"""
PubMed E-utilities client.
Search by term (disease/intervention) and return article IDs and snippets.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class PubMedError(Exception):
    pass


class PubMedRateLimitError(PubMedError):
    pass


class _RateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._last = 0.0

    def configure(self, min_interval_seconds: float) -> None:
        min_interval = max(0.0, float(min_interval_seconds))
        if min_interval <= 0:
            return
        with self._lock:
            # Keep the strictest (largest) interval across callers.
            if min_interval > self._min_interval:
                self._min_interval = min_interval

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last = time.monotonic()


_GLOBAL_RATE_LIMITER = _RateLimiter(0.0)


def _get_rate_limiter(requests_per_second: float) -> _RateLimiter:
    if requests_per_second and requests_per_second > 0:
        _GLOBAL_RATE_LIMITER.configure(1.0 / float(requests_per_second))
    return _GLOBAL_RATE_LIMITER


@dataclass
class _CacheEntry:
    value: str
    expires_at: float


class _TTLCache:
    def __init__(self, ttl_seconds: int, max_entries: int = 2048) -> None:
        self._ttl = max(0, int(ttl_seconds))
        self._max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        if self._ttl <= 0:
            return None
        now = time.time()
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            if entry.expires_at <= now:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return entry.value

    def set(self, key: str, value: str) -> None:
        if self._ttl <= 0:
            return
        now = time.time()
        with self._lock:
            self._data[key] = _CacheEntry(value=value, expires_at=now + self._ttl)
            self._data.move_to_end(key)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)


_GLOBAL_CACHE: _TTLCache | None = None
_GLOBAL_CACHE_LOCK = threading.Lock()


def _get_cache(ttl_seconds: int, max_entries: int) -> _TTLCache:
    global _GLOBAL_CACHE
    with _GLOBAL_CACHE_LOCK:
        if _GLOBAL_CACHE is None:
            _GLOBAL_CACHE = _TTLCache(ttl_seconds=ttl_seconds, max_entries=max_entries)
        return _GLOBAL_CACHE


class PubMedClient:
    """Client for NCBI PubMed E-utilities."""

    def __init__(
        self,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        timeout_seconds: int = 30,
        max_retries: int = 2,
        api_key_env: str = "NCBI_API_KEY",
        tool: Optional[str] = None,
        email: Optional[str] = None,
        requests_per_second: float = 3.0,
        backoff_min_seconds: float = 1.0,
        backoff_max_seconds: float = 10.0,
        cache_ttl_seconds: int = 86400,
        cache_max_entries: int = 2048,
        circuit_breaker_registry: Optional[Any] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.api_key = os.environ.get(api_key_env) if api_key_env else None
        self.tool = tool
        self.email = email
        self._rate_limiter = _get_rate_limiter(requests_per_second)
        self._backoff_min = max(0.0, float(backoff_min_seconds))
        self._backoff_max = max(0.0, float(backoff_max_seconds))
        self._cache = _get_cache(cache_ttl_seconds, cache_max_entries)
        self.circuit_breaker_registry = circuit_breaker_registry

    def search(
        self,
        term: str,
        max_results: int = 10,
    ) -> list[dict[str, Any]]:
        """Search PubMed; return list of {pmid, title, snippet}."""
        if self.circuit_breaker_registry:
            return self.circuit_breaker_registry.call(
                "pubmed",
                self._search_impl,
                term,
                max_results,
            )
        return self._search_impl(term, max_results)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    )
    def _search_impl(
        self,
        term: str,
        max_results: int,
    ) -> list[dict[str, Any]]:
        """Internal search implementation."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                # esearch
                r = self._request_with_backoff(
                    client,
                    f"{self.base_url}/esearch.fcgi",
                    params={
                        "db": "pubmed",
                        "term": term,
                        "retmax": max_results,
                        "retmode": "json",
                    },
                )
                data = r.json()
        except (httpx.HTTPError, PubMedError) as e:
            logger.warning("PubMed request failed: %s", e)
            from ..utils.prometheus_metrics import increment_api_errors
            increment_api_errors()
            return []
        from ..utils.prometheus_metrics import increment_api_calls
        increment_api_calls()
        id_list = data.get("esearchresult", {}).get("idlist", [])
        if not id_list:
            return []
        # efetch for titles
        text = ""
        try:
            cached = self._cache.get(id_list[0])
            if cached is not None:
                text = cached
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    r2 = self._request_with_backoff(
                        client,
                        f"{self.base_url}/efetch.fcgi",
                        params={
                            "db": "pubmed",
                            "id": ",".join(id_list),
                            "rettype": "abstract",
                            "retmode": "text",
                        },
                    )
                    text = r2.text
                    for pmid in id_list:
                        self._cache.set(pmid, text)
        except (httpx.HTTPError, PubMedError) as e:
            logger.warning("PubMed efetch failed: %s", e)
            from ..utils.prometheus_metrics import increment_api_errors
            increment_api_errors()
        out = []
        for i, pmid in enumerate(id_list):
            out.append({
                "pmid": pmid,
                "title": f"PubMed {pmid}",
                "snippet": text[:500] if i == 0 else "",
                "source": "PubMed",
            })
        return out

    def _request_with_backoff(
        self,
        client: httpx.Client,
        url: str,
        params: dict[str, Any],
    ) -> httpx.Response:
        params = dict(params)
        if self.api_key:
            params["api_key"] = self.api_key
        if self.tool:
            params["tool"] = self.tool
        if self.email:
            params["email"] = self.email

        attempts = 0
        while True:
            self._rate_limiter.wait()
            try:
                resp = client.get(url, params=params)
            except httpx.HTTPError as e:
                attempts += 1
                if attempts > self.max_retries:
                    raise
                self._sleep_backoff(attempts, None)
                continue

            if resp.status_code == 429:
                attempts += 1
                if attempts > self.max_retries:
                    raise PubMedRateLimitError("PubMed rate limit exceeded (HTTP 429)")
                self._sleep_backoff(attempts, resp)
                continue

            resp.raise_for_status()
            return resp

    def _sleep_backoff(self, attempts: int, resp: Optional[httpx.Response]) -> None:
        retry_after = None
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
        base = self._backoff_min * (2 ** max(0, attempts - 1))
        if retry_after and retry_after.isdigit():
            base = max(base, float(retry_after))
        wait_for = min(self._backoff_max, base)
        wait_for += random.uniform(0.0, 0.5)
        if wait_for > 0:
            logger.info("PubMed backoff %.2fs (attempt %s)", wait_for, attempts)
            time.sleep(wait_for)
