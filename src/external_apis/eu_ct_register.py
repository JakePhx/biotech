"""
EU Clinical Trials Register (EU CTR) client.
Search by condition or keyword; returns trial identifiers and titles.
API: https://www.clinicaltrialsregister.eu/ctr-search/search
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


class EUCTRegisterError(Exception):
    pass


class EUCTRegisterClient:
    """
    Client for EU Clinical Trials Register.
    Uses the public search endpoint (HTML or JSON if available); parses results.
    """

    def __init__(
        self,
        base_url: str = "https://www.clinicaltrialsregister.eu/ctr-search/search",
        timeout_seconds: int = 30,
        max_retries: int = 2,
        circuit_breaker_registry: Optional[Any] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.circuit_breaker_registry = circuit_breaker_registry

    def search(
        self,
        query: str,
        count: int = 10,
    ) -> list[dict[str, Any]]:
        """Search EU CTR by query (condition or keyword). Returns list of trial summaries."""
        if self.circuit_breaker_registry:
            return self.circuit_breaker_registry.call(
                "eu_ct_register",
                self._search_impl,
                query,
                count,
            )
        return self._search_impl(query, count)

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        """Internal search implementation."""
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                # EU CTR search: query parameter
                r = client.get(
                    self.base_url,
                    params={"query": query},
                    headers={"Accept": "application/json"},
                )
                r.raise_for_status()
                content_type = r.headers.get("content-type", "")
                if "json" in content_type:
                    data = r.json()
                    return self._parse_json_response(data, count)
                # HTML fallback: parse trial links
                return self._parse_html_response(r.text, query, count)
        except httpx.HTTPError as e:
            logger.warning("EU CTR request failed: %s", e)
            return []

    def _parse_json_response(self, data: dict, count: int) -> list[dict[str, Any]]:
        """Parse JSON response if API returns JSON."""
        out = []
        trials = data if isinstance(data, list) else data.get("trials", data.get("results", []))
        if not isinstance(trials, list):
            return []
        for t in trials[:count]:
            if isinstance(t, dict):
                out.append({
                    "eudract_id": t.get("eudractId") or t.get("eudract_id"),
                    "title": t.get("title") or t.get("trialName", ""),
                    "condition": t.get("condition", ""),
                    "source": "EU_CT_Register",
                })
        return out

    def _parse_html_response(self, html: str, query: str, count: int) -> list[dict[str, Any]]:
        """Parse HTML search results page for trial links and titles."""
        out = []
        # Pattern for trial number (e.g. EudraCT Number: 2020-001234-56)
        eudract_re = re.compile(r"EudraCT\s*Number[:\s]+(\d{4}-\d{6}-\d{2})", re.I)
        # Simple extraction: look for EudraCT numbers and preceding title-like text
        for m in eudract_re.finditer(html):
            eudract_id = m.group(1)
            snippet = html[max(0, m.start() - 200):m.end() + 100]
            title = snippet[:200].split(">")[-1].strip() if ">" in snippet else ""
            out.append({
                "eudract_id": eudract_id,
                "title": title or query,
                "condition": query,
                "source": "EU_CT_Register",
            })
            if len(out) >= count:
                break
        return out
