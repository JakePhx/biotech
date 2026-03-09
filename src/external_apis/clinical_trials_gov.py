"""
ClinicalTrials.gov API v2 client.
Query by condition (disease) and return study summaries.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class ClinicalTrialsGovError(Exception):
    pass


class ClinicalTrialsGovClient:
    """Client for ClinicalTrials.gov API v2."""

    def __init__(
        self,
        base_url: str = "https://clinicaltrials.gov/api/v2/studies",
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
        condition: str,
        count: int = 10,
    ) -> list[dict[str, Any]]:
        """Search studies by condition (disease). Returns list of study summaries."""
        if self.circuit_breaker_registry:
            return self.circuit_breaker_registry.call(
                "clinical_trials_gov",
                self._search_impl,
                condition,
                count,
            )
        return self._search_impl(condition, count)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    )
    def _search_impl(
        self,
        condition: str,
        count: int,
    ) -> list[dict[str, Any]]:
        """Internal search implementation."""
        params = {"query.cond": condition, "pageSize": min(count, 100), "format": "json"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(self.base_url, params=params)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as e:
            logger.warning("ClinicalTrials.gov request failed: %s", e)
            from ..utils.prometheus_metrics import increment_api_errors
            increment_api_errors()
            return []
        from ..utils.prometheus_metrics import increment_api_calls
        increment_api_calls()
        studies = data.get("studies") or []
        out = []
        for s in studies[:count]:
            protocol = s.get("protocolSection", {}) or {}
            ident = protocol.get("identificationModule", {}) or {}
            cond = protocol.get("conditionsModule", {}) or {}
            out.append({
                "nct_id": ident.get("nctId"),
                "brief_title": ident.get("briefTitle"),
                "conditions": cond.get("conditions", []),
                "source": "ClinicalTrials.gov",
            })
        return out
