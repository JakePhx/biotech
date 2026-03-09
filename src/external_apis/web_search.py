"""
General web search (e.g. Tavily) for non-biomedical insights:
regulatory news, patient forum trends, off-label uses, etc.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


class WebSearchError(Exception):
    pass


class TavilyClient:
    """
    Tavily API client for general web search.
    Use for regulatory news, patient forums, off-label uses, non-biomedical context.
    """

    def __init__(
        self,
        api_key_env: str = "TAVILY_API_KEY",
        base_url: str = "https://api.tavily.com/search",
        timeout_seconds: int = 30,
        max_results: int = 5,
    ):
        import os
        self.api_key = os.environ.get(api_key_env, "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_seconds
        self.max_results = max_results

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        include_domains: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """
        Search the web. Returns list of {title, url, content, score}.
        """
        if not self.api_key:
            logger.debug("TAVILY_API_KEY not set; returning empty web results")
            return []
        n = max_results or self.max_results
        try:
            with httpx.Client(timeout=self.timeout) as client:
                payload = {
                    "api_key": self.api_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": n,
                }
                if include_domains:
                    payload["include_domains"] = include_domains
                r = client.post(f"{self.base_url}", json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as e:
            logger.warning("Tavily request failed: %s", e)
            return []
        results = data.get("results", [])
        out = []
        for r in results[:n]:
            out.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")[:500],
                "score": r.get("score"),
                "source": "tavily",
            })
        return out


def get_web_search_client() -> Optional[TavilyClient]:
    """Factory: return Tavily client if enabled and API key set."""
    from ..settings import get_settings
    import os
    s = get_settings()
    tavily = getattr(s.external_apis, "tavily", None)
    if not tavily or not getattr(tavily, "enabled", False):
        return None
    key_env = getattr(tavily, "api_key_env", "TAVILY_API_KEY")
    if not os.environ.get(key_env):
        return None
    return TavilyClient(
        api_key_env=key_env,
        timeout_seconds=getattr(tavily, "timeout_seconds", 30),
        max_results=getattr(tavily, "max_results", 5),
    )
