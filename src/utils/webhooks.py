"""
Webhook notifications: fire-and-forget POST of CURE_FINDING (and future events) to external URLs.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)


def _post_url(url: str, payload: dict[str, Any], timeout: int = 10) -> None:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=timeout)
    except Exception as e:
        logger.warning("Webhook POST to %s failed: %s", url, e)


def notify_cure_finding(cure: str, confidence: float, source: str = "general", meta: dict[str, Any] | None = None) -> None:
    """POST CURE_FINDING payload to all configured webhook URLs (fire-and-forget)."""
    try:
        from ..settings import get_settings
        settings = get_settings()
        urls = getattr(settings.notifications, "cure_finding_webhook_urls", None) or []
    except Exception as e:
        logger.debug("Could not get webhook URLs: %s", e)
        return
    if not urls:
        return
    payload = {
        "event": "CURE_FINDING",
        "cure": cure,
        "confidence": confidence,
        "source": source,
        "meta": meta or {},
    }
    for url in urls:
        t = threading.Thread(target=_post_url, args=(url, payload), daemon=True)
        t.start()
