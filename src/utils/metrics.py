"""
Optional Prometheus-style metrics: reports per minute, agent uptime, cure discoveries.
Enable via settings.metrics.enabled and expose on settings.metrics.port.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# In-memory counters for now; replace with prometheus_client when enabled
_metrics: dict[str, Any] = {
    "reports_total": 0,
    "cure_findings_total": 0,
    "agents_active": 0,
}


def increment_reports() -> None:
    _metrics["reports_total"] += 1


def increment_cure_findings() -> None:
    _metrics["cure_findings_total"] += 1


def set_agents_active(n: int) -> None:
    _metrics["agents_active"] = n


def get_metrics() -> dict[str, Any]:
    return dict(_metrics)
