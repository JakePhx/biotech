"""
Prometheus metrics: reports processed, cures found, LLM calls, cache hits, etc.
Persists to data/metrics.json so the dashboard container can read live values.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# In-memory counters; replace with prometheus_client when enabled
_metrics: dict[str, Any] = {
    "reports_processed_total": 0,
    "cure_findings_total": 0,
    "llm_calls_total": 0,
    "llm_cache_hits_total": 0,
    "llm_cache_misses_total": 0,
    "api_calls_total": 0,
    "api_errors_total": 0,
    "agents_active": 0,
    "simulation_cycles_total": 0,
}
_metrics_lock = threading.Lock()

def _metrics_file() -> Path:
    base = Path(os.environ.get("DATA_DIR", "data"))
    base.mkdir(parents=True, exist_ok=True)
    return base / "metrics.json"

def _persist() -> None:
    """Write current metrics to disk so the dashboard can read them."""
    try:
        p = _metrics_file()
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(_metrics, f)
        tmp.replace(p)
    except Exception as e:
        logger.debug("Could not persist metrics: %s", e)


def increment_reports_processed() -> None:
    with _metrics_lock:
        _metrics["reports_processed_total"] += 1
    _persist()


def increment_cure_findings() -> None:
    with _metrics_lock:
        _metrics["cure_findings_total"] += 1
    _persist()


def increment_llm_calls() -> None:
    with _metrics_lock:
        _metrics["llm_calls_total"] += 1


def increment_llm_cache_hit() -> None:
    with _metrics_lock:
        _metrics["llm_cache_hits_total"] += 1


def increment_llm_cache_miss() -> None:
    with _metrics_lock:
        _metrics["llm_cache_misses_total"] += 1


def increment_api_calls() -> None:
    with _metrics_lock:
        _metrics["api_calls_total"] += 1


def increment_api_errors() -> None:
    with _metrics_lock:
        _metrics["api_errors_total"] += 1


def set_agents_active(n: int) -> None:
    with _metrics_lock:
        _metrics["agents_active"] = n
    _persist()


def increment_simulation_cycles() -> None:
    with _metrics_lock:
        _metrics["simulation_cycles_total"] += 1
    _persist()


def get_metrics() -> dict[str, Any]:
    """Return all metrics. Reads from shared file if this is the dashboard process."""
    try:
        p = _metrics_file()
        if p.exists():
            with open(p) as f:
                return json.load(f)
    except Exception:
        pass
    return dict(_metrics)


def expose_prometheus(port: int = 9090) -> None:
    """Start Prometheus HTTP server (if prometheus_client installed)."""
    try:
        from prometheus_client import Counter, Gauge, start_http_server
        # Define Prometheus metrics
        reports_counter = Counter("reports_processed_total", "Total reports processed")
        cures_counter = Counter("cure_findings_total", "Total cure findings")
        llm_calls_counter = Counter("llm_calls_total", "Total LLM calls")
        llm_cache_hits_counter = Counter("llm_cache_hits_total", "LLM cache hits")
        llm_cache_misses_counter = Counter("llm_cache_misses_total", "LLM cache misses")
        api_calls_counter = Counter("api_calls_total", "Total API calls")
        api_errors_counter = Counter("api_errors_total", "Total API errors")
        agents_gauge = Gauge("agents_active", "Active agents")
        cycles_counter = Counter("simulation_cycles_total", "Total simulation cycles")

        # Sync from in-memory to Prometheus
        def sync_metrics():
            reports_counter._value._value = _metrics["reports_processed_total"]
            cures_counter._value._value = _metrics["cure_findings_total"]
            llm_calls_counter._value._value = _metrics["llm_calls_total"]
            llm_cache_hits_counter._value._value = _metrics["llm_cache_hits_total"]
            llm_cache_misses_counter._value._value = _metrics["llm_cache_misses_total"]
            api_calls_counter._value._value = _metrics["api_calls_total"]
            api_errors_counter._value._value = _metrics["api_errors_total"]
            agents_gauge.set(_metrics["agents_active"])
            cycles_counter._value._value = _metrics["simulation_cycles_total"]

        start_http_server(port)
        logger.info("Prometheus metrics server started on port %d", port)
        return sync_metrics
    except ImportError:
        logger.warning("prometheus_client not installed; metrics disabled")
        return None
