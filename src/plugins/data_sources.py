"""
Plugin system for external data sources: register custom API clients via entry points.
In pyproject.toml: [project.entry-points."aging_cure.data_sources"] name = "module:function"
Function should return a client with a .search(query, **kwargs) -> list[dict] method.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, List

logger = logging.getLogger(__name__)

_DATA_SOURCE_REGISTRY: dict[str, Callable[..., Any]] = {}


def register_data_source(name: str, factory: Callable[..., Any]) -> None:
    """Register a data source factory (e.g. returns client with .search())."""
    _DATA_SOURCE_REGISTRY[name] = factory


def get_data_sources() -> dict[str, Callable[..., Any]]:
    """Return all registered data source factories."""
    _load_entry_points()
    return dict(_DATA_SOURCE_REGISTRY)


def _load_entry_points() -> None:
    """Load entry points from aging_cure.data_sources."""
    try:
        import importlib.metadata
        eps = importlib.metadata.entry_points()
        group = getattr(eps, "select", lambda g: [])("aging_cure.data_sources") or getattr(eps, "get", lambda g: []).get("aging_cure.data_sources", [])
        for ep in group:
            try:
                factory = ep.load()
                register_data_source(ep.name, factory)
            except Exception as e:
                logger.warning("Failed to load data source %s: %s", ep.name, e)
    except Exception as e:
        logger.debug("Entry points not available: %s", e)
