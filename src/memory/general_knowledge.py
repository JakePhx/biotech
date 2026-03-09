"""
General Agent knowledge: store cures, ideas, simulations and their links.
Simple JSON-backed knowledge store with checksum + backup/restore.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from .memory_health import load_with_verify, save_with_backup

logger = logging.getLogger(__name__)


class GeneralKnowledge:
    """Knowledge graph–style store for the General Agent: cures, ideas, simulations."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self.cures: list[dict[str, Any]] = []
        self.ideas: list[dict[str, Any]] = []
        self.simulations_index: list[dict[str, Any]] = []
        self.trends: list[dict[str, Any]] = []
        if path and path.exists():
            self._load()

    def _load(self) -> None:
        if not self.path:
            return
        data, _ = load_with_verify(self.path)
        if data is None:
            return
        self.cures = data.get("cures", [])
        self.ideas = data.get("ideas", [])
        self.simulations_index = data.get("simulations_index", [])
        self.trends = data.get("trends", [])

    def save(self) -> None:
        if not self.path:
            return
        payload = {
            "cures": self.cures[-500:],
            "ideas": self.ideas[-500:],
            "simulations_index": self.simulations_index[-200:],
            "trends": self.trends[-100:],
        }
        if not save_with_backup(self.path, payload):
            logger.warning("GeneralKnowledge save failed: %s", self.path)

    def add_cure_finding(self, intervention: str, confidence: float, source: str, meta: dict[str, Any] | None = None) -> None:
        self.cures.append({
            "intervention": intervention,
            "confidence": confidence,
            "source": source,
            "meta": meta or {},
        })
        self.save()

    def add_idea(self, idea: str, disease: str, source_agent: str) -> None:
        self.ideas.append({"idea": idea, "disease": disease, "source_agent": source_agent})
        self.save()

    def record_simulation(self, sim_id: str, disease: str, agent_id: str) -> None:
        self.simulations_index.append({"sim_id": sim_id, "disease": disease, "agent_id": agent_id})
        self.save()

    def add_trend(self, disease_or_intervention: str, metric: str, value: float) -> None:
        self.trends.append({"topic": disease_or_intervention, "metric": metric, "value": value})
        self.save()
