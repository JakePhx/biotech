"""
Evaluate and retire underperforming agents.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


class AgentRetirementPolicy:
    def __init__(
        self,
        productivity_threshold: float = 0.05,
        accuracy_threshold: float = 0.6,
        min_cycles: int = 10,
    ):
        """
        productivity_threshold: min ratio (cure_hypotheses / cycles) below which agent is retired.
        accuracy_threshold: for retrospective agents, min accuracy below which retired.
        min_cycles: do not retire before this many cycles.
        """
        self.productivity_threshold = productivity_threshold
        self.accuracy_threshold = accuracy_threshold
        self.min_cycles = min_cycles

    def should_retire(self, agent_stats: Dict[str, Any]) -> bool:
        """
        agent_stats should contain:
        - total_cycles (int)
        - total_cure_hypotheses (int)
        - optionally: accuracy (float) for retrospective simulations
        """
        total_cycles = agent_stats.get("total_cycles", 0)
        if total_cycles < self.min_cycles:
            return False
        total_cures = agent_stats.get("total_cure_hypotheses", 0)
        productivity = total_cures / total_cycles if total_cycles else 0
        if productivity < self.productivity_threshold:
            return True
        if "accuracy" in agent_stats and agent_stats["accuracy"] < self.accuracy_threshold:
            return True
        return False
