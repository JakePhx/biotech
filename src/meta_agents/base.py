"""
Base for meta-agents: specialised agents the General Agent can hand off to for complex meta-tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class MetaTaskResult:
    """Result from a meta-agent."""
    meta_agent_id: str
    success: bool
    output: str
    data: dict[str, Any]


class BaseMetaAgent(ABC):
    """Base class for Literature Synthesis, Synthetic Design, etc."""

    @property
    @abstractmethod
    def meta_agent_id(self) -> str:
        pass

    @abstractmethod
    def run(self, context: dict[str, Any]) -> MetaTaskResult:
        """Execute the meta-task; context contains reports, knowledge, etc."""
        pass
