"""
Per-agent memory: store past reports and findings for context.
Backend: JSON file per agent (or SQLite). Supports checksum + backup/restore.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from .memory_health import load_with_verify, save_with_backup

logger = logging.getLogger(__name__)


class AgentMemory:
    """In-memory + optional JSON persistence for a single simulation agent."""

    def __init__(
        self,
        agent_id: str,
        persist_path: Optional[Path] = None,
        max_history: int = 100,
    ):
        self.agent_id = agent_id
        self.persist_path = persist_path
        self.max_history = max_history
        self._reports: list[dict[str, Any]] = []
        self._findings: list[str] = []
        self._improvements: list[str] = []
        self._cure_solutions: list[str] = []
        self._new_ideas: list[str] = []
        if persist_path and persist_path.exists():
            self._load()

    def _load(self) -> None:
        if not self.persist_path:
            return
        data, _ = load_with_verify(self.persist_path)
        if data is None:
            return
        self._reports = data.get("reports", [])[-self.max_history:]
        self._findings = data.get("findings", [])[-self.max_history:]
        self._improvements = data.get("improvements", [])[-self.max_history:]
        self._cure_solutions = data.get("cure_solutions", [])[-self.max_history:]
        self._new_ideas = data.get("new_ideas", [])[-self.max_history:]

    def save(self) -> None:
        if not self.persist_path:
            return
        payload = {
            "agent_id": self.agent_id,
            "reports": self._reports[-self.max_history:],
            "findings": self._findings[-self.max_history:],
            "improvements": self._improvements[-self.max_history:],
            "cure_solutions": self._cure_solutions[-self.max_history:],
            "new_ideas": self._new_ideas[-self.max_history:],
        }
        if not save_with_backup(self.persist_path, payload):
            logger.warning("AgentMemory save failed for %s", self.agent_id)

    def add_report(self, report_dict: dict[str, Any]) -> None:
        self._reports.append(report_dict)
        if len(self._reports) > self.max_history:
            self._reports = self._reports[-self.max_history:]
        for s in (report_dict.get("cure_solutions") or []):
            if s and s not in self._cure_solutions:
                self._cure_solutions.append(s)
        for s in (report_dict.get("new_ideas") or []):
            if s and s not in self._new_ideas:
                self._new_ideas.append(s)
        for s in (report_dict.get("improvements") or []):
            if s and s not in self._improvements:
                self._improvements.append(s)
        self._findings.append(report_dict.get("findings", "")[:500])
        if len(self._findings) > self.max_history:
            self._findings = self._findings[-self.max_history:]
        self.save()

    def get_context_summary(self) -> str:
        """Summary of past findings for LLM context (avoid repetition)."""
        lines = []
        if self._cure_solutions:
            lines.append("Previous cure hypotheses: " + "; ".join(self._cure_solutions[-10:]))
        if self._new_ideas:
            lines.append("Previous ideas: " + "; ".join(self._new_ideas[-10:]))
        if self._improvements:
            lines.append("Previous improvements: " + "; ".join(self._improvements[-5:]))
        return "\n".join(lines) if lines else "No prior history."

    def get_recent_reports(self, n: int = 5) -> list[dict]:
        return self._reports[-n:]
