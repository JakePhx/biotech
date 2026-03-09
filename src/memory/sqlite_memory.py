"""
SQLite-backed agent memory for scale (concurrent reads, single file).
Use when memory.backend = "sqlite".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AgentMemorySQLite:
    """Per-agent memory persisted in a shared SQLite DB. Faster at scale than JSON per agent."""

    def __init__(
        self,
        agent_id: str,
        db_path: Optional[Path] = None,
        max_history: int = 100,
    ):
        self.agent_id = agent_id
        self.db_path = db_path or Path("data/memory/agent_memory.db")
        self.max_history = max_history
        self._reports: list[dict] = []
        self._cure_solutions: list[str] = []
        self._new_ideas: list[str] = []
        self._improvements: list[str] = []
        self._findings: list[str] = []
        self._init_db()
        self._load()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        import sqlite3
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_reports (
                agent_id TEXT, report_json TEXT, created_at REAL,
                PRIMARY KEY (agent_id, created_at)
            )
        """)
        conn.commit()
        conn.close()

    def _load(self) -> None:
        import sqlite3
        try:
            conn = sqlite3.connect(str(self.db_path))
            rows = conn.execute(
                "SELECT report_json FROM agent_reports WHERE agent_id = ? ORDER BY created_at DESC LIMIT ?",
                (self.agent_id, self.max_history),
            ).fetchall()
            conn.close()
            for (report_json,) in reversed(rows):
                r = json.loads(report_json)
                self._reports.append(r)
                for s in (r.get("cure_solutions") or []):
                    if s and s not in self._cure_solutions:
                        self._cure_solutions.append(s)
                for s in (r.get("new_ideas") or []):
                    if s and s not in self._new_ideas:
                        self._new_ideas.append(s)
                for s in (r.get("improvements") or []):
                    if s and s not in self._improvements:
                        self._improvements.append(s)
                self._findings.append((r.get("findings") or "")[:500])
        except Exception as e:
            logger.warning("AgentMemorySQLite load failed: %s", e)

    def save(self) -> None:
        pass  # Persisted in add_report

    def add_report(self, report_dict: dict[str, Any]) -> None:
        import sqlite3
        import time
        self._reports.append(report_dict)
        for s in (report_dict.get("cure_solutions") or []):
            if s and s not in self._cure_solutions:
                self._cure_solutions.append(s)
        for s in (report_dict.get("new_ideas") or []):
            if s and s not in self._new_ideas:
                self._new_ideas.append(s)
        for s in (report_dict.get("improvements") or []):
            if s and s not in self._improvements:
                self._improvements.append(s)
        self._findings.append((report_dict.get("findings") or "")[:500])
        if len(self._reports) > self.max_history:
            self._reports = self._reports[-self.max_history:]
        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.execute(
                "INSERT INTO agent_reports (agent_id, report_json, created_at) VALUES (?, ?, ?)",
                (self.agent_id, json.dumps(report_dict), time.time()),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("AgentMemorySQLite add_report failed: %s", e)

    def get_context_summary(self) -> str:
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
