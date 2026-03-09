"""
Simulation agent that runs a Jupyter notebook each cycle and reports results.
Use for client-provided notebook-based simulations (e.g. 9 .ipynb files in agents/).
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..data.schemas import Simulation, AgentReport
from ..orchestration.messaging import Message, MessageHub, MessageType
from ..memory import AgentMemory
from ..notebook_runner import run_notebook

logger = logging.getLogger(__name__)


class NotebookSimulationAgent:
    """
    One agent per notebook simulation. Each poll cycle executes the notebook
    and sends an AgentReport built from the run output.
    """

    def __init__(
        self,
        agent_id: str,
        simulation: Simulation,
        notebook_path: Path | str,
        poll_interval: Optional[int] = None,
        memory_path: Optional[Path] = None,
        max_memory_history: int = 100,
        timeout_seconds: int = 300,
    ):
        self.agent_id = agent_id
        self.simulation = simulation
        self._notebook_path = Path(notebook_path)
        self._hub: Optional[MessageHub] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._poll_interval = poll_interval or 60
        self._timeout = timeout_seconds
        self._memory = AgentMemory(
            agent_id=agent_id,
            persist_path=Path(memory_path) if memory_path else None,
            max_history=max_memory_history,
        )

    def set_hub(self, hub: MessageHub) -> None:
        self._hub = hub

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Notebook simulation agent started: %s (notebook=%s)", self.agent_id, self._notebook_path.name)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        while self._running:
            report = self._run_cycle()
            if self._hub and report:
                msg = Message(
                    type=MessageType.AGENT_REPORT,
                    source_id=self.agent_id,
                    target_id="general",
                    payload=report.to_dict(),
                )
                self._hub.publish(msg)
            time.sleep(self._poll_interval)

    def _run_cycle(self) -> Optional[AgentReport]:
        cwd = self._notebook_path.parent
        result = run_notebook(
            self._notebook_path,
            cwd=cwd,
            timeout_seconds=self._timeout,
        )
        findings = result.get("findings", "")
        cure_solutions = result.get("cure_solutions") or []
        new_ideas = result.get("new_ideas") or []
        improvements = result.get("improvements") or []
        cell_errors = result.get("cell_errors") or []
        success = result.get("success", False)
        status = "ok" if success else ("failed" if not result.get("findings") else "partial")
        if result.get("error"):
            findings = f"[Error: {result['error']}]\n{findings}"

        report = AgentReport(
            agent_id=self.agent_id,
            simulation_id=self.simulation.id,
            task="notebook_run",
            findings=findings[:10000],
            improvements=improvements,
            new_data_found=[],
            cure_solutions=cure_solutions,
            new_ideas=new_ideas,
            timestamp=datetime.utcnow().isoformat(),
            status=status,
            cell_errors=cell_errors,
            error_detail=result.get("error"),
            raw={
                "disease": self.simulation.disease_or_focus,
                "results_known": self.simulation.results_known,
                "notebook": self._notebook_path.name,
                "success": success,
            },
        )
        self._memory.add_report(report.to_dict())
        return report
