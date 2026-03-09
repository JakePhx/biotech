"""
Simulation Agent: one per simulation.
Runs the 5 tasks continuously with memory; reports to the General Agent via the hub.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..data.schemas import Simulation, AgentReport
from ..orchestration.messaging import Message, MessageHub, MessageType
from ..memory import AgentMemory
from ..plugins import simulation_task_registry
from ..workflows import run_handoff_cycle, HandoffState
from .tasks import TaskResult

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class SimulationAgent:
    """
    One agent per simulation. Tasks:
    1. Verify current simulation
    2. Improve current
    3. Look for new data (disease/research)
    4. Find cure/solution
    5. Propose new ideas
    Uses AgentMemory for stateful context across cycles.
    """

    def __init__(
        self,
        agent_id: str,
        simulation: Simulation,
        poll_interval: Optional[int] = None,
        memory_path: Optional[Path] = None,
        max_memory_history: int = 100,
    ):
        self.agent_id = agent_id
        self.simulation = simulation
        self._hub: Optional[MessageHub] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # Adaptive polling: longer for retrospective (known results), shorter for blinded/prospective
        if poll_interval is None:
            from ..settings import get_settings
            s = get_settings()
            if simulation.results_known:
                self._poll_interval = s.simulation_agent.poll_interval_seconds * 2  # Slower for retrospective
            else:
                self._poll_interval = s.simulation_agent.poll_interval_seconds  # Normal for blinded/prospective
        else:
            self._poll_interval = poll_interval
        self._memory = AgentMemory(
            agent_id=agent_id,
            persist_path=memory_path,
            max_history=max_memory_history,
        )
        from ..settings import get_settings
        self._use_handoff = get_settings().simulation_agent.use_handoff_workflow

    def set_hub(self, hub: MessageHub) -> None:
        self._hub = hub

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Simulation agent started: %s (sim=%s)", self.agent_id, self.simulation.id)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def is_alive(self) -> bool:
        """True if the agent's run loop thread is alive (for supervisor health checks)."""
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        while self._running:
            report = self._run_cycle()
            if self._hub and report:
                payload = report.to_dict()
                msg = Message(
                    type=MessageType.AGENT_REPORT,
                    source_id=self.agent_id,
                    target_id="general",
                    payload=payload,
                )
                self._hub.publish(msg)
            time.sleep(self._poll_interval)

    def _run_cycle(self) -> Optional[AgentReport]:
        context: dict = {
            "memory_summary": self._memory.get_context_summary(),
            "new_data_summary": "",
        }

        if self._use_handoff:
            # Handoff workflow: verify → improve → research → hypothesise → innovate (sequential)
            state = run_handoff_cycle(self.simulation, context, state=None)
            findings = state.step_outputs
            improvements = state.improvement_suggestions
            new_data_found = state.new_data + state.web_search_results
            cure_solutions = state.cure_solutions
            new_ideas = state.new_ideas
        else:
            # Legacy: run all tasks independently (no handoff)
            findings = []
            improvements = []
            new_data_found = []
            cure_solutions = []
            new_ideas = []
            tasks = simulation_task_registry.all_tasks()
            if not tasks:
                from .tasks import ALL_TASKS
                tasks = ALL_TASKS
            for task_fn in tasks:
                try:
                    result: TaskResult = task_fn(self.simulation, context)
                    findings.append(result.output)
                    if result.task_name == "improve_current" and result.data.get("suggestions"):
                        improvements.extend(result.data["suggestions"])
                    if result.task_name == "look_for_new_data":
                        new_data_found.extend(result.data.get("new_data", []))
                        new_data_found.extend(result.data.get("web_search_results", []))
                        context["new_data_summary"] = " ".join(
                            str(d.get("title", d.get("snippet", d.get("content", ""))))[:200]
                            for d in (result.data.get("new_data", []) + result.data.get("web_search_results", []))[:5]
                        )
                    if result.task_name == "find_cure_solution" and result.data.get("solutions"):
                        cure_solutions.extend(result.data["solutions"])
                    if result.task_name == "propose_new_ideas" and result.data.get("ideas"):
                        new_ideas.extend(result.data["ideas"])
                except Exception as e:
                    task_name = getattr(task_fn, "task_name", task_fn.__name__)
                    logger.exception("Agent %s task %s failed: %s", self.agent_id, task_name, e)
                    findings.append(f"Error: {e}")

        report = AgentReport(
            agent_id=self.agent_id,
            simulation_id=self.simulation.id,
            task="full_cycle",
            findings=" | ".join(findings),
            improvements=improvements,
            new_data_found=new_data_found,
            cure_solutions=cure_solutions,
            new_ideas=new_ideas,
            timestamp=datetime.utcnow().isoformat(),
            raw={"disease": self.simulation.disease_or_focus, "results_known": self.simulation.results_known},
        )
        self._memory.add_report(report.to_dict())
        from ..utils.prometheus_metrics import increment_simulation_cycles
        increment_simulation_cycles()
        return report
