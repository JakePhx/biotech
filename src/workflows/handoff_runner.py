"""
Handoff runner: executes simulation tasks in sequence (verify → improve → research → hypothesise → innovate).
Each step receives handoff state from the previous; output is passed to the next.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from ..data.schemas import Simulation
from ..plugins import simulation_task_registry
from .handoff_state import HandoffState

logger = logging.getLogger(__name__)

# Ordered step names for handoff pipeline (must match task_name in tasks)
HANDOFF_PIPELINE = [
    "verify_simulation",
    "improve_current",
    "look_for_new_data",
    "find_cure_solution",
    "propose_new_ideas",
]


def get_tasks_in_handoff_order() -> list[Callable]:
    """Return tasks in pipeline order from registry (or fallback)."""
    all_tasks = simulation_task_registry.all_tasks()
    if not all_tasks:
        from ..simulation_agent.tasks import ALL_TASKS
        all_tasks = ALL_TASKS
    name_to_fn = {getattr(fn, "task_name", fn.__name__): fn for fn in all_tasks}
    ordered = []
    for name in HANDOFF_PIPELINE:
        if name in name_to_fn:
            ordered.append(name_to_fn[name])
    # Append any registered tasks not in pipeline
    for fn in all_tasks:
        n = getattr(fn, "task_name", fn.__name__)
        if n not in HANDOFF_PIPELINE and fn not in ordered:
            ordered.append(fn)
    return ordered


def run_handoff_cycle(
    simulation: Simulation,
    context: dict,
    state: Optional[HandoffState] = None,
) -> HandoffState:
    """
    Run one handoff cycle: execute each task in order, updating state after each.
    Returns the final HandoffState (and context is updated with state for next steps).
    """
    if state is None:
        state = HandoffState()
    tasks = get_tasks_in_handoff_order()
    for task_fn in tasks:
        task_name = getattr(task_fn, "task_name", task_fn.__name__)
        # Inject previous step outputs into context for handoff protocol
        context["handoff_state"] = state.to_context_dict()
        context["previous_step_outputs"] = state.step_outputs
        try:
            result = task_fn(simulation, context)
            state.step_outputs.append(result.output)
            # Update state from result for next step
            if result.task_name == "verify_simulation":
                state.verification_issues = result.data.get("issues", [])
                state.verification_valid = result.data.get("valid", True)
            elif result.task_name == "improve_current":
                state.improvement_suggestions = result.data.get("suggestions", [])
            elif result.task_name == "look_for_new_data":
                state.new_data = result.data.get("new_data", [])
                state.web_search_results = result.data.get("web_search_results", state.web_search_results)
            elif result.task_name == "find_cure_solution":
                state.cure_solutions = result.data.get("solutions", [])
            elif result.task_name == "propose_new_ideas":
                state.new_ideas = result.data.get("ideas", [])
        except Exception as e:
            logger.exception("Handoff step %s failed: %s", task_name, e)
            state.step_outputs.append(f"Error in {task_name}: {e}")
    return state
