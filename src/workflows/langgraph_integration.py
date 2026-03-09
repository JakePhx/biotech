"""
Optional LangGraph integration: wrap the handoff pipeline in a graph for standardised orchestration.
Use when langgraph is installed; otherwise handoff_runner is used.
Reduces boilerplate and improves maintainability via a mature agent framework.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def run_handoff_via_langgraph(
    simulation: Any,
    context: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """
    Run verify → improve → research → hypothesise → innovate as a LangGraph graph.
    Returns state dict if successful; otherwise None (fallback to handoff_runner).
    """
    try:
        from langgraph.graph import StateGraph, END, START
    except ImportError:
        logger.debug("LangGraph not installed; use handoff_runner instead")
        return None

    from ..data.schemas import Simulation
    from ..simulation_agent.tasks import (
        task_1_verify_simulation,
        task_2_improve_current,
        task_3_look_for_new_data,
        task_4_find_cure_solution,
        task_5_propose_new_ideas,
    )

    # State: dict with step_outputs, context, simulation, cure_solutions, new_ideas
    def node_verify(state: dict) -> dict:
        r = task_1_verify_simulation(state["simulation"], state["context"])
        state.setdefault("step_outputs", []).append(r.output)
        state.setdefault("context", {})["verification_issues"] = r.data.get("issues", [])
        return state

    def node_improve(state: dict) -> dict:
        r = task_2_improve_current(state["simulation"], state["context"])
        state.setdefault("step_outputs", []).append(r.output)
        state.setdefault("context", {})["improvement_suggestions"] = r.data.get("suggestions", [])
        return state

    def node_research(state: dict) -> dict:
        r = task_3_look_for_new_data(state["simulation"], state["context"])
        state.setdefault("step_outputs", []).append(r.output)
        state.setdefault("context", {})["new_data_summary"] = " ".join(
            str(d.get("title", d.get("snippet", d.get("content", ""))))[:200]
            for d in (r.data.get("new_data", []) + r.data.get("web_search_results", []))[:5]
        )
        return state

    def node_hypothesise(state: dict) -> dict:
        r = task_4_find_cure_solution(state["simulation"], state["context"])
        state.setdefault("step_outputs", []).append(r.output)
        state["cure_solutions"] = r.data.get("solutions", [])
        return state

    def node_innovate(state: dict) -> dict:
        r = task_5_propose_new_ideas(state["simulation"], state["context"])
        state.setdefault("step_outputs", []).append(r.output)
        state["new_ideas"] = r.data.get("ideas", [])
        return state

    graph = StateGraph(dict)
    graph.add_node("verify", node_verify)
    graph.add_node("improve", node_improve)
    graph.add_node("research", node_research)
    graph.add_node("hypothesise", node_hypothesise)
    graph.add_node("innovate", node_innovate)
    graph.add_edge(START, "verify")
    graph.add_edge("verify", "improve")
    graph.add_edge("improve", "research")
    graph.add_edge("research", "hypothesise")
    graph.add_edge("hypothesise", "innovate")
    graph.add_edge("innovate", END)
    app = graph.compile()

    initial: dict = {"simulation": simulation, "context": context, "step_outputs": [], "cure_solutions": [], "new_ideas": []}
    try:
        final = app.invoke(initial)
        return dict(final)
    except Exception as e:
        logger.warning("LangGraph run failed: %s", e)
        return None
