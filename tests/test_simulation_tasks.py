"""Unit tests for simulation agent tasks with mock LLM."""

import os
import pytest

# Force mock LLM before importing tasks
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.data.schemas import Simulation, SimulationType
from src.simulation_agent.tasks import (
    task_1_verify_simulation,
    task_2_improve_current,
    task_3_look_for_new_data,
    task_4_find_cure_solution,
    task_5_propose_new_ideas,
    TaskResult,
)


@pytest.fixture
def simulation(sample_simulation_payload):
    return Simulation(
        id=sample_simulation_payload["id"],
        type=SimulationType(sample_simulation_payload["type"]),
        disease_or_focus=sample_simulation_payload["disease_or_focus"],
        payload=sample_simulation_payload["payload"],
        metadata=sample_simulation_payload.get("metadata", {}),
        results_known=sample_simulation_payload.get("results_known", True),
    )


def test_task_1_verify_returns_result(simulation):
    result = task_1_verify_simulation(simulation, {})
    assert isinstance(result, TaskResult)
    assert result.task_name == "verify_simulation"
    assert "issues" in result.data or "valid" in result.data


def test_task_2_improve_returns_suggestions(simulation):
    result = task_2_improve_current(simulation, {})
    assert result.task_name == "improve_current"
    assert "suggestions" in result.data
    assert isinstance(result.data["suggestions"], list)


def test_task_3_look_for_new_data_returns_list(simulation):
    result = task_3_look_for_new_data(simulation, {})
    assert result.task_name == "look_for_new_data"
    assert "new_data" in result.data
    assert isinstance(result.data["new_data"], list)


def test_task_4_find_cure_returns_solutions(simulation):
    result = task_4_find_cure_solution(simulation, {})
    assert result.task_name == "find_cure_solution"
    assert "solutions" in result.data
    assert isinstance(result.data["solutions"], list)


def test_task_5_propose_ideas_returns_ideas(simulation):
    result = task_5_propose_new_ideas(simulation, {})
    assert result.task_name == "propose_new_ideas"
    assert "ideas" in result.data
    assert isinstance(result.data["ideas"], list)
