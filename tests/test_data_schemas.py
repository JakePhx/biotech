"""Tests for data schemas and validation."""

import pytest

from src.data.schemas import (
    Simulation,
    SimulationType,
    AgentReport,
    validate_payload_against_schema,
    SIMULATION_PAYLOAD_JSON_SCHEMA,
)


def test_validate_payload_valid():
    payload = {"phase": 2, "intervention": "drug", "outcome_measures": ["p1"], "enrollment": 100}
    issues = validate_payload_against_schema(payload)
    assert issues == []


def test_simulation_to_dict():
    sim = Simulation(
        id="x",
        type=SimulationType.RETROSPECTIVE,
        disease_or_focus="aging",
        payload={"phase": 2},
        metadata={},
        results_known=True,
    )
    d = sim.to_dict()
    assert d["id"] == "x"
    assert d["type"] == "retrospective"
    assert d["disease_or_focus"] == "aging"


def test_agent_report_to_dict():
    r = AgentReport(
        agent_id="a1",
        simulation_id="s1",
        task="cycle",
        findings="f",
        improvements=[],
        new_data_found=[],
        cure_solutions=[],
        new_ideas=[],
        timestamp="2020-01-01T00:00:00",
        raw={},
    )
    d = r.to_dict()
    assert d["agent_id"] == "a1"
    assert d["simulation_id"] == "s1"
