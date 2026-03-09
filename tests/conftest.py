"""Pytest fixtures: mock LLM, settings, sample simulations."""

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def mock_llm_env(monkeypatch):
    """Use mock LLM in tests unless OPENAI_API_KEY is set."""
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("LLM_PROVIDER", "mock")


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_simulation_payload():
    return {
        "id": "test_001",
        "type": "retrospective",
        "disease_or_focus": "aging",
        "payload": {
            "phase": 2,
            "intervention": "metformin",
            "outcome_measures": ["primary_endpoint", "secondary"],
            "enrollment": 100,
        },
        "metadata": {},
        "results_known": True,
    }
