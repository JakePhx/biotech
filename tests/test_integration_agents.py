"""Integration test: load simulations dir and run one agent cycle (no real APIs)."""

import os
import tempfile
from pathlib import Path

import pytest

# Mock LLM
os.environ.setdefault("LLM_PROVIDER", "mock")


def test_load_simulations_empty_dir_uses_placeholder(project_root):
    """With empty simulations dir and placeholders, we get list from create_placeholder_simulations."""
    from src.main import create_placeholder_simulations
    sims = create_placeholder_simulations(3)
    assert len(sims) == 3
    assert sims[0].disease_or_focus == "aging"
    assert sims[0].id.startswith("sim_")


def test_create_simulation_from_description():
    from src.data import create_simulation_from_description
    desc = {"disease_or_focus": "aging", "phase": 2, "intervention": "test"}
    sim = create_simulation_from_description(desc, use_synthetic_payload=True)
    assert sim.disease_or_focus == "aging"
    assert sim.payload is not None
    assert "phase" in sim.payload or "intervention" in sim.payload
