"""
Create new Simulation from description (for dynamic agent creation).
Used when General Agent requests a new agent; can use synthetic payload from LLM.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .schemas import Simulation, SimulationType


def create_simulation_from_description(
    description: dict[str, Any],
    simulation_id: str | None = None,
    use_synthetic_payload: bool = True,
) -> Simulation:
    """
    Create a Simulation from a description dict (e.g. from decide_new_agents).
    If use_synthetic_payload and description has no payload, can call LLM to generate one.
    Validates payload against schema before returning.
    """
    sim_id = simulation_id or description.get("id") or f"sim_{uuid.uuid4().hex[:8]}"
    disease = description.get("disease_or_focus") or description.get("disease") or "aging"
    payload = description.get("payload")
    if not payload and use_synthetic_payload:
        from ..general_agent.tasks import generate_synthetic_data
        spec = {"disease": disease, "phase": description.get("phase", 2), "n": 1}
        result = generate_synthetic_data(spec)
        payloads = result.data.get("payloads", [])
        payload = payloads[0] if payloads else None
    if not payload:
        payload = {"phase": description.get("phase", 2), "intervention": description.get("intervention", "unknown"), "outcome_measures": ["primary"], "enrollment": 100}
    
    # Validate payload against schema
    from .schemas import validate_payload_against_schema
    issues = validate_payload_against_schema(payload)
    if issues:
        logger.warning("Synthetic payload validation issues: %s; using minimal valid payload", issues)
        # Fallback to minimal valid payload
        payload = {
            "phase": description.get("phase", 2),
            "intervention": description.get("intervention", "unknown"),
            "outcome_measures": ["primary_endpoint"],
            "enrollment": 100,
        }
        issues = validate_payload_against_schema(payload)
        if issues:
            logger.error("Even minimal payload failed validation: %s", issues)
    
    return Simulation(
        id=sim_id,
        type=SimulationType.PROSPECTIVE,
        disease_or_focus=disease,
        payload=payload,
        metadata={"source": "dynamic", "description": description, "_validation_issues": issues if issues else None},
        results_known=False,
    )
