"""
Data schemas for clinical trial simulations.
Versioned schema: phase, intervention, outcome_measures, enrollment, results.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

# JSON Schema for simulation payload validation at load time
SIMULATION_PAYLOAD_JSON_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "phase": {"type": ["string", "integer"], "description": "Trial phase (1, 2, 3, 4 or string)"},
        "intervention": {"type": "string", "description": "Intervention type or name"},
        "outcome_measures": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Primary/secondary endpoints",
        },
        "enrollment": {"type": "integer", "minimum": 0, "description": "Planned or actual enrollment"},
        "results": {"type": "object", "description": "Optional; for retrospective, known outcomes"},
        "trial_id": {"type": "string"},
        "primary_endpoint": {"type": "string"},
        "n_patients": {"type": "integer"},
    },
    "additionalProperties": True,
}


def validate_payload_against_schema(payload: dict[str, Any]) -> list[str]:
    """Validate payload against SIMULATION_PAYLOAD_JSON_SCHEMA. Returns list of issue descriptions."""
    try:
        import jsonschema
    except ImportError:
        return []
    issues: list[str] = []
    try:
        jsonschema.validate(instance=payload, schema=SIMULATION_PAYLOAD_JSON_SCHEMA)
    except jsonschema.ValidationError as e:
        issues.append(str(e.message))
    except Exception as e:
        issues.append(str(e))
    return issues


class SimulationType(str, Enum):
    RETROSPECTIVE = "retrospective"
    BLINDED = "blinded"
    PROSPECTIVE = "prospective"


@dataclass
class Simulation:
    """Single clinical trial simulation with full trial fields."""
    id: str
    type: SimulationType
    disease_or_focus: str
    payload: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    results_known: bool = True

    @property
    def phase(self) -> Optional[Any]:
        return self.payload.get("phase")

    @property
    def intervention(self) -> Optional[str]:
        return self.payload.get("intervention")

    @property
    def outcome_measures(self) -> list[str]:
        return self.payload.get("outcome_measures") or []

    @property
    def enrollment(self) -> Optional[int]:
        return self.payload.get("enrollment") or self.payload.get("n_patients")

    @property
    def results(self) -> Optional[dict]:
        return self.payload.get("results")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type.value,
            "disease_or_focus": self.disease_or_focus,
            "payload": self.payload,
            "metadata": self.metadata,
            "results_known": self.results_known,
        }


@dataclass
class AgentReport:
    """Report from a Simulation Agent to the General Agent."""
    agent_id: str
    simulation_id: str
    task: str
    findings: str
    improvements: list[str]
    new_data_found: list[dict]
    cure_solutions: list[str]
    new_ideas: list[str]
    timestamp: str
    status: str = "ok"
    cell_errors: list[str] = field(default_factory=list)
    error_detail: str | None = None
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "simulation_id": self.simulation_id,
            "task": self.task,
            "findings": self.findings,
            "improvements": self.improvements,
            "new_data_found": self.new_data_found,
            "cure_solutions": self.cure_solutions,
            "new_ideas": self.new_ideas,
            "timestamp": self.timestamp,
            "status": self.status,
            "cell_errors": self.cell_errors,
            "error_detail": self.error_detail,
            "raw": self.raw,
        }
