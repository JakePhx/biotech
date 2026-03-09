"""
Load simulations from disk.
Place 52 simulation files (JSON/YAML) in simulations/ directory.
"""

import json
import os
from pathlib import Path
from typing import Iterator, Optional

from .schemas import Simulation, SimulationType, validate_payload_against_schema


def get_simulations_dir(base_path: Optional[Path] = None) -> Path:
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent.parent
    return base_path / "simulations"


def load_simulation_from_file(path: Path, validate: bool = True) -> Simulation:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    payload = data.get("payload", data)
    if validate:
        issues = validate_payload_against_schema(payload)
        if issues:
            data.setdefault("metadata", {})["_validation_issues"] = issues
    return Simulation(
        id=data.get("id", path.stem),
        type=SimulationType(data.get("type", "retrospective")),
        disease_or_focus=data.get("disease_or_focus", "aging"),
        payload=payload,
        metadata=data.get("metadata", {}),
        results_known=data.get("results_known", True),
    )


def load_all_simulations(
    base_path: Optional[Path] = None,
    validate: Optional[bool] = None,
) -> list[Simulation]:
    """Load all simulations from the simulations/ directory."""
    sim_dir = get_simulations_dir(base_path)
    sim_dir.mkdir(parents=True, exist_ok=True)
    if validate is None:
        validate = True
    out: list[Simulation] = []
    for p in sim_dir.glob("*.json"):
        try:
            out.append(load_simulation_from_file(p, validate=validate))
        except Exception as e:
            raise RuntimeError(f"Failed to load {p}: {e}") from e
    return out


def iter_simulations(base_path: Optional[Path] = None) -> Iterator[Simulation]:
    """Stream simulations one by one (for memory-efficient startup)."""
    sim_dir = get_simulations_dir(base_path)
    sim_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(sim_dir.glob("*.json")):
        yield load_simulation_from_file(p)
