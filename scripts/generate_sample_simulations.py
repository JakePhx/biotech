"""
Generate sample simulation JSON files into simulations/.
Run from project root: python scripts/generate_sample_simulations.py [--count 52] [--notebooks] [--out simulations]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root so we can use src.data.schemas
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Sample payloads for generic (non-notebook) simulations
GENERIC_PAYLOADS = [
    {"phase": 1, "intervention": "metformin", "outcome_measures": ["glucose_reduction", "HbA1c"], "enrollment": 80},
    {"phase": 2, "intervention": "NAD+ precursor", "outcome_measures": ["biomarker_aging", "vitality"], "enrollment": 120},
    {"phase": 2, "intervention": "senolytic combination", "outcome_measures": ["senescent_clearance", "safety"], "enrollment": 60},
    {"phase": 3, "intervention": "rapamycin analog", "outcome_measures": ["mTOR_inhibition", "longevity_markers"], "enrollment": 200},
    {"phase": 1, "intervention": "alpha-ketoglutarate", "outcome_measures": ["safety", "tolerability"], "enrollment": 40},
    {"phase": 2, "intervention": "resveratrol formulation", "outcome_measures": ["inflammatory_markers", "endurance"], "enrollment": 100},
    {"phase": 2, "intervention": "FGF21 mimetic", "outcome_measures": ["metabolic_profile", "weight"], "enrollment": 90},
    {"phase": 1, "intervention": "mitochondrial peptide", "outcome_measures": ["bioavailability", "safety"], "enrollment": 30},
    {"phase": 3, "intervention": "SGLT2 inhibitor", "outcome_measures": ["cardiovascular_events", "renal"], "enrollment": 300},
    {"phase": 2, "intervention": "GDF11 modulation", "outcome_measures": ["cardiac_function", "muscle"], "enrollment": 70},
    {"phase": 1, "intervention": "plasma fraction", "outcome_measures": ["safety", "immunity"], "enrollment": 24},
    {"phase": 2, "intervention": "ketone ester", "outcome_measures": ["cognitive", "metabolic"], "enrollment": 50},
    {"phase": 2, "intervention": "intermittent fasting protocol", "outcome_measures": ["autophagy_markers", "weight"], "enrollment": 80},
    {"phase": 3, "intervention": "antioxidant combination", "outcome_measures": ["oxidative_stress", "mortality"], "enrollment": 250},
    {"phase": 1, "intervention": "gene therapy vector", "outcome_measures": ["expression", "safety"], "enrollment": 18},
    {"phase": 2, "intervention": "AMPK activator", "outcome_measures": ["glucose", "lipid_profile"], "enrollment": 95},
    {"phase": 2, "intervention": "cold exposure protocol", "outcome_measures": ["brown_fat", "metabolic_rate"], "enrollment": 45},
    {"phase": 2, "intervention": "hyperbaric oxygen", "outcome_measures": ["telomere_length", "cognitive"], "enrollment": 35},
    {"phase": 3, "intervention": "ACE inhibitor", "outcome_measures": ["cardiovascular", "renal"], "enrollment": 180},
    {"phase": 2, "intervention": "probiotic blend", "outcome_measures": ["microbiome", "inflammatory"], "enrollment": 65},
]

NOTEBOOK_PAYLOADS = [
    {"phase": 1, "intervention": "MIMIC-III mortality", "outcome_measures": ["mortality"], "enrollment": 100, "notebook_path": "agents/01_Simulations.ipynb"},
    {"phase": 2, "intervention": "trial outcome prediction", "outcome_measures": ["success"], "enrollment": 500, "notebook_path": "agents/02_Simulation.ipynb"},
    {"phase": 1, "intervention": "Tox21", "outcome_measures": ["toxicity"], "enrollment": 100, "notebook_path": "agents/03_Simulation.ipynb"},
    {"phase": 2, "intervention": "trial analysis", "outcome_measures": ["outcome"], "enrollment": 200, "notebook_path": "agents/04_Simulation.ipynb"},
    {"phase": 2, "intervention": "Framingham CHD", "outcome_measures": ["TenYearCHD"], "enrollment": 4240, "notebook_path": "agents/05_Simulation.ipynb"},
    {"phase": 2, "intervention": "Bells Palsy trial", "outcome_measures": ["recovery"], "enrollment": 100, "notebook_path": "agents/06_Simulation.ipynb"},
    {"phase": 2, "intervention": "trial prediction", "outcome_measures": ["success"], "enrollment": 500, "notebook_path": "agents/07_Simulation.ipynb"},
    {"phase": 2, "intervention": "success probability", "outcome_measures": ["success"], "enrollment": 300, "notebook_path": "agents/08_Simulation.ipynb"},
    {"phase": 2, "intervention": "COVID-19 adverse events", "outcome_measures": ["adverse_event_risk"], "enrollment": 500, "notebook_path": "agents/09_Simulation.ipynb"},
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate sample simulation JSON files")
    ap.add_argument("--count", type=int, default=20, help="Number of generic samples to generate (default 20)")
    ap.add_argument("--notebooks", action="store_true", help="Also write 9 notebook-linked simulation files")
    ap.add_argument("--out", type=str, default="simulations", help="Output directory (default: simulations)")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    # Generic samples
    for i in range(min(args.count, len(GENERIC_PAYLOADS))):
        payload = GENERIC_PAYLOADS[i % len(GENERIC_PAYLOADS)]
        sim_id = f"sample_{i+1:03d}"
        obj = {
            "id": sim_id,
            "type": "retrospective" if i % 3 == 0 else "blinded",
            "disease_or_focus": "aging",
            "results_known": i % 3 == 0,
            "payload": {**payload, "trial_id": f"TRIAL-{i+1:04d}"},
            "metadata": {"source": "generated", "sample": True},
        }
        path = out_dir / f"{sim_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        written += 1

    # If more than we have templates, repeat with slight variation
    for i in range(len(GENERIC_PAYLOADS), args.count):
        payload = GENERIC_PAYLOADS[i % len(GENERIC_PAYLOADS)].copy()
        payload["enrollment"] = payload.get("enrollment", 100) + (i * 5)
        sim_id = f"sample_{i+1:03d}"
        obj = {
            "id": sim_id,
            "type": "retrospective" if i % 3 == 0 else "blinded",
            "disease_or_focus": "aging",
            "results_known": i % 3 == 0,
            "payload": {**payload, "trial_id": f"TRIAL-{i+1:04d}"},
            "metadata": {"source": "generated", "sample": True},
        }
        path = out_dir / f"{sim_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        written += 1

    if args.notebooks:
        for i, payload in enumerate(NOTEBOOK_PAYLOADS):
            sim_id = f"sim_notebook_{i+1:02d}"
            obj = {
                "id": sim_id,
                "type": "retrospective",
                "disease_or_focus": payload.get("intervention", "clinical_trials").split()[0].lower() if isinstance(payload.get("intervention"), str) else "aging",
                "results_known": True,
                "payload": payload,
                "metadata": {"source": "notebook", "notebook_file": payload["notebook_path"].split("/")[-1]},
            }
            path = out_dir / f"{sim_id}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
            written += 1

    print(f"Wrote {written} sample simulation(s) to {out_dir}")


if __name__ == "__main__":
    main()
