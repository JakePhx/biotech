# Simulation files

Place **JSON simulation files** here. The system loads all `*.json` files from this directory and runs one simulation agent per file (up to `system.max_simulations` in config).

## If you don't have any simulation files

**Option 1 – Use the samples already here**

- **sample_001.json … sample_020.json** – 20 generic aging-trial simulations (no notebook). Use these with the default `SimulationAgent`.
- **sim_notebook_01.json … sim_notebook_09.json** – 9 simulations that run the Jupyter notebooks in `agents/` (require `nbconvert` and the notebooks’ data files).

**Option 2 – Generate more samples**

From the **project root**:

```bash
# Generate 20 generic sample simulations (default)
python scripts/generate_sample_simulations.py

# Generate 52 generic samples
python scripts/generate_sample_simulations.py --count 52

# Generate 20 generic + 9 notebook-linked files
python scripts/generate_sample_simulations.py --count 20 --notebooks

# Custom output directory
python scripts/generate_sample_simulations.py --count 30 --out simulations
```

**Option 3 – Run with no files (placeholders)**

If this folder is **empty**, the app can still run using in-memory placeholder simulations. Start with:

```bash
python -m src.main
```

and ensure `use_placeholder_if_empty=True` (default). The system will create placeholder simulations so you can test the pipeline.

## JSON format

Each file should look like:

```json
{
  "id": "sim_001",
  "type": "retrospective",
  "disease_or_focus": "aging",
  "results_known": true,
  "payload": {
    "phase": 2,
    "intervention": "drug name",
    "outcome_measures": ["primary", "secondary"],
    "enrollment": 100
  },
  "metadata": {}
}
```

- **type:** `retrospective` | `blinded` | `prospective`
- **payload:** can include `notebook_path`: `"agents/01_Simulations.ipynb"` to run that notebook as the simulation (notebook agents).
