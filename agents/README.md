# Custom agents (Python files)

You can define a **simulation agent in a Python file** instead of using only the built-in `SimulationAgent`.

1. Set in `config/settings.yaml`:
   ```yaml
   plugins:
     agent_dir: "agents"
   ```

2. In that directory, add a `.py` file that exports either:
   - **`Agent`** – a class with:
     - `__init__(self, agent_id, simulation, poll_interval, memory_path, max_memory_history)`
     - `start()`, `stop()`, `set_hub(hub)`, `is_alive()`
   - or **`create_agent(agent_id, simulation, poll_interval, memory_path, max_memory_history)`** – a function that returns an instance with the same interface.

3. The first valid file (alphabetically) is used for **all** simulation agents in that run.

See `example_agent.py` for a template (subclass of `SimulationAgent` or a minimal standalone class).
