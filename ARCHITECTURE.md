# Architecture: Aging Cure AI Agent System

## High-Level Structure

```
                    +------------------+
                    |  General Agent   |
                    | (orchestrator)   |
                    +--------+---------+
                             |
              +--------------+--------------+
              |     Orchestration Hub       |
              |  (MessageHub + routing)     |
              +--------------+--------------+
                             |
     +-----------+-----------+-----------+-----------+
     |           |           |           |           |
  Agent_000  Agent_001  Agent_002  ...  Agent_051  (expandable)
  Sim_000    Sim_001    Sim_002    ...  Sim_051
```

## Components

| Component | Role |
|-----------|------|
| **General Agent** | Receives reports from all simulation agents; aggregates; runs meta-tasks (search clinical data, generate synthetic data, decide new agents); top goal = find cure from aging. |
| **Orchestration Hub** | Registers simulation agents; routes `AGENT_REPORT` messages to General Agent; can broadcast commands from General to all agents; supports `register_simulation_agent()` to add agents beyond 50/52. |
| **Simulation Agent** | One per simulation. Runs a loop: execute 5 tasks (verify, improve, new data, cure, new ideas) → build `AgentReport` → publish to hub (target = General). |
| **Message Hub** | Thread-safe inbox; agents publish; General subscribes. Message types: `AGENT_REPORT`, `GENERAL_COMMAND`, `NEW_AGENT_REQUEST`, `CURE_FINDING`, etc. |

## Data Flow

1. **Simulation Agent** (every `poll_interval`): runs 5 tasks → produces `AgentReport` → `Message(AGENT_REPORT)` → `hub.publish(msg)`.
2. **Hub** subscribes and calls `general_agent.receive_message(msg)` for reports targeting General.
3. **General Agent** (every `poll_interval`): drains inbox → aggregates reports → runs meta-tasks (search, synthetic data, new agents) → can publish `GENERAL_COMMAND` or request new agents via callback.

## Adding More Agents After 50/52

- **At startup:** Add more JSON files under `simulations/`; `main.py` loads all and creates one agent per simulation (capped by `max_agents` in config).
- **At runtime:** General Agent (or your code) can call `hub.register_simulation_agent(new_agent)` and `new_agent.start()`. The callback `on_new_agent_request` in `main.py` is the hook for creating new simulations/agents from General’s decisions.

## Configuration

- `config/settings.yaml`: `max_simulations`, `initial_agent_count`, poll intervals, logging. Change these to scale or tune behavior.
