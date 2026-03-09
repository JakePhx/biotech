"""
Entry point: build General Agent + N Simulation Agents, link via hub.
Supports dynamic agent creation, graceful shutdown, and full config from settings.
Run: python -m src.main
"""

from __future__ import annotations

import logging
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from src.data import (
    load_all_simulations,
    Simulation,
    create_simulation_from_description,
)
from src.data.schemas import SimulationType
from src.general_agent import GeneralAgent
from src.simulation_agent import SimulationAgent
from src.simulation_agent.notebook_agent import NotebookSimulationAgent
from src.orchestration import OrchestrationHub
from src.utils import setup_logging
from src.settings import get_settings
from src.scaling import ResourceController, AgentCreationQueue
from src.plugins.agent_loader import load_agent_class, load_agent_factory

logger = logging.getLogger(__name__)

# Global for graceful shutdown
_shutdown_event = threading.Event()


def create_placeholder_simulations(count: int) -> list[Simulation]:
    """Create placeholder simulations until real 52 are provided."""
    sims = []
    for i in range(count):
        sim_type = SimulationType.RETROSPECTIVE if i < 29 else SimulationType.BLINDED
        sims.append(Simulation(
            id=f"sim_{i:03d}",
            type=sim_type,
            disease_or_focus="aging",
            payload={"placeholder": True, "index": i, "phase": 2, "intervention": "placeholder", "outcome_measures": ["primary"], "enrollment": 100},
            metadata={"retrospective": i < 29, "blinded": i >= 29},
            results_known=i < 29,
        ))
    return sims


def run(
    max_agents: int | None = None,
    use_placeholder_if_empty: bool = True,
    config_path: Path | None = None,
) -> None:
    settings = get_settings(config_path or _project_root / "config" / "settings.yaml")
    setup_logging(
        level=settings.logging.level,
        log_file=settings.logging.file,
        json_format=getattr(settings.logging, "json_format", False),
    )

    base_path = _project_root
    validate = getattr(settings.data, "validate_on_load", True)
    simulations = load_all_simulations(base_path, validate=validate)

    if not simulations and use_placeholder_if_empty:
        max_agents = max_agents or settings.system.max_simulations
        logger.info("No simulation files in simulations/; using %d placeholders", max_agents)
        simulations = create_placeholder_simulations(max_agents)
    elif not simulations:
        logger.error("No simulations found. Add JSON files to simulations/ or set use_placeholder_if_empty=True")
        return

    max_agents = max_agents or settings.system.max_simulations
    simulations = simulations[:max_agents]
    logger.info("Running with %d simulations (max_agents=%d)", len(simulations), max_agents)

    memory_dir = base_path / settings.memory.path
    memory_dir.mkdir(parents=True, exist_ok=True)
    general_knowledge_path = base_path / settings.memory.general_knowledge_path

    agent_dir = getattr(settings.plugins, "agent_dir", None) if hasattr(settings, "plugins") else None
    agent_dir_path = (base_path / agent_dir) if agent_dir else None
    CustomAgentClass = load_agent_class(agent_dir_path) if agent_dir_path else None
    create_agent_fn = load_agent_factory(agent_dir_path) if agent_dir_path else None
    if CustomAgentClass:
        logger.info("Using custom agent class from %s", agent_dir)
    elif create_agent_fn:
        logger.info("Using custom agent factory from %s", agent_dir)

    def _resolve_notebook_path(notebook_path: str) -> Path:
        path = Path(notebook_path)
        candidates: list[Path] = []
        if path.is_absolute():
            candidates.append(path)
        else:
            candidates.append(base_path / path)
            sim_dir = base_path / "simulations"
            candidates.append(sim_dir / path)
            candidates.append(base_path / "agents" / path)
        # If no extension or wrong extension, try .ipynb
        extra: list[Path] = []
        for p in candidates:
            if p.suffix.lower() != ".ipynb":
                extra.append(p.with_suffix(".ipynb"))
        candidates.extend(extra)
        for c in candidates:
            if c.is_file():
                return c.resolve()
        return (base_path / path).resolve()

    def make_simulation_agent(agent_id: str, sim: Simulation, memory_path: Path) -> SimulationAgent:
        """Create one simulation agent (notebook, custom class/factory, or default)."""
        poll = settings.simulation_agent.poll_interval_seconds
        max_hist = settings.memory.max_history_per_agent
        notebook_path = sim.payload.get("notebook_path")
        if notebook_path:
            resolved = _resolve_notebook_path(str(notebook_path))
            if not resolved.is_file():
                logger.warning("Notebook path not found: %s (payload=%s)", resolved, notebook_path)
            return NotebookSimulationAgent(
                agent_id=agent_id,
                simulation=sim,
                notebook_path=resolved,
                poll_interval=poll,
                memory_path=memory_path,
                max_memory_history=max_hist,
                timeout_seconds=getattr(settings.deployment, "notebook_timeout_seconds", 300),
            )
        if create_agent_fn:
            return create_agent_fn(agent_id, sim, poll, memory_path, max_hist)
        if CustomAgentClass:
            return CustomAgentClass(
                agent_id=agent_id,
                simulation=sim,
                poll_interval=poll,
                memory_path=memory_path,
                max_memory_history=max_hist,
            )
        return SimulationAgent(
            agent_id=agent_id,
            simulation=sim,
            poll_interval=poll,
            memory_path=memory_path,
            max_memory_history=max_hist,
        )

    general_agent = GeneralAgent(
        poll_interval_seconds=settings.general_agent.poll_interval_seconds,
        cure_confidence_threshold=settings.general_agent.cure_confidence_threshold,
        max_agents_cap=settings.general_agent.max_agents_cap,
        knowledge_path=general_knowledge_path,
    )

    hub = OrchestrationHub(general_agent)
    general_agent.set_hub(hub)
    hub.link_all_to_general()

    agents: list[SimulationAgent] = []
    agents_lock = threading.Lock()
    agent_registry: dict[str, tuple[Simulation, Path]] = {}  # agent_id -> (simulation, memory_path) for supervisor restart
    resource_controller = ResourceController()
    creation_queue = AgentCreationQueue(max_rate=getattr(settings.general_agent, "creation_queue_max_rate", None))

    def do_create_agent(payload: dict) -> None:
        """Actual creation: check cap, resources, then create and start agent."""
        with agents_lock:
            current = len(agents)
        cap = settings.general_agent.max_agents_cap
        if cap is not None and current >= cap:
            logger.warning("At max agents cap (%s); ignoring new agent request", cap)
            return
        if not resource_controller.can_create_agent():
            logger.warning("Insufficient resources; deferring agent creation")
            return
        try:
            sim = create_simulation_from_description(payload, use_synthetic_payload=True)
            with agents_lock:
                current = len(agents)
                agent_id = f"agent_dyn_{current:03d}"
            memory_path = memory_dir / f"{agent_id}_memory.json"
            agent = make_simulation_agent(agent_id, sim, memory_path)
            hub.register_simulation_agent(agent)
            agent.start()
            with agents_lock:
                agents.append(agent)
                agent_registry[agent_id] = (sim, memory_path)
            logger.info("Dynamic agent created: %s for sim %s", agent_id, sim.id)
        except Exception as e:
            logger.exception("Failed to create agent from request %s: %s", payload, e)

    def on_new_agent_request(payload: dict) -> None:
        """Enqueue agent creation request (priority-based); worker will create when ready."""
        priority = 1.0  # Could derive from payload novelty/impact
        creation_queue.push(priority, payload, callback=do_create_agent)

    def queue_worker() -> None:
        """Background: pop from queue and create agents when resources allow."""
        while not _shutdown_event.is_set():
            req = creation_queue.pop_ready()
            if req is not None and resource_controller.can_create_agent():
                if req.callback:
                    req.callback(req.payload)
            time.sleep(5)

    def on_agent_retire(agent_id: str) -> None:
        """Stop agent, unregister from hub, remove from list, archive memory."""
        with agents_lock:
            agent = next((a for a in agents if a.agent_id == agent_id), None)
            if agent is None:
                return
            agent.stop()
            hub.unregister_simulation_agent(agent_id)
            agents.remove(agent)
            agent_registry.pop(agent_id, None)
        archive_dir = memory_dir / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        memory_path = memory_dir / f"{agent_id}_memory.json"
        if memory_path.exists():
            try:
                archive_path = archive_dir / f"{agent_id}_memory.json"
                shutil.move(str(memory_path), str(archive_path))
            except Exception as e:
                logger.warning("Could not archive memory for %s: %s", agent_id, e)
        logger.info("Agent retired and memory archived: %s", agent_id)

    def supervisor_loop() -> None:
        """Ping agents every 30s; restart any that died from persisted memory."""
        interval = getattr(settings.deployment, "supervisor_interval_seconds", 30) or 30
        while not _shutdown_event.is_set():
            _shutdown_event.wait(timeout=interval)
            if _shutdown_event.is_set():
                break
            with agents_lock:
                for i, a in enumerate(agents):
                    if a.is_alive():
                        continue
                    reg = agent_registry.get(a.agent_id)
                    if not reg:
                        continue
                    sim, mem_path = reg
                    try:
                        hub.unregister_simulation_agent(a.agent_id)
                        new_agent = make_simulation_agent(a.agent_id, sim, mem_path)
                        hub.register_simulation_agent(new_agent)
                        new_agent.start()
                        agents[i] = new_agent
                        logger.info("Supervisor restarted agent %s from persisted memory", a.agent_id)
                    except Exception as e:
                        logger.exception("Supervisor failed to restart agent %s: %s", a.agent_id, e)

    general_agent.set_on_new_agent_request(on_new_agent_request)
    general_agent.set_on_agent_retire(on_agent_retire)
    queue_worker_thread = threading.Thread(target=queue_worker, daemon=True)
    queue_worker_thread.start()

    for i, sim in enumerate(simulations):
        agent_id = f"agent_{i:03d}"
        memory_path = memory_dir / f"{agent_id}_memory.json"
        agent = make_simulation_agent(agent_id, sim, memory_path)
        hub.register_simulation_agent(agent)
        agents.append(agent)
        agent_registry[agent_id] = (sim, memory_path)

    general_agent.start()
    for a in agents:
        a.start()

    supervisor_thread = threading.Thread(target=supervisor_loop, daemon=True)
    supervisor_thread.start()

    logger.info("All agents started. General + %d simulation agents linked; supervisor running.", len(agents))
    
    # Start Prometheus metrics if enabled
    if settings.metrics.enabled:
        from src.utils.prometheus_metrics import expose_prometheus, set_agents_active
        expose_prometheus(settings.metrics.port)
        set_agents_active(len(agents))
    # Health check endpoint for Kubernetes liveness/readiness
    health_port = getattr(settings.metrics, "health_port", None) or getattr(settings.deployment, "health_port", 0)
    if health_port and health_port > 0:
        from src.utils.health_server import start_health_server, set_ready
        start_health_server(health_port)
        set_ready(False)

        def _llm_startup_self_test() -> bool:
            try:
                from src.llm import LLMClient
                from src.llm.client import get_global_circuit_breaker_registry
                llm = LLMClient(
                    provider=settings.llm.provider,
                    model=settings.llm.model,
                    api_key_env=settings.llm.api_key_env,
                    timeout_seconds=settings.llm.timeout_seconds,
                    max_retries=settings.llm.max_retries,
                    temperature=0.0,
                    cache_dir=settings.llm.cache_dir,
                    use_cache=settings.llm.use_cache,
                    calls_per_minute=settings.llm.calls_per_minute,
                    circuit_breaker_registry=get_global_circuit_breaker_registry(),
                )
                resp = llm.complete(
                    prompt="Return the word OK.",
                    system="Return plain text only. No JSON.",
                    max_tokens=8,
                    task_name="startup_self_test",
                    simulation_id="system",
                    disease="system",
                    expect_json=False,
                )
                return bool(resp and resp.strip())
            except Exception as e:
                logger.warning("LLM startup self-test failed: %s", e)
                return False

        def _ready_worker() -> None:
            if not getattr(settings.deployment, "llm_startup_self_test", False):
                set_ready(True)
                return
            ok = _llm_startup_self_test()
            if ok:
                set_ready(True)
                return
            if getattr(settings.deployment, "llm_startup_fail_open", False):
                logger.warning("LLM self-test failed but llm_startup_fail_open=true; marking ready")
                set_ready(True)
            else:
                set_ready(False)

        threading.Thread(target=_ready_worker, daemon=True).start()

    def shutdown(signum: int | None = None, frame: object | None = None) -> None:
        logger.info("Shutdown requested (signal=%s)...", signum)
        _shutdown_event.set()
        general_agent.stop()
        with agents_lock:
            for a in agents:
                a.stop()
        try:
            timeout = settings.deployment.graceful_shutdown_timeout_seconds
            time.sleep(min(5, timeout))
        except Exception:
            pass
        logger.info("Shutdown complete.")

    signal.signal(signal.SIGINT, shutdown)
    try:
        signal.signal(signal.SIGTERM, shutdown)
    except AttributeError:
        pass

    try:
        while not _shutdown_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    shutdown()


if __name__ == "__main__":
    run(use_placeholder_if_empty=True)
