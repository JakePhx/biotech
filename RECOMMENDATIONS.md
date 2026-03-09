# Remaining Gaps & Recommendations

This document tracks maturity-assessment recommendations and their status. Implemented items are linked to code or config.

---

## Critical (Immediate) – Implemented

| Item | Status | Notes |
|------|--------|--------|
| **Tiered summarisation (Mount Sinai)** – avoid context-window collapse and 65× token explosion in General Agent aggregation | **Done** | `src/general_agent/tasks.py`: `aggregate_reports_tiered()`; groups of reports summarised in tier-1, then meta-summarised in tier-2. Used when `len(reports) > tiered_aggregation_threshold` (default 12). Config: `general_agent.tiered_aggregation_threshold`, `tiered_aggregation_group_size`. |
| **Connection pooling** – reuse httpx/client across LLM calls to cut latency ~30% and prevent socket exhaustion | **Done** | `src/llm/client.py`: `get_shared_http_client()` (process-wide `httpx.Client` with keepalive); OpenAI client reused per `LLMClient` instance. |
| **Active supervisor** – health-check supervisor pings each Simulation Agent every 30s and restarts failed agents from persisted memory | **Done** | `src/main.py`: `supervisor_loop()`, `agent_registry` (agent_id → simulation, memory_path); `SimulationAgent.is_alive()`. Config: `deployment.supervisor_interval_seconds` (default 30). |

---

## 1. Production Hardening

| Item | Status | Notes |
|------|--------|--------|
| **Rate limit monitoring** – integrate with resource controller to dynamically back off when API limits are approached | Planned | `ResourceController.update_rate_limit(remaining, total)` exists; API clients can call it from response headers. Back-off logic (e.g. skip agent creation when ratio &lt; threshold) is in place. |
| **Self-healing for memory corruption** – periodic checksum verification; restore from backup if corrupted | **Done** | `src/memory/memory_health.py`: checksum on save, verify on load, restore from `.backup` on failure. Used by `AgentMemory` and `GeneralKnowledge`. |
| **Health check endpoint** for Kubernetes liveness/readiness probes | **Done** | `src/utils/health_server.py`: GET `:health_port/health` (liveness), GET `:health_port/ready` (readiness). Config: `metrics.health_port` (default 8080). |

---

## 2. Advanced AI Features

| Item | Status | Notes |
|------|--------|--------|
| **Multi-step reasoning** – planner agent / LangGraph for dynamic DAG workflows | Planned | Current handoff pipeline is sequential; consider a planner that composes steps (e.g. LangGraph) for more complex DAGs. |
| **Active learning** – General Agent queries human experts when confidence is borderline (human-in-the-loop) | Planned | Add a “borderline” branch: when confidence near threshold, emit a `HUMAN_REVIEW_REQUEST` or call a configurable callback. |
| **Explainability** – natural-language explanations for cure findings, linking to simulations and literature | Planned | Extend CURE_FINDING payload with `explanation` and `supporting_simulation_ids` / `supporting_literature`; optionally generate via LLM. |

---

## 3. Integration & Ecosystem

| Item | Status | Notes |
|------|--------|--------|
| **REST API** – expose agent status, reports, cure findings for external systems | Planned | Add a small FastAPI/Flask app (or extend health server) with e.g. `GET /agents`, `GET /reports`, `GET /cure-findings`. |
| **Webhook notifications** – emit CURE_FINDING to external endpoints (Slack, email) | **Done** | `src/utils/webhooks.py` + `notifications.cure_finding_webhook_urls` in config; fire-and-forget POST on each emit. |
| **Pre-built Docker images** – publish to Docker Hub / GitHub Container Registry | Planned | Dockerfile exists; add CI to build and push images (e.g. GitHub Actions). |

---

## 4. Data & Compliance

| Item | Status | Notes |
|------|--------|--------|
| **Data retention policies** – automatic archiving of old simulation results and logs | Planned | Define retention window in config; background job or per-cycle cleanup to move/delete old files (e.g. reports, logs) to archive. |
| **Anonymisation** – de-identify patient-level data before storage | Planned | If processing patient-level data, add a module (e.g. in data load path) to de-identify before writing to memory or logs. |

---

## 5. Documentation & Community

| Item | Status | Notes |
|------|--------|--------|
| **API reference** – auto-generate docs for plugin interfaces | Planned | Use Sphinx/autodoc or MkDocs for plugin interfaces (tasks, data sources, meta-agents). |
| **Tutorials** – step-by-step guides for new data sources or custom tasks | Planned | Add `docs/tutorials/` with guides for adding a data source, a custom task, and a meta-agent. |
| **Open-source strategy** – permissive license for core; commercial features proprietary | Optional | Decision only; no code change. |

---

---

## Strategic Differentiators (Roadmap)

| Item | Status | Notes |
|------|--------|--------|
| **Vector-based retrieval-augmented memory** – replace JSON AgentMemory with Chroma/FAISS for semantic retrieval and agent specialization | Planned | Enables semantic search over past reports and true specialization. RAG already present for literature; extend to per-agent memory. |
| **Kafka for durable message transport** – replace in-memory queues with Kafka-backed topics for auditability, crash recovery, compliance | Planned | Current hub uses in-process `MessageHub`; Kafka would give replay, multi-consumer, and regulatory audit trail. |
| **VLLM capacity-aware load balancing** – if self-hosting LLMs, real-time GPU block monitoring and request routing | Planned | Relevant when moving to self-hosted (e.g. Nvidia NIM / vLLM); route requests by GPU availability and block usage. |

---

## Breakthroughs (R&D track)

| Item | Status | Notes |
|------|--------|--------|
| **Decentralized AgentNet-style architecture** – prototype subset of simulations without central General Agent; validate emergent specialization and fault tolerance | R&D | Run experiments on a subset to test peer-to-peer coordination and emergent behaviour. |
| **U2F-style novelty-seeking agents** – dedicated agents rewarded for semantic divergence and “unknown unknowns” exploration | R&D | Add exploration bonus or novelty-seeking objectives to a subset of agents. |
| **Human-in-the-loop checkpoints** – for high-confidence cure findings or costly new simulations, pause and request human validation | R&D | Callback or queue for human approval before emitting CURE_FINDING or creating expensive new simulations. |

---

## Quick reference – config added for implemented items

- **Health:** `config/settings.yaml` → `metrics.health_port` (default `8080`; use `0` to disable).
- **Webhooks:** `config/settings.yaml` → `notifications.cure_finding_webhook_urls` (list of URLs).
- **Memory:** No config; backup/checksum apply to all JSON memory files under `memory.path` and general knowledge.
- **Tiered aggregation:** `general_agent.tiered_aggregation_threshold` (default 12), `general_agent.tiered_aggregation_group_size` (default 10).
- **Supervisor:** `deployment.supervisor_interval_seconds` (default 30).
