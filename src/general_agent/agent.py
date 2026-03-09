"""
General Agent: top-level orchestrator with knowledge store and cure finding.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from ..orchestration.messaging import Message, MessageHub, MessageType
from ..memory import GeneralKnowledge
from ..scaling import AgentRetirementPolicy

if TYPE_CHECKING:
    from ..orchestration.hub import OrchestrationHub

from .tasks import (
    aggregate_reports,
    aggregate_reports_tiered,
    search_clinical_trial_data,
    generate_synthetic_data,
    decide_new_agents,
    evaluate_cure_confidence,
    should_emit_cure_finding,
)

logger = logging.getLogger(__name__)


class GeneralAgent:
    """
    General Agent: aggregates reports, maintains knowledge, emits CURE_FINDING when
    confidence exceeds threshold, and requests new agents via NEW_AGENT_REQUEST.
    """

    def __init__(
        self,
        poll_interval_seconds: int = 60,
        cure_confidence_threshold: float = 0.75,
        max_agents_cap: Optional[int] = None,
        knowledge_path: Optional[Path] = None,
    ):
        self.agent_id = "general"
        self._poll_interval = poll_interval_seconds
        self._cure_threshold = cure_confidence_threshold
        self._max_agents_cap = max_agents_cap  # None = unlimited
        self._inbox: list[Message] = []
        self._inbox_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._hub: Optional[OrchestrationHub] = None
        self._message_hub: Optional[MessageHub] = None
        self._on_new_agent_request: Optional[Callable[[dict], None]] = None
        self._on_agent_retire: Optional[Callable[[str], None]] = None
        self._aggregated_reports: list[dict] = []
        self._agent_stats: dict[str, dict] = {}  # agent_id -> {total_cycles, total_cure_hypotheses, accuracy?}
        self._retirement_policy = AgentRetirementPolicy()
        self._knowledge = GeneralKnowledge(knowledge_path)
        # Meta-agents for complex meta-tasks (dispatcher pattern)
        self._meta_agents: list = []
        self._register_default_meta_agents()

    def set_hub(self, hub: OrchestrationHub) -> None:
        self._hub = hub
        self._message_hub = hub.message_hub if hasattr(hub, "message_hub") else None

    def set_on_new_agent_request(self, callback: Callable[[dict], None]) -> None:
        self._on_new_agent_request = callback

    def set_on_agent_retire(self, callback: Callable[[str], None]) -> None:
        self._on_agent_retire = callback

    def _register_default_meta_agents(self) -> None:
        from ..meta_agents import LiteratureSynthesisAgent, SyntheticDesignAgent
        self._meta_agents = [LiteratureSynthesisAgent(), SyntheticDesignAgent()]

    def _dispatch_to_meta_agents(self, reports: list[dict]) -> dict[str, Any]:
        """Hand off to specialised meta-agents; return combined results."""
        knowledge_cures = [c.get("intervention", "") for c in self._knowledge.cures[-20:]]
        context = {"reports": reports, "knowledge_cures": knowledge_cures}
        results = {}
        for meta in self._meta_agents:
            try:
                out = meta.run(context)
                results[meta.meta_agent_id] = {"success": out.success, "output": out.output, "data": out.data}
                if out.success:
                    logger.info("Meta-agent %s: %s", meta.meta_agent_id, out.output[:200])
            except Exception as e:
                logger.exception("Meta-agent %s failed: %s", meta.meta_agent_id, e)
                results[meta.meta_agent_id] = {"success": False, "output": str(e), "data": {}}
        return results

    def receive_message(self, msg: Message) -> None:
        with self._inbox_lock:
            self._inbox.append(msg)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("General agent started")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None

    def _run_loop(self) -> None:
        while self._running:
            self._process_inbox()
            self._run_general_cycle()
            time.sleep(self._poll_interval)

    def _process_inbox(self) -> None:
        with self._inbox_lock:
            messages = self._inbox.copy()
            self._inbox.clear()
        for msg in messages:
            if msg.type == MessageType.AGENT_REPORT:
                self._aggregated_reports.append(msg.payload)
                from ..utils.prometheus_metrics import increment_reports_processed
                increment_reports_processed()
            elif msg.type == MessageType.NEW_AGENT_REQUEST and self._on_new_agent_request:
                self._on_new_agent_request(msg.payload)

    def _run_general_cycle(self) -> None:
        if not self._aggregated_reports:
            return
        reports = self._aggregated_reports.copy()
        self._aggregated_reports.clear()

        # Update per-agent stats for retirement evaluation
        for r in reports:
            aid = r.get("agent_id") or r.get("source_id")
            if not aid:
                continue
            self._agent_stats.setdefault(aid, {"total_cycles": 0, "total_cure_hypotheses": 0})
            self._agent_stats[aid]["total_cycles"] = self._agent_stats[aid].get("total_cycles", 0) + 1
            self._agent_stats[aid]["total_cure_hypotheses"] = self._agent_stats[aid].get("total_cure_hypotheses", 0) + len(r.get("cure_solutions") or [])

        from ..settings import get_settings
        st = get_settings()
        threshold = getattr(st.general_agent, "tiered_aggregation_threshold", 12)
        group_size = getattr(st.general_agent, "tiered_aggregation_group_size", 10)
        if len(reports) > threshold:
            agg = aggregate_reports_tiered(reports, group_size=group_size)
        else:
            agg = aggregate_reports(reports)
        logger.info("General agent: %s", agg.output)

        # Dispatch complex meta-tasks to specialised meta-agents (handoff)
        meta_results = self._dispatch_to_meta_agents(reports)
        if meta_results.get("literature_synthesis", {}).get("success"):
            self._knowledge.add_idea(
                meta_results["literature_synthesis"]["output"][:500],
                "aging",
                "literature_synthesis",
            )
        # Synthetic Design may propose new simulation designs; use them in decide step
        synthetic_designs = meta_results.get("synthetic_design", {}).get("data", {}).get("designs", [])

        # Store trends and ideas in knowledge
        for topic in (agg.data.get("top_progress") or [])[:5]:
            self._knowledge.add_trend(topic, "progress", 1.0)
        for idea in (agg.data.get("new_ideas") or [])[:10]:
            self._knowledge.add_idea(idea, "aging", "aggregate")

        # Cure confidence and CURE_FINDING (optionally LLM-based with RAG context)
        all_cures = agg.data.get("cure_solutions") or []
        retrospective_count = sum(1 for r in reports if r.get("raw", {}).get("results_known") is True)
        retrieved_context = ""
        try:
            from ..settings import get_settings
            from ..rag import get_rag_store
            st = get_settings()
            if getattr(st.general_agent, "cure_confidence_use_llm", False):
                store = get_rag_store(getattr(getattr(st, "rag", None), "persist_dir", "data/rag_chroma"), enabled=getattr(getattr(st, "rag", None), "enabled", False))
                if store:
                    retrieved_context = store.retrieve_for_prompt("aging cure therapy", n_results=8)
        except Exception:
            pass
        try:
            from ..settings import get_settings
            use_llm = get_settings().general_agent.cure_confidence_use_llm
        except Exception:
            use_llm = False
        scored = evaluate_cure_confidence(all_cures, reports, retrospective_count, use_llm=use_llm, retrieved_context=retrieved_context)
        to_emit = should_emit_cure_finding(scored, self._cure_threshold)
        for cure_text, confidence in to_emit:
            self._knowledge.add_cure_finding(cure_text, confidence, "general_aggregate", {"reports": len(reports)})
            from ..utils.prometheus_metrics import increment_cure_findings
            increment_cure_findings()
            if self._message_hub:
                self._message_hub.publish(Message(
                    type=MessageType.CURE_FINDING,
                    source_id=self.agent_id,
                    target_id=None,
                    payload={"cure": cure_text, "confidence": confidence, "source": "general"},
                ))
                logger.info("CURE_FINDING emitted: confidence=%.2f %s", confidence, cure_text[:80])
            try:
                from ..utils.webhooks import notify_cure_finding
                notify_cure_finding(cure_text, confidence, "general_aggregate", {"reports": len(reports)})
            except Exception:
                pass

        search = search_clinical_trial_data("aging interventions clinical trials")
        logger.info("General agent search: %s", search.output)

        synth = generate_synthetic_data({"disease": "aging", "phase": 2, "n": 1})
        logger.info("General agent synthetic: %s", synth.output)

        agent_count = self._hub.get_agent_count() if self._hub else 0
        decide = decide_new_agents(reports, agent_count, max_cap=self._max_agents_cap, knowledge=self._knowledge)
        logger.info("General agent decide: %s", decide.output)

        # Prefer Synthetic Design agent's designs if available, else use decide_new_agents description
        if decide.data.get("recommend_new"):
            desc = decide.data.get("description") or {}
            if synthetic_designs and isinstance(synthetic_designs[0], dict):
                desc = synthetic_designs[0]
            if desc and self._on_new_agent_request:
                self._on_new_agent_request(desc)
                if self._message_hub:
                    self._message_hub.publish(Message(
                        type=MessageType.NEW_AGENT_REQUEST,
                        source_id=self.agent_id,
                        target_id=None,
                        payload=desc,
                    ))

        # Retirement: evaluate underperforming agents and invoke callback
        to_retire = [aid for aid, stats in list(self._agent_stats.items()) if self._retirement_policy.should_retire(stats)]
        for aid in to_retire:
            if self._on_agent_retire:
                self._on_agent_retire(aid)
            self._agent_stats.pop(aid, None)
