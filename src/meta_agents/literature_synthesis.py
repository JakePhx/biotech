"""
Literature Synthesis Meta-Agent: synthesises literature and report findings into a coherent summary.
General Agent hands off aggregated report data to this agent.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .base import BaseMetaAgent, MetaTaskResult

logger = logging.getLogger(__name__)


class LiteratureSynthesisAgent(BaseMetaAgent):
    """Synthesises agent reports and literature into summaries and trends."""

    @property
    def meta_agent_id(self) -> str:
        return "literature_synthesis"

    def run(self, context: dict[str, Any]) -> MetaTaskResult:
        reports = context.get("reports", [])
        if not reports:
            return MetaTaskResult(
                meta_agent_id=self.meta_agent_id,
                success=True,
                output="No reports to synthesise",
                data={},
            )
        try:
            from ..settings import get_settings
            from ..llm import LLMClient
            from ..llm.client import get_global_circuit_breaker_registry
            s = get_settings()
            llm = LLMClient(
                provider=s.llm.provider,
                model=s.llm.model,
                api_key_env=s.llm.api_key_env,
                timeout_seconds=s.llm.timeout_seconds,
                cache_dir=s.llm.cache_dir,
                use_cache=s.llm.use_cache,
                calls_per_minute=s.llm.calls_per_minute,
                circuit_breaker_registry=get_global_circuit_breaker_registry(),
            )
            summaries = [{"agent": r.get("agent_id"), "findings": (r.get("findings") or "")[:400], "cures": r.get("cure_solutions", [])[:3]} for r in reports[:30]]
            prompt = f"Synthesise these simulation agent reports into a short literature-style summary (2-3 paragraphs): key findings, common themes, and notable cure hypotheses.\nReports:\n{json.dumps(summaries)}"
            system = "You are a literature synthesis agent. Produce a coherent, concise synthesis. Return plain text (no JSON)."
            resp = llm.complete(prompt=prompt, system=system, max_tokens=1024, task_name="literature_synthesis", simulation_id="general", disease="aging", expect_json=False)
            return MetaTaskResult(
                meta_agent_id=self.meta_agent_id,
                success=True,
                output=resp,
                data={"synthesis": resp, "report_count": len(reports)},
            )
        except Exception as e:
            logger.exception("LiteratureSynthesisAgent failed: %s", e)
            return MetaTaskResult(meta_agent_id=self.meta_agent_id, success=False, output=str(e), data={})
