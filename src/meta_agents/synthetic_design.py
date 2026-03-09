"""
Synthetic Design Meta-Agent: designs new simulations / synthetic data specs from aggregated knowledge.
General Agent hands off when it needs new simulation designs or synthetic data strategy.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from src.utils.llm_json import parse_llm_json

from .base import BaseMetaAgent, MetaTaskResult

logger = logging.getLogger(__name__)


class SyntheticDesignAgent(BaseMetaAgent):
    """Proposes new simulation designs and synthetic data strategies."""

    @property
    def meta_agent_id(self) -> str:
        return "synthetic_design"

    def run(self, context: dict[str, Any]) -> MetaTaskResult:
        reports = context.get("reports", [])
        knowledge_cures = context.get("knowledge_cures", [])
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
            prompt = f"Given these cure findings and report context, propose 1-2 new simulation designs (disease focus, phase, intervention type) that would best advance the aging-cure goal.\nCure highlights: {knowledge_cures[:10]}\nReport count: {len(reports)}.\nReturn JSON: {{\"designs\": [{{\"disease_or_focus\": \"...\", \"phase\": 2, \"intervention\": \"...\"}}]}}"
            system = "You are a synthetic design meta-agent. Output only valid JSON."
            resp = llm.complete(prompt=prompt, system=system, max_tokens=512, task_name="synthetic_design", simulation_id="general", disease="aging", expect_json=True)
            if isinstance(resp, dict):
                parsed = resp
            else:
                text = str(resp).strip()
                if "```" in text:
                    text = text.split("```")[1].replace("json", "").strip()
                parsed = parse_llm_json(text)
            designs = parsed.get("designs", [])
            return MetaTaskResult(
                meta_agent_id=self.meta_agent_id,
                success=True,
                output=json.dumps(designs),
                data={"designs": designs},
            )
        except Exception as e:
            logger.exception("SyntheticDesignAgent failed: %s", e)
            return MetaTaskResult(meta_agent_id=self.meta_agent_id, success=False, output=str(e), data={})
