"""
General Agent tasks: aggregate reports, search clinical data, generate synthetic data,
decide on new agents, evaluate cure confidence, and emit cure findings.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional
from src.utils.llm_json import parse_llm_json

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    task_name: str
    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _get_llm():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    from ..llm import LLMClient
    s = get_settings()
    return LLMClient(
        provider=s.llm.provider,
        model=s.llm.model,
        api_key_env=s.llm.api_key_env,
        timeout_seconds=s.llm.timeout_seconds,
        max_retries=s.llm.max_retries,
        temperature=s.llm.temperature,
        cache_dir=s.llm.cache_dir,
        use_cache=s.llm.use_cache,
        calls_per_minute=s.llm.calls_per_minute,
        circuit_breaker_registry=get_global_circuit_breaker_registry(),
    )


def _get_ct_client():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    s = get_settings()
    if not s.external_apis.clinical_trials_gov.enabled:
        return None
    from ..external_apis import ClinicalTrialsGovClient
    return ClinicalTrialsGovClient(
        base_url=s.external_apis.clinical_trials_gov.base_url,
        timeout_seconds=s.external_apis.clinical_trials_gov.timeout_seconds,
        max_retries=s.external_apis.clinical_trials_gov.max_retries,
        circuit_breaker_registry=get_global_circuit_breaker_registry(),
    )


def _get_pubmed_client():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    s = get_settings()
    if not s.external_apis.pubmed.enabled:
        return None
    from ..external_apis import PubMedClient
    return PubMedClient(
        base_url=s.external_apis.pubmed.base_url,
        timeout_seconds=s.external_apis.pubmed.timeout_seconds,
        max_retries=s.external_apis.pubmed.max_retries,
        api_key_env=s.external_apis.pubmed.api_key_env,
        tool=s.external_apis.pubmed.tool,
        email=s.external_apis.pubmed.email,
        requests_per_second=s.external_apis.pubmed.requests_per_second,
        backoff_min_seconds=s.external_apis.pubmed.backoff_min_seconds,
        backoff_max_seconds=s.external_apis.pubmed.backoff_max_seconds,
        cache_ttl_seconds=s.external_apis.pubmed.cache_ttl_seconds,
        cache_max_entries=s.external_apis.pubmed.cache_max_entries,
        circuit_breaker_registry=get_global_circuit_breaker_registry(),
    )


# ── aggregate_reports ─────────────────────────────────────────────────────────

AGGREGATE_SYSTEM = """You are a clinical research aggregator.

Return ONLY valid JSON in this exact shape:
{"summary": string, "top_progress": [string], "new_ideas": [string], "cure_solutions": [string], "recurring_issues": [string], "top_progress": [string], "cure_highlights": [string]}

Rules:
- summary: 1-2 sentence overall synthesis
- top_progress: 3-5 key findings across all reports
- new_ideas: 3-5 research ideas
- cure_solutions: 2-4 specific therapy hypotheses
- recurring_issues: 1-3 common problems seen across reports
- cure_highlights: 1-2 most promising specific results
- no markdown, no extra keys, no line breaks inside strings
"""


def aggregate_reports(reports: list[dict]) -> TaskResult:
    """Aggregate simulation reports into a combined summary using LLM."""
    if not reports:
        return TaskResult(
            task_name="aggregate_reports",
            success=True,
            output="No reports to aggregate.",
            data={
                "summary": "",
                "top_progress": [],
                "new_ideas": [],
                "cure_solutions": [],
                "recurring_issues": [],
                "cure_highlights": [],
            },
        )

    snippets = []
    for r in reports[-20:]:
        raw = r.get("raw", r)
        findings = str(raw.get("findings", ""))[:300]
        cures = raw.get("cure_solutions", [])
        ideas = raw.get("new_ideas", [])
        snippets.append(f"- findings: {findings} | cures: {cures[:2]} | ideas: {ideas[:2]}")
    prompt = "Aggregate these simulation reports:\n" + "\n".join(snippets)

    top_progress: list[str] = []
    new_ideas: list[str] = []
    cure_solutions: list[str] = []
    cure_highlights: list[str] = []
    recurring_issues: list[str] = []
    summary = ""

    try:
        llm = _get_llm()
        resp = llm.complete(
            prompt=prompt,
            system=AGGREGATE_SYSTEM,
            max_tokens=1024,
            task_name="aggregate_reports",
            simulation_id="general",
            disease="aging",
            expect_json=True,
        )
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        if isinstance(parsed, dict):
            top_progress = parsed.get("top_progress", [])
            new_ideas = parsed.get("new_ideas", [])
            cure_solutions = parsed.get("cure_solutions", [])
            cure_highlights = parsed.get("cure_highlights", [])
            recurring_issues = parsed.get("recurring_issues", [])
            summary = parsed.get("summary", "")
    except Exception as e:
        logger.warning("aggregate_reports LLM failed: %s", e)
        for r in reports:
            raw = r.get("raw", r)
            cure_solutions.extend(raw.get("cure_solutions", []))
            new_ideas.extend(raw.get("new_ideas", []))
        cure_solutions = list(dict.fromkeys(cure_solutions))[:5]
        new_ideas = list(dict.fromkeys(new_ideas))[:5]
        summary = f"Aggregated {len(reports)} reports (LLM unavailable)"

    return TaskResult(
        task_name="aggregate_reports",
        success=True,
        output=f"Aggregated {len(reports)} reports; cures: {len(cure_solutions)}, ideas: {len(new_ideas)}",
        data={
            "summary": summary,
            "top_progress": top_progress,
            "new_ideas": new_ideas,
            "cure_solutions": cure_solutions,
            "recurring_issues": recurring_issues,
            "cure_highlights": cure_highlights,
        },
    )


# ── aggregate_reports_tiered ──────────────────────────────────────────────────

TIER1_SYSTEM = """You are a clinical trial summariser.

Return ONLY valid JSON:
{"summary": string, "cure_solutions": [string], "new_ideas": [string]}

- summary: 2-3 sentence synthesis of this batch
- cure_solutions: up to 3 therapy hypotheses
- new_ideas: up to 3 research ideas
- no markdown, no extra keys
"""


def aggregate_reports_tiered(reports: list[dict], group_size: int = 10) -> TaskResult:
    """Two-tier aggregation (Mount Sinai pattern) for large report sets."""
    if not reports:
        return aggregate_reports(reports)

    tier1_summaries: list[str] = []
    all_cures: list[str] = []
    all_ideas: list[str] = []

    for i in range(0, len(reports), group_size):
        group = reports[i: i + group_size]
        snippets = []
        for r in group:
            raw = r.get("raw", r)
            findings = str(raw.get("findings", ""))[:200]
            cures = raw.get("cure_solutions", [])
            snippets.append(f"findings: {findings} | cures: {cures[:2]}")
        prompt = f"Summarise this batch of {len(group)} clinical reports:\n" + "\n".join(snippets)

        try:
            llm = _get_llm()
            resp = llm.complete(
                prompt=prompt,
                system=TIER1_SYSTEM,
                max_tokens=512,
                task_name=f"aggregate_tier1_{i // group_size}_tier1",
                simulation_id="general",
                disease="aging",
                expect_json=True,
            )
            if isinstance(resp, dict):
                parsed = resp
            else:
                text = str(resp).strip()
                if "```" in text:
                    text = text.split("```")[1].replace("json", "").strip()
                parsed = parse_llm_json(text)
            if isinstance(parsed, dict):
                tier1_summaries.append(parsed.get("summary", ""))
                all_cures.extend(parsed.get("cure_solutions", []))
                all_ideas.extend(parsed.get("new_ideas", []))
        except Exception as e:
            logger.warning("Tier-1 summarisation failed: %s", e)
            for r in group:
                raw = r.get("raw", r)
                all_cures.extend(raw.get("cure_solutions", []))
                all_ideas.extend(raw.get("new_ideas", []))

    top_progress: list[str] = []
    final_summary = ""
    cure_highlights: list[str] = []
    recurring_issues: list[str] = []

    if tier1_summaries:
        prompt2 = "Synthesise these batch summaries:\n" + "\n".join(tier1_summaries)
        try:
            llm = _get_llm()
            resp2 = llm.complete(
                prompt=prompt2,
                system=AGGREGATE_SYSTEM,
                max_tokens=1024,
                task_name="aggregate_reports_tier2",
                simulation_id="general",
                disease="aging",
                expect_json=True,
            )
            if isinstance(resp2, dict):
                parsed2 = resp2
            else:
                text2 = str(resp2).strip()
                if "```" in text2:
                    text2 = text2.split("```")[1].replace("json", "").strip()
                parsed2 = parse_llm_json(text2)
            if isinstance(parsed2, dict):
                top_progress = parsed2.get("top_progress", [])
                all_cures.extend(parsed2.get("cure_solutions", []))
                all_ideas.extend(parsed2.get("new_ideas", []))
                cure_highlights = parsed2.get("cure_highlights", [])
                recurring_issues = parsed2.get("recurring_issues", [])
                final_summary = parsed2.get("summary", "")
        except Exception as e:
            logger.warning("Tier-2 aggregate failed: %s", e)
            final_summary = f"Tiered aggregation of {len(reports)} reports (LLM unavailable)"

    cure_solutions = list(dict.fromkeys(all_cures))[:8]
    new_ideas = list(dict.fromkeys(all_ideas))[:8]

    return TaskResult(
        task_name="aggregate_reports_tiered",
        success=True,
        output=f"Aggregated {len(reports)} reports (tiered); cures: {len(cure_solutions)}, ideas: {len(new_ideas)}",
        data={
            "summary": final_summary,
            "top_progress": top_progress,
            "new_ideas": new_ideas,
            "cure_solutions": cure_solutions,
            "recurring_issues": recurring_issues,
            "cure_highlights": cure_highlights,
        },
    )


# ── search_clinical_trial_data ────────────────────────────────────────────────

def search_clinical_trial_data(query: str) -> TaskResult:
    """Search ClinicalTrials.gov and PubMed for the given query."""
    results: list[dict] = []

    ct = _get_ct_client()
    if ct:
        try:
            studies = ct.search(condition=query, count=10)
            for s in studies:
                results.append({
                    "source": "ClinicalTrials.gov",
                    "nct_id": s.get("nct_id"),
                    "title": s.get("brief_title"),
                })
        except Exception as e:
            logger.warning("ClinicalTrials search failed: %s", e)

    pm = _get_pubmed_client()
    if pm:
        try:
            articles = pm.search(term=query, max_results=5)
            for a in articles:
                results.append({
                    "source": "PubMed",
                    "pmid": a.get("pmid"),
                    "title": a.get("title"),
                })
        except Exception as e:
            logger.warning("PubMed search failed: %s", e)

    return TaskResult(
        task_name="search_clinical_trial_data",
        success=True,
        output=f"Searched '{query}': {len(results)} results",
        data={"results": results, "query": query},
    )


# ── generate_synthetic_data ───────────────────────────────────────────────────

SYNTHETIC_SYSTEM = """You are a clinical trial data generator.

Return ONLY valid JSON — a single simulation payload object:
{"disease_or_focus": string, "phase": integer, "intervention": string,
 "outcome_measures": [string], "enrollment": integer, "results_known": boolean}

Rules:
- realistic clinical trial parameters for aging/longevity research
- no markdown, no extra keys
"""


def generate_synthetic_data(config: dict) -> TaskResult:
    """Generate a synthetic simulation payload via LLM."""
    disease = config.get("disease", "aging")
    phase = config.get("phase", 2)
    n = config.get("n", 1)

    payloads: list[dict] = []
    try:
        llm = _get_llm()
        prompt = (
            f"Generate {n} synthetic clinical trial simulation payload(s) for "
            f"disease='{disease}', phase={phase}. "
            "Focus on longevity/aging interventions."
        )
        resp = llm.complete(
            prompt=prompt,
            system=SYNTHETIC_SYSTEM,
            max_tokens=1500,
            task_name="generate_synthetic_data",
            simulation_id="general",
            disease=disease,
            expect_json=True,
        )
        if isinstance(resp, (dict, list)):
            payloads = [resp] if isinstance(resp, dict) else resp
        else:
            text = str(resp).strip()
            for line in text.split("\n"):
                line = line.strip()
                if not line or line.startswith("```"):
                    continue
                try:
                    payloads.append(json.loads(line))
                except json.JSONDecodeError:
                    try:
                        payloads.append(json.loads(text))
                        break
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        logger.warning("Synthetic data generation failed: %s", e)

    if not payloads:
        payloads = [{
            "disease_or_focus": disease,
            "phase": phase,
            "intervention": "NAD+ precursor + senolytic combination",
            "outcome_measures": ["biological_age", "p16INK4a_burden"],
            "enrollment": 120,
            "results_known": False,
        }]

    return TaskResult(
        task_name="generate_synthetic_data",
        success=True,
        output=f"Generated {len(payloads)} synthetic payload(s)",
        data={"payloads": payloads},
    )


# ── decide_new_agents ─────────────────────────────────────────────────────────

DECIDE_SYSTEM = """You are a clinical AI research director.

Return ONLY valid JSON:
{"recommend_new": boolean, "reason": string, "description": {"disease_or_focus": string, "phase": integer, "intervention": string}}

Rules:
- recommend_new: true only if current agents are missing a significant research area
- reason: 1 sentence
- description: only required when recommend_new=true (else empty object)
- no markdown, no extra keys
"""


def decide_new_agents(
    reports: list[dict],
    agent_count: int,
    max_cap: Optional[int] = None,
    knowledge: Any = None,
) -> TaskResult:
    """Decide whether to spawn new simulation agents."""
    if max_cap is not None and agent_count >= max_cap:
        return TaskResult(
            task_name="decide_new_agents",
            success=True,
            output=f"Current: {agent_count}. Recommend new: False. Reason: At cap ({max_cap})",
            data={"recommend_new": False, "reason": f"At cap ({max_cap})", "description": {}},
        )

    recommend = False
    reason = "LLM unavailable"
    description: dict = {}

    try:
        llm = _get_llm()
        known_cures: list[str] = []
        if knowledge:
            try:
                known_cures = [c.get("intervention", "") for c in (knowledge.get_cures() or [])[:5]]
            except Exception:
                pass
        prompt = (
            f"We have {agent_count} active simulation agents covering aging interventions.\n"
            f"Known cure hypotheses so far: {known_cures}\n"
            f"Report count: {len(reports)}\n"
            "Should we spawn a new agent for an under-explored area?"
        )
        resp = llm.complete(
            prompt=prompt,
            system=DECIDE_SYSTEM,
            max_tokens=512,
            task_name="decide_new_agents",
            simulation_id="general",
            disease="aging",
            expect_json=True,
        )
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        if isinstance(parsed, dict):
            recommend = bool(parsed.get("recommend_new", False))
            reason = str(parsed.get("reason", ""))
            description = parsed.get("description", {}) or {}
    except Exception as e:
        logger.warning("LLM decide_new_agents failed: %s", e)

    return TaskResult(
        task_name="decide_new_agents",
        success=True,
        output=f"Current: {agent_count}. Recommend new: {recommend}. Reason: {reason}",
        data={"recommend_new": recommend, "reason": reason, "description": description},
    )


# ── evaluate_cure_confidence ──────────────────────────────────────────────────

CURE_CONFIDENCE_LLM_SYSTEM = """You are a clinical evidence evaluator.

Return ONLY valid JSON:
{"confidence": float, "rationale": string}

- confidence: 0.0-1.0 (probability this intervention reduces aging biomarkers)
- rationale: one sentence
- no markdown, no extra keys
"""


def evaluate_cure_confidence(
    cure_solutions: list[str],
    reports: list[dict],
    retrospective_count: int = 0,
    use_llm: bool = False,
    retrieved_context: str = "",
) -> list[tuple[str, float]]:
    """Return list of (cure_text, confidence) pairs."""
    if not cure_solutions:
        return []

    if use_llm:
        return _evaluate_cure_confidence_llm(cure_solutions, reports, retrieved_context)

    # Heuristic scoring based on report support
    scored: list[tuple[str, float]] = []
    support = len(reports)
    for c in cure_solutions:
        if not c or not c.strip():
            continue
        confidence = min(0.95, 0.5 + support * 0.05)
        scored.append((c, round(confidence, 2)))
    return scored


def _evaluate_cure_confidence_llm(
    cure_solutions: list[str],
    reports: list[dict],
    retrieved_context: str = "",
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    try:
        llm = _get_llm()
        for c in cure_solutions[:10]:
            if not c or not c.strip():
                continue
            prompt = (
                f"Hypothesis: {c}\n"
                f"Retrieved literature:\n{retrieved_context[:3000]}\n"
                f"Report count: {len(reports)}. Score plausibility 0.0-1.0."
            )
            resp = llm.complete(
                prompt=prompt,
                system=CURE_CONFIDENCE_LLM_SYSTEM,
                max_tokens=256,
                task_name="cure_confidence",
                simulation_id="general",
                disease="aging",
                expect_json=True,
            )
            if isinstance(resp, dict):
                parsed = resp
            else:
                text = str(resp).strip()
                if "```" in text:
                    text = text.split("```")[1].replace("json", "").strip()
                parsed = parse_llm_json(text)
            conf = float(parsed.get("confidence", 0.5)) if isinstance(parsed, dict) else 0.5
            conf = max(0.0, min(1.0, conf))
            scored.append((c, round(conf, 2)))
    except Exception as e:
        logger.warning("LLM cure confidence failed: %s; falling back to heuristic", e)
        return evaluate_cure_confidence(cure_solutions, reports, use_llm=False)
    return scored


# ── should_emit_cure_finding ──────────────────────────────────────────────────

def should_emit_cure_finding(
    scored: list[tuple[str, float]],
    threshold: float = 0.75,
) -> list[tuple[str, float]]:
    """Return (cure, confidence) pairs that exceed the threshold."""
    return [(c, conf) for c, conf in scored if conf >= threshold]
