"""
Simulation Agent tasks: real LLM validation, improvement, APIs, RAG-style hypothesis, ideas.
Each task is a callable with optional retries/timeout via shared LLM and API clients.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional
from src.utils.llm_json import parse_llm_json

from ..data.schemas import Simulation, validate_payload_against_schema

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    task_name: str
    success: bool
    output: str
    data: dict[str, Any]


def _get_llm_client():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    s = get_settings()
    from ..llm import LLMClient
    cb_registry = get_global_circuit_breaker_registry()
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
        circuit_breaker_registry=cb_registry,
    )


def _get_ct_client():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    s = get_settings()
    if not s.external_apis.clinical_trials_gov.enabled:
        return None
    from ..external_apis import ClinicalTrialsGovClient
    cb_registry = get_global_circuit_breaker_registry()
    return ClinicalTrialsGovClient(
        base_url=s.external_apis.clinical_trials_gov.base_url,
        timeout_seconds=s.external_apis.clinical_trials_gov.timeout_seconds,
        max_retries=s.external_apis.clinical_trials_gov.max_retries,
        circuit_breaker_registry=cb_registry,
    )


def _get_pubmed_client():
    from ..settings import get_settings
    from ..llm.client import get_global_circuit_breaker_registry
    s = get_settings()
    if not s.external_apis.pubmed.enabled:
        return None
    from ..external_apis import PubMedClient
    cb_registry = get_global_circuit_breaker_registry()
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
        circuit_breaker_registry=cb_registry,
    )


# --- Task 1: Verify simulation (LLM + schema) ---

VERIFY_SYSTEM = """
You are a strict QA reviewer for a clinical simulation report.

Return ONLY valid JSON in this exact shape:
{"valid": boolean, "issues": [string]}

Rules:
- issues: 0-8 items
- each issue <= 160 characters
- no markdown, no extra keys
- no line breaks inside strings
"""

def task_1_verify_simulation(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    issues_schema = validate_payload_against_schema(simulation.payload)
    try:
        llm = _get_llm_client()
        prompt = f"Validate this clinical trial simulation payload:\n{json.dumps(simulation.payload, indent=2)}\nDisease/focus: {simulation.disease_or_focus}"
        resp = llm.complete(
            prompt=prompt,
            system=VERIFY_SYSTEM,
            max_tokens=1024,
            task_name="verify_simulation",
            simulation_id=simulation.id,
            disease=simulation.disease_or_focus,
            expect_json=True
        )
        # Parse JSON from response (may be wrapped in markdown)
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        issues = parsed.get("issues", []) if isinstance(parsed, dict) else []
        valid = parsed.get("valid", len(issues) == 0) if isinstance(parsed, dict) else False
    except Exception as e:
        logger.warning("LLM verify failed: %s", e)
        issues = issues_schema or ["LLM validation unavailable"]
        valid = len(issues_schema) == 0
    all_issues = issues_schema + issues
    return TaskResult(
        task_name="verify_simulation",
        success=valid and len(all_issues) == 0,
        output=f"Validation: {'PASS' if valid and not all_issues else 'ISSUES'}. Issues: {all_issues}",
        data={"issues": all_issues, "valid": valid and len(all_issues) == 0, "simulation_id": simulation.id},
    )


# --- Task 2: Improve current (LLM) ---

IMPROVE_SYSTEM = """
You are a clinical trial design expert.

Return ONLY valid JSON in this exact shape:
{"suggestions": [string]}

Rules:
- 3-6 suggestions
- each suggestion <= 160 characters
- be specific: endpoints, inclusion/exclusion, stratification, stats, monitoring
- no markdown, no extra keys
- no line breaks inside strings
"""

def task_2_improve_current(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    memory_summary = context.get("memory_summary", "")
    try:
        llm = _get_llm_client()
        prompt = f"Simulation: {simulation.disease_or_focus}, payload: {json.dumps(simulation.payload)}\n{memory_summary}\nSuggest concrete improvements (endpoints, stratification, analyses)."
        resp = llm.complete(
            prompt=prompt,
            system=IMPROVE_SYSTEM,
            max_tokens=1024,
            task_name="improve_current",
            simulation_id=simulation.id,
            disease=simulation.disease_or_focus,
            expect_json=True
        )
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        suggestions = parsed.get("suggestions", []) if isinstance(parsed, dict) else []
    except Exception as e:
        logger.warning("LLM improve failed: %s", e)
        suggestions = ["Add primary endpoint", "Stratify by age", "Sensitivity analysis"]
    return TaskResult(
        task_name="improve_current",
        success=True,
        output=f"Improvements: {suggestions}",
        data={"suggestions": suggestions, "simulation_id": simulation.id},
    )


# --- Task 3: Look for new data (APIs) ---

def task_3_look_for_new_data(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    disease = simulation.disease_or_focus
    new_data: list[dict] = []
    web_search_results: list[dict] = []
    ct = _get_ct_client()
    if ct:
        try:
            studies = ct.search(condition=disease, count=5)
            for s in studies:
                new_data.append({"source": "ClinicalTrials.gov", "nct_id": s.get("nct_id"), "title": s.get("brief_title"), "conditions": s.get("conditions", [])})
        except Exception as e:
            logger.warning("ClinicalTrials.gov search failed: %s", e)
    pm = _get_pubmed_client()
    if pm:
        try:
            articles = pm.search(term=disease + " clinical trial", max_results=5)
            for a in articles:
                new_data.append({"source": "PubMed", "pmid": a.get("pmid"), "title": a.get("title"), "snippet": (a.get("snippet") or "")[:300]})
        except Exception as e:
            logger.warning("PubMed search failed: %s", e)
    # EU Clinical Trials Register
    try:
        from ..settings import get_settings
        from ..llm.client import get_global_circuit_breaker_registry
        st = get_settings()
        if getattr(getattr(st.external_apis, "eu_ct_register", None), "enabled", False):
            from ..external_apis.eu_ct_register import EUCTRegisterClient
            eu = EUCTRegisterClient(
                base_url=st.external_apis.eu_ct_register.base_url,
                timeout_seconds=st.external_apis.eu_ct_register.timeout_seconds,
                max_retries=st.external_apis.eu_ct_register.max_retries,
                circuit_breaker_registry=get_global_circuit_breaker_registry(),
            )
            for row in eu.search(query=disease, count=3):
                new_data.append({"source": "EU_CT_Register", "eudract_id": row.get("eudract_id"), "title": row.get("title"), "condition": row.get("condition")})
    except Exception as e:
        logger.debug("EU CTR not available: %s", e)
    # General web search (Tavily): regulatory news, patient forums, off-label uses
    try:
        from ..external_apis.web_search import get_web_search_client
        tavily = get_web_search_client()
        if tavily:
            for q in [f"{disease} regulatory news", f"{disease} patient forum", f"{disease} off-label use"]:
                web_search_results.extend(tavily.search(query=q, max_results=2))
    except Exception as e:
        logger.debug("Web search not available: %s", e)
    if not new_data and not web_search_results:
        new_data = [{"source": "none", "topic": disease, "snippet": "No external data found (APIs disabled or failed)."}]
    return TaskResult(
        task_name="look_for_new_data",
        success=True,
        output=f"Found {len(new_data)} biomedical + {len(web_search_results)} web for {disease}",
        data={"new_data": new_data, "web_search_results": web_search_results, "simulation_id": simulation.id},
    )


# --- Task 4: Find cure/solution (LLM RAG-style: use context + memory) ---

CURE_SYSTEM = """
You are a longevity/aging researcher.

Return ONLY valid JSON in this exact shape:
{"solutions": [string]}

Rules:
- 2-4 solutions
- each solution <= 220 characters
- focus on plausible mechanisms + why prior results might be mixed
- no markdown, no extra keys
- no line breaks inside strings
"""

def task_4_find_cure_solution(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    memory_summary = context.get("memory_summary", "")
    new_data_summary = context.get("new_data_summary", "")
    rag_context = ""
    try:
        from ..rag import get_rag_store
        from ..settings import get_settings
        st = get_settings()
        rag_enabled = getattr(getattr(st, "rag", None), "enabled", False)
        store = get_rag_store(getattr(getattr(st, "rag", None), "persist_dir", "data/rag_chroma"), enabled=rag_enabled)
        if store:
            rag_context = store.retrieve_for_prompt(simulation.disease_or_focus + " cure therapy", n_results=5)
        # Index current cycle data for future RAG (from handoff state or context)
        if store:
            from ..rag import index_from_new_data
            hs = context.get("handoff_state") or {}
            nd = hs.get("new_data", context.get("new_data", []))
            wr = hs.get("web_search_results", context.get("web_search_results", []))
            index_from_new_data(nd, wr, store)
    except Exception as e:
        logger.debug("RAG not used: %s", e)
    try:
        llm = _get_llm_client()
        prompt = f"Disease: {simulation.disease_or_focus}. Simulation type: {simulation.type.value}, results_known={simulation.results_known}.\nRetrieved literature (RAG):\n{rag_context}\nRecent data: {new_data_summary}\nPrior context: {memory_summary}\nPropose cure/therapy hypotheses."
        resp = llm.complete(
            prompt=prompt,
            system=CURE_SYSTEM,
            max_tokens=1024,
            task_name="find_cure_solution",
            simulation_id=simulation.id,
            disease=simulation.disease_or_focus,
            expect_json=True
        )
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        solutions = parsed.get("solutions", []) if isinstance(parsed, dict) else []
    except Exception as e:
        logger.warning("LLM cure failed: %s", e)
        solutions = [f"Hypothesis for {simulation.disease_or_focus} (LLM unavailable)"]
    return TaskResult(
        task_name="find_cure_solution",
        success=True,
        output=f"Cure hypotheses: {solutions}",
        data={"solutions": solutions, "simulation_id": simulation.id},
    )


# --- Task 5: Propose new ideas (LLM) ---

IDEAS_SYSTEM = """
You are a clinical trial methodologist.

Return ONLY valid JSON in this exact shape:
{"ideas": [string]}

Rules:
- 3-6 ideas
- each idea <= 200 characters
- prioritize study design / measurement / analysis improvements
- no markdown, no extra keys
- no line breaks inside strings
"""

def task_5_propose_new_ideas(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    memory_summary = context.get("memory_summary", "")
    try:
        llm = _get_llm_client()
        prompt = f"Disease: {simulation.disease_or_focus}. Payload: {json.dumps(simulation.payload)}\n{memory_summary}\nPropose new ideas (trial design, combinations, biomarkers)."
        resp = llm.complete(
            prompt=prompt,
            system=IDEAS_SYSTEM,
            max_tokens=1024,
            task_name="propose_new_ideas",
            simulation_id=simulation.id,
            disease=simulation.disease_or_focus,
            expect_json=True
        )
        if isinstance(resp, dict):
            parsed = resp
        else:
            text = str(resp).strip()
            if "```" in text:
                text = text.split("```")[1].replace("json", "").strip()
            parsed = parse_llm_json(text)
        ideas = parsed.get("ideas", []) if isinstance(parsed, dict) else []
    except Exception as e:
        logger.warning("LLM ideas failed: %s", e)
        ideas = ["Combination therapy", "Biomarker-driven subpopulation", "Adaptive design"]
    return TaskResult(
        task_name="propose_new_ideas",
        success=True,
        output=f"New ideas: {ideas}",
        data={"ideas": ideas, "simulation_id": simulation.id},
    )


# Attach task_name for logging/registry
task_1_verify_simulation.task_name = "verify_simulation"  # type: ignore
task_2_improve_current.task_name = "improve_current"  # type: ignore
task_3_look_for_new_data.task_name = "look_for_new_data"  # type: ignore
task_4_find_cure_solution.task_name = "find_cure_solution"  # type: ignore
task_5_propose_new_ideas.task_name = "propose_new_ideas"  # type: ignore

# Register default tasks with plugin registry
def _register_default_tasks() -> None:
    from ..plugins import simulation_task_registry
    for fn in [task_1_verify_simulation, task_2_improve_current, task_3_look_for_new_data, task_4_find_cure_solution, task_5_propose_new_ideas]:
        simulation_task_registry.register(fn, name=getattr(fn, "task_name", fn.__name__.replace("task_", "").replace("_", "-")))

# Auto-register on import
_register_default_tasks()

# Default list for backward compatibility (use registry.all_tasks() instead)
ALL_TASKS = [
    task_1_verify_simulation,
    task_2_improve_current,
    task_3_look_for_new_data,
    task_4_find_cure_solution,
    task_5_propose_new_ideas,
]
