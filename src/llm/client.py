"""
LLM client with retries, timeout, circuit breaker, and caching.
Supports Google GenAI (Gemini; Vertex mode supported) and mock providers.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type

try:
    from google.api_core.exceptions import GoogleAPIError, ResourceExhausted
except ImportError:
    GoogleAPIError = Exception  # no-op when SDK not installed
    ResourceExhausted = Exception  # no-op when SDK not installed
try:
    from pybreaker import CircuitBreakerError
except ImportError:
    CircuitBreakerError = Exception  # type: ignore

from .cache import LLMCache

logger = logging.getLogger(__name__)
python_json_fail_logger = logging.getLogger("llm.json_failures")
_json_fail_logger = python_json_fail_logger

# Global circuit breaker registry (shared across LLM clients)
_circuit_breaker_registry: Any | None = None

# Shared HTTP client for connection pooling (optional)
_shared_http_client: Any = None
_shared_http_client_lock = threading.Lock()

_llm_semaphore: threading.Semaphore | None = None
_llm_semaphore_lock = threading.Lock()
_llm_calls_per_minute_limiter: "_CallsPerMinuteLimiter | None" = None
_llm_calls_per_minute_limiter_lock = threading.Lock()


def _get_llm_semaphore(max_concurrent: int) -> threading.Semaphore:
    global _llm_semaphore
    with _llm_semaphore_lock:
        if _llm_semaphore is None:
            _llm_semaphore = threading.Semaphore(max(1, int(max_concurrent)))
    return _llm_semaphore


class _CallsPerMinuteLimiter:
    """Thread-safe global sliding-window limiter for LLM API attempts."""

    def __init__(self, calls_per_minute: int) -> None:
        self._lock = threading.Lock()
        self._window_seconds = 60.0
        self._timestamps: deque[float] = deque()
        self._calls_per_minute = max(1, int(calls_per_minute))

    def configure(self, calls_per_minute: int) -> None:
        limit = max(1, int(calls_per_minute))
        with self._lock:
            # Keep strictest cap across all clients sharing this global limiter.
            self._calls_per_minute = min(self._calls_per_minute, limit)

    def wait(self) -> None:
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                cutoff = now - self._window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._calls_per_minute:
                    self._timestamps.append(now)
                    return
                oldest = self._timestamps[0]
                sleep_for = max(0.05, self._window_seconds - (now - oldest))
            time.sleep(sleep_for)


def _get_llm_calls_per_minute_limiter(calls_per_minute: int | None) -> _CallsPerMinuteLimiter | None:
    if calls_per_minute is None:
        return None
    try:
        limit = int(calls_per_minute)
    except (TypeError, ValueError):
        return None
    if limit <= 0:
        return None

    global _llm_calls_per_minute_limiter
    with _llm_calls_per_minute_limiter_lock:
        if _llm_calls_per_minute_limiter is None:
            _llm_calls_per_minute_limiter = _CallsPerMinuteLimiter(limit)
        else:
            _llm_calls_per_minute_limiter.configure(limit)
    return _llm_calls_per_minute_limiter


def _configure_json_failure_logger() -> None:
    if _json_fail_logger.handlers:
        return
    log_path = Path("logs") / "llm_json_failures.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    _json_fail_logger.setLevel(logging.WARNING)
    _json_fail_logger.addHandler(handler)
    _json_fail_logger.propagate = False


_configure_json_failure_logger()


def get_shared_http_client() -> Any:
    """Return a process-wide httpx.Client with connection pooling for LLM API calls."""
    global _shared_http_client
    if _shared_http_client is not None:
        return _shared_http_client
    with _shared_http_client_lock:
        if _shared_http_client is not None:
            return _shared_http_client
        try:
            import httpx

            _shared_http_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=30.0),
                timeout=60.0,
            )
        except ImportError:
            pass
        return _shared_http_client


def get_global_circuit_breaker_registry() -> Any | None:
    """Get or create global circuit breaker registry."""
    global _circuit_breaker_registry
    if _circuit_breaker_registry is None:
        from ..resilience import CircuitBreakerRegistry
        from ..settings import get_settings

        s = get_settings()
        _circuit_breaker_registry = CircuitBreakerRegistry(
            default_failure_threshold=s.resilience.circuit_breaker_failure_threshold,
            default_recovery_timeout=max(120, s.resilience.circuit_breaker_recovery_timeout),
        )
    return _circuit_breaker_registry


class LLMError(Exception):
    pass


# --- Structured output schemas for your known tasks ---
# Используем "vertex schema" стиль: OBJECT/ARRAY/STRING/INTEGER/NUMBER/BOOLEAN
_TASK_SCHEMAS: dict[str, dict[str, Any]] = {
    "verify": {
        "type": "OBJECT",
        "properties": {
            "valid": {"type": "BOOLEAN"},
            "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["valid", "issues"],
    },
    "improve": {
        "type": "OBJECT",
        "properties": {"suggestions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["suggestions"],
    },
    "cure": {
        "type": "OBJECT",
        "properties": {"solutions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["solutions"],
    },
    "ideas": {
        "type": "OBJECT",
        "properties": {"ideas": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["ideas"],
    },
"tier1_chunk": {
        "type": "OBJECT",
        "properties": {"summary": {"type": "STRING"}},
        "required": ["summary"],
    },
    "tier1_summarisation": {
        "type": "OBJECT",
        "properties": {
            "summary": {"type": "STRING"},
            "recurring_issues": {"type": "ARRAY", "items": {"type": "STRING"}},
            "top_progress": {"type": "ARRAY", "items": {"type": "STRING"}},
            "cure_highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["summary", "recurring_issues", "top_progress", "cure_highlights"],
    },
    "decide_new_agents": {
        "type": "OBJECT",
        "properties": {
            "recommend_new": {"type": "BOOLEAN"},
            "reason": {"type": "STRING"},
            "description": {
                "type": "OBJECT",
                "properties": {
                    "disease_or_focus": {"type": "STRING"},
                    "phase": {"type": "INTEGER"},
                    "intervention": {"type": "STRING"},
                },
                "required": ["disease_or_focus", "phase", "intervention"],
            },
        },
        "required": ["recommend_new", "reason"],
    },
    "synthetic_design": {
        "type": "OBJECT",
        "properties": {
            "designs": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "disease_or_focus": {"type": "STRING"},
                        "phase": {"type": "INTEGER"},
                        "intervention": {"type": "STRING"},
                    },
                    "required": ["disease_or_focus", "phase", "intervention"],
                },
            }
        },
        "required": ["designs"],
    },
    "literature_synthesis": {
        "type": "OBJECT",
        "properties": {
            "synthesis_title": {"type": "STRING"},
            "summary": {"type": "STRING"},
        },
        "required": ["synthesis_title", "summary"],
    },
    "hypothesis_scoring": {
        "type": "OBJECT",
        "properties": {
            "hypothesis": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
            "reason": {"type": "STRING"},
        },
        "required": ["hypothesis", "confidence", "reason"],
    },
}


SAFE_DEFAULTS: dict[str, str] = {
    "decide_new_agents": '{"recommend_new": false, "reason": "parse-failure-safe-default"}',
    "aggregate_reports": '{"summary": "Aggregation unavailable due to parse error.", "recurring_issues": [], "top_progress": [], "cure_highlights": []}',
    "tier1": '{"summary": "Tier-1 summary unavailable."}',
    "tier2": '{"summary": "Tier-2 summary unavailable."}',
    "synthetic_design": '{"designs": []}',
    "cure_hypothesis": '{"solutions": [], "confidence": 0.0}',
    "new_ideas": '{"ideas": []}',
    "verify": '{"valid": false, "issues": ["parse-failure"]}',
    "improve": '{"suggestions": []}',
}


def _safe_default_for_task(task_name: str) -> str:
    task = (task_name or "").lower()
    if task in SAFE_DEFAULTS:
        return SAFE_DEFAULTS[task]
    if "tier1" in task:
        return SAFE_DEFAULTS["tier1"]
    if "tier2" in task:
        return SAFE_DEFAULTS["tier2"]
    if "aggregate_reports" in task:
        return SAFE_DEFAULTS["aggregate_reports"]
    if "synthetic_design" in task:
        return SAFE_DEFAULTS["synthetic_design"]
    if "cure" in task and "confidence" not in task:
        return SAFE_DEFAULTS["cure_hypothesis"]
    if "ideas" in task:
        return SAFE_DEFAULTS["new_ideas"]
    if "verify" in task:
        return SAFE_DEFAULTS["verify"]
    if "improve" in task:
        return SAFE_DEFAULTS["improve"]
    return "{}"


def _log_json_failure(task_name: str, simulation_id: str, raw_response: str) -> None:
    _json_fail_logger.warning(
        "JSON parse failed | task=%s simulation=%s | raw_response=%s",
        task_name,
        simulation_id,
        raw_response,
    )


def _parse_json_or_none(text: str) -> str | None:
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    return json.dumps(parsed, ensure_ascii=False)


def _schema_for_task(task_name: str) -> dict[str, Any] | None:
    """Map arbitrary task_name strings to a known structured-output schema."""
    if not task_name:
        return None
    tn = task_name.lower()

    # Specific first
    if "aggregate_reports" in tn or "tier2" in tn:
        return _TASK_SCHEMAS.get("tier1_summarisation")
    if "tier1" in tn:
        return _TASK_SCHEMAS.get("tier1_chunk")

    if "verify" in tn:
        return _TASK_SCHEMAS.get("verify")
    if "improve" in tn:
        return _TASK_SCHEMAS.get("improve")
    if "cure" in tn or "solution" in tn:
        return _TASK_SCHEMAS.get("cure")
    if "ideas" in tn:
        return _TASK_SCHEMAS.get("ideas")
    if "decide" in tn:
        return _TASK_SCHEMAS.get("decide_new_agents")
    if "synthetic_design" in tn:
        return _TASK_SCHEMAS.get("synthetic_design")
    if "confidence" in tn or "scoring" in tn:
        return _TASK_SCHEMAS.get("hypothesis_scoring")

    return None


def _infer_expect_json(expect_json: bool | None, task_name: str, system: str | None, prompt: str) -> bool:
    """Best-effort inference: default to *not* forcing JSON unless clearly needed."""
    if expect_json is not None:
        return bool(expect_json)

    # If task_name maps to a schema, it is JSON.
    if _schema_for_task(task_name):
        return True

    combined = f"{system or ''}\n{prompt}".lower()
    # Heuristic: if the instruction explicitly asks to return JSON, treat as JSON
    if "return json" in combined or "only valid json" in combined or "output only valid json" in combined:
        return True
    return False

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_blob(text: str) -> str:
    """
    Best-effort: достать JSON, если модель вдруг обернула в ```json ...```
    или добавила лишние слова вокруг.
    """
    if not text:
        return text

    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()

    # Ищем первый { или [ и последний } или ]
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return text.strip()
    start = min(start_candidates)

    end_candidates = [text.rfind("}"), text.rfind("]")]
    end = max(end_candidates)
    if end == -1 or end <= start:
        return text.strip()

    return text[start : end + 1].strip()


def _escape_newlines_inside_strings(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
                continue
            if ch == "\\":
                esc = True
                out.append(ch)
                continue
            if ch == '"':
                in_str = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _find_last_complete_json(text: str) -> str | None:
    if not text:
        return None
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)
    stack: list[str] = []
    in_str = False
    esc = False
    last_end: int | None = None

    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()
                    if not stack:
                        last_end = i

    if last_end is None:
        return None
    return text[start : last_end + 1]


def _balance_json_brackets(text: str) -> str:
    if not text:
        return text
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    esc = False

    for ch in text:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()

    if in_str:
        out.append('"')
    while stack:
        opener = stack.pop()
        out.append("}" if opener == "{" else "]")
    return "".join(out)


def _normalize_json_text(text: str) -> str:
    blob = _extract_json_blob(text)
    candidates: list[str] = []
    if blob:
        candidates.append(blob)
    fixed = _escape_newlines_inside_strings(blob)
    if fixed and fixed != blob:
        candidates.append(fixed)
    trimmed = _find_last_complete_json(blob)
    if trimmed:
        candidates.append(trimmed)
        trimmed_fixed = _escape_newlines_inside_strings(trimmed)
        if trimmed_fixed != trimmed:
            candidates.append(trimmed_fixed)
    balanced = _balance_json_brackets(blob)
    if balanced and balanced != blob:
        candidates.append(balanced)
        balanced_fixed = _escape_newlines_inside_strings(balanced)
        if balanced_fixed != balanced:
            candidates.append(balanced_fixed)

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            return json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError:
            continue

    snippet = (candidates[-1] if candidates else blob)[:800].replace("\n", "\\n")
    raise LLMError(f"LLM returned invalid JSON: unable to repair. Snippet: {snippet}")


class LLMClient:
    """LLM client: Google GenAI (Gemini, including Vertex mode) or mock."""

    def __init__(
        self,
        provider: str = "google-genai",
        model: str = "gemini-2.5-pro",
        api_key_env: str = "OPENAI_API_KEY",  # ignored; kept for config compatibility
        timeout_seconds: int = 60,
        max_retries: int = 3,
        temperature: float = 0.3,
        cache_dir: Optional[Path | str] = None,
        use_cache: bool = True,
        max_concurrent_calls: int = 4,
        calls_per_minute: int | None = 20,
        circuit_breaker_registry: Optional[Any] = None,
    ):
        self.provider = provider
        self.model = model
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.use_cache = use_cache
        self.cache = LLMCache(cache_dir or "data/llm_cache") if use_cache else None
        self.max_concurrent_calls = max(1, int(max_concurrent_calls))
        self.calls_per_minute = int(calls_per_minute) if calls_per_minute is not None else None
        if self.calls_per_minute is not None and self.calls_per_minute <= 0:
            self.calls_per_minute = None
        self._calls_per_minute_limiter = _get_llm_calls_per_minute_limiter(self.calls_per_minute)
        self.circuit_breaker_registry = circuit_breaker_registry

    def complete(
            self,
            prompt: str,
            system: str | None = None,
            max_tokens: int = 2048,
            temperature: float | None = None,
            task_name: str = "unknown",
            simulation_id: str = "unknown",
            disease: str = "unknown",
            expect_json: bool | None = None,
            priority: str = "normal",
            **_ignored: Any,
    ) -> str:
        """Send prompt to LLM with caching and circuit breaker. Retries on transient failures."""
        expect_json = _infer_expect_json(expect_json, task_name, system, prompt)
        schema = _schema_for_task(task_name) if expect_json else None

        # Check cache first (include task_name + expect_json in the key)
        cache_key_prompt = f"TASK={task_name}\nEXPECT_JSON={expect_json}\n{system or ''}\n{prompt}"
        if self.cache:
            cached = self.cache.get(task_name, simulation_id, disease, cache_key_prompt)
            if cached:
                logger.debug("LLM cache hit: %s/%s", task_name, simulation_id)
                from ..utils.prometheus_metrics import increment_llm_cache_hit
                increment_llm_cache_hit()
                return cached
            from ..utils.prometheus_metrics import increment_llm_cache_miss
            increment_llm_cache_miss()

        from ..utils.prometheus_metrics import increment_llm_calls
        increment_llm_calls()

        temp = temperature if temperature is not None else self.temperature
        # JSON mode tends to be more stable at low temperature
        if expect_json and temp is not None:
            temp = min(float(temp), 0.3)
        if priority == "low":
            time.sleep(random.uniform(2, 5))

        try:
            if self.circuit_breaker_registry:
                result = self.circuit_breaker_registry.call(
                    f"llm_{self.provider}",
                    self._complete_impl,
                    prompt,
                    system,
                    max_tokens,
                    temp,
                    expect_json,
                    schema,
                )
            else:
                result = self._complete_impl(prompt, system, max_tokens, temp, expect_json, schema)
        except CircuitBreakerError as e:
            logger.warning(
                "LLM circuit breaker open (provider=%s task=%s simulation=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise
        except Exception as e:
            logger.warning(
                "LLM request failed (provider=%s task=%s simulation=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise

        if expect_json and result:
            parsed = _parse_json_or_none(result)
            if parsed is not None:
                result = parsed
            else:
                _log_json_failure(task_name, simulation_id, result)
                retry_prompt = "Return ONLY valid JSON. No markdown. No explanation. No preamble.\n\nOriginal task:\n" + prompt
                stage1_result = ""
                stage1_failed = False
                try:
                    stage1_result = self._complete_impl(
                        prompt=retry_prompt,
                        system=system,
                        max_tokens=max_tokens,
                        temperature=0.1,
                        expect_json=True,
                        schema=schema,
                    )
                except Exception:
                    stage1_failed = True
                    stage1_result = result
                stage1_parsed = _parse_json_or_none(stage1_result)
                if stage1_parsed is not None:
                    result = stage1_parsed
                else:
                    if not stage1_failed:
                        _log_json_failure(task_name, simulation_id, stage1_result)
                    candidate = stage1_result
                    try:
                        result = _normalize_json_text(candidate)
                    except LLMError:
                        _log_json_failure(task_name, simulation_id, candidate)
                        blob = _extract_json_blob(candidate)[:4000]
                        schema_hint = ""
                        if schema:
                            schema_hint = f"\nSchema (vertex style): {json.dumps(schema)}"
                        repair_system = (
                            "You are a JSON repair bot. Return ONLY valid JSON. No markdown. No explanations."
                            " Keep values concise; avoid long paragraphs; no line breaks inside strings."
                            + schema_hint
                        )
                        repair_prompt = (
                            "Fix the following invalid JSON so that it becomes valid JSON"
                            " (and matches the schema, if provided).\n\nINVALID_JSON:\n"
                            + blob
                        )
                        try:
                            repaired = self._complete_impl(
                                prompt=repair_prompt,
                                system=repair_system,
                                max_tokens=max_tokens,
                                temperature=0.1,
                                expect_json=True,
                                schema=schema,
                            )
                            result = _normalize_json_text(repaired)
                        except Exception:
                            repaired_raw = locals().get("repaired", "")
                            if repaired_raw:
                                _log_json_failure(task_name, simulation_id, repaired_raw)
                            default = _safe_default_for_task(task_name)
                            _json_fail_logger.error(
                                "Both repair stages failed for task=%s; returning safe default",
                                task_name,
                            )
                            result = default

        if self.cache and result:
            self.cache.set(task_name, simulation_id, disease, cache_key_prompt, result)
        return result


    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential_jitter(initial=20, max=120, jitter=15),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, GoogleAPIError, ResourceExhausted)),
        reraise=True,
    )
    def _complete_impl(
            self,
            prompt: str,
            system: str | None,
            max_tokens: int,
            temperature: float,
            expect_json: bool,
            schema: dict[str, Any] | None = None,
    ) -> str:
        """Internal implementation: send prompt to LLM."""
        sem = _get_llm_semaphore(self.max_concurrent_calls)
        with sem:
            provider = (self.provider or "").lower().strip()
            if provider == "mock":
                return self._mock_complete(prompt, system, expect_json, schema)
            if provider in ("google-genai", "google_genai", "genai"):
                return self._google_genai_complete(
                    prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=False
                )
            if provider == "vertex":
                return self._google_genai_complete(
                    prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=True
                )
            raise LLMError(f"Unknown provider: {self.provider}. Use 'google-genai' (or alias 'vertex') or 'mock'.")
    def _mock_complete(self, prompt: str, system: str | None, expect_json: bool, schema: dict[str, Any] | None = None) -> str:
        import random
        combined = f"{system or ''}\n{prompt}"
        if expect_json or ("valid JSON" in combined) or ("Return JSON" in combined) or ("Only valid JSON" in combined):
            if "issues" in combined and "valid" in combined:
                return '{"valid": true, "issues": []}'
            if "suggestions" in combined:
                suggestions = random.choice([
                    '{"suggestions": ["Increase NAD+ precursor dosage to 500mg/day", "Add concurrent exercise protocol"]}',
                    '{"suggestions": ["Incorporate senolytics window dosing", "Extend washout period to 4 weeks"]}',
                ])
                return suggestions
            if "solutions" in combined:
                hypotheses = [
                    '{"solutions": ["NAD+ precursor supplementation restores mitochondrial function in aged tissues via SIRT1 activation", "Senolytic therapy targeting p16-expressing cells reduces inflammatory SASP burden", "mTOR pathway inhibition via rapamycin analogues extends healthspan in multiple mammalian models"]}',
                    '{"solutions": ["Telomerase activators combined with antioxidant protocols show synergistic lifespan extension in primate models", "Epigenetic reprogramming via partial Yamanaka factor expression reverses age-associated gene silencing"]}',
                ]
                return random.choice(hypotheses)
            if "ideas" in combined:
                return '{"ideas": ["Biomarker-driven subpopulation stratification to identify responders to senolytics", "Adaptive trial design using AI-predicted biomarker trajectories for early futility stopping", "Combination therapy: NAD+ precursors plus intermittent fasting protocol for synergistic effect"]}'
            if "summary" in combined and "top_progress" in combined:
                return '{"summary": "Strong convergence across simulations on NAD+/mitochondrial axis and senolytic approaches. Epigenetic reprogramming shows highest theoretical potential. Recommend Phase II senolytic trial.", "recurring_issues": ["heterogeneity in patient response", "biomarker standardisation"], "top_progress": ["NAD+ pathway", "senolytics", "epigenetic reprogramming"], "cure_highlights": ["Dasatinib+Quercetin showed 23% SASP reduction", "NMN 500mg/day improved mitochondrial respiration"]}'
            if "recommend_new" in combined or "description" in combined:
                return '{"recommend_new": false, "reason": "Current 10 agents cover target search space; await cycle completion before spawning"}'
            if "designs" in combined:
                return '{"designs": [{"disease_or_focus": "aging", "phase": 2, "intervention": "Senolytic combination (Dasatinib + Quercetin) with NAD+ precursor co-treatment", "primary_endpoint": "p16INK4a+ cell burden reduction", "duration_weeks": 24}]}'
            if "hypothesis" in combined and "confidence" in combined:
                return '{"hypothesis": "Senolytic clearance of p16+ cells combined with NAD+ repletion synergistically reduces biological age markers", "confidence": 0.74, "reason": "Supported by 3 independent simulation branches and recent CALERIE trial data"}'
            return '{"ok": true}'
        return f"[SIM] Processed {len(prompt)} token context. Key focus areas: mitochondrial biogenesis, senescent cell clearance, epigenetic drift reversal."


    def _google_genai_complete(
            self,
            prompt: str,
            system: str | None,
            max_tokens: int,
            temperature: float,
            expect_json: bool,
            schema: dict[str, Any] | None = None,
            vertex_required: bool = False,
    ) -> str:
        try:
            from google import genai
            from google.genai import types as genai_types
        except Exception as e:
            raise LLMError(f"google-genai SDK not available: {e}") from e

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("VERTEX_LOCATION", "us-central1")
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        if project:
            client = genai.Client(vertexai=True, project=project, location=location)
        elif api_key and not vertex_required:
            client = genai.Client(api_key=api_key)
        else:
            raise LLMError(
                "GOOGLE_CLOUD_PROJECT is required for Vertex. "
                "Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use google-genai without Vertex."
            )

        full_prompt = prompt if not system else f"{system}\n\n{prompt}"
        if expect_json:
            full_prompt = "Return ONLY valid JSON. No markdown. No explanation.\n\n" + full_prompt

        cfg_kwargs: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        if expect_json:
            cfg_kwargs["response_mime_type"] = "application/json"
            if schema:
                cfg_kwargs["response_schema"] = schema

        response = None
        if self._calls_per_minute_limiter:
            self._calls_per_minute_limiter.wait()
        try:
            config = genai_types.GenerateContentConfig(**cfg_kwargs)
            response = client.models.generate_content(model=self.model, contents=full_prompt, config=config)
        except TypeError:
            response = client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                generation_config=cfg_kwargs,
            )
        except Exception as e:
            logger.warning("google-genai call failed: %s", e)
            raise

        text = getattr(response, "text", None)
        if text is None and getattr(response, "candidates", None):
            try:
                part = response.candidates[0].content.parts[0]
                text = getattr(part, "text", None)
            except Exception:
                text = None
        if not text:
            raise LLMError("Empty completion from google-genai")
        return text.strip()
