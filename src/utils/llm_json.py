# src/utils/llm_json.py
from __future__ import annotations

import json
import re
from typing import Any


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.DOTALL)


def _extract_first_json_block(s: str) -> str:
    """
    Extract first JSON object/array substring from a possibly noisy LLM response.
    Handles:
      - leading/trailing text
      - ```json ... ``` fences
    """
    s = s.strip()
    s = _CODE_FENCE_RE.sub("", s).strip()

    # find first '{' or '['
    start_candidates = [s.find("{"), s.find("[")]
    start_candidates = [i for i in start_candidates if i != -1]
    if not start_candidates:
        return s  # nothing better; json.loads will error with a helpful message

    start = min(start_candidates)
    opening = s[start]
    closing = "}" if opening == "{" else "]"

    depth = 0
    in_str = False
    esc = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        # not in string
        if ch == '"':
            in_str = True
            continue

        if ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    # if we didn't close properly, return from start (still may help debugging)
    return s[start:]


def parse_llm_json(text: str) -> Any:
    """
    Strict json.loads, but first:
      - strip code fences
      - extract the first JSON block (object/array)
    """
    candidate = _extract_first_json_block(text)
    return json.loads(candidate)
