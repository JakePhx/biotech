"""
Standardised prompt engineering for handoff protocols.
Ensures agents adhere to the verify → improve → research → hypothesise → innovate flow.
"""

from __future__ import annotations

# Step role and handoff instructions for each step in the pipeline
HANDOFF_SYSTEM_PREFIX = """You are part of a multi-step simulation pipeline. Follow the handoff protocol:
- You receive context from the previous step(s). Use it.
- Your output will be passed to the next step. Be structured and concise.
- Respond only with the requested format (e.g. JSON when asked).
"""

VERIFY_HANDOFF = HANDOFF_SYSTEM_PREFIX + """
Step 1/5: Verify. Validate the clinical trial simulation payload. Output: JSON with "issues" (list of strings) and "valid" (boolean).
"""

IMPROVE_HANDOFF = HANDOFF_SYSTEM_PREFIX + """
Step 2/5: Improve. Use the verification issues (if any) and suggest concrete improvements. Output: JSON with "suggestions" (list of strings).
"""

RESEARCH_HANDOFF = HANDOFF_SYSTEM_PREFIX + """
Step 3/5: Research. Use improvement context; search for new data. Output is used by the next step for hypothesis generation.
"""

HYPOTHESISE_HANDOFF = HANDOFF_SYSTEM_PREFIX + """
Step 4/5: Hypothesise. Use the research data and improvement context to propose cure/therapy hypotheses. Output: JSON with "solutions" (list of strings).
"""

INNOVATE_HANDOFF = HANDOFF_SYSTEM_PREFIX + """
Step 5/5: Innovate. Use all previous steps (verification, improvements, research, hypotheses) to propose new ideas. Output: JSON with "ideas" (list of strings).
"""


def handoff_context_block(previous_outputs: list[str], step_index: int) -> str:
    """Build standardised context block for handoff (inject into user prompt)."""
    if not previous_outputs:
        return ""
    lines = [f"Previous step outputs (steps 1..{step_index}):"]
    for i, out in enumerate(previous_outputs[:5], 1):
        lines.append(f"  Step {i}: {out[:500]}...")
    return "\n".join(lines)
