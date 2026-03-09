"""
Handoff state: carries output from one step to the next in the simulation pipeline.
Pipeline: verify → improve → research → hypothesise → innovate
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HandoffState:
    """
    State passed between steps in the handoff workflow.
    Each step reads from and writes to this state so the next step can use it.
    """
    # Step 1: verify
    verification_issues: list[str] = field(default_factory=list)
    verification_valid: bool = True

    # Step 2: improve (can use verification_issues)
    improvement_suggestions: list[str] = field(default_factory=list)

    # Step 3: research (can use improvements; produces data for hypothesise)
    new_data: list[dict[str, Any]] = field(default_factory=list)
    web_search_results: list[dict[str, Any]] = field(default_factory=list)

    # Step 4: hypothesise (uses new_data, improvement_suggestions)
    cure_solutions: list[str] = field(default_factory=list)

    # Step 5: innovate (uses all above)
    new_ideas: list[str] = field(default_factory=list)

    # Accumulated findings for report
    step_outputs: list[str] = field(default_factory=list)

    def to_context_dict(self) -> dict[str, Any]:
        """Export state for use as task context (e.g. memory_summary, previous step output)."""
        return {
            "verification_issues": self.verification_issues,
            "verification_valid": self.verification_valid,
            "improvement_suggestions": self.improvement_suggestions,
            "new_data_summary": " ".join(
                str(d.get("title", d.get("snippet", d.get("content", ""))))[:200]
                for d in (self.new_data + self.web_search_results)[:10]
            ),
            "new_data": self.new_data,
            "web_search_results": self.web_search_results,
            "cure_solutions": self.cure_solutions,
            "new_ideas": self.new_ideas,
            "step_outputs": self.step_outputs,
        }
