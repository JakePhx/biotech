"""
Cost-aware scaling: track LLM token usage and optionally adjust polling or model selection.
Can be integrated with Prometheus metrics and the resource controller.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class CostController:
    def __init__(
        self,
        token_budget_per_hour: Optional[int] = None,
        high_cost_threshold_ratio: float = 0.9,
    ):
        self.token_budget_per_hour = token_budget_per_hour
        self.high_cost_threshold_ratio = high_cost_threshold_ratio
        self._lock = threading.Lock()
        self._tokens_this_hour: int = 0
        self._hour_start: float = 0

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        import time
        with self._lock:
            now = time.time()
            if now - self._hour_start >= 3600:
                self._tokens_this_hour = 0
                self._hour_start = now
            self._tokens_this_hour += prompt_tokens + completion_tokens

    def is_over_budget(self) -> bool:
        if self.token_budget_per_hour is None:
            return False
        with self._lock:
            return self._tokens_this_hour >= self.token_budget_per_hour * self.high_cost_threshold_ratio

    def get_tokens_this_hour(self) -> int:
        with self._lock:
            return self._tokens_this_hour
