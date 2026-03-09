"""
Resource-aware scaling: monitor CPU/memory and API rate limits.
Used before creating new agents to avoid overloading the system.
"""

from __future__ import annotations

import threading
from typing import Optional

logger = None

try:
    import psutil
except ImportError:
    psutil = None


class ResourceController:
    def __init__(
        self,
        cpu_threshold: float = 80,
        memory_threshold: float = 80,
        rate_limit_threshold: float = 0.8,
    ):
        self.cpu_threshold = cpu_threshold
        self.memory_threshold = memory_threshold
        self.rate_limit_threshold = rate_limit_threshold
        self._lock = threading.Lock()
        self._rate_limit_remaining: Optional[int] = None
        self._rate_limit_total: Optional[int] = None

    def update_rate_limit(self, remaining: int, total: int) -> None:
        """Update rate limit info (e.g. from API response headers)."""
        with self._lock:
            self._rate_limit_remaining = remaining
            self._rate_limit_total = total

    def can_create_agent(self) -> bool:
        """Return True if CPU, memory, and rate limits allow creating a new agent."""
        with self._lock:
            if psutil is not None:
                cpu = psutil.cpu_percent(interval=0.1)
                mem = psutil.virtual_memory().percent
                if cpu >= self.cpu_threshold or mem >= self.memory_threshold:
                    return False
            if self._rate_limit_remaining is not None and self._rate_limit_total is not None and self._rate_limit_total > 0:
                ratio = self._rate_limit_remaining / self._rate_limit_total
                if ratio < self.rate_limit_threshold:
                    return False
            return True
