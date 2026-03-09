"""
Priority queue for pending agent creation requests.
Higher priority and rate limiting supported.
"""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass(order=True)
class PriorityRequest:
    priority: float
    timestamp: float = field(compare=False)
    payload: dict = field(compare=False)
    callback: Optional[Callable[[dict], None]] = field(compare=False)


class AgentCreationQueue:
    """Thread-safe priority queue for agent creation. Higher priority = smaller negated value = popped first."""

    def __init__(self, max_rate: Optional[int] = None):
        self._heap: list[PriorityRequest] = []
        self._lock = threading.Lock()
        self._max_rate = max_rate  # e.g. 5 agents per hour
        self._last_creation_times: list[float] = []

    def push(self, priority: float, payload: dict, callback: Optional[Callable[[dict], None]] = None) -> None:
        """Push a request. Higher priority value = processed first."""
        with self._lock:
            heapq.heappush(
                self._heap,
                PriorityRequest(priority=-priority, timestamp=time.time(), payload=payload, callback=callback),
            )

    def pop_ready(self) -> Optional[PriorityRequest]:
        """Pop the highest-priority request if rate limit allows; else None."""
        with self._lock:
            if not self._heap:
                return None
            if self._max_rate is not None:
                now = time.time()
                self._last_creation_times = [t for t in self._last_creation_times if now - t < 3600]
                if len(self._last_creation_times) >= self._max_rate:
                    return None
            req = heapq.heappop(self._heap)
            if self._max_rate is not None:
                self._last_creation_times.append(time.time())
            return req

    def size(self) -> int:
        with self._lock:
            return len(self._heap)
