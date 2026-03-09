"""
Plugin/task registry: register new task types without modifying core code.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)


class TaskRunner(Protocol):
    """Protocol for a runnable task: (simulation, context) -> TaskResult."""

    def __call__(self, simulation: Any, context: dict[str, Any]) -> Any: ...
    @property
    def task_name(self) -> str: ...


class TaskRegistry:
    """Registry of simulation agent tasks. Default tasks can be overridden or extended."""

    def __init__(self):
        self._tasks: list[Callable[..., Any]] = []
        self._task_names: set[str] = set()

    def register(self, task_fn: Callable[..., Any], name: str | None = None) -> None:
        task_name = name or getattr(task_fn, "task_name", task_fn.__name__)
        if task_name in self._task_names:
            logger.warning("Task %s already registered; replacing", task_name)
            self._tasks = [t for t in self._tasks if getattr(t, "task_name", t.__name__) != task_name]
            self._task_names.discard(task_name)
        self._tasks.append(task_fn)
        self._task_names.add(task_name)

    def unregister(self, name: str) -> None:
        self._tasks = [t for t in self._tasks if getattr(t, "task_name", t.__name__) != name]
        self._task_names.discard(name)

    def all_tasks(self) -> list[Callable[..., Any]]:
        return list(self._tasks)

    def clear(self) -> None:
        self._tasks.clear()
        self._task_names.clear()


# Global registry; modules can import and register
simulation_task_registry = TaskRegistry()
