"""
Load simulation agent classes from Python files.
Place .py files in the configured agents directory; each module can export
an Agent class (subclass of SimulationAgent) or create_agent factory.
The system will use the first valid agent class found when creating agents.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any, Optional, Type

logger = logging.getLogger(__name__)


def load_agent_class_from_file(py_path: Path) -> Optional[Type[Any]]:
    """
    Load a single Python file and return an agent class if it exports one.
    The module should define:
      - Agent: a class (subclass of SimulationAgent or compatible), or
      - create_agent: not used for class-based loading; see load_agent_factory.
    """
    if not py_path.suffix == ".py" or not py_path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "Agent"):
            cls = getattr(mod, "Agent")
            if isinstance(cls, type) and hasattr(cls, "start") and hasattr(cls, "stop") and hasattr(cls, "set_hub"):
                return cls
        for name in dir(mod):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name)
            if isinstance(obj, type) and hasattr(obj, "start") and hasattr(obj, "stop") and hasattr(obj, "set_hub"):
                return obj
        return None
    except Exception as e:
        logger.warning("Could not load agent from %s: %s", py_path, e)
        return None


def load_agent_class(agents_dir: Optional[Path | str] = None) -> Optional[Type[Any]]:
    """
    Discover and return the first simulation agent class from a directory of Python files.
    If agents_dir is None or empty, returns None (use default SimulationAgent).
    """
    if agents_dir is None:
        return None
    path = Path(agents_dir)
    if not path.is_dir():
        return None
    for py_file in sorted(path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        cls = load_agent_class_from_file(py_file)
        if cls is not None:
            logger.info("Using agent class from %s: %s", py_file.name, getattr(cls, "__name__", cls))
            return cls
    return None


def load_agent_factory(agents_dir: Optional[Path | str] = None):
    """
    Load a create_agent(agent_id, simulation, poll_interval, memory_path, max_memory_history) -> agent
    callable from the first Python file that defines it. If none, returns None.
    """
    if agents_dir is None:
        return None
    path = Path(agents_dir)
    if not path.is_dir():
        return None
    for py_file in sorted(path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "create_agent"):
                logger.info("Using agent factory from %s", py_file.name)
                return getattr(mod, "create_agent")
        except Exception as e:
            logger.warning("Could not load agent factory from %s: %s", py_file, e)
    return None
