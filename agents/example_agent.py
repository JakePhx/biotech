"""
Example: define a simulation agent in a Python file.
Place this file in the directory set by config: plugins.agent_dir (e.g. "agents").
The system will use this Agent class instead of the default SimulationAgent when creating agents.

Your class must implement: __init__(agent_id, simulation, poll_interval, memory_path, max_memory_history),
and methods: start(), stop(), set_hub(hub), is_alive().
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

# Optional: subclass the built-in SimulationAgent to override only what you need
try:
    from src.simulation_agent import SimulationAgent as BaseAgent
except ImportError:
    BaseAgent = None


if BaseAgent is not None:

    class Agent(BaseAgent):
        """Custom simulation agent (subclass of SimulationAgent)."""
        # Override methods here if needed, e.g. _run_cycle for different task logic
        pass

else:
    # Standalone: minimal interface (must have start, stop, set_hub, is_alive and report via hub)
    class Agent:
        def __init__(
            self,
            agent_id: str,
            simulation,
            poll_interval: Optional[int] = None,
            memory_path: Optional[Path] = None,
            max_memory_history: int = 100,
        ):
            self.agent_id = agent_id
            self.simulation = simulation
            self._hub = None
            self._running = False
            self._thread: Optional[threading.Thread] = None
            self._poll_interval = poll_interval or 30

        def set_hub(self, hub) -> None:
            self._hub = hub

        def start(self) -> None:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

        def stop(self) -> None:
            self._running = False
            if self._thread:
                self._thread.join(timeout=5)
                self._thread = None

        def is_alive(self) -> bool:
            return self._thread is not None and self._thread.is_alive()

        def _run_loop(self) -> None:
            while self._running:
                if self._hub:
                    from src.orchestration.messaging import Message, MessageType
                    self._hub.publish(Message(
                        type=MessageType.AGENT_REPORT,
                        source_id=self.agent_id,
                        target_id="general",
                        payload={"agent_id": self.agent_id, "findings": "Custom agent placeholder"},
                    ))
                time.sleep(self._poll_interval)
