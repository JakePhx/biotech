"""
Orchestration hub: links Simulation Agents to the General Agent.
Supports adding more agents after initial 50/52.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .messaging import Message, MessageHub, MessageType

if TYPE_CHECKING:
    from ..general_agent.agent import GeneralAgent
    from ..simulation_agent.agent import SimulationAgent

logger = logging.getLogger(__name__)


class OrchestrationHub:
    """
    Links N simulation agents to one General Agent.
    - Registers agents and routes messages.
    - General Agent can request new agents; hub can spawn and link them.
    """

    def __init__(self, general_agent: GeneralAgent):
        self.general_agent = general_agent
        self.message_hub = MessageHub()
        self._agents: dict[str, SimulationAgent] = {}
        self._general_id = "general"

    def register_simulation_agent(self, agent: SimulationAgent) -> None:
        aid = agent.agent_id
        if aid in self._agents:
            logger.warning("Agent %s already registered", aid)
            return
        self._agents[aid] = agent
        agent.set_hub(self.message_hub)
        logger.info("Registered simulation agent: %s", aid)

    def unregister_simulation_agent(self, agent_id: str) -> None:
        self._agents.pop(agent_id, None)

    def link_all_to_general(self) -> None:
        """Ensure all simulation agents send reports to the General Agent."""
        self.message_hub.subscribe(self._route_to_general)

    def _route_to_general(self, msg: Message) -> None:
        if msg.target_id is None or msg.target_id == self._general_id:
            self.general_agent.receive_message(msg)

    def broadcast_from_general(self, msg: Message) -> None:
        """General Agent broadcasts a command to all simulation agents."""
        self.message_hub.publish(msg)

    def get_agent_count(self) -> int:
        return len(self._agents)

    def get_agent_ids(self) -> list[str]:
        return list(self._agents.keys())
