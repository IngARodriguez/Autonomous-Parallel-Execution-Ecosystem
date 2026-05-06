"""APEX agents — the live actors of the ecosystem.

Phase 3 wires the three roles together:

* :class:`Orchestrator` — the entry point; analyses the user's task and
  dispatches it.
* :class:`Supervisor` — project manager for a task; coordinates,
  intervenes, certifies the result.
* :class:`Worker` — specialist that actually executes work.

Each agent picks its model via
:class:`apex.utils.model_selector.ModelSelector` and talks to the rest
of the ecosystem through the :class:`apex.memory.Blackboard`. Agents
respect the **anti-loop** invariant — a task may be attempted at most
:data:`apex.memory.ActiveMemory.MAX_ATTEMPTS` times across all agents.
"""

from apex.agents.base_agent import BaseAgent
from apex.agents.exceptions import (
    AgentAPIError,
    AgentTimeoutError,
    DelegationError,
    MaxAttemptsExceeded,
    OrchestratorError,
)
from apex.agents.factory import (
    create_orchestrator,
    create_supervisor,
    create_worker,
)
from apex.agents.orchestrator import Orchestrator
from apex.agents.supervisor import Supervisor
from apex.agents.worker import Worker

__all__ = [
    "AgentAPIError",
    "AgentTimeoutError",
    "BaseAgent",
    "DelegationError",
    "MaxAttemptsExceeded",
    "Orchestrator",
    "OrchestratorError",
    "Supervisor",
    "Worker",
    "create_orchestrator",
    "create_supervisor",
    "create_worker",
]
