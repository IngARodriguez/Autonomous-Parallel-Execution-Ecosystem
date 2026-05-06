"""Exception hierarchy for the agents module.

These are deliberately narrow: they describe *failure modes the rest
of the ecosystem cares about*. Internal recoverable problems should
not surface as exceptions — agents log and degrade gracefully instead.
"""

from __future__ import annotations

from typing import Any, Optional


class AgentError(Exception):
    """Base class for every agent-side failure."""


class AgentAPIError(AgentError):
    """The model call failed after exhausting retries."""

    def __init__(
        self,
        agent_id: str,
        attempts: int,
        last_error: Optional[BaseException],
    ) -> None:
        self.agent_id = agent_id
        self.attempts = attempts
        self.last_error = last_error
        message = (
            f"model call failed for agent {agent_id!r} after "
            f"{attempts} attempt(s); last error: {last_error!r}"
        )
        super().__init__(message)


class AgentTimeoutError(AgentError):
    """An agent took longer than the allotted budget."""

    def __init__(self, agent_id: str, seconds: float) -> None:
        self.agent_id = agent_id
        self.seconds = seconds
        super().__init__(
            f"Agent {agent_id!r} timed out after {seconds:.1f}s"
        )


class MaxAttemptsExceeded(AgentError):
    """The :data:`ActiveMemory.MAX_ATTEMPTS` cap was reached for a task."""

    def __init__(self, task_id: str, attempts: int) -> None:
        self.task_id = task_id
        self.attempts = attempts
        super().__init__(
            f"Task {task_id!r} reached the attempt cap ({attempts})"
        )


class DelegationError(AgentError):
    """A delegation could not produce a valid sub-team."""

    def __init__(self, task_id: str, detail: str) -> None:
        self.task_id = task_id
        self.detail = detail
        super().__init__(f"Delegation for {task_id!r} failed: {detail}")


class OrchestratorError(AgentError):
    """The orchestrator could not complete the user's task."""

    def __init__(self, task_description: str, detail: str, partial: Optional[Any] = None) -> None:
        self.task_description = task_description
        self.detail = detail
        self.partial = partial
        super().__init__(detail)


__all__ = [
    "AgentAPIError",
    "AgentError",
    "AgentTimeoutError",
    "DelegationError",
    "MaxAttemptsExceeded",
    "OrchestratorError",
]
