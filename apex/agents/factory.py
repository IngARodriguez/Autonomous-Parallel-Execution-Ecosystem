"""Factory functions for the three agent roles.

Centralising construction here keeps the rules (model selection,
default token budgets, blackboard wiring) in one place. The
:class:`Orchestrator` uses these to build sub-teams; tests use them to
build agents with mocked clients.

Side effect: each ``create_*`` registers an :class:`AgentSnapshot` in
the blackboard's :class:`ActiveMemory` so that downstream calls to
``agent_complete`` / ``agent_fail`` find a known agent. The snapshot
starts without a ``task_id``; the agent itself overwrites it via
:meth:`BaseAgent.checkin` when it picks up an assignment.

Phase 4: each agent accepts an optional ``coordinator`` parameter
(``DecisionCoordinator``). When passed, the agent uses the engine for
planning, decomposition, and self-evaluation. ``create_orchestrator``
constructs a default coordinator when one is not supplied so a fresh
``run_apex`` session always benefits from the engine.
"""

from __future__ import annotations

from typing import Any, Final, Optional
from uuid import uuid4

from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.engine import DecisionCoordinator
from apex.engine.decision_tracker import DecisionTracker
from apex.memory import Blackboard
from apex.memory.models import AgentSnapshot
from apex.tools import ToolRegistry
from apex.utils.model_selector import ModelSelector

# ---------------------------------------------------------------------------
# Default token budgets per role.
#
# These are ceilings, not targets — the model uses what it needs and stops.
# Tuned for capable backends (gpt-4.1 family); smaller proxies / free
# OpenRouter accounts can clamp every agent at construction time via the
# ``APEX_MAX_TOKENS`` environment variable (see
# :func:`apex.agents.base_agent._apply_max_tokens_ceiling`).
# ---------------------------------------------------------------------------

#: Worker default — long enough for code, JSON results, and self-eval.
WORKER_DEFAULT_MAX_TOKENS: Final[int] = 4000

#: Supervisor default — judgment is short; verdict + gaps fit in a few hundred tokens.
SUPERVISOR_DEFAULT_MAX_TOKENS: Final[int] = 1000

#: Orchestrator default — analysis + decomposition + final synthesis can be long.
ORCHESTRATOR_DEFAULT_MAX_TOKENS: Final[int] = 8000

#: Red Team default (Phase 10.2). Adversarial reviewers produce
#: structured findings, not free-form essays — the budget is closer
#: to the supervisor's than the worker's.
RED_TEAM_DEFAULT_MAX_TOKENS: Final[int] = 1200


def _register(
    blackboard: Blackboard,
    *,
    agent_id: str,
    role: AgentRole,
    model: str,
    parent_id: Optional[str],
) -> None:
    """Stamp an initial snapshot in the blackboard for the new agent."""
    blackboard.agent_checkin(
        AgentSnapshot(
            agent_id=agent_id,
            role=role,
            task_id=None,
            status=TaskStatus.PENDING,
            model_used=model,
            parent_agent_id=parent_id,
        )
    )


def create_worker(
    blackboard: Blackboard,
    complexity: TaskComplexity,
    parent_id: Optional[str] = None,
    client: Any = None,
    max_tokens: int = WORKER_DEFAULT_MAX_TOKENS,
    coordinator: Optional[DecisionCoordinator] = None,
    tool_registry: Optional[ToolRegistry] = None,
) -> "Worker":  # noqa: F821 — forward ref to avoid hard import
    """Build a :class:`Worker` matched to ``complexity`` and register it.

    When ``tool_registry`` is supplied (Phase 9), the Worker enters
    its tool-call loop in :meth:`Worker._execute_task`. ``None`` (the
    default) preserves the legacy single-shot behaviour.
    """
    from apex.agents.worker import Worker

    agent_id = str(uuid4())
    model = ModelSelector.select_model(complexity)
    worker = Worker(
        agent_id=agent_id,
        model=model,
        blackboard=blackboard,
        max_tokens=max_tokens,
        parent_agent_id=parent_id,
        client=client,
        coordinator=coordinator,
        tool_registry=tool_registry,
    )
    _register(
        blackboard,
        agent_id=agent_id,
        role=AgentRole.WORKER,
        model=model,
        parent_id=parent_id,
    )
    return worker


def create_supervisor(
    blackboard: Blackboard,
    parent_id: Optional[str] = None,
    client: Any = None,
    max_tokens: int = SUPERVISOR_DEFAULT_MAX_TOKENS,
    coordinator: Optional[DecisionCoordinator] = None,
    red_team_factory: Optional[Any] = None,
) -> "Supervisor":  # noqa: F821
    """Build a :class:`Supervisor` and register it.

    Supervisors always run on the BALANCED tier or better — never the
    fast tier — because their job is judgement, not throughput.

    ``red_team_factory`` (Phase 10.2) is a zero-arg callable returning
    a fresh :class:`RedTeam` for one review pass. When wired in, the
    supervisor runs the red-team review after every APPROVED verdict;
    a red-team REJECTED routes back through NEEDS_REVISION.
    """
    from apex.agents.supervisor import Supervisor

    agent_id = str(uuid4())
    model = ModelSelector.select_model(TaskComplexity.MODERATE)
    supervisor = Supervisor(
        agent_id=agent_id,
        model=model,
        blackboard=blackboard,
        max_tokens=max_tokens,
        parent_agent_id=parent_id,
        client=client,
        coordinator=coordinator,
        red_team_factory=red_team_factory,
    )
    _register(
        blackboard,
        agent_id=agent_id,
        role=AgentRole.SUPERVISOR,
        model=model,
        parent_id=parent_id,
    )
    return supervisor


def create_red_team(
    blackboard: Blackboard,
    parent_id: Optional[str] = None,
    client: Any = None,
    max_tokens: int = RED_TEAM_DEFAULT_MAX_TOKENS,
    tool_registry: Optional[ToolRegistry] = None,
) -> "RedTeam":  # noqa: F821
    """Phase 10.2 — build a :class:`RedTeam` and register it.

    Runs on the POWERFUL tier: an adversarial review must reason
    carefully across security, logic and citations, and a weak
    model produces shallow nitpicks instead of real findings.

    The Red Team gets the same ``tool_registry`` the worker received,
    so a future v2 (Phase 10.3) can let it re-run security tools
    to verify findings independently. The v1 prompt asks the model
    to use the existing worker output and citations rather than
    re-execute tools — keeps the loop bounded.
    """
    from apex.agents.red_team import RedTeam

    agent_id = str(uuid4())
    model = ModelSelector.select_model(TaskComplexity.COMPLEX)
    red_team = RedTeam(
        agent_id=agent_id,
        model=model,
        blackboard=blackboard,
        max_tokens=max_tokens,
        parent_agent_id=parent_id,
        client=client,
        tool_registry=tool_registry,
    )
    _register(
        blackboard,
        agent_id=agent_id,
        role=AgentRole.RED_TEAM,
        model=model,
        parent_id=parent_id,
    )
    return red_team


def create_orchestrator(
    blackboard: Blackboard,
    client: Any = None,
    max_tokens: int = ORCHESTRATOR_DEFAULT_MAX_TOKENS,
    coordinator: Optional[DecisionCoordinator] = None,
    *,
    use_engine: bool = False,
    tool_registry: Optional[ToolRegistry] = None,
    red_team_enabled: bool = False,
) -> "Orchestrator":  # noqa: F821
    """Build the top-level :class:`Orchestrator` and register it.

    The orchestrator runs on the POWERFUL tier by default. When the
    caller passes ``use_engine=True`` (or supplies a ``coordinator``
    explicitly), engine-driven decision-making activates. The default
    is ``False`` so that test suites built before Phase 4 keep working
    with simple mocks; ``run_apex`` flips this on.
    """
    from apex.agents.orchestrator import Orchestrator

    agent_id = str(uuid4())
    model = ModelSelector.select_model(TaskComplexity.COMPLEX)

    if coordinator is None and use_engine:
        # Locate the blackboard storage so the tracker shares the same
        # ``.apex/`` directory.
        storage_root = getattr(blackboard, "_root", None)
        if storage_root is None:
            tracker = DecisionTracker()
        else:
            tracker = DecisionTracker(
                storage_path=storage_root / "decision_outcomes.json"
            )
        coordinator = DecisionCoordinator(tracker=tracker)

    orch = Orchestrator(
        agent_id=agent_id,
        model=model,
        blackboard=blackboard,
        max_tokens=max_tokens,
        client=client,
        coordinator=coordinator,
        tool_registry=tool_registry,
        red_team_enabled=red_team_enabled,
    )
    _register(
        blackboard,
        agent_id=agent_id,
        role=AgentRole.ORCHESTRATOR,
        model=model,
        parent_id=None,
    )
    return orch


__all__ = [
    "ORCHESTRATOR_DEFAULT_MAX_TOKENS",
    "RED_TEAM_DEFAULT_MAX_TOKENS",
    "SUPERVISOR_DEFAULT_MAX_TOKENS",
    "WORKER_DEFAULT_MAX_TOKENS",
    "create_orchestrator",
    "create_red_team",
    "create_supervisor",
    "create_worker",
]
