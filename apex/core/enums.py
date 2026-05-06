"""Enumerations shared across the APEX communication core.

These enums are the vocabulary every APEX agent speaks. They are deliberately
minimal: only what's needed for Phase 1 message routing. Extending the
ecosystem in later phases should *add* enum members, not redefine them.
"""

from __future__ import annotations

from enum import Enum


class MessageType(str, Enum):
    """Types of messages that can flow through the APEX bus.

    Inherits from ``str`` so messages serialize cleanly to JSON without
    custom encoders.
    """

    TASK_ASSIGNMENT = "TASK_ASSIGNMENT"
    STATUS_UPDATE = "STATUS_UPDATE"
    DEPENDENCY_BLOCK = "DEPENDENCY_BLOCK"
    INTERVENTION = "INTERVENTION"
    TASK_COMPLETE = "TASK_COMPLETE"
    ESCALATE = "ESCALATE"
    HEARTBEAT = "HEARTBEAT"
    RESULT_PARTIAL = "RESULT_PARTIAL"
    RESULT_FINAL = "RESULT_FINAL"
    REQUEST_HELP = "REQUEST_HELP"
    DELEGATION_REQUEST = "DELEGATION_REQUEST"


class AgentRole(str, Enum):
    """The role an agent plays in the APEX hierarchy.

    Phase 10.2 adds :attr:`RED_TEAM` — an adversarial reviewer that
    runs **after** the supervisor approves a worker output. Where the
    supervisor asks "are essentials met?", the red team asks "what
    breaks?": vulnerabilities, unverified claims, security holes,
    silent regressions. A red-team rejection routes back through the
    same NEEDS_REVISION path the supervisor uses, subject to the
    same ``MAX_ATTEMPTS`` fuse, so a confused agent cannot loop the
    work forever.
    """

    ORCHESTRATOR = "ORCHESTRATOR"
    SUPERVISOR = "SUPERVISOR"
    WORKER = "WORKER"
    RED_TEAM = "RED_TEAM"


class TaskStatus(str, Enum):
    """Lifecycle states for a unit of work in APEX."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    BLOCKED = "BLOCKED"
    DELEGATED = "DELEGATED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    WAITING_DEPENDENCY = "WAITING_DEPENDENCY"


class TaskComplexity(str, Enum):
    """Coarse complexity buckets used for model selection and routing."""

    TRIVIAL = "TRIVIAL"
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX = "COMPLEX"
    CRITICAL = "CRITICAL"


class ModelTier(str, Enum):
    """Performance tiers that map onto concrete model IDs.

    The mapping itself lives in :mod:`apex.utils.model_selector` so
    model IDs can evolve without touching every call site. Three tiers
    cover the cost/capability curve of the proxy's chat-completion
    allowlist:

    * ``FAST`` — trivial tasks, classification, formatting.
    * ``BALANCED`` — moderate analysis, code-like work.
    * ``POWERFUL`` — complex reasoning, architecture.
    """

    FAST = "FAST"
    BALANCED = "BALANCED"
    POWERFUL = "POWERFUL"
