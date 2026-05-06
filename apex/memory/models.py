"""Pydantic v2 schemas for the APEX memory layer.

These models cover the three layers of the blackboard:

* live snapshots (:class:`AgentSnapshot`, :class:`TaskSnapshot`),
* execution-time records (:class:`DecisionRecord`,
  :class:`ExecutionSummary`),
* long-term knowledge (:class:`AgentStory`,
  :class:`InstitutionalMemory`).

Unlike the Phase 1 message models, snapshot types are *mutable* —
``ActiveMemory`` rewrites their fields in place to reflect current
state. The execution and institutional records are written once and
treated as append-only, but we don't enforce immutability on them
either; that's a Phase 5 concern.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Final, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import AgentRole, TaskComplexity, TaskStatus

DECISION_TYPES: Final[frozenset[str]] = frozenset(
    {
        "DELEGATE",
        "ESCALATE",
        "INTERVENE",
        "BLOCK",
        "COMPLETE",
        "CREATE_TEAM",
    }
)


def _utcnow() -> datetime:
    """Return a naive UTC ``datetime`` (matches the Phase 1 convention)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _new_id() -> str:
    """Generate a fresh UUID4 string."""
    return str(uuid4())


class _MemoryBase(BaseModel):
    """Common Pydantic config for memory-layer models."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=False,
    )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict representation."""
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        """JSON string representation."""
        return self.model_dump_json()

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        """Reconstruct a model instance from a dict."""
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, payload: str):
        """Reconstruct a model instance from a JSON string."""
        return cls.model_validate_json(payload)


class AgentSnapshot(_MemoryBase):
    """Live snapshot of one agent in the active memory.

    A snapshot is a *current* picture, not an event. ``ActiveMemory``
    keeps exactly one snapshot per agent id and overwrites fields
    in place as the agent makes progress.
    """

    agent_id: str = Field(..., min_length=1)
    role: AgentRole
    task_id: Optional[str] = Field(default=None)
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    model_used: str = Field(default="")
    parent_agent_id: Optional[str] = Field(default=None)
    child_agent_ids: list[str] = Field(default_factory=list)
    partial_results: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    last_heartbeat: datetime = Field(default_factory=_utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskSnapshot(_MemoryBase):
    """Live snapshot of one task in the active memory."""

    task_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    complexity: TaskComplexity = Field(default=TaskComplexity.MODERATE)
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    assigned_to: Optional[str] = Field(default=None)
    supervisor_id: Optional[str] = Field(default=None)
    parent_task_id: Optional[str] = Field(default=None)
    child_task_ids: list[str] = Field(default_factory=list)
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    blocked_by: list[str] = Field(default_factory=list)
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)
    result: Optional[dict[str, Any]] = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DecisionRecord(_MemoryBase):
    """A single recorded decision made by an agent.

    Decisions are append-only: ``ActiveMemory.record_decision`` adds
    them in chronological order, never mutates them.
    """

    decision_id: str = Field(default_factory=_new_id)
    timestamp: datetime = Field(default_factory=_utcnow)
    agent_id: str = Field(..., min_length=1)
    agent_role: AgentRole
    decision_type: str = Field(..., min_length=1)
    reasoning: str = Field(default="")
    context: dict[str, Any] = Field(default_factory=dict)
    outcome: Optional[str] = Field(default=None)
    task_id: str = Field(..., min_length=1)


class AgentStory(_MemoryBase):
    """Long-term, narrative record of one agent's contribution.

    Stories are extracted automatically when an agent completes its
    task. They live in :class:`InstitutionalMemory` and are queried by
    future agents to learn from past runs.
    """

    story_id: str = Field(default_factory=_new_id)
    agent_role: AgentRole
    task_type: str = Field(default="")
    task_description_summary: str = Field(..., min_length=1, max_length=200)
    what_worked: str = Field(default="")
    what_failed: Optional[str] = Field(default=None)
    approach_used: str = Field(default="")
    model_used: str = Field(default="")
    complexity: TaskComplexity = Field(default=TaskComplexity.MODERATE)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)


class ExecutionSummary(_MemoryBase):
    """Per-execution archive saved at the end of a root task."""

    execution_id: str = Field(default_factory=_new_id)
    root_task_description: str = Field(..., min_length=1)
    started_at: datetime = Field(default_factory=_utcnow)
    completed_at: Optional[datetime] = Field(default=None)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    total_agents_created: int = Field(default=0, ge=0)
    max_depth_reached: int = Field(default=0, ge=0)
    tasks_completed: int = Field(default=0, ge=0)
    tasks_failed: int = Field(default=0, ge=0)
    key_decisions: list[DecisionRecord] = Field(default_factory=list)
    lessons_learned: list[str] = Field(default_factory=list)
    final_result: dict[str, Any] = Field(default_factory=dict)
    success: bool = Field(default=False)


class InstitutionalMemory(_MemoryBase):
    """Container for the third memory layer (long-term knowledge)."""

    agent_stories: list[AgentStory] = Field(default_factory=list)
    known_patterns: list[dict[str, Any]] = Field(default_factory=list)
    known_pitfalls: list[dict[str, Any]] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=_utcnow)


__all__ = [
    "DECISION_TYPES",
    "AgentSnapshot",
    "AgentStory",
    "DecisionRecord",
    "ExecutionSummary",
    "InstitutionalMemory",
    "TaskSnapshot",
]
