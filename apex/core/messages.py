"""Pydantic v2 message schemas for the APEX communication core.

Every cross-agent communication in APEX is a structured message defined
here. Using Pydantic guarantees that:

* Required fields are enforced at construction time.
* Enum values are validated against :mod:`apex.core.enums`.
* Messages serialize to and from JSON / dict trivially, so the bus can
  be backed by any transport in later phases.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from apex.core.enums import (
    AgentRole,
    MessageType,
    TaskComplexity,
    TaskStatus,
)


def _new_id() -> str:
    """Generate a fresh UUID4 string for use as a message id."""
    return str(uuid4())


def _utcnow() -> datetime:
    """Return a naive UTC ``datetime``.

    Naive (no ``tzinfo``) so it composes with ``datetime.utcnow()`` in
    callers without raising ``TypeError`` from mixed-aware comparisons.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


class InterventionType(str, Enum):
    """Sub-type for an :class:`Intervention` message."""

    REDIRECT = "REDIRECT"
    ASSIST = "ASSIST"
    CANCEL = "CANCEL"
    ESCALATE = "ESCALATE"


class BaseMessage(BaseModel):
    """Common envelope for every APEX message.

    Concrete message classes inherit from this and add the payload fields
    relevant to their semantics. Messages are immutable once constructed:
    attempting to set an attribute raises ``ValidationError``. To produce
    a variant, use :meth:`pydantic.BaseModel.model_copy` (with ``update=``
    if you need to change fields), which returns a fresh instance.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        use_enum_values=False,
    )

    id: str = Field(default_factory=_new_id, description="Unique UUID4 message id.")
    timestamp: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp at message creation (naive).",
    )
    sender_id: str = Field(..., min_length=1, description="ID of the sending agent.")
    sender_role: AgentRole = Field(..., description="Role of the sender.")
    receiver_id: Optional[str] = Field(
        default=None,
        description="ID of the target agent. None for broadcasts.",
    )
    message_type: MessageType = Field(..., description="Discriminator for the payload.")
    conversation_id: str = Field(
        ...,
        min_length=1,
        description="Groups related messages (typically a task id or root task id).",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form key/value extensions that don't deserve a field.",
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict representation of this message."""
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        """Return a JSON string representation of this message."""
        return self.model_dump_json()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseMessage":
        """Reconstruct a message from a dict produced by :meth:`to_dict`.

        When called on :class:`BaseMessage` itself the lookup is
        *polymorphic*: the ``message_type`` discriminator selects the
        right subclass via :data:`MESSAGE_TYPE_REGISTRY`. When called on
        a concrete subclass (e.g. ``TaskAssignment.from_dict``), the
        original class is honored and validation will fail if the dict
        does not match it.
        """
        if cls is BaseMessage:
            target = _resolve_message_class(data.get("message_type"))
            return target.model_validate(data)
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, payload: str) -> "BaseMessage":
        """Reconstruct a message from JSON produced by :meth:`to_json`.

        Polymorphic dispatch follows the same rule as :meth:`from_dict`.
        """
        if cls is BaseMessage:
            return cls.from_dict(json.loads(payload))
        return cls.model_validate_json(payload)


class TaskAssignment(BaseMessage):
    """A supervisor or orchestrator hands a unit of work to another agent."""

    message_type: MessageType = Field(default=MessageType.TASK_ASSIGNMENT, frozen=True)

    task_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1, description="What needs to be done.")
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured background information for the worker.",
    )
    expected_output: str = Field(
        ...,
        min_length=1,
        description="What 'done' looks like for this task.",
    )
    complexity: TaskComplexity = Field(default=TaskComplexity.MODERATE)
    deadline_hint: Optional[datetime] = Field(
        default=None,
        description="Soft deadline; the bus does not enforce it.",
    )
    parent_task_id: Optional[str] = Field(
        default=None,
        description="The task this one was spawned from, if any.",
    )
    requires_supervisor: bool = Field(
        default=True,
        description="Whether this task should be paired with a supervisor.",
    )

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        if v != MessageType.TASK_ASSIGNMENT:
            raise ValueError("TaskAssignment.message_type must be TASK_ASSIGNMENT")
        return v


class StatusUpdate(BaseMessage):
    """A worker reports current progress on a task."""

    message_type: MessageType = Field(default=MessageType.STATUS_UPDATE, frozen=True)

    task_id: str = Field(..., min_length=1)
    status: TaskStatus
    progress_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Completion estimate from 0 to 100.",
    )
    notes: str = Field(default="", description="Free-form notes for the supervisor.")
    blockers: list[str] = Field(
        default_factory=list,
        description="Human-readable blockers, if any.",
    )

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        if v != MessageType.STATUS_UPDATE:
            raise ValueError("StatusUpdate.message_type must be STATUS_UPDATE")
        return v


class DependencyBlock(BaseMessage):
    """A task cannot make progress until other tasks deliver something."""

    message_type: MessageType = Field(default=MessageType.DEPENDENCY_BLOCK, frozen=True)

    task_id: str = Field(..., min_length=1)
    waiting_for: list[str] = Field(
        ...,
        min_length=1,
        description="Task ids whose results are required.",
    )
    reason: str = Field(..., min_length=1)
    can_proceed_partial: bool = Field(
        default=False,
        description="If True, the task can produce partial results meanwhile.",
    )

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        if v != MessageType.DEPENDENCY_BLOCK:
            raise ValueError("DependencyBlock.message_type must be DEPENDENCY_BLOCK")
        return v


class Intervention(BaseMessage):
    """A supervisor intervenes on an in-flight task.

    ``intervention_type`` accepts the canonical strings ``REDIRECT``,
    ``ASSIST``, ``CANCEL``, ``ESCALATE`` (validated by the
    :class:`InterventionType` enum). ``urgency`` is a free-form string
    label (e.g. ``"LOW"``, ``"NORMAL"``, ``"HIGH"``, ``"CRITICAL"``);
    semantics are advisory and not enforced by the bus.
    """

    message_type: MessageType = Field(default=MessageType.INTERVENTION, frozen=True)

    task_id: str = Field(..., min_length=1)
    intervention_type: InterventionType
    new_instructions: str = Field(default="")
    urgency: str = Field(default="NORMAL", min_length=1)

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        if v != MessageType.INTERVENTION:
            raise ValueError("Intervention.message_type must be INTERVENTION")
        return v


class TaskResult(BaseMessage):
    """The outcome of a task — partial or final."""

    message_type: MessageType = Field(default=MessageType.RESULT_FINAL)

    task_id: str = Field(..., min_length=1)
    status: TaskStatus
    output: Any = Field(
        default=None,
        description="Whatever the task produced (str, dict, list, ...).",
    )
    quality_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Self-reported confidence/quality, 0..1.",
    )
    lessons_learned: str = Field(default="")
    sub_results: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Aggregated outputs from delegated subtasks.",
    )

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        allowed = {
            MessageType.RESULT_FINAL,
            MessageType.RESULT_PARTIAL,
            MessageType.TASK_COMPLETE,
        }
        if v not in allowed:
            raise ValueError(
                "TaskResult.message_type must be one of "
                "{RESULT_FINAL, RESULT_PARTIAL, TASK_COMPLETE}"
            )
        return v


class DelegationRequest(BaseMessage):
    """An agent asks the orchestrator to spawn subtasks on its behalf."""

    message_type: MessageType = Field(default=MessageType.DELEGATION_REQUEST, frozen=True)

    parent_task_id: str = Field(..., min_length=1)
    subtasks: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Each entry describes one subtask to spawn.",
    )
    needs_supervisor: bool = Field(default=True)
    parallelizable: bool = Field(default=True)

    @field_validator("message_type")
    @classmethod
    def _check_type(cls, v: MessageType) -> MessageType:
        if v != MessageType.DELEGATION_REQUEST:
            raise ValueError("DelegationRequest.message_type must be DELEGATION_REQUEST")
        return v


# ---------------------------------------------------------------------------
# Polymorphic dispatch
# ---------------------------------------------------------------------------

#: Mapping from a message-type discriminator to the concrete subclass that
#: should reconstruct it. ``TaskResult`` covers the three result kinds
#: (final, partial, complete) because they share the same payload schema.
#: Discriminators not listed here (``HEARTBEAT``, ``ESCALATE``,
#: ``REQUEST_HELP``) fall back to :class:`BaseMessage`, which carries no
#: extra payload of its own.
MESSAGE_TYPE_REGISTRY: dict[MessageType, type[BaseMessage]] = {
    MessageType.TASK_ASSIGNMENT: TaskAssignment,
    MessageType.STATUS_UPDATE: StatusUpdate,
    MessageType.DEPENDENCY_BLOCK: DependencyBlock,
    MessageType.INTERVENTION: Intervention,
    MessageType.RESULT_FINAL: TaskResult,
    MessageType.RESULT_PARTIAL: TaskResult,
    MessageType.TASK_COMPLETE: TaskResult,
    MessageType.DELEGATION_REQUEST: DelegationRequest,
}


def _resolve_message_class(message_type: Any) -> type[BaseMessage]:
    """Return the concrete subclass that should decode ``message_type``.

    Falls back to :class:`BaseMessage` for unknown or missing
    discriminators so that ``HEARTBEAT`` and other envelope-only
    messages decode correctly.
    """
    if message_type is None:
        return BaseMessage
    if isinstance(message_type, MessageType):
        return MESSAGE_TYPE_REGISTRY.get(message_type, BaseMessage)
    if isinstance(message_type, str):
        try:
            mt = MessageType(message_type)
        except ValueError:
            return BaseMessage
        return MESSAGE_TYPE_REGISTRY.get(mt, BaseMessage)
    return BaseMessage


__all__ = [
    "MESSAGE_TYPE_REGISTRY",
    "BaseMessage",
    "DelegationRequest",
    "DependencyBlock",
    "Intervention",
    "InterventionType",
    "StatusUpdate",
    "TaskAssignment",
    "TaskResult",
]
