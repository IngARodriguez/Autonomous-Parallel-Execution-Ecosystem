"""Structured logging for APEX based on loguru.

Every agent log line carries the role and id of the speaker plus the
message type so that the trace of a multi-agent run can be read top to
bottom without confusion.

The format the user sees is::

    [TIMESTAMP] [ROLE:AGENT_ID] [MESSAGE_TYPE] description

Colors are applied per-role so a glance at the terminal shows who is
talking.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

from loguru import logger as _loguru_logger

from apex.core.enums import AgentRole, MessageType
from apex.core.messages import BaseMessage

_ROLE_COLORS: dict[AgentRole, str] = {
    AgentRole.ORCHESTRATOR: "blue",
    AgentRole.SUPERVISOR: "yellow",
    AgentRole.WORKER: "green",
}

_FORMAT = (
    "<dim>[{time:YYYY-MM-DD HH:mm:ss.SSS}]</dim> "
    "<{role_color}>[{extra[role]}:{extra[agent_id]}]</{role_color}> "
    "<bold>[{extra[msg_type]}]</bold> "
    "<level>{message}</level>"
)


def _patch(record: dict[str, Any]) -> None:
    """Inject defaults and per-role color into the log record."""
    extra = record["extra"]
    extra.setdefault("role", "SYSTEM")
    extra.setdefault("agent_id", "-")
    extra.setdefault("msg_type", "-")

    role_value = extra["role"]
    color = "white"
    try:
        role_enum = AgentRole(role_value)
        color = _ROLE_COLORS.get(role_enum, "white")
    except ValueError:
        color = "white"
    extra["role_color"] = color


_configured = False


def _configure() -> None:
    """Configure loguru once for the lifetime of the process."""
    global _configured
    if _configured:
        return
    _loguru_logger.remove()
    _loguru_logger.configure(patcher=_patch)

    def _fmt(record: dict[str, Any]) -> str:
        return _FORMAT.replace("{role_color}", record["extra"]["role_color"]) + "\n"

    _loguru_logger.add(
        sys.stderr,
        level="DEBUG",
        format=_fmt,
        colorize=True,
        backtrace=False,
        diagnose=False,
    )
    _configured = True


def get_logger(
    agent_id: str = "-",
    role: AgentRole | str = "SYSTEM",
    msg_type: MessageType | str = "-",
):
    """Return a loguru logger bound to a given agent's identity.

    The returned object is a normal loguru logger; ``.debug()``,
    ``.info()``, ``.warning()``, ``.error()`` all work as expected.
    """
    _configure()

    role_str = role.value if isinstance(role, AgentRole) else str(role)
    msg_type_str = (
        msg_type.value if isinstance(msg_type, MessageType) else str(msg_type)
    )
    return _loguru_logger.bind(
        agent_id=agent_id,
        role=role_str,
        msg_type=msg_type_str,
    )


def log_message(message: BaseMessage, description: Optional[str] = None) -> None:
    """Emit a one-line log entry that summarises ``message``.

    Severity is chosen from the message type:

    * blockers / interventions → WARNING
    * heartbeats / partial results → DEBUG
    * everything else → INFO
    """
    _configure()
    desc = description or _default_description(message)
    role_str = (
        message.sender_role.value
        if isinstance(message.sender_role, AgentRole)
        else str(message.sender_role)
    )
    msg_type_str = (
        message.message_type.value
        if isinstance(message.message_type, MessageType)
        else str(message.message_type)
    )
    bound = _loguru_logger.bind(
        agent_id=message.sender_id,
        role=role_str,
        msg_type=msg_type_str,
    )

    if message.message_type in (
        MessageType.DEPENDENCY_BLOCK,
        MessageType.INTERVENTION,
        MessageType.ESCALATE,
        MessageType.REQUEST_HELP,
    ):
        bound.warning(desc)
    elif message.message_type in (MessageType.HEARTBEAT, MessageType.RESULT_PARTIAL):
        bound.debug(desc)
    else:
        bound.info(desc)


def _default_description(message: BaseMessage) -> str:
    """Best-effort one-line summary of a message for logs."""
    parts: list[str] = []
    for attr in ("task_id", "status", "progress_pct", "intervention_type"):
        value = getattr(message, attr, None)
        if value is None:
            continue
        if hasattr(value, "value"):
            value = value.value
        parts.append(f"{attr}={value}")
    target = message.receiver_id or "ALL"
    parts.append(f"-> {target}")
    return " ".join(parts) if parts else "(no payload)"


class ApexLogger:
    """Class wrapper around the structured loguru logger.

    Use :meth:`get` to obtain a logger bound to a specific agent
    identity, or :meth:`log_message` to emit a one-line summary of a
    :class:`BaseMessage`. The class holds no state — both methods are
    classmethods that delegate to the module-level helpers.
    """

    @classmethod
    def get(
        cls,
        agent_id: str = "-",
        role: AgentRole | str = "SYSTEM",
        msg_type: MessageType | str = "-",
    ):
        """Return a loguru logger bound to ``(agent_id, role, msg_type)``."""
        return get_logger(agent_id=agent_id, role=role, msg_type=msg_type)

    @classmethod
    def log_message(
        cls,
        message: BaseMessage,
        description: Optional[str] = None,
    ) -> None:
        """Emit a one-line entry summarising ``message``."""
        log_message(message, description=description)


__all__ = ["ApexLogger", "get_logger", "log_message"]
