"""In-memory message bus and conversation context for APEX.

Phase 1 building blocks: a synchronous, in-process publish/subscribe
with per-agent inboxes and a global history. The blackboard
(:mod:`apex.memory`) ended up absorbing the inter-agent coordination
in Phase 2+, so :class:`MessageBus` and :class:`ConversationContext`
are not used by the live agents in Phases 3-8 — they are kept here
as the canonical Phase 1 contract, with their full test coverage
in :mod:`tests.test_phase1_complete`.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from threading import RLock
from typing import Any, Callable, Iterable, Optional

from apex.core.enums import AgentRole, MessageType
from apex.core.messages import BaseMessage

MessageCallback = Callable[[BaseMessage], None]

# Stdlib logger so a callback failure has somewhere to land without
# pulling apex.utils.logger into apex.core (which would be a layer
# violation).
_callback_log = logging.getLogger("apex.core.protocols")


class ConversationContext:
    """Groups messages that belong to the same conversation/task tree.

    A conversation is identified by ``conversation_id`` on each message
    (typically the root task id). The context exposes the ordered
    history and convenience filters.
    """

    def __init__(self, conversation_id: str) -> None:
        if not conversation_id:
            raise ValueError("conversation_id must be a non-empty string")
        self.conversation_id: str = conversation_id
        self._messages: list[BaseMessage] = []
        self._lock = RLock()

    def add_message(self, message: BaseMessage) -> None:
        """Append a message to this conversation's history.

        Raises ``ValueError`` if the message's ``conversation_id`` does
        not match this context's id.
        """
        if message.conversation_id != self.conversation_id:
            raise ValueError(
                f"Message conversation_id {message.conversation_id!r} does not match "
                f"context {self.conversation_id!r}"
            )
        with self._lock:
            self._messages.append(message)

    # Backwards-compatible alias.
    append = add_message

    @property
    def messages(self) -> list[BaseMessage]:
        """Return a snapshot copy of the conversation's messages."""
        with self._lock:
            return list(self._messages)

    def get_by_type(self, message_type: MessageType) -> list[BaseMessage]:
        """Return messages whose ``message_type`` matches ``message_type``."""
        with self._lock:
            return [m for m in self._messages if m.message_type == message_type]

    def get_by_sender(self, sender_id: str) -> list[BaseMessage]:
        """Return messages whose ``sender_id`` matches ``sender_id``."""
        with self._lock:
            return [m for m in self._messages if m.sender_id == sender_id]

    def summary(self) -> dict[str, Any]:
        """Return a small dict summary suitable for logs and dashboards.

        Includes the conversation id, total message count, the
        per-message-type breakdown, the unique senders, and the first
        and last timestamps observed (or ``None`` if empty).
        """
        with self._lock:
            messages = list(self._messages)

        type_counts = Counter(
            (
                m.message_type.value
                if hasattr(m.message_type, "value")
                else str(m.message_type)
            )
            for m in messages
        )
        senders = sorted({m.sender_id for m in messages})
        first_ts = messages[0].timestamp.isoformat() if messages else None
        last_ts = messages[-1].timestamp.isoformat() if messages else None

        return {
            "conversation_id": self.conversation_id,
            "total_messages": len(messages),
            "message_types": dict(type_counts),
            "senders": senders,
            "first_message_at": first_ts,
            "last_message_at": last_ts,
        }

    def __len__(self) -> int:
        with self._lock:
            return len(self._messages)

    def __iter__(self):
        return iter(self.messages)


class MessageBus:
    """Central, in-memory communication hub for APEX agents.

    The bus is the single source of truth for who-sent-what to whom.
    Each agent has an *inbox* (a queue of messages waiting to be read)
    and may register a *callback* to be notified synchronously the
    moment a message arrives.

    Phase 1 is single-process, single-threaded by default but uses an
    ``RLock`` so that early experiments with threads don't corrupt the
    state.
    """

    def __init__(self) -> None:
        self._inboxes: dict[str, deque[BaseMessage]] = defaultdict(deque)
        self._callbacks: dict[str, list[MessageCallback]] = defaultdict(list)
        self._roles: dict[str, AgentRole] = {}
        self._conversations: dict[str, ConversationContext] = {}
        self._history: list[BaseMessage] = []
        self._lock = RLock()

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------
    def register_agent(self, agent_id: str, role: AgentRole) -> None:
        """Register an agent so broadcasts can find it by role.

        Calling this is optional for point-to-point sends but required
        for :meth:`broadcast` to reach the agent.
        """
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        with self._lock:
            self._roles[agent_id] = role
            # Touch inbox so it exists.
            self._inboxes[agent_id]

    def subscribe(self, agent_id: str, callback: MessageCallback) -> None:
        """Subscribe ``callback`` to messages addressed to ``agent_id``.

        Multiple callbacks may be registered; they are invoked in
        registration order. Exceptions raised by a callback are caught,
        logged via the stdlib ``logging`` module, and do not interrupt
        delivery to the remaining callbacks or the inbox.
        """
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        with self._lock:
            self._callbacks[agent_id].append(callback)

    def unsubscribe(self, agent_id: str, callback: MessageCallback) -> None:
        """Remove a previously-registered callback for ``agent_id``."""
        with self._lock:
            if agent_id in self._callbacks:
                try:
                    self._callbacks[agent_id].remove(callback)
                except ValueError:
                    pass

    # ------------------------------------------------------------------
    # Sending and receiving
    # ------------------------------------------------------------------
    def send(self, message: BaseMessage) -> None:
        """Publish a message.

        If ``receiver_id`` is set the message lands in that agent's
        inbox. Either way the message is recorded in history and in
        its conversation context, and any registered callbacks fire.
        """
        with self._lock:
            self._history.append(message)
            ctx = self._conversations.setdefault(
                message.conversation_id,
                ConversationContext(message.conversation_id),
            )
            ctx.append(message)

            receiver = message.receiver_id
            if receiver is not None:
                self._inboxes[receiver].append(message)
                callbacks = list(self._callbacks.get(receiver, ()))
            else:
                callbacks = []

        for cb in callbacks:
            try:
                cb(message)
            except Exception:
                _callback_log.exception(
                    "Callback for agent %r raised while delivering message %s (%s)",
                    message.receiver_id,
                    message.id,
                    message.message_type,
                )

    def get_messages(self, agent_id: str, *, drain: bool = True) -> list[BaseMessage]:
        """Return queued messages for ``agent_id``.

        By default the inbox is drained (FIFO). Pass ``drain=False`` to
        peek without consuming.
        """
        with self._lock:
            inbox = self._inboxes.get(agent_id)
            if not inbox:
                return []
            if drain:
                msgs = list(inbox)
                inbox.clear()
                return msgs
            return list(inbox)

    def broadcast(
        self,
        message: BaseMessage,
        roles: Optional[Iterable[AgentRole]] = None,
    ) -> list[str]:
        """Deliver ``message`` to every registered agent matching ``roles``.

        ``roles=None`` means every registered agent. Returns the list of
        agent ids that received the broadcast. The original ``message``
        is left unchanged; the bus stores per-recipient copies so each
        carries the correct ``receiver_id``.
        """
        target_roles: Optional[set[AgentRole]] = (
            set(roles) if roles is not None else None
        )

        with self._lock:
            agent_ids = [
                aid
                for aid, role in self._roles.items()
                if (target_roles is None or role in target_roles)
                and aid != message.sender_id
            ]

        delivered: list[str] = []
        for aid in agent_ids:
            copy = message.model_copy(update={"receiver_id": aid})
            self.send(copy)
            delivered.append(aid)
        return delivered

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    def get_conversation_history(self, conversation_id: str) -> list[BaseMessage]:
        """Return the ordered messages of a conversation, or [] if unknown."""
        with self._lock:
            ctx = self._conversations.get(conversation_id)
            return ctx.messages if ctx is not None else []

    def get_history(self) -> list[BaseMessage]:
        """Return the full ordered history of every message ever sent."""
        with self._lock:
            return list(self._history)

    def clear(self) -> None:
        """Reset bus state. Intended for tests."""
        with self._lock:
            self._inboxes.clear()
            self._callbacks.clear()
            self._roles.clear()
            self._conversations.clear()
            self._history.clear()


__all__ = ["ConversationContext", "MessageBus"]
