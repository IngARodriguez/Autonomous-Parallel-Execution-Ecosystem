"""Common behaviour shared by every APEX agent role.

The base class wraps four things that all three roles need:

1. A lazily-constructed backend client (mockable for tests). The
   actual backend is chosen by :func:`apex.utils.client.build_apex_client`
   from ``APEX_BACKEND`` (``openai`` or ``anthropic``).
2. ``_call_api`` — a retry-aware call to ``messages.create`` that keeps
   the conversation history coherent.
3. ``_think`` — a thin wrapper for "agent reasons about a situation".
4. Blackboard plumbing — checkin / complete / fail / record_decision.

It does not define ``execute`` / ``oversee`` / ``run`` — those belong
to the concrete role classes.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from apex.agents.exceptions import AgentAPIError, AgentError
from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.memory import Blackboard
from apex.memory.models import AgentSnapshot, DecisionRecord
from apex.utils.logger import ApexLogger


class WorkerCancelled(AgentError):
    """Raised inside a worker's thread when its cancellation token fires.

    The supervisor sets the token from the event-loop side; the worker
    sees it on the next ``_call_api`` boundary and exits cleanly.
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"agent {agent_id!r} cancelled mid-flight")

# Total attempts (initial + retries) for one ``_call_api`` invocation.
# This is the API-level retry, NOT the task-level anti-loop cap which
# lives in :data:`apex.memory.ActiveMemory.MAX_ATTEMPTS`.
_API_CALL_ATTEMPTS: int = 3
_API_BACKOFF_SECONDS: float = 0.05


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _coerce_token_count(value: Any) -> int:
    """Return ``value`` as a non-negative ``int``, or ``0`` if dubious.

    ``MagicMock`` attributes implement ``__int__`` and return ``1`` —
    that produces phantom token counts in tests. Restrict to actual
    ``int``/``float`` instances (and reject ``bool``, which is a subclass
    of ``int`` but never represents a token count).
    """
    if isinstance(value, bool):
        return 0
    if not isinstance(value, (int, float)):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _apply_max_tokens_ceiling(value: int) -> int:
    """Cap ``value`` at ``APEX_MAX_TOKENS`` if that env var is set.

    The factory functions assign per-role budgets (worker 4000,
    supervisor 1000, orchestrator 8000) tuned for capable backends.
    Smaller proxies / free OpenRouter accounts cap each request at
    a lower number; ``APEX_MAX_TOKENS`` lets an operator clamp every
    agent at construction time without changing those defaults.

    Behaviour:
    * env var unset / empty / non-numeric / <= 0 → no cap, return ``value``.
    * env var set to N → ``min(value, N)``.
    """
    raw = os.environ.get("APEX_MAX_TOKENS")
    if not raw:
        return value
    try:
        ceiling = int(raw)
    except ValueError:
        return value
    if ceiling <= 0:
        return value
    return min(value, ceiling)


class BaseAgent:
    """Shared scaffolding for :class:`Worker`, :class:`Supervisor`,
    :class:`Orchestrator`."""

    role: AgentRole = AgentRole.WORKER  # overridden by subclasses

    def __init__(
        self,
        *,
        agent_id: Optional[str] = None,
        role: Optional[AgentRole] = None,
        model: str,
        blackboard: Blackboard,
        max_tokens: int = 1000,
        parent_agent_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        client: Any = None,
    ) -> None:
        self.agent_id: str = agent_id or str(uuid4())
        if role is not None:
            self.role = role
        self.model: str = model
        self.blackboard: Blackboard = blackboard
        self.max_tokens: int = _apply_max_tokens_ceiling(max_tokens)
        self.parent_agent_id: Optional[str] = parent_agent_id
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.created_at: datetime = _utcnow()
        self.conversation_history: list[dict[str, str]] = []
        self._client = client  # may be None until first _get_client call
        self._cancel_event: Optional[threading.Event] = None
        self._logger = ApexLogger.get(
            agent_id=self.agent_id,
            role=self.role,
        )

    # ------------------------------------------------------------------
    # Cancellation token (Phase 5 — see WorkerCancelled)
    # ------------------------------------------------------------------
    def attach_cancel_event(self, event: threading.Event) -> None:
        """Wire a cancellation token. Set from the event-loop side to
        abort an in-flight worker thread at the next API boundary."""
        self._cancel_event = event

    def detach_cancel_event(self) -> None:
        """Clear the cancellation token."""
        self._cancel_event = None

    def _check_cancel(self) -> None:
        """Raise :class:`WorkerCancelled` if the token has been set."""
        evt = self._cancel_event
        if evt is not None and evt.is_set():
            raise WorkerCancelled(self.agent_id)

    # ------------------------------------------------------------------
    # OpenAI-compatible client
    # ------------------------------------------------------------------
    def _get_client(self) -> Any:
        """Return the model client, constructing it lazily if needed.

        Tests pass a mock through ``__init__`` and never reach this
        branch. Production delegates to
        :func:`apex.utils.client.build_apex_client`, which dispatches
        to the OpenAI Chat adapter or the Anthropic stream adapter
        based on ``APEX_BACKEND``.
        """
        if self._client is not None:
            return self._client
        # Imported lazily so test paths that pass a mock don't pull in
        # either backend SDK at module import time.
        from apex.utils.client import build_apex_client

        self._client = build_apex_client()
        return self._client

    # ------------------------------------------------------------------
    # Core API call
    # ------------------------------------------------------------------
    def _call_api(
        self,
        system_prompt: str,
        user_message: str,
        include_history: bool = False,
    ) -> str:
        """Call ``messages.create`` with retries and history bookkeeping.

        Parameters
        ----------
        system_prompt:
            The ``system`` field for this turn.
        user_message:
            The new user content. It is appended to the messages list
            and, on success, to the conversation history.
        include_history:
            When ``True``, the prior :attr:`conversation_history` is
            sent before ``user_message``. When ``False`` only the new
            message is sent.

        Returns
        -------
        str
            The text of the assistant's first content block.

        Raises
        ------
        AgentAPIError
            If every retry attempt failed.
        """
        messages_to_send: list[dict[str, str]] = []
        if include_history:
            messages_to_send.extend(self.conversation_history)
        messages_to_send.append({"role": "user", "content": user_message})

        # Cancellation check BEFORE the API call — if the supervisor
        # already cancelled us, never spend the token round-trip.
        self._check_cancel()

        last_error: Optional[BaseException] = None
        for attempt in range(_API_CALL_ATTEMPTS):
            try:
                client = self._get_client()
                response = client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt,
                    messages=messages_to_send,
                )
                text = self._extract_text(response)
                self._record_token_usage(response)
                self.conversation_history.append(
                    {"role": "user", "content": user_message}
                )
                self.conversation_history.append(
                    {"role": "assistant", "content": text}
                )
                # Cancellation check AFTER each successful response —
                # don't continue the worker's flow if we've been told
                # to stop while the API was responding.
                self._check_cancel()
                return text
            except WorkerCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 — retryable boundary
                last_error = exc
                self._logger.warning(
                    f"API call failed on attempt {attempt + 1}/"
                    f"{_API_CALL_ATTEMPTS}: {exc!r}"
                )
                if attempt + 1 < _API_CALL_ATTEMPTS:
                    time.sleep(_API_BACKOFF_SECONDS * (2 ** attempt))
                    self._check_cancel()

        raise AgentAPIError(
            agent_id=self.agent_id,
            attempts=_API_CALL_ATTEMPTS,
            last_error=last_error,
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Pull the text out of a ``messages.create`` response, mock-friendly."""
        try:
            block = response.content[0]
        except (AttributeError, IndexError, TypeError):
            return ""
        text = getattr(block, "text", None)
        if isinstance(text, str):
            return text
        if isinstance(block, dict):
            return str(block.get("text", ""))
        return str(block)

    def _record_token_usage(self, response: Any) -> None:
        """Forward the response's reported usage to the blackboard.

        The OpenAI-shaped adapter exposes a ``_Usage`` dataclass on
        ``response.usage``. Tests with bare ``MagicMock`` clients
        either omit ``usage`` entirely or auto-create truthy MagicMock
        attributes — both cases must be a no-op so test runs don't
        accumulate phantom tokens. Anything that isn't a real ``int``
        or ``float`` is treated as zero. Zero usage is also dropped
        (skips a lock round-trip in mock-heavy paths).
        """
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        i = _coerce_token_count(getattr(usage, "input_tokens", 0))
        o = _coerce_token_count(getattr(usage, "output_tokens", 0))
        if i == 0 and o == 0:
            return
        try:
            self.blackboard.record_token_usage(
                input_tokens=i,
                output_tokens=o,
                model=self.model,
            )
        except Exception:  # noqa: BLE001 — usage is observability only
            # If the blackboard accounting blows up, we still want the
            # actual call to return cleanly. Token tallies are nice to
            # have, not load-bearing.
            return

    # ------------------------------------------------------------------
    # Reasoning helpers
    # ------------------------------------------------------------------
    def _think(self, situation: str) -> str:
        """Ask the model to reason briefly about ``situation``.

        The default system prompt asks for short, structured thinking
        — JSON when possible — so callers can feed the result through
        :meth:`_parse_json_response` if they need fields back.
        """
        system_prompt = (
            "You are an APEX agent reasoning about a situation. "
            "Be concise and concrete. When the question can be answered "
            "as JSON, reply with a single JSON object inside a ```json``` "
            "block. Otherwise reply in one short paragraph."
        )
        return self._call_api(
            system_prompt=system_prompt,
            user_message=situation,
            include_history=False,
        )

    @staticmethod
    def _parse_json_response(response: str) -> dict[str, Any]:
        """Pull a JSON object out of a model response, defensively.

        Delegates to :func:`apex.utils.json_parsing.extract_json_object`,
        which tolerates fenced blocks, prose preambles and trailing
        commas. Returns ``{"raw": response, "parse_error": True}`` when
        no JSON object can be recovered, so callers always get a dict.
        """
        from apex.utils.json_parsing import extract_json_object

        if not response:
            return {"raw": "", "parse_error": True}
        parsed = extract_json_object(response)
        if parsed is not None:
            return parsed
        return {"raw": response, "parse_error": True}

    # ------------------------------------------------------------------
    # Blackboard glue
    # ------------------------------------------------------------------
    def checkin(
        self,
        task_id: str,
        task_description: str,
        complexity: TaskComplexity,
    ) -> AgentSnapshot:
        """Register this agent in the blackboard for the given task."""
        snapshot = AgentSnapshot(
            agent_id=self.agent_id,
            role=self.role,
            task_id=task_id,
            status=TaskStatus.IN_PROGRESS,
            model_used=self.model,
            parent_agent_id=self.parent_agent_id,
            metadata={
                **self.metadata,
                "task_description": task_description[:200],
                "complexity": complexity.value,
            },
        )
        self.blackboard.agent_checkin(snapshot)
        self._logger.info(f"checked in for task {task_id}")
        return snapshot

    def complete(
        self,
        task_id: str,
        result: dict[str, Any],
        lessons: Optional[list[str]] = None,
    ) -> None:
        """Mark this agent's task as completed via the blackboard."""
        self.blackboard.agent_complete(
            self.agent_id,
            task_id,
            result,
            list(lessons or []),
        )
        self._logger.info(f"completed task {task_id}")

    def fail(
        self,
        task_id: str,
        error: str,
        lessons: Optional[list[str]] = None,
    ) -> None:
        """Mark this agent's task as failed via the blackboard."""
        self.blackboard.agent_fail(
            self.agent_id,
            task_id,
            error,
            list(lessons or []),
        )
        self._logger.error(f"failed task {task_id}: {error}")

    def delegate(
        self,
        task_id: str,
        subtasks: list[dict[str, Any]],
        lessons: Optional[list[str]] = None,
    ) -> None:
        """Mark this agent's task as delegated via the blackboard.

        Used when an agent decomposes its task into subtasks. The task
        ends up in :attr:`TaskStatus.DELEGATED`, not ``COMPLETED`` —
        the actual work is now the orchestrator's responsibility to
        dispatch.
        """
        self.blackboard.agent_delegate(
            self.agent_id,
            task_id,
            list(subtasks),
            list(lessons or []),
        )
        self._logger.info(f"delegated task {task_id} ({len(subtasks)} subtasks)")

    def record_decision(
        self,
        task_id: str,
        decision_type: str,
        reasoning: str,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        """Persist a notable decision to the blackboard."""
        record = DecisionRecord(
            agent_id=self.agent_id,
            agent_role=self.role,
            decision_type=decision_type,
            reasoning=reasoning,
            context=dict(context or {}),
            task_id=task_id,
        )
        self.blackboard.record_decision(record)
        self._logger.info(f"decision[{decision_type}] on task {task_id}")

    # ------------------------------------------------------------------
    # Engine adapter (Phase 4)
    # ------------------------------------------------------------------
    def _engine_api_caller(self):
        """Return an ``api_caller(system, user) -> str`` for the engine.

        Engine components (planner, decomposer, evaluator) expect a
        narrow ``(str, str) -> str`` callable. This helper adapts
        :meth:`_call_api` accordingly. Each engine prompt is
        self-contained so we always pass ``include_history=False`` —
        the engine drives its own context.
        """
        def caller(system: str, user: str) -> str:
            return self._call_api(system, user, include_history=False)

        return caller

    # ------------------------------------------------------------------
    # Async layer (Phase 5)
    # ------------------------------------------------------------------
    async def _call_api_async(
        self,
        system_prompt: str,
        user_message: str,
        include_history: bool = False,
    ) -> str:
        """Awaitable wrapper around :meth:`_call_api`.

        The OpenAI Python SDK is synchronous, so we hand the actual
        call off to a thread via :func:`asyncio.to_thread`. The event
        loop stays free to drive other workers while this one waits
        for its response. Retry logic, history bookkeeping and
        :class:`AgentAPIError` propagation are inherited unchanged
        from the sync method.
        """
        return await asyncio.to_thread(
            self._call_api, system_prompt, user_message, include_history,
        )

    async def _prepare_while_waiting(
        self,
        context: dict[str, Any],
        waiting_for: list[str],
    ) -> dict[str, Any]:
        """Do useful preparation work while a dependency resolves.

        Phase 5 design: an agent that's blocked on a sibling's result
        does NOT sit idle. It consults institutional memory for the
        pending task, gathers the relevant prior knowledge, and
        returns a small dict that the actual ``execute`` call later
        merges into its prompt.

        Returns a dict with at least ``prepared``, ``prior_knowledge``,
        ``waiting_for`` and ``ready_at``. Subclasses may override to
        add more (e.g. a draft outline), but the default already
        delivers measurable value.
        """
        description = ""
        if isinstance(context, dict):
            description = str(context.get("task_description") or "").strip()

        prior_knowledge: dict[str, Any] = {}
        if description:
            try:
                # Blackboard reads are cheap and synchronous; we wrap
                # them in to_thread to keep the event loop unblocked
                # if the institutional store ever grows or moves to
                # network-backed storage.
                prior_knowledge = await asyncio.to_thread(
                    self.blackboard.what_do_i_know_about,
                    description,
                    self.role,
                )
            except Exception:  # noqa: BLE001 — preparation must not block
                prior_knowledge = {}

        return {
            "prepared": True,
            "prior_knowledge": prior_knowledge,
            "waiting_for": list(waiting_for or []),
            "context_seed": (
                {k: v for k, v in (context or {}).items() if k != "task_description"}
                if isinstance(context, dict) else {}
            ),
            "ready_at": _utcnow().isoformat(),
        }


__all__ = ["BaseAgent", "WorkerCancelled"]
