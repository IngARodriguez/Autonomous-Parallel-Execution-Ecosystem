"""Public façade over the three memory layers.

The :class:`Blackboard` is what APEX agents are expected to talk to.
It hides the layout of the three layers behind a small, agent-friendly
API:

* check-in / status / completion for an individual agent,
* "what do I know about this kind of task?" for the worker that's
  about to start,
* team-status / guidance / deadlock resolution for supervisors,
* close-execution to archive the current run.

The blackboard does *not* talk to the message bus from Phase 1 — that
glue lives at the agent layer (Phase 3). It is intentionally synchronous
in Phase 2; async wiring will be added in Phase 5.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.memory._text import extract_tags
from apex.memory.active_memory import ActiveMemory
from apex.memory.execution_history import ExecutionHistory
from apex.memory.institutional_memory import InstitutionalMemoryStore
from apex.memory.models import (
    AgentSnapshot,
    AgentStory,
    DecisionRecord,
    ExecutionSummary,
    TaskSnapshot,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _classify_task_type(description: str) -> str:
    """Pick a coarse task-type label from the first salient token."""
    if not description:
        return ""
    tags = extract_tags(description)
    return tags[0] if tags else ""


class Blackboard:
    """Single entry point for memory operations performed by agents."""

    def __init__(self, storage_path: Path | str = ".apex") -> None:
        self._root = Path(storage_path)
        self._root.mkdir(parents=True, exist_ok=True)

        self.active = ActiveMemory()
        self.history = ExecutionHistory(self._root / "history")
        self.institutional = InstitutionalMemoryStore(
            self._root / "institutional_memory.json"
        )
        # Eagerly load institutional memory so subsequent queries don't
        # take the first-call I/O hit.
        self.institutional.load()

        self._execution_started_at: datetime = _utcnow()
        self._session_lessons: list[str] = []
        # Snapshot of the last execution's token usage. ``ActiveMemory``
        # is cleared in place at ``close_execution`` time, so the
        # counters disappear with it; we copy them here first so
        # callers (e.g. ``run_apex``) can include cost information in
        # the returned dict.
        self._last_token_usage: dict[str, Any] = {
            "input": 0, "output": 0, "total": 0, "by_model": {},
        }
        self._lock = RLock()

    # ------------------------------------------------------------------
    # Token usage aggregation (layer 1)
    # ------------------------------------------------------------------
    def record_token_usage(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        model: str = "",
    ) -> None:
        """Forward an API call's usage to :class:`ActiveMemory` for tallying.

        Called by :meth:`apex.agents.base_agent.BaseAgent._call_api` after
        every successful response. Useful for cost attribution and as a
        signal for "are we burning more tokens than expected?" without
        having to instrument the SDK.
        """
        self.active.record_token_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
        )

    def get_token_usage(self) -> dict[str, Any]:
        """Snapshot of cumulative token consumption for this execution."""
        return self.active.get_token_usage()

    def get_last_token_usage(self) -> dict[str, Any]:
        """Token usage captured at the most recent ``close_execution``.

        Survives the ``ActiveMemory.clear()`` that happens at
        execution close, so callers can report cost after
        ``run_apex`` returns. Returns zeroes before the first close.
        """
        with self._lock:
            return {
                "input": self._last_token_usage["input"],
                "output": self._last_token_usage["output"],
                "total": self._last_token_usage["total"],
                "by_model": {
                    m: dict(stats)
                    for m, stats in self._last_token_usage["by_model"].items()
                },
            }

    # ------------------------------------------------------------------
    # Agent operations (layer 1)
    # ------------------------------------------------------------------
    def agent_checkin(self, snapshot: AgentSnapshot) -> AgentSnapshot:
        """Register or refresh an agent's snapshot."""
        return self.active.register_agent(snapshot)

    def agent_update_status(
        self,
        agent_id: str,
        status: TaskStatus,
        progress_pct: float,
        notes: str = "",
    ) -> None:
        """Mark fresh progress on an agent and (when allowed) its task.

        The task is updated in place only when the agent is its
        ``assigned_to`` *and* the task has no supervisor on record. If
        a supervisor is assigned, progress on the task itself flows
        through the bus and the supervisor decides when to apply it —
        this method only refreshes the agent snapshot.
        """
        snap = self.active.get_agent(agent_id)
        if snap is None:
            raise KeyError(f"Unknown agent: {agent_id!r}")

        merged_metadata = {**snap.metadata, "last_notes": notes}
        self.active.update_agent(
            agent_id,
            status=status,
            last_heartbeat=_utcnow(),
            metadata=merged_metadata,
        )

        if snap.task_id is not None:
            task = self.active.get_task(snap.task_id)
            if task is not None and task.supervisor_id is None:
                self.active.update_task(
                    snap.task_id,
                    caller_id=agent_id,
                    progress_pct=progress_pct,
                )

    def agent_complete(
        self,
        agent_id: str,
        task_id: str,
        result: dict[str, Any],
        lessons: list[str],
    ) -> AgentStory:
        """Mark agent + task as completed and harvest a long-term story.

        The :class:`AgentStory` is added to institutional memory
        immediately. Its ``what_worked`` is taken from the first lesson
        (when present); ``approach_used`` is read from the agent's
        ``metadata['approach']`` (when present) or left empty —
        following the "never invent" rule.

        Raises :class:`PermissionError` if ``agent_id`` is not the
        ``assigned_to`` of the task.
        """
        return self._finalise_agent(
            agent_id=agent_id,
            task_id=task_id,
            terminal_status=TaskStatus.COMPLETED,
            result=result,
            lessons=lessons,
            error=None,
        )

    def agent_delegate(
        self,
        agent_id: str,
        task_id: str,
        subtasks: list[dict[str, Any]],
        lessons: Optional[list[str]] = None,
    ) -> AgentStory:
        """Mark agent + task as ``DELEGATED`` and harvest a story.

        Used when a worker decomposes a task it cannot do alone. The
        task moves to :attr:`TaskStatus.DELEGATED` (not ``COMPLETED``)
        so the blackboard correctly reflects that the work has been
        forwarded, not finished. The :class:`AgentStory` records what
        the agent actually did — split the task — which is itself
        useful institutional knowledge.

        Raises :class:`PermissionError` if ``agent_id`` is not the
        ``assigned_to`` of the task.
        """
        return self._finalise_agent(
            agent_id=agent_id,
            task_id=task_id,
            terminal_status=TaskStatus.DELEGATED,
            result={"delegated": True, "subtasks": list(subtasks or [])},
            lessons=list(lessons or []),
            error=None,
        )

    def agent_fail(
        self,
        agent_id: str,
        task_id: str,
        error: str,
        lessons: list[str],
    ) -> AgentStory:
        """Mark agent + task as failed and harvest a long-term story.

        Symmetric to :meth:`agent_complete`. The story carries
        ``what_failed=error``; ``what_worked`` falls to the first
        lesson if any (a failure can still teach something). Failures
        propagate through :class:`ExecutionSummary` via ``tasks_failed``
        and ``success=False``.

        Raises :class:`PermissionError` if ``agent_id`` is not the
        ``assigned_to`` of the task.
        """
        if not isinstance(error, str) or not error:
            raise ValueError("error must be a non-empty string")
        return self._finalise_agent(
            agent_id=agent_id,
            task_id=task_id,
            terminal_status=TaskStatus.FAILED,
            result={"error": error},
            lessons=lessons,
            error=error,
        )

    def _finalise_agent(
        self,
        *,
        agent_id: str,
        task_id: str,
        terminal_status: TaskStatus,
        result: dict[str, Any],
        lessons: list[str],
        error: Optional[str],
    ) -> AgentStory:
        snap = self.active.get_agent(agent_id)
        if snap is None:
            raise KeyError(f"Unknown agent: {agent_id!r}")

        task = self.active.get_task(task_id)
        if (
            task is not None
            and task.assigned_to is not None
            and task.assigned_to != agent_id
        ):
            raise PermissionError(
                f"Agent {agent_id!r} is not the owner of task {task_id!r} "
                f"(assigned_to={task.assigned_to!r})"
            )

        # The agent always owns its own snapshot — no auth needed.
        self.active.update_agent(
            agent_id,
            status=terminal_status,
            last_heartbeat=_utcnow(),
        )

        # Blackboard has authority over task closure (caller_id=None
        # bypasses agent/supervisor auth — completion is a privileged path).
        if task is not None:
            update_kwargs: dict[str, Any] = {
                "status": terminal_status,
                "result": result,
                "completed_at": _utcnow(),
            }
            if terminal_status == TaskStatus.COMPLETED:
                update_kwargs["progress_pct"] = 100.0
            self.active.update_task(task_id, caller_id=None, **update_kwargs)
            task = self.active.get_task(task_id)  # refresh

        duration_seconds = 0.0
        description = ""
        complexity = TaskComplexity.MODERATE
        if task is not None:
            description = task.description
            complexity = task.complexity
            if task.started_at and task.completed_at:
                duration_seconds = max(
                    (task.completed_at - task.started_at).total_seconds(),
                    0.0,
                )

        approach = ""
        if isinstance(snap.metadata, dict):
            approach_value = snap.metadata.get("approach")
            if isinstance(approach_value, str):
                approach = approach_value

        summary_text = (description or "(no description)")[:200]
        # Preserve every lesson — taking ``lessons[0]`` was a bug: the
        # ordering of ``lessons_learned`` from the model is arbitrary
        # so the institutional memory was learning whatever the LLM
        # happened to mention first ("minor typo fixed" beating
        # "architecture sound"). Keeping all of them avoids that
        # pollution and lets future searches match on any phrasing.
        what_worked = (
            "\n".join(f"- {lesson}" for lesson in lessons) if lessons else ""
        )
        story = AgentStory(
            agent_role=snap.role,
            task_type=_classify_task_type(description),
            task_description_summary=summary_text,
            what_worked=what_worked,
            what_failed=error,
            approach_used=approach,
            model_used=snap.model_used,
            complexity=complexity,
            duration_seconds=duration_seconds,
            tags=extract_tags(description, extra=[snap.role.value]),
        )
        self.institutional.add_agent_story(story)

        with self._lock:
            self._session_lessons.extend(lessons)

        return story

    def record_decision(self, record: DecisionRecord) -> None:
        """Append a decision to the active memory via the façade.

        Decisions recorded here surface in the ``key_decisions`` field
        of the next :class:`ExecutionSummary`. Agents should prefer
        this over reaching into ``self.active`` directly.
        """
        self.active.record_decision(record)

    # ------------------------------------------------------------------
    # Pre-action consultation
    # ------------------------------------------------------------------
    def what_do_i_know_about(
        self,
        task_description: str,
        role: AgentRole,
    ) -> dict[str, Any]:
        """Bundle of information an agent should consult before acting.

        Returns a dict with the keys ``similar_stories``, ``guidance``
        and ``known_pitfalls``. Empty values mean "no recorded
        knowledge"; we never fabricate.
        """
        similar = self.institutional.query_similar_stories(
            task_description, role=role, limit=5
        )
        pitfalls = self.institutional.get_pitfalls()
        guidance = self.institutional.get_supervisor_guidance(
            task_description, TaskComplexity.MODERATE
        )
        return {
            "similar_stories": [s.to_dict() for s in similar],
            "guidance": guidance,
            "known_pitfalls": pitfalls,
        }

    # ------------------------------------------------------------------
    # Supervisor helpers
    # ------------------------------------------------------------------
    def supervisor_get_team_status(self, supervisor_id: str) -> dict[str, Any]:
        """Return the live state of every task and agent under one supervisor."""
        all_tasks = self.active.get_all_tasks()
        team_tasks = [t for t in all_tasks if t.supervisor_id == supervisor_id]
        team_agent_ids = {
            t.assigned_to for t in team_tasks if t.assigned_to is not None
        }
        team_agents = [
            a for a in self.active.get_all_agents()
            if a.agent_id in team_agent_ids
        ]
        return {
            "supervisor_id": supervisor_id,
            "task_count": len(team_tasks),
            "tasks": [t.to_dict() for t in team_tasks],
            "agents": [a.to_dict() for a in team_agents],
        }

    def supervisor_guide_worker(
        self,
        supervisor_id: str,
        worker_task: str,
        complexity: TaskComplexity,
    ) -> dict[str, Any]:
        """Surface institutional guidance the supervisor can pass to a worker."""
        return self.institutional.get_supervisor_guidance(worker_task, complexity)

    def supervisor_resolve_deadlock(
        self,
        supervisor_id: str,
        task_ids: list[str],
    ) -> bool:
        """Cancel the listed tasks and clear their ``blocked_by`` lists.

        Returns ``True`` if at least one task was successfully updated
        (i.e. the supervisor had authority). Failures on individual
        tasks are skipped, not raised, so a partial deadlock can still
        be partially resolved.
        """
        any_resolved = False
        for tid in task_ids:
            try:
                self.active.supervisor_approve_update(
                    supervisor_id,
                    tid,
                    status=TaskStatus.CANCELLED,
                    blocked_by=[],
                )
                self.active.record_decision(
                    DecisionRecord(
                        agent_id=supervisor_id,
                        agent_role=AgentRole.SUPERVISOR,
                        decision_type="INTERVENE",
                        reasoning="Deadlock resolution: cancel blocked task.",
                        context={"task_id": tid},
                        task_id=tid,
                    )
                )
                any_resolved = True
            except (KeyError, PermissionError):
                continue
        return any_resolved

    # ------------------------------------------------------------------
    # Execution close
    # ------------------------------------------------------------------
    def close_execution(
        self,
        root_task_description: str,
        final_result: dict[str, Any],
    ) -> ExecutionSummary:
        """Archive the active memory into history and clear it for the next run.

        Returns the freshly-written :class:`ExecutionSummary`. Side
        effects:

        * appends to :class:`ExecutionHistory` (layer 2);
        * touches :class:`InstitutionalMemoryStore` so its
          ``last_updated`` reflects the close;
        * resets the in-RAM :class:`ActiveMemory` so the blackboard is
          ready for the next root task.
        """
        with self._lock:
            session_lessons = list(self._session_lessons)
            self._session_lessons = []
            started_at = self._execution_started_at

        summary = self.history.archive_active_memory(
            self.active,
            root_task_description=root_task_description,
            final_result=final_result,
            started_at=started_at,
            lessons_learned=session_lessons,
        )

        # Touch institutional memory so its last_updated reflects this close.
        self.institutional.save()

        # Capture token usage BEFORE clearing — ``ActiveMemory.clear``
        # resets the counters in place.
        with self._lock:
            self._last_token_usage = self.active.get_token_usage()

        # Reset the active layer in place so any outstanding references
        # (agents that cached self.active) keep pointing at a live object.
        self.active.clear()
        self._execution_started_at = _utcnow()

        return summary

    # ------------------------------------------------------------------
    # Metrics & history
    # ------------------------------------------------------------------
    def get_live_metrics(self) -> dict[str, Any]:
        return self.active.get_metrics()

    def get_execution_history(self, limit: int = 10) -> list[ExecutionSummary]:
        return self.history.list_executions(limit=limit)


__all__ = ["Blackboard"]
