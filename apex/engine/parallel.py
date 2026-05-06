"""Parallel execution of independent and dependency-aware tasks.

Phase 5 introduces real concurrency. APEX agents run via asyncio: the
event loop drives many in-flight workers, the synchronous backend SDK
calls (OpenAI / Anthropic) happen in a thread pool (``asyncio.to_thread``)
so they don't block the loop, and a semaphore caps how many run
concurrently.

The :class:`ParallelExecutor` is the single coordinator agents talk
to when they need to run a batch of sub-tasks concurrently. It:

* respects ``MAX_CONCURRENT`` (default 10) via an :class:`asyncio.Semaphore`,
* preserves task order in returned results,
* emits :class:`ProgressEvent` instances through an optional callback
  so the orchestrator can show live progress on the console,
* knows how to wait for inter-task dependencies, and *while waiting*
  asks the dependent worker to do useful preparation
  (:meth:`apex.agents.BaseAgent._prepare_while_waiting`).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import TaskStatus
from apex.core.messages import TaskAssignment, TaskResult
from apex.memory import Blackboard

#: Default cap on concurrent worker/supervisor pairs. Configurable per
#: :class:`ParallelExecutor` instance.
MAX_CONCURRENT_DEFAULT: int = 10

#: How often :meth:`ParallelExecutor._wait_for_dependencies` polls the
#: blackboard while waiting for upstream tasks to complete.
DEPENDENCY_POLL_SECONDS: float = 2.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ProgressEventType(str, Enum):
    """Types of progress events the executor emits."""

    AGENT_STARTED = "AGENT_STARTED"
    AGENT_COMPLETED = "AGENT_COMPLETED"
    AGENT_FAILED = "AGENT_FAILED"
    DEPENDENCY_WAITING = "DEPENDENCY_WAITING"
    DEPENDENCY_RESOLVED = "DEPENDENCY_RESOLVED"
    SUPERVISOR_INTERVENED = "SUPERVISOR_INTERVENED"
    CONTRADICTION_DETECTED = "CONTRADICTION_DETECTED"
    CONTRADICTION_RESOLVED = "CONTRADICTION_RESOLVED"
    PARALLEL_BATCH_COMPLETE = "PARALLEL_BATCH_COMPLETE"


class SiblingFailureDecision(str, Enum):
    """What the supervisor decides when one sibling task fails."""

    CONTINUE = "CONTINUE"
    CANCEL_ALL = "CANCEL_ALL"
    REDISTRIBUTE = "REDISTRIBUTE"


class ProgressEvent(BaseModel):
    """One discrete event in a parallel run."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=_utcnow)
    event_type: ProgressEventType
    agent_id: str = Field(default="")
    task_id: str = Field(default="")
    message: str = Field(default="")
    data: dict[str, Any] = Field(default_factory=dict)


ProgressCallback = Callable[[ProgressEvent], None]
WorkerFactory = Callable[[TaskAssignment], Any]
SupervisorFactory = Callable[[TaskAssignment], Any]


class ParallelExecutor:
    """Run a batch of :class:`TaskAssignment` instances concurrently.

    Two flavours:

    * :meth:`run_parallel` — every task is independent.
    * :meth:`run_with_dependencies` — explicit DAG of ``task_id ->
      [task_id]``. Tasks with no upstreams start immediately; dependent
      tasks await their upstream's completion *while running
      :meth:`_prepare_while_waiting` on their own worker* so the agent
      isn't idle.

    The executor never imposes a wall-clock timeout. Per the project
    decision, "tasks take the time they need". Bounded concurrency
    (``max_concurrent``) and the per-task ``MAX_ATTEMPTS`` cap from
    :mod:`apex.memory.active_memory` are the safety rails.
    """

    def __init__(self, max_concurrent: int = MAX_CONCURRENT_DEFAULT) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.max_concurrent: int = max_concurrent
        # Semaphore is built lazily inside the running loop the first
        # time we need it — semaphores bind to a loop on creation.
        self._semaphore: Optional[asyncio.Semaphore] = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore

    # ------------------------------------------------------------------
    # Independent batch
    # ------------------------------------------------------------------
    async def run_parallel(
        self,
        tasks: list[TaskAssignment],
        worker_factory: WorkerFactory,
        supervisor_factory: SupervisorFactory,
        blackboard: Blackboard,
        on_progress: Optional[ProgressCallback] = None,
        sibling_failure_resolver: Optional[
            Callable[[TaskResult, list[TaskAssignment]], Awaitable[SiblingFailureDecision]]
        ] = None,
    ) -> list[TaskResult]:
        """Run ``tasks`` concurrently and return results in input order.

        ``sibling_failure_resolver`` lets the orchestrator inject a
        supervisor decision when one sibling fails — if it returns
        :attr:`SiblingFailureDecision.CANCEL_ALL` the still-pending
        tasks are cancelled and reported as ``FAILED``.
        """
        if not tasks:
            return []

        sem = self._get_semaphore()
        cancellation_event = asyncio.Event()

        async def run_one(index: int, assignment: TaskAssignment) -> tuple[int, TaskResult]:
            if cancellation_event.is_set():
                return index, _cancelled_result(assignment, "batch cancelled")
            async with sem:
                if cancellation_event.is_set():
                    return index, _cancelled_result(assignment, "batch cancelled")
                worker = worker_factory(assignment)
                supervisor = supervisor_factory(assignment)
                # The supervisor uses ``worker_factory()`` (no args) for
                # retries; the executor's ``WorkerFactory`` is per-task,
                # so bind ``assignment`` here.
                retry_factory = lambda a=assignment: worker_factory(a)
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.AGENT_STARTED,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message=f"agent starting: {assignment.description[:60]}",
                    ),
                )
                try:
                    result = await _run_supervisor(
                        supervisor, assignment, worker,
                        worker_factory=retry_factory,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 — defensive boundary
                    result = _failed_result(assignment, f"unexpected: {exc}")

                if result.status == TaskStatus.FAILED:
                    _emit(
                        on_progress,
                        ProgressEvent(
                            event_type=ProgressEventType.AGENT_FAILED,
                            agent_id=getattr(worker, "agent_id", ""),
                            task_id=assignment.task_id,
                            message=f"failed: {_short_reason(result)}",
                        ),
                    )
                    if sibling_failure_resolver is not None:
                        try:
                            decision = await sibling_failure_resolver(
                                result, list(tasks)
                            )
                        except Exception:  # noqa: BLE001
                            decision = SiblingFailureDecision.CONTINUE
                        if decision == SiblingFailureDecision.CANCEL_ALL:
                            cancellation_event.set()
                else:
                    _emit(
                        on_progress,
                        ProgressEvent(
                            event_type=ProgressEventType.AGENT_COMPLETED,
                            agent_id=getattr(worker, "agent_id", ""),
                            task_id=assignment.task_id,
                            message=(
                                f"completed: {assignment.description[:60]}"
                            ),
                        ),
                    )
                return index, result

        coros = [run_one(i, t) for i, t in enumerate(tasks)]
        outcomes = await asyncio.gather(*coros)
        outcomes.sort(key=lambda pair: pair[0])
        results = [r for _, r in outcomes]

        _emit(
            on_progress,
            ProgressEvent(
                event_type=ProgressEventType.PARALLEL_BATCH_COMPLETE,
                message=f"{len(results)} tasks finished",
                data={
                    "total": len(results),
                    "failed": sum(
                        1 for r in results if r.status == TaskStatus.FAILED
                    ),
                },
            ),
        )
        return results

    # ------------------------------------------------------------------
    # Dependency-aware batch
    # ------------------------------------------------------------------
    async def run_with_dependencies(
        self,
        tasks: list[TaskAssignment],
        dependencies: dict[str, list[str]],
        worker_factory: WorkerFactory,
        supervisor_factory: SupervisorFactory,
        blackboard: Blackboard,
        on_progress: Optional[ProgressCallback] = None,
    ) -> list[TaskResult]:
        """Run ``tasks`` honouring an explicit dependency graph.

        Tasks with no upstream dependencies start immediately. Tasks
        with upstreams ``await`` their upstream's completion event.
        While they wait, their worker calls
        :meth:`apex.agents.BaseAgent._prepare_while_waiting` so the
        agent isn't idle.

        The dependency graph is validated up-front: if any cycle is
        present, :class:`ValueError` is raised before any worker is
        constructed. Without this guard, a cyclic graph would silently
        deadlock — every worker would await an event that never fires.
        """
        if not tasks:
            return []

        cycle = _find_cycle(
            task_ids=[t.task_id for t in tasks],
            dependencies=dependencies,
        )
        if cycle is not None:
            raise ValueError(
                f"dependency graph contains a cycle: {' -> '.join(cycle)}"
            )

        sem = self._get_semaphore()
        events: dict[str, asyncio.Event] = {
            t.task_id: asyncio.Event() for t in tasks
        }
        results_by_id: dict[str, TaskResult] = {}

        async def run_one(assignment: TaskAssignment) -> None:
            depends_on = list(dependencies.get(assignment.task_id, []) or [])
            worker = worker_factory(assignment)
            prepared_context: Optional[dict[str, Any]] = None

            if depends_on:
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.DEPENDENCY_WAITING,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message=(
                            f"waiting on {len(depends_on)} dependencies; "
                            "preparing meanwhile"
                        ),
                        data={"depends_on": depends_on},
                    ),
                )
                prepared_context = await self._wait_for_dependencies(
                    task_id=assignment.task_id,
                    depends_on=depends_on,
                    events=events,
                    results_by_id=results_by_id,
                    worker=worker,
                    context={
                        **(assignment.context or {}),
                        "task_description": assignment.description,
                        "expected_output": assignment.expected_output,
                    },
                )
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.DEPENDENCY_RESOLVED,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message="dependencies resolved",
                    ),
                )

            supervisor = supervisor_factory(assignment)
            retry_factory = lambda a=assignment: worker_factory(a)
            async with sem:
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.AGENT_STARTED,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message=f"agent starting: {assignment.description[:60]}",
                    ),
                )
                try:
                    result = await _run_supervisor(
                        supervisor,
                        assignment,
                        worker,
                        prepared_context=prepared_context,
                        worker_factory=retry_factory,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    result = _failed_result(assignment, f"unexpected: {exc}")

            if result.status == TaskStatus.FAILED:
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.AGENT_FAILED,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message=f"failed: {_short_reason(result)}",
                    ),
                )
            else:
                _emit(
                    on_progress,
                    ProgressEvent(
                        event_type=ProgressEventType.AGENT_COMPLETED,
                        agent_id=getattr(worker, "agent_id", ""),
                        task_id=assignment.task_id,
                        message=(
                            f"completed: {assignment.description[:60]}"
                        ),
                    ),
                )

            results_by_id[assignment.task_id] = result
            events[assignment.task_id].set()

        await asyncio.gather(*(run_one(t) for t in tasks))

        _emit(
            on_progress,
            ProgressEvent(
                event_type=ProgressEventType.PARALLEL_BATCH_COMPLETE,
                message=f"{len(tasks)} tasks finished",
            ),
        )
        return [results_by_id[t.task_id] for t in tasks]

    # ------------------------------------------------------------------
    # Dependency wait helper
    # ------------------------------------------------------------------
    async def _wait_for_dependencies(
        self,
        *,
        task_id: str,
        depends_on: list[str],
        events: dict[str, asyncio.Event],
        results_by_id: dict[str, TaskResult],
        worker: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Wait for upstream tasks and run preparation in parallel.

        The agent's ``_prepare_while_waiting`` is launched as a
        background task. We then ``await`` every dependency's event.
        When all are set, we collect the results and combine them with
        whatever ``_prepare_while_waiting`` produced.
        """
        prepare_task: Optional[asyncio.Task[Any]] = None
        prepare_method = getattr(worker, "_prepare_while_waiting", None)
        if callable(prepare_method):
            prepare_task = asyncio.create_task(
                prepare_method(context, list(depends_on))
            )

        for dep_id in depends_on:
            evt = events.get(dep_id)
            if evt is None:
                continue
            await evt.wait()

        prepared: dict[str, Any] = {}
        if prepare_task is not None:
            try:
                value = await prepare_task
                if isinstance(value, dict):
                    prepared = value
            except Exception:  # noqa: BLE001 — preparation must not block delivery
                prepared = {}

        prepared["dependency_results"] = {
            dep: (
                results_by_id[dep].output
                if dep in results_by_id and isinstance(
                    results_by_id[dep].output, (dict, list, str, int, float, bool)
                )
                else None
            )
            for dep in depends_on
        }
        return prepared


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


async def _run_supervisor(
    supervisor: Any,
    assignment: TaskAssignment,
    worker: Any,
    prepared_context: Optional[dict[str, Any]] = None,
    worker_factory: Optional[Callable[[], Any]] = None,
) -> TaskResult:
    """Run a supervisor's oversight, async-first then sync fallback.

    ``prepared_context`` propagates through both the async and sync
    paths. ``worker_factory`` is a no-arg callable that produces a
    fresh :class:`Worker` for retries — without it,
    :meth:`Supervisor._engine_review` cannot honour
    ``NEEDS_REVISION`` / ``REJECT_AND_RETRY`` verdicts and escalates
    instead. The executor builds it per-assignment from the
    :data:`WorkerFactory` (which expects an assignment) so the
    supervisor sees the no-arg signature it documents.
    """
    kwargs: dict[str, Any] = {}
    if prepared_context is not None:
        kwargs["prepared_context"] = prepared_context
    if worker_factory is not None:
        kwargs["worker_factory"] = worker_factory

    if hasattr(supervisor, "oversee_async"):
        return await supervisor.oversee_async(assignment, worker, **kwargs)
    return await asyncio.to_thread(
        supervisor.oversee, assignment, worker, **kwargs,
    )


def _emit(
    callback: Optional[ProgressCallback],
    event: ProgressEvent,
) -> None:
    """Best-effort delivery of one progress event."""
    if callback is None:
        return
    try:
        callback(event)
    except Exception:  # noqa: BLE001 — observers must not break the run
        pass


def _failed_result(assignment: TaskAssignment, reason: str) -> TaskResult:
    return TaskResult(
        sender_id="parallel-executor",
        sender_role=assignment.sender_role,
        receiver_id=None,
        conversation_id=assignment.conversation_id,
        task_id=assignment.task_id,
        status=TaskStatus.FAILED,
        output={"reason": reason},
        quality_score=0.0,
    )


def _cancelled_result(assignment: TaskAssignment, reason: str) -> TaskResult:
    return TaskResult(
        sender_id="parallel-executor",
        sender_role=assignment.sender_role,
        receiver_id=None,
        conversation_id=assignment.conversation_id,
        task_id=assignment.task_id,
        status=TaskStatus.CANCELLED,
        output={"reason": reason, "cancelled_by": "sibling-failure"},
        quality_score=0.0,
    )


def _short_reason(result: TaskResult) -> str:
    if isinstance(result.output, dict):
        return str(
            result.output.get("reason")
            or result.output.get("error")
            or "unknown"
        )[:80]
    return str(result.output)[:80]


def _find_cycle(
    task_ids: list[str],
    dependencies: dict[str, list[str]],
) -> Optional[list[str]]:
    """Return the cycle as a list of ids, or ``None`` if the graph is acyclic.

    Tri-color DFS: ``WHITE`` = not visited, ``GRAY`` = on the current
    recursion stack, ``BLACK`` = fully explored. A back-edge to a
    ``GRAY`` node means we found a cycle; we reconstruct the path from
    the parent map.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {tid: WHITE for tid in task_ids}
    parent: dict[str, str] = {}

    # Edges to nodes outside the batch don't form a cycle inside it; we
    # only check edges that point at members of ``task_ids``.
    in_batch = set(task_ids)

    def visit(start: str) -> Optional[list[str]]:
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = GRAY
        while stack:
            node, idx = stack[-1]
            neighbours = [
                n for n in (dependencies.get(node) or [])
                if n in in_batch
            ]
            if idx >= len(neighbours):
                color[node] = BLACK
                stack.pop()
                continue
            stack[-1] = (node, idx + 1)
            nb = neighbours[idx]
            state = color.get(nb, WHITE)
            if state == GRAY:
                # Back edge — cycle from nb back to node.
                cycle: list[str] = [node]
                while cycle[-1] != nb:
                    prev = parent.get(cycle[-1])
                    if prev is None:
                        break
                    cycle.append(prev)
                cycle.reverse()
                cycle.append(node)
                return cycle
            if state == WHITE:
                parent[nb] = node
                color[nb] = GRAY
                stack.append((nb, 0))
        return None

    for tid in task_ids:
        if color[tid] == WHITE:
            cycle = visit(tid)
            if cycle is not None:
                return cycle
    return None


__all__ = [
    "DEPENDENCY_POLL_SECONDS",
    "MAX_CONCURRENT_DEFAULT",
    "ParallelExecutor",
    "ProgressCallback",
    "ProgressEvent",
    "ProgressEventType",
    "SiblingFailureDecision",
]
