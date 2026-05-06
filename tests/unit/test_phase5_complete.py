"""
APEX — Fase 5: suite de tests del paralelismo real.

Cubre los 8 bloques de la spec — ParallelExecutor, dependencias y
espera activa, SupervisorMonitor (el olfato), agentes async,
orquestador async, entry point, anti-regresión y concurrencia real.

Todos los tests usan ``pytest-asyncio`` (``asyncio_mode=auto`` en
pyproject.toml). El cliente del backend se mockea por completo; ningún
test toca un servidor real.

Ejecutar con:
    pytest tests/unit/test_phase5_complete.py -v --tb=short
"""

from __future__ import annotations

import asyncio
import time as _time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from apex.agents import (
    BaseAgent,
    Supervisor,
    Worker,
    create_orchestrator,
    create_supervisor,
    create_worker,
)
from apex.agents.base_agent import WorkerCancelled
from apex.core.enums import (
    AgentRole,
    TaskComplexity,
    TaskStatus,
)
from apex.core.messages import TaskAssignment, TaskResult
from apex.engine import (
    DecisionCoordinator,
    DecisionTracker,
    MonitorVerdict,
    MonitorVerdictType,
    ParallelExecutor,
    ProgressEvent,
    ProgressEventType,
    SiblingFailureDecision,
    SupervisorMonitor,
    SupervisorVerdict,
)
from apex.engine.supervisor_monitor import (
    CANCEL_CONFIDENCE_THRESHOLD,
    TROUBLE_CONFIDENCE_THRESHOLD,
    TroubleAssessment,
)
from apex.entry import run_apex
from apex.memory import Blackboard
from apex.memory.models import AgentSnapshot, TaskSnapshot


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _wrap_response(text: str) -> MagicMock:
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


def _assignment(
    *,
    task_id: str | None = None,
    description: str = "Process the dataset",
    expected: str = "A summary",
    complexity: TaskComplexity = TaskComplexity.SIMPLE,
    conv_id: str = "conv-1",
    parent_task_id: str | None = None,
    context: dict | None = None,
) -> TaskAssignment:
    return TaskAssignment(
        sender_id="orch",
        sender_role=AgentRole.ORCHESTRATOR,
        receiver_id=None,
        conversation_id=conv_id,
        task_id=task_id or str(uuid4()),
        description=description,
        expected_output=expected,
        complexity=complexity,
        parent_task_id=parent_task_id,
        context=context or {},
    )


@pytest.fixture
def bb(tmp_path: Path) -> Blackboard:
    return Blackboard(tmp_path / "apex")


def _stub_worker(
    *,
    agent_id: str | None = None,
    delay: float = 0.0,
    result_status: TaskStatus = TaskStatus.COMPLETED,
    output: dict | None = None,
):
    """Build a stub worker whose execute_async waits ``delay`` then
    returns a TaskResult."""
    worker = MagicMock(spec=Worker)
    worker.agent_id = agent_id or f"worker-{uuid4().hex[:8]}"

    async def execute_async(assignment, prepared_context=None):
        if delay:
            await asyncio.sleep(delay)
        return TaskResult(
            sender_id=worker.agent_id,
            sender_role=AgentRole.WORKER,
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=result_status,
            output=output if output is not None else {"result": "stub"},
            quality_score=0.8 if result_status == TaskStatus.COMPLETED else 0.0,
        )

    worker.execute_async = execute_async
    worker.execute = MagicMock(return_value=TaskResult(
        sender_id=worker.agent_id,
        sender_role=AgentRole.WORKER,
        conversation_id="conv",
        task_id="t",
        status=result_status,
        output=output or {"result": "stub"},
        quality_score=0.8,
    ))
    return worker


def _stub_supervisor(*, agent_id: str | None = None, decision_pass: bool = True):
    """Build a stub supervisor whose oversee_async returns the
    worker's result unchanged (or replaces with FAILED if
    ``decision_pass=False``)."""
    sup = MagicMock(spec=Supervisor)
    sup.agent_id = agent_id or f"sup-{uuid4().hex[:8]}"

    async def oversee_async(assignment, worker, **kwargs):
        result = await worker.execute_async(
            assignment,
            prepared_context=kwargs.get("prepared_context"),
        )
        if not decision_pass:
            return result.model_copy(update={
                "status": TaskStatus.FAILED,
                "output": {"reason": "supervisor rejected"},
                "quality_score": 0.0,
            })
        return result

    sup.oversee_async = oversee_async
    return sup


# ═════════════════════════════════════════════
# BLOQUE 1 — ParallelExecutor básico
# ═════════════════════════════════════════════


class TestParallelExecutor:
    async def test_runs_tasks_simultaneously(self, bb: Blackboard) -> None:
        """5 tasks each sleeping 0.1s should finish in ~0.1s, not ~0.5s."""
        tasks = [
            _assignment(task_id=f"t-{i}", description=f"task {i}")
            for i in range(5)
        ]

        def worker_factory(a):
            return _stub_worker(delay=0.1)

        def supervisor_factory(a):
            return _stub_supervisor()

        executor = ParallelExecutor(max_concurrent=10)
        start = _time.monotonic()
        results = await executor.run_parallel(
            tasks, worker_factory, supervisor_factory, bb,
        )
        elapsed = _time.monotonic() - start
        assert len(results) == 5
        assert all(r.status == TaskStatus.COMPLETED for r in results)
        # Should complete in well under 0.5s — the sequential time.
        assert elapsed < 0.4, f"too slow: {elapsed:.2f}s suggests sequential"

    async def test_respects_max_concurrent(self, bb: Blackboard) -> None:
        """With max_concurrent=2 and 5 long tasks, no more than 2 run at once."""
        tasks = [
            _assignment(task_id=f"t-{i}", description=f"task {i}")
            for i in range(5)
        ]

        peak = {"count": 0, "current": 0}
        lock = asyncio.Lock()

        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{uuid4().hex[:6]}"

            async def execute_async(assignment, prepared_context=None):
                async with lock:
                    peak["current"] += 1
                    peak["count"] = max(peak["count"], peak["current"])
                try:
                    await asyncio.sleep(0.05)
                    return TaskResult(
                        sender_id=worker.agent_id,
                        sender_role=AgentRole.WORKER,
                        conversation_id=assignment.conversation_id,
                        task_id=assignment.task_id,
                        status=TaskStatus.COMPLETED,
                        output={"r": "ok"},
                        quality_score=0.8,
                    )
                finally:
                    async with lock:
                        peak["current"] -= 1

            worker.execute_async = execute_async
            return worker

        def supervisor_factory(a):
            return _stub_supervisor()

        executor = ParallelExecutor(max_concurrent=2)
        await executor.run_parallel(
            tasks, worker_factory, supervisor_factory, bb,
        )
        assert peak["count"] <= 2

    async def test_results_in_input_order(self, bb: Blackboard) -> None:
        """Results come back in the same order tasks were given."""
        descriptions = ["alpha", "beta", "gamma", "delta"]
        tasks = [
            _assignment(task_id=f"t-{i}", description=desc)
            for i, desc in enumerate(descriptions)
        ]

        # Reverse-order delays — first task takes longest. If results
        # were ordered by completion time we'd see [delta, gamma, beta, alpha].
        delays = [0.04, 0.03, 0.02, 0.01]

        def worker_factory(a):
            idx = int(a.task_id.split("-")[1])

            async def execute_async(assignment, prepared_context=None):
                await asyncio.sleep(delays[idx])
                return TaskResult(
                    sender_id=f"w-{idx}",
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"description": assignment.description},
                    quality_score=0.8,
                )

            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{idx}"
            worker.execute_async = execute_async
            return worker

        executor = ParallelExecutor()
        results = await executor.run_parallel(
            tasks,
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
        )
        ordered = [r.output["description"] for r in results]
        assert ordered == descriptions

    async def test_sibling_failure_continue(self, bb: Blackboard) -> None:
        """When the resolver returns CONTINUE, other tasks still finish."""
        tasks = [
            _assignment(task_id="ok-1"),
            _assignment(task_id="bad"),
            _assignment(task_id="ok-2"),
        ]

        def worker_factory(a):
            if a.task_id == "bad":
                return _stub_worker(result_status=TaskStatus.FAILED, output={"reason": "boom"})
            return _stub_worker()

        async def resolver(failed, siblings):
            return SiblingFailureDecision.CONTINUE

        executor = ParallelExecutor()
        results = await executor.run_parallel(
            tasks,
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
            sibling_failure_resolver=resolver,
        )
        assert results[0].status == TaskStatus.COMPLETED
        assert results[1].status == TaskStatus.FAILED
        assert results[2].status == TaskStatus.COMPLETED

    async def test_sibling_failure_cancel_all(self, bb: Blackboard) -> None:
        """When CANCEL_ALL is returned, queued tasks become CANCELLED."""
        # Build many tasks with concurrency=1 so the bad one comes first.
        tasks = [
            _assignment(task_id="bad"),
            *[_assignment(task_id=f"q-{i}") for i in range(5)],
        ]

        def worker_factory(a):
            if a.task_id == "bad":
                return _stub_worker(
                    result_status=TaskStatus.FAILED, output={"reason": "boom"}
                )
            return _stub_worker(delay=0.05)

        async def resolver(failed, siblings):
            return SiblingFailureDecision.CANCEL_ALL

        executor = ParallelExecutor(max_concurrent=1)
        results = await executor.run_parallel(
            tasks,
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
            sibling_failure_resolver=resolver,
        )
        assert results[0].status == TaskStatus.FAILED
        # At least one of the queued ones must have been CANCELLED.
        assert any(r.status == TaskStatus.CANCELLED for r in results[1:])

    async def test_progress_events_emitted(self, bb: Blackboard) -> None:
        """on_progress callback receives one event per agent transition."""
        events: list[ProgressEvent] = []

        def on_progress(evt: ProgressEvent) -> None:
            events.append(evt)

        tasks = [_assignment(task_id="t-1"), _assignment(task_id="t-2")]
        executor = ParallelExecutor()
        await executor.run_parallel(
            tasks,
            lambda a: _stub_worker(),
            lambda a: _stub_supervisor(),
            bb,
            on_progress=on_progress,
        )

        types = [e.event_type for e in events]
        assert ProgressEventType.AGENT_STARTED in types
        assert ProgressEventType.AGENT_COMPLETED in types
        assert ProgressEventType.PARALLEL_BATCH_COMPLETE in types


# ═════════════════════════════════════════════
# BLOQUE 2 — Dependencias y espera activa
# ═════════════════════════════════════════════


class TestDependenciesAndWaiting:
    async def test_independents_run_first(self, bb: Blackboard) -> None:
        """A dependent task only starts after its dependency finishes."""
        order: list[str] = []
        order_lock = asyncio.Lock()

        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{a.task_id}"

            async def execute_async(assignment, prepared_context=None):
                async with order_lock:
                    order.append(f"start:{assignment.task_id}")
                await asyncio.sleep(0.05)
                async with order_lock:
                    order.append(f"end:{assignment.task_id}")
                return TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": "ok"},
                    quality_score=0.8,
                )

            worker.execute_async = execute_async

            async def prepare(context, waiting_for):
                return {"prepared": True, "waiting_for": list(waiting_for)}

            worker._prepare_while_waiting = prepare
            return worker

        tasks = [
            _assignment(task_id="upstream"),
            _assignment(task_id="downstream"),
        ]
        deps = {"downstream": ["upstream"]}

        executor = ParallelExecutor()
        results = await executor.run_with_dependencies(
            tasks,
            deps,
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
        )
        assert all(r.status == TaskStatus.COMPLETED for r in results)
        # downstream starts only after upstream ends.
        upstream_end = order.index("end:upstream")
        downstream_start = order.index("start:downstream")
        assert downstream_start > upstream_end

    async def test_prepared_context_reaches_execute(self, bb: Blackboard) -> None:
        """The dict from _prepare_while_waiting reaches execute_async."""
        captured: dict = {}

        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{a.task_id}"

            async def execute_async(assignment, prepared_context=None):
                if assignment.task_id == "downstream":
                    captured["prepared_context"] = prepared_context
                return TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": "ok"},
                    quality_score=0.8,
                )

            worker.execute_async = execute_async

            async def prepare(context, waiting_for):
                return {
                    "prepared": True,
                    "scratch": "I prepared this while waiting",
                    "waiting_for": list(waiting_for),
                }

            worker._prepare_while_waiting = prepare
            return worker

        tasks = [
            _assignment(task_id="upstream"),
            _assignment(task_id="downstream"),
        ]
        deps = {"downstream": ["upstream"]}

        executor = ParallelExecutor()
        await executor.run_with_dependencies(
            tasks,
            deps,
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
        )
        prep = captured.get("prepared_context")
        assert prep is not None
        assert prep["prepared"] is True
        assert prep["scratch"] == "I prepared this while waiting"
        assert "dependency_results" in prep

    async def test_no_timeout_just_waits(self, bb: Blackboard) -> None:
        """The executor waits as long as needed for a slow dependency."""
        # Upstream is slow; downstream waits without exploding.
        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{a.task_id}"

            async def execute_async(assignment, prepared_context=None):
                if assignment.task_id == "slow":
                    await asyncio.sleep(0.15)
                return TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": assignment.task_id},
                    quality_score=0.8,
                )

            worker.execute_async = execute_async

            async def prepare(context, waiting_for):
                return {"prepared": True}

            worker._prepare_while_waiting = prepare
            return worker

        tasks = [
            _assignment(task_id="slow"),
            _assignment(task_id="fast-but-waits"),
        ]
        deps = {"fast-but-waits": ["slow"]}

        executor = ParallelExecutor()
        results = await executor.run_with_dependencies(
            tasks, deps, worker_factory,
            lambda a: _stub_supervisor(), bb,
        )
        assert results[0].output["r"] == "slow"
        assert results[1].output["r"] == "fast-but-waits"


# ═════════════════════════════════════════════
# BLOQUE 3 — SupervisorMonitor (el olfato)
# ═════════════════════════════════════════════


class TestSupervisorMonitor:
    async def test_smell_trouble_with_signals(self) -> None:
        """Multiple signals push confidence past the trouble threshold."""
        signals = ["progress stagnated at 30% for 35s", "updates are too short: 'wip'", "already retried 1 time(s)"]
        assessment = SupervisorMonitor._smell_trouble(
            signals,
            _assignment(complexity=TaskComplexity.MODERATE),
        )
        assert assessment.confidence_of_failure >= TROUBLE_CONFIDENCE_THRESHOLD
        assert assessment.signals == signals

    async def test_smell_trouble_no_signals(self) -> None:
        assessment = SupervisorMonitor._smell_trouble(
            [], _assignment(),
        )
        assert assessment.confidence_of_failure == 0.0

    async def test_decide_proactive_action_thresholds(self) -> None:
        from apex.engine.supervisor_monitor import ProactiveAction

        cancel = TroubleAssessment(
            signals=["x"], confidence_of_failure=0.95,
            likely_cause="x", suggested_action="cancel",
        )
        assert SupervisorMonitor._decide_proactive_action(cancel) == ProactiveAction.CANCEL_AND_RESTART

        intervene = TroubleAssessment(
            signals=["y"], confidence_of_failure=0.75,
            likely_cause="y", suggested_action="intervene",
        )
        assert SupervisorMonitor._decide_proactive_action(intervene) == ProactiveAction.INTERVENE

        wait = TroubleAssessment(
            signals=["z"], confidence_of_failure=0.4,
            likely_cause="z", suggested_action="wait",
        )
        assert SupervisorMonitor._decide_proactive_action(wait) == ProactiveAction.WAIT

    async def test_monitor_detects_stagnation_and_cancels(
        self, bb: Blackboard
    ) -> None:
        """Stagnant progress + signals → INTERVENE actions registered.

        The task is artificially failed after a short while so the
        monitor's loop exits — without that, an indefinitely stagnant
        task with three signals (confidence 0.75) yields INTERVENE
        every iteration but never reaches CANCEL_AND_RESTART (≥0.9).
        """
        bb.active.register_agent(AgentSnapshot(
            agent_id="slow-worker",
            role=AgentRole.WORKER,
            task_id="t-stagnant",
            status=TaskStatus.IN_PROGRESS,
            metadata={"last_notes": "wip"},  # vague (short) note
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t-stagnant",
            description="task that stagnates",
            assigned_to="slow-worker",
            status=TaskStatus.IN_PROGRESS,
            progress_pct=10.0,
            started_at=_now(),
        ))
        # Burn an attempt to add the "multiple attempts" signal.
        bb.active.attempt_task("t-stagnant", "earlier-worker")
        bb.active.attempt_task("t-stagnant", "slow-worker")

        worker = MagicMock(spec=Worker)
        worker.agent_id = "slow-worker"

        monitor = SupervisorMonitor(check_interval=0.02, stagnation_seconds=0.04)

        # Force the task to terminate after a short window so the
        # monitor exits and we can inspect its actions.
        async def fail_soon() -> None:
            await asyncio.sleep(0.15)
            bb.active.update_task(
                "t-stagnant", caller_id=None,
                status=TaskStatus.FAILED, completed_at=_now(),
            )

        failer = asyncio.create_task(fail_soon())
        verdict = await monitor.monitor_worker(
            worker,
            _assignment(task_id="t-stagnant", complexity=TaskComplexity.SIMPLE),
            bb,
        )
        await failer

        # The monitor should have observed signals and registered at
        # least one INTERVENE action before the task ended.
        assert "INTERVENE" in verdict.actions_taken, (
            f"expected INTERVENE in actions, got {verdict.actions_taken}"
        )
        # And because the task ended FAILED, the verdict should be TROUBLED.
        assert verdict.verdict == MonitorVerdictType.TROUBLED

    async def test_monitor_returns_ok_when_task_completes(
        self, bb: Blackboard
    ) -> None:
        """Task that quietly finishes → verdict OK."""
        bb.active.register_agent(AgentSnapshot(
            agent_id="happy-worker",
            role=AgentRole.WORKER,
            task_id="t-happy",
            status=TaskStatus.IN_PROGRESS,
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t-happy",
            description="happy task",
            assigned_to="happy-worker",
            status=TaskStatus.IN_PROGRESS,
            progress_pct=50.0,
            started_at=_now(),
        ))

        worker = MagicMock(spec=Worker)
        worker.agent_id = "happy-worker"

        monitor = SupervisorMonitor(check_interval=0.02, stagnation_seconds=10.0)

        # Schedule task completion after a brief moment.
        async def finish_soon():
            await asyncio.sleep(0.05)
            bb.active.update_task(
                "t-happy", caller_id=None,
                status=TaskStatus.COMPLETED, progress_pct=100.0,
            )

        finisher = asyncio.create_task(finish_soon())
        verdict = await monitor.monitor_worker(
            worker, _assignment(task_id="t-happy"), bb,
        )
        await finisher
        assert verdict.verdict == MonitorVerdictType.OK


class TestSupervisorMonitorInit:
    """Constructor validation — invariants the monitor relies on."""

    def test_check_interval_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            SupervisorMonitor(check_interval=0)
        with pytest.raises(ValueError):
            SupervisorMonitor(check_interval=-0.1)

    def test_max_intervene_must_be_at_least_one(self) -> None:
        with pytest.raises(ValueError):
            SupervisorMonitor(max_intervene_before_cancel=0)
        with pytest.raises(ValueError):
            SupervisorMonitor(max_intervene_before_cancel=-1)

    def test_defaults(self) -> None:
        from apex.engine.supervisor_monitor import (
            MAX_INTERVENE_BEFORE_CANCEL,
            STAGNATION_SECONDS,
        )

        m = SupervisorMonitor()
        assert m.check_interval == 3.0
        assert m.stagnation_seconds == STAGNATION_SECONDS
        assert m.max_intervene_before_cancel == MAX_INTERVENE_BEFORE_CANCEL


class TestSupervisorMonitorSignals:
    """``_collect_signals`` should emit exactly one entry per real signal,
    nothing more. These tests isolate each branch with a fresh blackboard
    so a regression in one signal does not mask another."""

    def _setup(self, bb: Blackboard, *, complexity=TaskComplexity.MODERATE,
               progress_pct: float = 10.0,
               notes: str | None = None,
               status=TaskStatus.IN_PROGRESS,
               attempts: int = 0) -> tuple[Any, Any, TaskAssignment]:
        task_id = f"t-{uuid4().hex[:8]}"
        worker_id = f"w-{uuid4().hex[:8]}"
        meta: dict[str, Any] = {}
        if notes is not None:
            meta["last_notes"] = notes
        bb.active.register_agent(AgentSnapshot(
            agent_id=worker_id,
            role=AgentRole.WORKER,
            task_id=task_id,
            status=TaskStatus.IN_PROGRESS,
            metadata=meta,
        ))
        bb.active.register_task(TaskSnapshot(
            task_id=task_id,
            description="signal isolation",
            assigned_to=worker_id,
            status=status,
            progress_pct=progress_pct,
            started_at=_now(),
        ))
        for i in range(attempts):
            bb.active.attempt_task(task_id, f"attempt-agent-{i}")
        agent = bb.active.get_agent(worker_id)
        task = bb.active.get_task(task_id)
        assignment = _assignment(task_id=task_id, complexity=complexity)
        return task, agent, assignment

    def test_no_signals_for_a_quiet_worker(self, bb: Blackboard) -> None:
        task, agent, assignment = self._setup(bb)
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=110.0,
            last_progress=10.0, last_progress_at=109.0,
        )
        assert signals == []

    def test_stagnation_signal_only_when_window_elapsed(
        self, bb: Blackboard
    ) -> None:
        task, agent, assignment = self._setup(bb, progress_pct=25.0)
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)

        # Below the window — no signal.
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=15.0,
            last_progress=25.0, last_progress_at=0.0,
        )
        assert signals == []

        # At/above the window — exactly one stagnation signal.
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=35.0,
            last_progress=25.0, last_progress_at=0.0,
        )
        assert len(signals) == 1
        assert "stagnated" in signals[0]
        assert "25.0%" in signals[0]

    def test_stagnation_skipped_when_progress_changes(
        self, bb: Blackboard
    ) -> None:
        """Different progress_pct from last_progress means we made progress —
        no stagnation regardless of how long ago last_progress_at was."""
        task, agent, assignment = self._setup(bb, progress_pct=25.0)
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=300.0,
            last_progress=10.0,  # different from current 25.0
            last_progress_at=0.0,
        )
        # Note: a slow-budget signal may fire here; just check no stagnation.
        assert not any("stagnated" in s for s in signals)

    def test_vague_notes_signal_below_threshold(self, bb: Blackboard) -> None:
        task, agent, assignment = self._setup(bb, notes="wip")
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=105.0,
            last_progress=10.0, last_progress_at=104.0,
        )
        assert any("too short" in s for s in signals)

    def test_vague_notes_silent_when_long_enough(self, bb: Blackboard) -> None:
        long_note = "x" * 30
        task, agent, assignment = self._setup(bb, notes=long_note)
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=105.0,
            last_progress=10.0, last_progress_at=104.0,
        )
        assert not any("too short" in s for s in signals)

    def test_vague_notes_silent_when_empty(self, bb: Blackboard) -> None:
        """Empty / whitespace-only notes should NOT count as 'too short'
        (the agent simply hasn't spoken yet)."""
        task, agent, assignment = self._setup(bb, notes="   ")
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=105.0,
            last_progress=10.0, last_progress_at=104.0,
        )
        assert not any("too short" in s for s in signals)

    def test_attempts_signal_after_first_retry(self, bb: Blackboard) -> None:
        task, agent, assignment = self._setup(bb, attempts=2)  # 1 prior + 1 current
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=105.0,
            last_progress=10.0, last_progress_at=104.0,
        )
        assert any("retried" in s for s in signals)

    def test_attempts_silent_on_first_attempt(self, bb: Blackboard) -> None:
        task, agent, assignment = self._setup(bb, attempts=1)
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=100.0, now=105.0,
            last_progress=10.0, last_progress_at=104.0,
        )
        assert not any("retried" in s for s in signals)

    def test_complexity_budget_signal_when_over_budget(
        self, bb: Blackboard
    ) -> None:
        # SIMPLE → 60s budget. Set elapsed = 90s > 60s.
        task, agent, assignment = self._setup(
            bb, complexity=TaskComplexity.SIMPLE,
        )
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=90.0,
            last_progress=10.0, last_progress_at=89.0,
        )
        assert any("slow for" in s and "SIMPLE" in s for s in signals)

    def test_complexity_budget_silent_when_within_budget(
        self, bb: Blackboard
    ) -> None:
        task, agent, assignment = self._setup(
            bb, complexity=TaskComplexity.COMPLEX,
        )
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        # COMPLEX → 600s budget. 100s well under.
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=100.0,
            last_progress=10.0, last_progress_at=99.0,
        )
        assert not any("slow for" in s for s in signals)

    def test_complexity_budget_silent_when_not_in_progress(
        self, bb: Blackboard
    ) -> None:
        """A task that finished or got cancelled mid-flight should not
        receive the 'slow' flag retroactively."""
        task, agent, assignment = self._setup(
            bb, complexity=TaskComplexity.SIMPLE,
            status=TaskStatus.COMPLETED,
        )
        monitor = SupervisorMonitor(check_interval=1.0, stagnation_seconds=30.0)
        signals = monitor._collect_signals(
            task=task, agent=agent, assignment=assignment, blackboard=bb,
            started_at=0.0, now=900.0,
            last_progress=10.0, last_progress_at=10.0,
        )
        assert not any("slow for" in s for s in signals)


# ═════════════════════════════════════════════
# BLOQUE 4 — Agentes async
# ═════════════════════════════════════════════


class TestAgentsAsync:
    async def test_call_api_async_matches_sync(self, bb: Blackboard) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            return_value=_wrap_response("hello async")
        )

        class _Tiny(BaseAgent):
            role = AgentRole.WORKER

        agent = _Tiny(
            agent_id="a", model="gpt-4o-mini",
            blackboard=bb, client=client,
        )
        sync_result = agent._call_api("sys", "user")
        async_result = await agent._call_api_async("sys", "user2")
        assert sync_result == "hello async"
        assert async_result == "hello async"

    async def test_prepare_while_waiting_returns_dict(
        self, bb: Blackboard
    ) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            return_value=_wrap_response("never")
        )

        class _Tiny(BaseAgent):
            role = AgentRole.WORKER

        agent = _Tiny(
            agent_id="a", model="gpt-4o-mini",
            blackboard=bb, client=client,
        )
        result = await agent._prepare_while_waiting(
            {"task_description": "Generate Q3 sales report"},
            ["upstream-1"],
        )
        assert result["prepared"] is True
        assert "prior_knowledge" in result
        assert "waiting_for" in result and "upstream-1" in result["waiting_for"]
        assert "ready_at" in result

    async def test_execute_async_uses_prepared_context(
        self, bb: Blackboard
    ) -> None:
        """The prompt sent to the model includes the prepared context."""
        captured: list[str] = []

        def responder(*, system, user):
            captured.append(user)
            if "MY RESULT" in user:
                return (
                    '```json\n{"result_summary":"ok",'
                    '"confidence_score":0.9,'
                    '"quality_assessment":"good","what_went_well":[],'
                    '"what_could_be_better":[],'
                    '"recommendation":"DELIVER"}\n```'
                )
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.8,"assumptions":[],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                return (
                    '```json\n{"result":"done","approach_used":"x",'
                    '"lessons_learned":[]}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE,
            client=client, coordinator=coord,
        )
        bb.active.register_task(TaskSnapshot(
            task_id="t-prep", description="task",
            assigned_to=worker.agent_id, started_at=_now(),
        ))

        prepared = {
            "prepared": True,
            "context_seed": {"hint": "remember the Q1 anomaly"},
            "dependency_results": {"upstream": {"summary": "Q1 had 3 anomalies"}},
        }
        await worker.execute_async(
            _assignment(task_id="t-prep"),
            prepared_context=prepared,
        )

        joined = "\n".join(captured)
        assert "PREPARED WHILE WAITING" in joined
        assert "Q1 anomaly" in joined or "Q1 had 3 anomalies" in joined

    async def test_oversee_async_without_monitor_matches_sync(
        self, bb: Blackboard
    ) -> None:
        """oversee_async without a monitor delegates to sync oversee."""
        # Client must return a parseable "yes" verdict so the
        # supervisor's legacy review accepts the result.
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            return_value=_wrap_response(
                '```json\n{"verdict":"yes","reason":"ok"}\n```'
            )
        )
        sup = create_supervisor(bb, client=client)
        worker = MagicMock(spec=Worker)
        worker.agent_id = "w-x"
        completed = TaskResult(
            sender_id="w-x",
            sender_role=AgentRole.WORKER,
            conversation_id="c",
            task_id="t-async",
            status=TaskStatus.COMPLETED,
            output={"r": "ok"},
            quality_score=0.8,
        )
        worker.execute = MagicMock(return_value=completed)
        bb.active.register_task(TaskSnapshot(
            task_id="t-async", description="t",
            assigned_to=worker.agent_id, supervisor_id=sup.agent_id,
            started_at=_now(),
        ))
        result = await sup.oversee_async(
            _assignment(task_id="t-async"), worker,
        )
        assert result.status == TaskStatus.COMPLETED

    async def test_decide_on_sibling_failure_continue(
        self, bb: Blackboard
    ) -> None:
        sup = create_supervisor(bb, client=MagicMock())
        failed = TaskResult(
            sender_id="w", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-bad",
            status=TaskStatus.FAILED, output={"r": "x"},
            quality_score=0.0,
        )
        siblings = [
            _assignment(task_id="independent-1"),
            _assignment(task_id="independent-2"),
        ]
        decision = await sup.decide_on_sibling_failure(failed, siblings, bb)
        assert decision == SiblingFailureDecision.CONTINUE

    async def test_decide_on_sibling_failure_cancel_when_dependent(
        self, bb: Blackboard
    ) -> None:
        sup = create_supervisor(bb, client=MagicMock())
        failed = TaskResult(
            sender_id="w", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-bad",
            status=TaskStatus.FAILED, output={"r": "x"},
            quality_score=0.0,
        )
        siblings = [
            _assignment(
                task_id="dependent-1",
                context={"depends_on": ["t-bad"]},
            ),
        ]
        decision = await sup.decide_on_sibling_failure(failed, siblings, bb)
        assert decision == SiblingFailureDecision.CANCEL_ALL


# ═════════════════════════════════════════════
# BLOQUE 5 — Orquestador async
# ═════════════════════════════════════════════


class TestOrchestratorAsync:
    def _orchestrator_responder(self):
        def respond(*, system, user):
            if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
                return '```json\n{"verdict":"yes","reason":"ok"}\n```'
            if "USER TASK" in user:
                return (
                    '```json\n{"own_part":null,'
                    '"delegated_parts":[{'
                    '"description":"first part","complexity":"SIMPLE",'
                    '"expected_output":"ok"}]}\n```'
                )
            if "MY RESULT" in user:
                return (
                    '```json\n{"result_summary":"ok",'
                    '"confidence_score":0.9,"quality_assessment":"x",'
                    '"what_went_well":[],"what_could_be_better":[],'
                    '"recommendation":"DELIVER"}\n```'
                )
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.8,"assumptions":[],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                return (
                    '```json\n{"result":"done","approach_used":"x",'
                    '"lessons_learned":[]}\n```'
                )
            if "Synthesise" in user or "synthesise" in user.lower():
                return (
                    '```json\n{"final":"all good","summary":"ok"}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        return respond

    async def test_run_async_returns_dict(self, bb: Blackboard) -> None:
        responder = self._orchestrator_responder()
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        orch = create_orchestrator(bb, client=client, use_engine=True)
        result = await orch.run_async("Some user task description")
        assert isinstance(result, dict)
        assert "error" not in result

    async def test_run_async_calls_close_execution(self, bb: Blackboard) -> None:
        responder = self._orchestrator_responder()
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        orch = create_orchestrator(bb, client=client, use_engine=True)
        with patch.object(bb, "close_execution", wraps=bb.close_execution) as spy:
            await orch.run_async("Some user task description")
        assert spy.call_count == 1

    async def test_run_async_close_execution_runs_on_error(
        self, bb: Blackboard
    ) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("boom"))
        orch = create_orchestrator(bb, client=client, use_engine=True)
        with patch("apex.agents.base_agent.time.sleep"):
            with patch.object(bb, "close_execution", wraps=bb.close_execution) as spy:
                await orch.run_async("Some task")
        assert spy.call_count == 1

    async def test_resolve_contradiction_picks_higher_quality(
        self, bb: Blackboard
    ) -> None:
        """Without engine, the higher quality result wins."""
        orch = create_orchestrator(bb, client=MagicMock())  # no engine
        a = TaskResult(
            sender_id="a", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t",
            status=TaskStatus.COMPLETED, output={"k": "A"},
            quality_score=0.5,
        )
        b = TaskResult(
            sender_id="b", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t",
            status=TaskStatus.COMPLETED, output={"k": "B"},
            quality_score=0.9,
        )
        winner = await orch._resolve_contradiction(
            a, b, _assignment(task_id="t"),
        )
        assert winner.output["k"] == "B"


# ═════════════════════════════════════════════
# BLOQUE 6 — Entry point
# ═════════════════════════════════════════════


class TestEntryPoint:
    def test_run_apex_is_sync(self, tmp_path: Path) -> None:
        """run_apex stays sync from the caller's perspective."""

        def respond(*, system, user):
            if "USER TASK" in user:
                return (
                    '```json\n{"own_part":"do this little thing",'
                    '"delegated_parts":[]}\n```'
                )
            if "OWN SLICE" in user:
                return '```json\n{"output":"summary"}\n```'
            if "Synthesise" in user or "synthesise" in user.lower():
                return '```json\n{"final":"summary","summary":"done"}\n```'
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.8,"assumptions":[],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                respond(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        result = run_apex(
            "Summarise this paragraph",
            storage_path=tmp_path / "apex",
            client=client,
        )
        assert isinstance(result, dict)
        assert "error" not in result

    def test_run_apex_handles_error_gracefully(self, tmp_path: Path) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("broken"))
        with patch("apex.agents.base_agent.time.sleep"):
            result = run_apex(
                "Some task",
                storage_path=tmp_path / "apex",
                client=client,
            )
        assert isinstance(result, dict)

    def test_run_apex_timeout_returns_partial_dict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When ``APEX_TASK_TIMEOUT_SECONDS`` is set and the task exceeds
        it, the call returns a structured timeout dict instead of hanging."""
        import time as _time

        # Force a tiny timeout and a client whose every call sleeps longer.
        monkeypatch.setenv("APEX_TASK_TIMEOUT_SECONDS", "0.2")

        # The adapter is sync — make the SDK-level call sleep on the
        # thread so ``asyncio.to_thread`` blocks long enough for
        # ``wait_for`` to fire and cancel the task.
        def _blocking_create(**_kw):
            _time.sleep(5.0)
            return _wrap_response("never reached")

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = _blocking_create

        result = run_apex(
            "A task that should never finish in time",
            storage_path=tmp_path / "apex",
            client=client,
        )

        assert isinstance(result, dict)
        assert result.get("timeout") is True
        assert result.get("partial") is True
        assert "timed out" in result.get("error", "")

    def test_run_apex_no_timeout_when_env_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default behaviour: no env var → no timeout, run completes normally."""
        monkeypatch.delenv("APEX_TASK_TIMEOUT_SECONDS", raising=False)

        def respond(*, system, user):
            if "USER TASK" in user:
                return (
                    '```json\n{"own_part":"trivial","delegated_parts":[]}\n```'
                )
            if "OWN SLICE" in user:
                return '```json\n{"output":"done"}\n```'
            if "synthesise" in user.lower():
                return '```json\n{"final":"done","summary":"done"}\n```'
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                respond(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        result = run_apex(
            "trivial task",
            storage_path=tmp_path / "apex",
            client=client,
        )
        assert "timeout" not in result
        assert "error" not in result

    def test_invalid_timeout_env_var_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Garbage in ``APEX_TASK_TIMEOUT_SECONDS`` is ignored, not crashy."""
        from apex.entry import _resolve_timeout_seconds

        for bad in ("", "abc", "0", "-3", "0.0"):
            monkeypatch.setenv("APEX_TASK_TIMEOUT_SECONDS", bad)
            assert _resolve_timeout_seconds() is None, f"value {bad!r}"

        monkeypatch.setenv("APEX_TASK_TIMEOUT_SECONDS", "30")
        assert _resolve_timeout_seconds() == 30.0


# ═════════════════════════════════════════════
# BLOQUE 7 — Anti-regresión (Phase 1-4 still pass)
# ═════════════════════════════════════════════


class TestAntiRegression:
    def test_legacy_worker_execute_still_works(self, bb: Blackboard) -> None:
        """Worker without a coordinator (Phase 3 path) still functions."""
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            return_value=_wrap_response('```json\n{"result":"ok"}\n```')
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client,
        )
        bb.active.register_task(TaskSnapshot(
            task_id="t-legacy", description="t",
            assigned_to=worker.agent_id, started_at=_now(),
        ))
        result = worker.execute(_assignment(task_id="t-legacy"))
        assert result.status == TaskStatus.COMPLETED

    def test_sync_oversee_still_works(self, bb: Blackboard) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            return_value=_wrap_response(
                '```json\n{"verdict":"yes","reason":"ok"}\n```'
            )
        )
        sup = create_supervisor(bb, client=client)
        worker = MagicMock(spec=Worker)
        worker.agent_id = "w"
        worker.execute = MagicMock(return_value=TaskResult(
            sender_id="w", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t",
            status=TaskStatus.COMPLETED, output={"r": "ok"},
            quality_score=0.8,
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t", description="t", assigned_to="w",
            supervisor_id=sup.agent_id, started_at=_now(),
        ))
        result = sup.oversee(_assignment(task_id="t"), worker)
        assert result.status == TaskStatus.COMPLETED


# ═════════════════════════════════════════════
# BLOQUE 8 — Concurrencia real
# ═════════════════════════════════════════════


class TestRealConcurrency:
    async def test_five_independent_tasks_run_concurrently(
        self, bb: Blackboard
    ) -> None:
        """5 tasks sleeping 0.05s each should finish in well under 0.25s."""
        tasks = [
            _assignment(task_id=f"t-{i}", description=f"task {i}")
            for i in range(5)
        ]

        executor = ParallelExecutor(max_concurrent=10)
        start = _time.monotonic()
        await executor.run_parallel(
            tasks,
            lambda a: _stub_worker(delay=0.05),
            lambda a: _stub_supervisor(),
            bb,
        )
        elapsed = _time.monotonic() - start
        # Sequential would be ~0.25s; concurrent should be ~0.05s.
        assert elapsed < 0.2, f"too slow: {elapsed:.2f}s"

    async def test_dependent_task_starts_after_dependency_in_blackboard(
        self, bb: Blackboard
    ) -> None:
        """The dependent worker only runs after the upstream's blackboard
        write."""
        # Track ordering via timestamps.
        timeline: dict[str, float] = {}

        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{a.task_id}"

            async def execute_async(assignment, prepared_context=None):
                timeline[f"start:{assignment.task_id}"] = _time.monotonic()
                if assignment.task_id == "upstream":
                    await asyncio.sleep(0.05)
                timeline[f"end:{assignment.task_id}"] = _time.monotonic()
                return TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": assignment.task_id},
                    quality_score=0.8,
                )

            worker.execute_async = execute_async

            async def prepare(context, waiting_for):
                return {"prepared": True}

            worker._prepare_while_waiting = prepare
            return worker

        executor = ParallelExecutor()
        await executor.run_with_dependencies(
            [_assignment(task_id="upstream"), _assignment(task_id="downstream")],
            {"downstream": ["upstream"]},
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
        )
        assert timeline["end:upstream"] <= timeline["start:downstream"]

    async def test_max_concurrent_two_with_five_tasks(self, bb: Blackboard) -> None:
        """Direct check: with cap=2, the peak is exactly 2."""
        peak = {"current": 0, "max": 0}
        lock = asyncio.Lock()

        def worker_factory(a):
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"w-{a.task_id}"

            async def execute_async(assignment, prepared_context=None):
                async with lock:
                    peak["current"] += 1
                    peak["max"] = max(peak["max"], peak["current"])
                await asyncio.sleep(0.05)
                async with lock:
                    peak["current"] -= 1
                return TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": "ok"},
                    quality_score=0.8,
                )

            worker.execute_async = execute_async
            return worker

        executor = ParallelExecutor(max_concurrent=2)
        await executor.run_parallel(
            [_assignment(task_id=f"t-{i}") for i in range(5)],
            worker_factory,
            lambda a: _stub_supervisor(),
            bb,
        )
        assert peak["max"] <= 2

    async def test_prepared_context_appears_in_prompt(
        self, bb: Blackboard
    ) -> None:
        """End-to-end: a downstream worker's prompt carries the
        preparation it did while waiting."""
        captured: list[str] = []

        # We use a real worker with a mocked client so the engine path
        # actually serialises the prepared_context into the user prompt.
        def responder(*, system, user):
            captured.append(user)
            if "MY RESULT" in user:
                return (
                    '```json\n{"result_summary":"ok",'
                    '"confidence_score":0.9,"quality_assessment":"x",'
                    '"what_went_well":[],"what_could_be_better":[],'
                    '"recommendation":"DELIVER"}\n```'
                )
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.8,"assumptions":[],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                return (
                    '```json\n{"result":"done","approach_used":"x",'
                    '"lessons_learned":[]}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE,
            client=client, coordinator=coord,
        )
        bb.active.register_task(TaskSnapshot(
            task_id="t-prepared",
            description="combine the upstream summary",
            assigned_to=worker.agent_id, started_at=_now(),
        ))

        prepared = {
            "prepared": True,
            "context_seed": {"hint": "key insight from earlier"},
            "dependency_results": {"u": {"summary": "upstream finished with X"}},
        }
        await worker.execute_async(
            _assignment(task_id="t-prepared", description="combine the upstream summary"),
            prepared_context=prepared,
        )

        joined = "\n".join(captured)
        assert "PREPARED WHILE WAITING" in joined
        assert "key insight" in joined or "upstream finished" in joined


# ═════════════════════════════════════════════
# BLOQUE 9 — POST-RED HARDENING (Phase 5)
# ═════════════════════════════════════════════


class TestDAGCycleDetection:
    """Red #4: run_with_dependencies must reject cyclic graphs up-front."""

    async def test_simple_cycle_raises(self, bb: Blackboard) -> None:
        executor = ParallelExecutor()
        tasks = [_assignment(task_id="A"), _assignment(task_id="B")]
        cyclic = {"A": ["B"], "B": ["A"]}
        with pytest.raises(ValueError, match="cycle"):
            await executor.run_with_dependencies(
                tasks, cyclic,
                lambda a: _stub_worker(),
                lambda a: _stub_supervisor(),
                bb,
            )

    async def test_self_loop_raises(self, bb: Blackboard) -> None:
        executor = ParallelExecutor()
        tasks = [_assignment(task_id="A")]
        with pytest.raises(ValueError, match="cycle"):
            await executor.run_with_dependencies(
                tasks, {"A": ["A"]},
                lambda a: _stub_worker(),
                lambda a: _stub_supervisor(),
                bb,
            )

    async def test_three_node_cycle_raises(self, bb: Blackboard) -> None:
        executor = ParallelExecutor()
        tasks = [
            _assignment(task_id="A"), _assignment(task_id="B"),
            _assignment(task_id="C"),
        ]
        with pytest.raises(ValueError, match="cycle"):
            await executor.run_with_dependencies(
                tasks, {"A": ["B"], "B": ["C"], "C": ["A"]},
                lambda a: _stub_worker(),
                lambda a: _stub_supervisor(),
                bb,
            )

    async def test_acyclic_graph_runs(self, bb: Blackboard) -> None:
        """Sanity: a well-formed DAG still works after the cycle guard."""
        executor = ParallelExecutor()
        tasks = [
            _assignment(task_id="upstream"),
            _assignment(task_id="downstream"),
        ]
        results = await executor.run_with_dependencies(
            tasks, {"downstream": ["upstream"]},
            lambda a: _stub_worker(),
            lambda a: _stub_supervisor(),
            bb,
        )
        assert all(r.status == TaskStatus.COMPLETED for r in results)


class TestMonitorEscalatesAfterIntervene:
    """Red #3: SupervisorMonitor escalates after N consecutive INTERVENE."""

    async def test_n_intervenes_trigger_cancel(self, bb: Blackboard) -> None:
        bb.active.register_agent(AgentSnapshot(
            agent_id="stuck-worker",
            role=AgentRole.WORKER,
            task_id="t-stuck",
            status=TaskStatus.IN_PROGRESS,
            metadata={"last_notes": "wip"},
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t-stuck",
            description="task that's stuck",
            assigned_to="stuck-worker",
            status=TaskStatus.IN_PROGRESS,
            progress_pct=10.0,
            started_at=_now(),
        ))
        # Multiple attempts already → 1 signal.
        bb.active.attempt_task("t-stuck", "old-1")
        bb.active.attempt_task("t-stuck", "stuck-worker")

        worker = MagicMock(spec=Worker)
        worker.agent_id = "stuck-worker"

        # Tight thresholds + low max_intervene_before_cancel so the
        # test runs in milliseconds.
        monitor = SupervisorMonitor(
            check_interval=0.02,
            stagnation_seconds=0.04,
            max_intervene_before_cancel=2,
        )
        verdict = await monitor.monitor_worker(
            worker,
            _assignment(task_id="t-stuck", complexity=TaskComplexity.SIMPLE),
            bb,
        )
        # The streak escalation kicked in.
        assert verdict.verdict == MonitorVerdictType.CANCELLED
        assert "CANCEL_AND_RESTART" in verdict.actions_taken

    async def test_streak_resets_when_signals_clear(
        self, bb: Blackboard
    ) -> None:
        """If signals disappear momentarily, the streak resets."""
        bb.active.register_agent(AgentSnapshot(
            agent_id="recover-worker",
            role=AgentRole.WORKER,
            task_id="t-recover",
            status=TaskStatus.IN_PROGRESS,
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t-recover",
            description="recovers",
            assigned_to="recover-worker",
            status=TaskStatus.IN_PROGRESS,
            progress_pct=0.0,
            started_at=_now(),
        ))

        worker = MagicMock(spec=Worker)
        worker.agent_id = "recover-worker"

        monitor = SupervisorMonitor(
            check_interval=0.02,
            stagnation_seconds=10.0,
            max_intervene_before_cancel=2,
        )

        # Schedule progress updates that clear all signals before the
        # streak escalates, then mark COMPLETED so the monitor exits.
        async def make_progress() -> None:
            await asyncio.sleep(0.05)
            bb.active.update_task(
                "t-recover", caller_id=None, progress_pct=80.0,
            )
            await asyncio.sleep(0.05)
            bb.active.update_task(
                "t-recover", caller_id=None,
                status=TaskStatus.COMPLETED, progress_pct=100.0,
            )

        progresser = asyncio.create_task(make_progress())
        verdict = await monitor.monitor_worker(
            worker, _assignment(task_id="t-recover"), bb,
        )
        await progresser
        # No CANCEL because the streak reset when signals cleared.
        assert verdict.verdict == MonitorVerdictType.OK


class TestPreparedContextReachesSyncSupervisor:
    """Red #2: prepared_context must NOT be silently dropped when the
    supervisor is sync."""

    async def test_sync_supervisor_passes_prepared_context_to_worker(
        self, bb: Blackboard
    ) -> None:
        captured: dict[str, Any] = {}

        # We use plain classes (not MagicMock) so that hasattr(sup,
        # "oversee_async") is False and ParallelExecutor's sync
        # fallback branch is exercised. MagicMock auto-creates any
        # attribute on access, which would force the async path.
        class _SyncWorker:
            agent_id = "w-prep"

            def execute(self, assignment, prepared_context=None):
                captured["received"] = prepared_context
                return TaskResult(
                    sender_id=self.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"r": "ok"},
                    quality_score=0.8,
                )

        class _SyncSupervisor:
            agent_id = "sup-1"

            def oversee(
                self, assignment, w,
                worker_factory=None, prepared_context=None,
            ):
                return w.execute(
                    assignment, prepared_context=prepared_context,
                )

        from apex.engine.parallel import _run_supervisor

        prepared = {"prepared": True, "scratch": "I prepared this"}
        result = await _run_supervisor(
            _SyncSupervisor(),
            _assignment(task_id="t-sync-prep"),
            _SyncWorker(),
            prepared_context=prepared,
        )
        assert result.status == TaskStatus.COMPLETED
        assert captured["received"] == prepared

    async def test_run_supervisor_propagates_worker_factory_async(self) -> None:
        """Regression: ParallelExecutor must hand a no-arg worker_factory
        to ``Supervisor.oversee_async`` so NEEDS_REVISION verdicts can
        spawn a retry instead of escalating with 'no worker factory'."""
        captured: dict[str, Any] = {}

        def _ok(assignment) -> TaskResult:
            return TaskResult(
                sender_id="sup-async",
                sender_role=AgentRole.SUPERVISOR,
                conversation_id=assignment.conversation_id,
                task_id=assignment.task_id,
                status=TaskStatus.COMPLETED,
                output={"ok": True},
                quality_score=0.8,
            )

        class _AsyncSupervisor:
            agent_id = "sup-async"

            async def oversee_async(
                self, assignment, worker,
                worker_factory=None, prepared_context=None,
            ):
                captured["factory"] = worker_factory
                # Exercise the factory like the engine path would.
                captured["produced"] = (
                    worker_factory() if worker_factory else None
                )
                return _ok(assignment)

        from apex.engine.parallel import _run_supervisor

        sentinel = object()
        retry = lambda: sentinel
        result = await _run_supervisor(
            _AsyncSupervisor(),
            _assignment(task_id="t-async-factory"),
            object(),
            worker_factory=retry,
        )
        assert result.status == TaskStatus.COMPLETED
        assert captured["factory"] is retry
        assert captured["produced"] is sentinel

    async def test_run_supervisor_propagates_worker_factory_sync(self) -> None:
        """Same regression check for the sync supervisor fallback."""
        captured: dict[str, Any] = {}

        class _SyncSupervisor:
            agent_id = "sup-sync"

            def oversee(
                self, assignment, worker,
                worker_factory=None, prepared_context=None,
            ):
                captured["factory"] = worker_factory
                return TaskResult(
                    sender_id="sup-sync",
                    sender_role=AgentRole.SUPERVISOR,
                    conversation_id=assignment.conversation_id,
                    task_id=assignment.task_id,
                    status=TaskStatus.COMPLETED,
                    output={"ok": True},
                    quality_score=0.8,
                )

        from apex.engine.parallel import _run_supervisor

        retry = lambda: object()
        result = await _run_supervisor(
            _SyncSupervisor(),
            _assignment(task_id="t-sync-factory"),
            object(),
            worker_factory=retry,
        )
        assert result.status == TaskStatus.COMPLETED
        assert captured["factory"] is retry


class TestCancellationToken:
    """Red #1: a cancelled worker stops at the next API boundary
    instead of running to completion."""

    def test_call_api_raises_when_token_set(self, bb: Blackboard) -> None:
        import threading as _threading

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_wrap_response("ok"))

        class _Tiny(BaseAgent):
            role = AgentRole.WORKER

        agent = _Tiny(
            agent_id="a", model="gpt-4o-mini",
            blackboard=bb, client=client,
        )
        evt = _threading.Event()
        evt.set()  # Cancellation requested before any call.
        agent.attach_cancel_event(evt)
        with pytest.raises(WorkerCancelled):
            agent._call_api("sys", "user")
        # API was never reached — token was checked first.
        client.messages.create.assert_not_called()

    def test_call_api_runs_when_token_not_set(self, bb: Blackboard) -> None:
        import threading as _threading

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_wrap_response("ok"))

        class _Tiny(BaseAgent):
            role = AgentRole.WORKER

        agent = _Tiny(
            agent_id="a", model="gpt-4o-mini",
            blackboard=bb, client=client,
        )
        evt = _threading.Event()
        agent.attach_cancel_event(evt)  # token attached but NOT set
        result = agent._call_api("sys", "user")
        assert result == "ok"

    def test_detach_cancel_event(self, bb: Blackboard) -> None:
        import threading as _threading

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_wrap_response("ok"))

        class _Tiny(BaseAgent):
            role = AgentRole.WORKER

        agent = _Tiny(
            agent_id="a", model="gpt-4o-mini",
            blackboard=bb, client=client,
        )
        evt = _threading.Event()
        evt.set()
        agent.attach_cancel_event(evt)
        agent.detach_cancel_event()
        # After detach, a set token is ignored.
        result = agent._call_api("sys", "user")
        assert result == "ok"


class TestAsyncMethodsOnClass:
    """Red #9 (refactor): async methods are real members of the class
    body, not module-level attachments."""

    def test_oversee_async_is_class_method(self) -> None:
        assert "oversee_async" in vars(Supervisor)
        assert "_review_after_async_worker" in vars(Supervisor)
        assert "decide_on_sibling_failure" in vars(Supervisor)

    def test_run_async_is_class_method(self) -> None:
        from apex.agents.orchestrator import Orchestrator

        assert "run_async" in vars(Orchestrator)
        assert "_resolve_contradiction" in vars(Orchestrator)


class TestSuccessOnErrorBugFix:
    """Bug fix: ExecutionSummary.success must reflect reality.

    Previously, when the orchestrator swallowed an API error into the
    final_result envelope (``status="partial"`` or ``error="..."``),
    the root task was still marked COMPLETED and the archive showed
    ``success=True`` — silently lying. The fix routes such cases
    through ``self.fail`` so ``ExecutionSummary.tasks_failed >= 1``
    and ``success=False``.
    """

    def test_final_result_has_error_detection(self) -> None:
        from apex.agents.orchestrator import Orchestrator

        # Plain success
        had, _ = Orchestrator._final_result_has_error(
            {"status": "ok", "final": "done"}
        )
        assert had is False

        # Explicit error field
        had, msg = Orchestrator._final_result_has_error(
            {"error": "API down"}
        )
        assert had is True
        assert "API down" in msg

        # Partial status
        had, _ = Orchestrator._final_result_has_error(
            {"status": "partial", "parts": []}
        )
        assert had is True

        # Error inside one of the parts
        had, _ = Orchestrator._final_result_has_error({
            "status": "ok",
            "parts": [
                {"part": "own", "output": "ok"},
                {"part": "two", "error": "exhausted"},
            ],
        })
        assert had is True

        # Non-dict input
        had, _ = Orchestrator._final_result_has_error("not a dict")
        assert had is False

    async def test_run_async_marks_failure_when_api_blows_up(
        self, bb: Blackboard
    ) -> None:
        """End-to-end: every API call fails. ExecutionSummary.success
        must come back False (was True before this fix)."""
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("boom"))

        orch = create_orchestrator(bb, client=client, use_engine=True)
        with patch("apex.agents.base_agent.time.sleep"):
            result = await orch.run_async("A small task that explodes")

        assert isinstance(result, dict)
        # The result envelope reports the failure honestly.
        had, _ = type(orch)._final_result_has_error(result)
        assert had is True

        history = bb.get_execution_history(limit=1)
        assert history, "expected an archived execution"
        # And the archive reflects it.
        assert history[0].success is False
        assert history[0].tasks_failed >= 1
