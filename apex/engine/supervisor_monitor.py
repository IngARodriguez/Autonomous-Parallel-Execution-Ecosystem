"""Active monitoring — the supervisor's "olfato" for trouble.

A :class:`SupervisorMonitor` runs concurrently with a worker.
Periodically it inspects the worker's state on the blackboard and
surfaces *signals* (stagnant progress, vague status notes, multiple
attempts, time-vs-complexity overrun). When the signals add up to
high confidence of failure, the monitor declares the worker
``CANCELLED`` so the supervisor can spin up a replacement *before*
the worker actually fails.

The monitor never invokes the model itself; it uses a simple,
deterministic heuristic over the signals it observes. This keeps it
cheap (it runs on a 3-second cadence by default) and predictable in
tests.
"""

from __future__ import annotations

import asyncio
import time
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import TaskComplexity, TaskStatus
from apex.core.messages import TaskAssignment
from apex.memory import Blackboard


class ProactiveAction(str, Enum):
    """What the monitor recommends when trouble is suspected."""

    WAIT = "WAIT"
    INTERVENE = "INTERVENE"
    REDIRECT = "REDIRECT"
    CANCEL_AND_RESTART = "CANCEL_AND_RESTART"


class MonitorVerdictType(str, Enum):
    """Outcome of a monitoring run."""

    OK = "OK"
    TROUBLED = "TROUBLED"
    CANCELLED = "CANCELLED"


class TroubleAssessment(BaseModel):
    """Aggregated view of the signals the monitor observed."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    signals: list[str] = Field(default_factory=list)
    confidence_of_failure: float = Field(default=0.0, ge=0.0, le=1.0)
    likely_cause: str = Field(default="")
    suggested_action: str = Field(default="")


class MonitorVerdict(BaseModel):
    """Final report from :meth:`SupervisorMonitor.monitor_worker`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    verdict_id: str = Field(default_factory=lambda: str(uuid4()))
    worker_id: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    verdict: MonitorVerdictType = Field(default=MonitorVerdictType.OK)
    actions_taken: list[str] = Field(default_factory=list)
    final_recommendation: str = Field(default="")


# ---------------------------------------------------------------------------
# Heuristic thresholds — extracted as constants so tests can tune them.
# ---------------------------------------------------------------------------

#: How long without a progress_pct change before we flag stagnation.
STAGNATION_SECONDS: float = 30.0

#: Notes strictly shorter than this are flagged as "vague updates".
SHORT_NOTES_THRESHOLD: int = 10

#: Per-complexity time budgets (seconds). Beyond these and still in
#: progress, the monitor flags slow execution.
COMPLEXITY_BUDGETS: dict[TaskComplexity, float] = {
    TaskComplexity.TRIVIAL: 30.0,
    TaskComplexity.SIMPLE: 60.0,
    TaskComplexity.MODERATE: 180.0,
    TaskComplexity.COMPLEX: 600.0,
    TaskComplexity.CRITICAL: 1200.0,
}

#: Confidence at or above this triggers a non-WAIT action.
TROUBLE_CONFIDENCE_THRESHOLD: float = 0.7

#: Confidence at or above this triggers CANCEL_AND_RESTART.
CANCEL_CONFIDENCE_THRESHOLD: float = 0.9

#: Fail-safe: after this many consecutive INTERVENE-grade ticks, the
#: monitor escalates to ``CANCEL_AND_RESTART`` even if confidence
#: hasn't reached :data:`CANCEL_CONFIDENCE_THRESHOLD`. Without this,
#: a worker that's *consistently* troubled (3 signals stuck at
#: confidence 0.75) keeps the monitor in an infinite loop.
MAX_INTERVENE_BEFORE_CANCEL: int = 5


class SupervisorMonitor:
    """Polls a worker's blackboard state and reports trouble early.

    Designed to be launched in parallel with the worker via
    :func:`asyncio.gather` / :func:`asyncio.wait`. The monitor exits
    when the task reaches a terminal status, when the agent disappears,
    or when it itself decides to cancel the worker.
    """

    def __init__(
        self,
        check_interval: float = 3.0,
        stagnation_seconds: float = STAGNATION_SECONDS,
        max_intervene_before_cancel: int = MAX_INTERVENE_BEFORE_CANCEL,
    ) -> None:
        if check_interval <= 0:
            raise ValueError("check_interval must be positive")
        if max_intervene_before_cancel < 1:
            raise ValueError("max_intervene_before_cancel must be >= 1")
        self.check_interval: float = check_interval
        self.stagnation_seconds: float = stagnation_seconds
        self.max_intervene_before_cancel: int = max_intervene_before_cancel

    async def monitor_worker(
        self,
        worker: Any,
        assignment: TaskAssignment,
        blackboard: Blackboard,
        coordinator: Any = None,
    ) -> MonitorVerdict:
        """Run until the worker finishes or gets cancelled.

        ``coordinator`` is accepted for API parity with
        the spec but not currently used — the monitor's heuristic is
        deterministic and does not need an LLM call. Adding one is a
        future enhancement that wouldn't change this signature.
        """
        del coordinator  # reserved for future LLM-based assessment
        worker_id = getattr(worker, "agent_id", "unknown")
        start_time = time.monotonic()
        last_progress: Optional[float] = None
        last_progress_at: float = start_time
        actions: list[str] = []
        intervene_streak: int = 0

        while True:
            await asyncio.sleep(self.check_interval)
            now = time.monotonic()

            task = blackboard.active.get_task(assignment.task_id)
            agent = blackboard.active.get_agent(worker_id)
            if task is None or agent is None:
                # The worker is gone — either finished and the
                # snapshot was reset, or hit a non-blackboard exit.
                return MonitorVerdict(
                    worker_id=worker_id,
                    task_id=assignment.task_id,
                    verdict=MonitorVerdictType.OK,
                    actions_taken=actions,
                    final_recommendation="task off the blackboard",
                )

            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return MonitorVerdict(
                    worker_id=worker_id,
                    task_id=assignment.task_id,
                    verdict=MonitorVerdictType.OK
                    if task.status == TaskStatus.COMPLETED
                    else MonitorVerdictType.TROUBLED,
                    actions_taken=actions,
                    final_recommendation=f"task ended with {task.status.value}",
                )

            signals = self._collect_signals(
                task=task,
                agent=agent,
                assignment=assignment,
                blackboard=blackboard,
                started_at=start_time,
                now=now,
                last_progress=last_progress,
                last_progress_at=last_progress_at,
            )

            # Update progress tracking even when we don't act.
            if last_progress != task.progress_pct:
                last_progress = task.progress_pct
                last_progress_at = now

            if not signals:
                # No trouble this tick — break the streak.
                intervene_streak = 0
                continue

            assessment = self._smell_trouble(signals, assignment)
            if assessment.confidence_of_failure < TROUBLE_CONFIDENCE_THRESHOLD:
                intervene_streak = 0
                continue

            action = self._decide_proactive_action(assessment)
            if action == ProactiveAction.WAIT:
                intervene_streak = 0
                continue

            actions.append(action.value)
            if action == ProactiveAction.CANCEL_AND_RESTART:
                return MonitorVerdict(
                    worker_id=worker_id,
                    task_id=assignment.task_id,
                    verdict=MonitorVerdictType.CANCELLED,
                    actions_taken=actions,
                    final_recommendation=assessment.suggested_action,
                )

            # INTERVENE / REDIRECT — record and keep monitoring, but
            # count consecutive ticks. After enough of them in a row
            # we escalate to CANCEL_AND_RESTART so the monitor never
            # spins forever on a "consistently troubled" worker.
            intervene_streak += 1
            if intervene_streak >= self.max_intervene_before_cancel:
                actions.append(ProactiveAction.CANCEL_AND_RESTART.value)
                return MonitorVerdict(
                    worker_id=worker_id,
                    task_id=assignment.task_id,
                    verdict=MonitorVerdictType.CANCELLED,
                    actions_taken=actions,
                    final_recommendation=(
                        f"escalated after {intervene_streak} consecutive "
                        "INTERVENE ticks: " + assessment.suggested_action
                    ),
                )

    # ------------------------------------------------------------------
    # Signal collection
    # ------------------------------------------------------------------
    def _collect_signals(
        self,
        *,
        task: Any,
        agent: Any,
        assignment: TaskAssignment,
        blackboard: Blackboard,
        started_at: float,
        now: float,
        last_progress: Optional[float],
        last_progress_at: float,
    ) -> list[str]:
        signals: list[str] = []

        # 1. Stagnation
        if (
            last_progress is not None
            and task.progress_pct == last_progress
            and now - last_progress_at >= self.stagnation_seconds
        ):
            signals.append(
                f"progress stagnated at {task.progress_pct:.1f}% "
                f"for {now - last_progress_at:.0f}s"
            )

        # 2. Vague updates
        notes = (
            agent.metadata.get("last_notes")
            if isinstance(agent.metadata, dict) else None
        )
        if isinstance(notes, str):
            stripped = notes.strip()
            if 0 < len(stripped) < SHORT_NOTES_THRESHOLD:
                signals.append(f"updates are too short: {notes!r}")

        # 3. Multiple attempts already used
        attempts = blackboard.active.get_attempts(assignment.task_id)
        if attempts > 1:
            signals.append(f"already retried {attempts - 1} time(s)")

        # 4. Excessive elapsed vs complexity budget
        budget = COMPLEXITY_BUDGETS.get(assignment.complexity, 180.0)
        elapsed = now - started_at
        if elapsed > budget and task.status == TaskStatus.IN_PROGRESS:
            signals.append(
                f"slow for {assignment.complexity.value}: "
                f"{elapsed:.0f}s > {budget:.0f}s"
            )

        return signals

    @staticmethod
    def _smell_trouble(
        signals: list[str],
        assignment: TaskAssignment,
    ) -> TroubleAssessment:
        """Combine signals into a confidence score.

        The base rate per signal is 0.25; we cap at 1.0. This is
        intentionally simple — a single weak signal won't trip the
        action threshold (0.7), but two or three together will.
        """
        if not signals:
            return TroubleAssessment(
                signals=[], confidence_of_failure=0.0,
                likely_cause="", suggested_action="(no signals)",
            )
        confidence = min(1.0, 0.25 * len(signals))
        likely = signals[0]
        if confidence >= CANCEL_CONFIDENCE_THRESHOLD:
            suggestion = (
                "cancel and restart with sharper instructions; "
                "this run is unlikely to recover"
            )
        elif confidence >= TROUBLE_CONFIDENCE_THRESHOLD:
            suggestion = (
                "intervene now: tell the worker explicitly what to fix"
            )
        else:
            suggestion = "keep watching"
        return TroubleAssessment(
            signals=list(signals),
            confidence_of_failure=confidence,
            likely_cause=likely,
            suggested_action=suggestion,
        )

    @staticmethod
    def _decide_proactive_action(
        assessment: TroubleAssessment,
    ) -> ProactiveAction:
        """Map confidence to a concrete action."""
        if assessment.confidence_of_failure >= CANCEL_CONFIDENCE_THRESHOLD:
            return ProactiveAction.CANCEL_AND_RESTART
        if assessment.confidence_of_failure >= TROUBLE_CONFIDENCE_THRESHOLD:
            return ProactiveAction.INTERVENE
        return ProactiveAction.WAIT


__all__ = [
    "CANCEL_CONFIDENCE_THRESHOLD",
    "COMPLEXITY_BUDGETS",
    "MAX_INTERVENE_BEFORE_CANCEL",
    "MonitorVerdict",
    "MonitorVerdictType",
    "ProactiveAction",
    "SHORT_NOTES_THRESHOLD",
    "STAGNATION_SECONDS",
    "SupervisorMonitor",
    "TROUBLE_CONFIDENCE_THRESHOLD",
    "TroubleAssessment",
]
