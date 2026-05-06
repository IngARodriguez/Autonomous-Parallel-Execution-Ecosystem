"""The Supervisor — project manager for one task.

The supervisor does not execute task content. It coordinates,
intervenes, and certifies the worker's result. The anti-loop fuse is
respected here too: a supervisor will never spawn a fourth worker for
the same task — once
:data:`apex.memory.ActiveMemory.MAX_ATTEMPTS` is reached it escalates.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, Optional

from apex.agents.base_agent import BaseAgent
from apex.agents.exceptions import AgentAPIError
from apex.core.enums import AgentRole, TaskStatus
from apex.core.messages import (
    Intervention,
    TaskAssignment,
    TaskResult,
)
from apex.core.messages import InterventionType
from apex.engine import (
    DecisionCoordinator,
    EvalRecommendation,
    MonitorVerdictType,
    SelfEvaluation,
    SiblingFailureDecision,
    SupervisorEvaluation,
    SupervisorMonitor,
    SupervisorVerdict,
)

SUPERVISOR_SYSTEM_PROMPT = (
    "You are an APEX project manager. You do not produce the deliverable "
    "yourself; you ensure the deliverable is right. Be terse, direct, "
    "and decisive. When asked yes/no, reply with JSON: "
    '{"verdict": "yes"|"no", "reason": "<short>"}.'
)

REVIEW_PROMPT_TEMPLATE = (
    "TASK\n{description}\n\n"
    "EXPECTED OUTPUT\n{expected}\n\n"
    "WORKER RESULT\n{result}\n\n"
    "Does the worker result fulfil the expected output? "
    'Reply with JSON: {{"verdict": "yes"|"no", "reason": "<short>"}}.'
)


# A worker_factory creates a fresh Worker for a retry. The supervisor
# does not import :class:`Worker` directly so this hook can also feed
# in mocks during tests.
WorkerFactory = Callable[[], Any]


def _malformed_self_eval_fallback(result: TaskResult) -> SelfEvaluation:
    """Synthetic ``ASK_SUPERVISOR`` self-eval for malformed inputs.

    When a worker emits a ``self_evaluation`` field that does not match
    the schema, we cannot trust whatever recommendation it intended. The
    safe default is to treat it as if the worker had asked the
    supervisor to take a look — that triggers the early-intervene path
    instead of silently letting a possibly-broken result through. The
    sender_id/task_id are best-effort; the field that matters for the
    supervisor's branching is ``recommendation``.
    """
    return SelfEvaluation(
        task_id=result.task_id or "unknown",
        agent_id=result.sender_id or "unknown",
        result_summary="(self-evaluation could not be parsed)",
        confidence_score=0.4,
        quality_assessment=(
            "Worker emitted a self_evaluation field but its shape did "
            "not match the schema; falling back to ASK_SUPERVISOR."
        ),
        recommendation=EvalRecommendation.ASK_SUPERVISOR,
    )


def _augment_assignment_for_retry(
    assignment: TaskAssignment,
    retry_context: dict[str, Any],
) -> TaskAssignment:
    """Return a copy of ``assignment`` with ``retry_context`` merged into
    its ``context`` dict.

    This is how supervisor feedback propagates to the retry worker:
    the engine path puts the gaps it identified under
    ``supervisor_feedback`` so :meth:`Worker._execute_task` can
    surface them in the next prompt as a ``PRIOR SUPERVISOR
    FEEDBACK`` block. Without this, retries would re-run with the
    original assignment and reproduce the rejected output.

    The original ``assignment`` is not mutated — :class:`TaskAssignment`
    is ``frozen`` so we use ``model_copy`` to produce a new instance.
    """
    if not retry_context:
        return assignment
    merged = dict(assignment.context or {})
    merged.update(retry_context)
    return assignment.model_copy(update={"context": merged})


class Supervisor(BaseAgent):
    """A coordinating agent that owns one task's quality.

    The supervisor's main loop is in :meth:`oversee`. It accepts the
    initial worker plus an optional ``worker_factory`` for retries; if
    no factory is supplied the supervisor cannot retry and escalates
    on the first bad result.

    With a :class:`apex.engine.DecisionCoordinator` injected, the
    supervisor delegates the verdict to the engine
    (:meth:`DecisionCoordinator.supervisor_review`) and acts on the
    returned :class:`SupervisorVerdict`. Without one it uses the
    Phase 3 yes/no review.
    """

    role = AgentRole.SUPERVISOR

    def __init__(
        self,
        *,
        coordinator: Optional[DecisionCoordinator] = None,
        red_team_factory: Optional[Callable[[], Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._coordinator: Optional[DecisionCoordinator] = coordinator
        # Phase 10.2: when supplied, this factory builds a ``RedTeam``
        # for one review pass after the supervisor APPROVES. A red-team
        # rejection routes back through the existing NEEDS_REVISION
        # path so the ``MAX_ATTEMPTS=3`` fuse still bounds the loop.
        # ``None`` (the default) preserves the legacy single-reviewer
        # flow exactly — the 409-test suite stays green.
        self._red_team_factory: Optional[Callable[[], Any]] = red_team_factory

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def oversee(
        self,
        assignment: TaskAssignment,
        worker: Any,
        worker_factory: Optional[WorkerFactory] = None,
        prepared_context: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        """Run the worker, review its result, retry within attempt cap.

        ``prepared_context`` (Phase 5) is forwarded to the worker so
        any preparation done while waiting for upstream tasks reaches
        the worker's prompt. The retry path also propagates it.
        """
        task_id = assignment.task_id
        max_attempts = self.blackboard.active.MAX_ATTEMPTS

        # Associate the supervisor snapshot with the task it owns.
        self.checkin(task_id, assignment.description, assignment.complexity)

        # Phase 2: surface guidance from institutional memory.
        guidance = self.blackboard.supervisor_guide_worker(
            self.agent_id, assignment.description, assignment.complexity
        )
        if guidance:
            self._logger.info("institutional guidance available")

        last_result: Optional[TaskResult] = None
        # Only the first attempt receives the prepared_context — retries
        # are fresh starts driven by the supervisor's intervention.
        first_attempt_context: Optional[dict[str, Any]] = prepared_context
        # The assignment fed to the worker on each iteration. Starts as
        # the original; after an intervention the supervisor enriches
        # ``current_assignment.context`` with ``supervisor_feedback`` so
        # the next worker actually sees what was wrong with the previous
        # attempt — without this propagation the retry would re-produce
        # the same flaws and waste an attempt slot.
        current_assignment: TaskAssignment = assignment
        while True:
            # Run the worker once.
            if first_attempt_context is not None:
                result = worker.execute(
                    current_assignment, prepared_context=first_attempt_context,
                )
                first_attempt_context = None
            else:
                result = worker.execute(current_assignment)
            last_result = result

            # Worker hit the anti-loop fuse — propagate up immediately.
            if (
                result.status == TaskStatus.FAILED
                and isinstance(result.output, dict)
                and result.output.get("reason") == "MAX_ATTEMPTS_REACHED"
            ):
                return self._escalate(
                    current_assignment,
                    reason="MAX_ATTEMPTS_REACHED",
                    last_result=result,
                )

            # Engine-driven review (Phase 4) when a coordinator is wired in.
            if self._coordinator is not None:
                final, next_worker, retry_context = self._engine_review(
                    assignment=current_assignment,
                    worker=worker,
                    result=result,
                    worker_factory=worker_factory,
                    max_attempts=max_attempts,
                )
                if final is not None:
                    return final
                if next_worker is not None:
                    worker = next_worker
                    if retry_context:
                        current_assignment = _augment_assignment_for_retry(
                            current_assignment, retry_context,
                        )
                    continue
                # Defensive: no final, no new worker — escalate to avoid
                # an infinite loop.
                return self._escalate(
                    assignment,
                    reason="engine review returned no actionable outcome",
                    last_result=result,
                )

            # Legacy review (Phase 3).
            try:
                accepted = self._review_result(result, current_assignment)
            except AgentAPIError as exc:
                self._logger.warning(f"review failed: {exc}")
                accepted = result.status == TaskStatus.COMPLETED

            if accepted:
                self.record_decision(
                    task_id=task_id,
                    decision_type="COMPLETE",
                    reasoning="Supervisor accepted worker result",
                    context={"quality_score": result.quality_score},
                )
                return result

            # Result not accepted. Can we retry?
            attempts_used = self.blackboard.active.get_attempts(task_id)
            if attempts_used >= max_attempts or worker_factory is None:
                return self._escalate(
                    current_assignment,
                    reason=(
                        "max attempts reached"
                        if attempts_used >= max_attempts
                        else "no worker factory available for retry"
                    ),
                    last_result=result,
                )

            # Intervene on the failing worker, then spin up a fresh one.
            # The legacy path has no structured ``gaps`` from an
            # evaluator, so the retry context is just a generic flag —
            # enough for the worker to know "your previous attempt was
            # rejected" without making up specific feedback.
            self._intervene(worker, current_assignment, bad_result=result)
            new_worker = worker_factory()
            self._reassign_task(task_id, new_worker.agent_id)
            worker = new_worker
            current_assignment = _augment_assignment_for_retry(
                current_assignment,
                {
                    "supervisor_feedback": [
                        "Previous attempt was rejected by the supervisor. "
                        "Re-read the task and address it more thoroughly."
                    ],
                    "previous_attempt_failed": True,
                },
            )

        # Unreachable, but keeps mypy happy.
        return last_result  # pragma: no cover

    # ------------------------------------------------------------------
    # Review
    # ------------------------------------------------------------------
    def _review_result(
        self,
        result: TaskResult,
        assignment: TaskAssignment,
    ) -> bool:
        """Ask the model whether ``result`` satisfies ``assignment``."""
        if result.status == TaskStatus.FAILED:
            return False
        if result.status == TaskStatus.DELEGATED:
            # Delegation is a legitimate outcome — accept it; the
            # orchestrator will pick up the subtasks.
            return True

        prompt = REVIEW_PROMPT_TEMPLATE.format(
            description=assignment.description,
            expected=assignment.expected_output,
            result=result.output,
        )
        response = self._call_api(
            system_prompt=SUPERVISOR_SYSTEM_PROMPT,
            user_message=prompt,
            include_history=False,
        )
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            # Conservative default: a result we can't review is not approved.
            return False
        verdict = str(parsed.get("verdict", "")).lower().strip()
        return verdict.startswith("y")  # "yes" / "yeah" / etc.

    # ------------------------------------------------------------------
    # Intervention
    # ------------------------------------------------------------------
    def _intervene(
        self,
        worker: Any,
        assignment: TaskAssignment,
        bad_result: Optional[TaskResult] = None,
        gaps: Optional[list[str]] = None,
    ) -> Intervention:
        """Send an :class:`Intervention` message and log it as a decision.

        The Phase 3 implementation does not yet plug into the message
        bus — the intervention is logged and recorded; the next worker
        instance receives the corrective context through the next
        :class:`TaskAssignment`. We still construct the message so the
        bus can pick it up in later phases without changing this code.
        """
        notes = (
            f"Result rejected. Status={bad_result.status if bad_result else 'unknown'}; "
            f"output preview={str(bad_result.output)[:120] if bad_result else 'n/a'}"
        )
        if gaps:
            instructions = (
                "Previous attempt did not satisfy the expected output. "
                "Specifically address: " + "; ".join(gaps[:5])
            )
        else:
            instructions = (
                "Previous attempt did not satisfy the expected output. "
                "Re-read the task and retry with stricter adherence."
            )
        message = Intervention(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=getattr(worker, "agent_id", None),
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            intervention_type=InterventionType.REDIRECT,
            new_instructions=instructions,
            urgency="HIGH",
            metadata={"notes": notes, "gaps": list(gaps or [])},
        )
        self.record_decision(
            task_id=assignment.task_id,
            decision_type="INTERVENE",
            reasoning="Worker result did not pass review",
            context={
                "intervention_id": message.id,
                "rejected_status": (
                    bad_result.status.value if bad_result else None
                ),
            },
        )
        self._logger.warning(f"intervened on task {assignment.task_id}")
        return message

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _reassign_task(self, task_id: str, new_assignee: str) -> None:
        """Point the task's ``assigned_to`` at the freshly-created worker.

        Without this, the new worker would not be able to call
        :meth:`fail` / :meth:`complete` on its own task — those methods
        validate ownership.
        """
        try:
            self.blackboard.active.supervisor_approve_update(
                self.agent_id, task_id, assigned_to=new_assignee
            )
        except (KeyError, PermissionError) as exc:
            self._logger.warning(
                f"could not reassign task {task_id} to {new_assignee}: {exc}"
            )

    def _engine_review(
        self,
        *,
        assignment: TaskAssignment,
        worker: Any,
        result: TaskResult,
        worker_factory: Optional[WorkerFactory],
        max_attempts: int,
    ) -> tuple[Optional[TaskResult], Optional[Any], dict[str, Any]]:
        """Engine-driven review path.

        Returns ``(final, next_worker, retry_context)``:

        * ``(TaskResult, None, {})`` — the loop returns ``TaskResult``.
        * ``(None, Worker, retry_context)`` — the loop replaces
          ``worker`` with ``next_worker`` *and* enriches the assignment
          via :func:`_augment_assignment_for_retry` so the new worker
          actually sees the supervisor's gaps. ``retry_context`` is
          empty when there is no actionable feedback.
        """
        coordinator = self._coordinator
        assert coordinator is not None  # narrowed for type checkers

        # Extract the worker's self-evaluation if it embedded one.
        worker_self_eval = self._extract_self_eval(result)

        # Early intervention — the worker self-flagged trouble. We
        # intervene proactively as well as letting the formal review
        # run; the verdict drives the actual retry decision.
        if worker_self_eval is not None and worker_self_eval.recommendation in (
            EvalRecommendation.DELIVER_WITH_CAVEAT,
            EvalRecommendation.ASK_SUPERVISOR,
        ):
            self._intervene(worker, assignment, bad_result=result)
            self.record_decision(
                task_id=assignment.task_id,
                decision_type="INTERVENE",
                reasoning=(
                    "Worker self-evaluation flagged uncertainty "
                    f"({worker_self_eval.recommendation.value})"
                ),
                context={"early_intervention": True},
            )

        evaluation = coordinator.supervisor_review(
            task_description=assignment.description,
            expected_output=assignment.expected_output,
            worker_result=(
                result.output if isinstance(result.output, dict) else {}
            ),
            worker_eval=worker_self_eval,
            supervisor_id=self.agent_id,
            task_id=assignment.task_id,
            api_caller=self._engine_api_caller(),
        )

        verdict = evaluation.verdict

        if verdict == SupervisorVerdict.APPROVED:
            # Phase 10.2 — Red Team adversarial second pass.
            # If a red-team factory is wired in, run it on the
            # already-approved output. A REJECTED verdict flips us
            # back to NEEDS_REVISION with the red-team findings as
            # gaps; the existing retry path then handles the rest
            # (subject to MAX_ATTEMPTS=3).
            if self._red_team_factory is not None:
                # Phase 12 — pass the current attempt count so the
                # Red Team's leniency on the final attempt kicks in.
                attempts_so_far = self.blackboard.active.get_attempts(
                    assignment.task_id
                )
                red_team_eval = self._run_red_team(
                    assignment=assignment,
                    worker_output=(
                        result.output if isinstance(result.output, dict) else {}
                    ),
                    attempt_number=attempts_so_far,
                    max_attempts=max_attempts,
                )
                if (
                    red_team_eval is not None
                    and red_team_eval.verdict.value == "REJECTED"
                ):
                    self._logger.warning(
                        f"red-team REJECTED task {assignment.task_id} "
                        f"with {len(red_team_eval.findings)} finding(s); "
                        "routing through NEEDS_REVISION"
                    )
                    self.record_decision(
                        task_id=assignment.task_id,
                        decision_type="RED_TEAM_REJECT",
                        reasoning=red_team_eval.summary
                        or "Red team flagged blocking issues",
                        context={
                            "findings": [
                                f.model_dump(mode="json")
                                for f in red_team_eval.findings
                            ],
                            "red_team_confidence": red_team_eval.confidence_score,
                        },
                    )
                    # Merge red-team gaps with whatever the supervisor
                    # had (usually empty on an APPROVED). Use the same
                    # ``supervisor_feedback`` key the worker prompt
                    # already understands so the retry sees the gaps
                    # under the dedicated PRIOR SUPERVISOR FEEDBACK
                    # block, not buried in CONTEXT.
                    merged_gaps = list(evaluation.gaps) + (
                        red_team_eval.gaps_for_supervisor_retry()
                    )
                    flipped_verdict = SupervisorVerdict.NEEDS_REVISION
                    # Fall through to the NEEDS_REVISION branch below
                    # by re-binding ``verdict`` and ``evaluation``.
                    evaluation = evaluation.model_copy(
                        update={
                            "verdict": flipped_verdict,
                            "gaps": merged_gaps,
                            "meets_requirements": False,
                        }
                    )
                    verdict = flipped_verdict

            if verdict == SupervisorVerdict.APPROVED:
                self.record_decision(
                    task_id=assignment.task_id,
                    decision_type="COMPLETE",
                    reasoning="Supervisor approved worker result",
                    context={"quality_score": evaluation.quality_score},
                )
                return result, None, {}

        if verdict in (
            SupervisorVerdict.NEEDS_REVISION,
            SupervisorVerdict.REJECT_AND_RETRY,
        ):
            attempts_used = self.blackboard.active.get_attempts(
                assignment.task_id
            )
            if attempts_used >= max_attempts or worker_factory is None:
                return (
                    self._escalate(
                        assignment,
                        reason=(
                            "max attempts reached"
                            if attempts_used >= max_attempts
                            else "no worker factory; cannot retry"
                        ),
                        last_result=result,
                    ),
                    None,
                    {},
                )
            gaps_for_retry = list(evaluation.gaps or [])
            self._intervene(
                worker, assignment, bad_result=result,
                gaps=(
                    gaps_for_retry
                    if verdict == SupervisorVerdict.NEEDS_REVISION
                    else None
                ),
            )
            new_worker = worker_factory()
            self._reassign_task(assignment.task_id, new_worker.agent_id)
            # Retry context for the next iteration: the gaps the
            # supervisor just identified, the verdict, and a flag the
            # worker can branch on. Empty list when REJECT_AND_RETRY
            # without gaps — the worker still gets the verdict.
            retry_context: dict[str, Any] = {
                "supervisor_feedback": gaps_for_retry,
                "supervisor_verdict": verdict.value,
                "previous_attempt_failed": True,
            }
            return None, new_worker, retry_context

        # ESCALATE (or any unknown verdict, defensively).
        return (
            self._escalate(
                assignment,
                reason=f"supervisor verdict={verdict.value}",
                last_result=result,
            ),
            None,
            {},
        )

    def _run_red_team(
        self,
        *,
        assignment: TaskAssignment,
        worker_output: dict[str, Any],
        attempt_number: int = 1,
        max_attempts: int = 3,
    ) -> Optional[Any]:
        """Run a single Red Team review pass on an APPROVED output.

        Returns the :class:`RedTeamEvaluation` produced by the agent,
        or ``None`` when red-team construction itself fails (logged
        as a warning; the supervisor falls back to its own APPROVED
        verdict — failing-open here is intentional, see
        ``RedTeam.review`` for the rationale).

        Phase 12 ``attempt_number`` / ``max_attempts``: forwarded to
        the Red Team prompt so its bias adapts across iterations.
        On the final attempt the prompt asks for APPROVED-with-caveat
        unless a finding is genuinely critical/high severity, avoiding
        the ESCALATE spiral on token-budget-bound tasks.
        """
        factory = self._red_team_factory
        if factory is None:
            return None
        try:
            agent = factory()
        except Exception as exc:  # noqa: BLE001 — observability path
            self._logger.warning(
                f"red-team factory raised: {exc!r}; skipping red-team review"
            )
            return None

        try:
            return agent.review(
                assignment,
                worker_output,
                attempt_number=attempt_number,
                max_attempts=max_attempts,
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(
                f"red-team agent raised: {exc!r}; skipping red-team review"
            )
            return None

    @staticmethod
    def _extract_self_eval(result: TaskResult) -> Optional[SelfEvaluation]:
        """Pull the worker's :class:`SelfEvaluation` out of the result envelope.

        Three outcomes:

        * ``None`` — the worker truly did not self-evaluate (legacy
          Phase 3 path or non-engine flow). Supervisor proceeds to its
          formal review without an early-intervene branch.
        * Valid :class:`SelfEvaluation` — used as the worker's own
          recommendation.
        * **Defensive fallback** when the worker DID emit a
          ``self_evaluation`` field but the shape is wrong: we assume
          ``ASK_SUPERVISOR`` (worst-case-honest) so the early-intervene
          path still triggers. Without this, a malformed self-eval
          would silently bypass the honesty signal.
        """
        if not isinstance(result.output, dict):
            return None
        if "self_evaluation" not in result.output:
            return None
        raw = result.output.get("self_evaluation")
        if isinstance(raw, dict):
            try:
                return SelfEvaluation.model_validate(raw)
            except Exception:  # noqa: BLE001 — fall through to fallback
                pass
        return _malformed_self_eval_fallback(result)

    def _escalate(
        self,
        assignment: TaskAssignment,
        reason: str,
        last_result: Optional[TaskResult] = None,
    ) -> TaskResult:
        """Bubble the failure upwards as a FAILED :class:`TaskResult`."""
        self.record_decision(
            task_id=assignment.task_id,
            decision_type="ESCALATE",
            reasoning=reason,
            context={
                "attempts_used": self.blackboard.active.get_attempts(
                    assignment.task_id
                ),
            },
        )
        self._logger.error(
            f"escalating task {assignment.task_id}: {reason}"
        )
        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.FAILED,
            output={
                "escalated": True,
                "reason": reason,
                "last_status": (
                    last_result.status.value if last_result else None
                ),
                "last_output": (
                    last_result.output if last_result else None
                ),
            },
            quality_score=0.0,
        )

    # ------------------------------------------------------------------
    # Async surface (Phase 5)
    # ------------------------------------------------------------------
    async def oversee_async(
        self,
        assignment: TaskAssignment,
        worker: Any,
        worker_factory: Optional[WorkerFactory] = None,
        monitor: Optional[SupervisorMonitor] = None,
        prepared_context: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        """Async oversight with optional concurrent monitor.

        When ``monitor`` is ``None`` this is just the sync
        :meth:`oversee` pushed onto a thread (so multiple supervisors
        can run in parallel without each one blocking the event loop).
        When a monitor is supplied, it runs *concurrently* with the
        worker:

        * If the worker finishes first → cancel the monitor, return
          the worker's result (subject to the supervisor's normal
          review).
        * If the monitor decides ``CANCELLED`` first → set the
          worker's cancellation token, await its thread, verify the
          attempt cap, and optionally spin up a fresh worker via
          ``worker_factory``.
        """
        if monitor is None:
            return await asyncio.to_thread(
                self.oversee, assignment, worker, worker_factory,
                prepared_context,
            )

        self.checkin(
            assignment.task_id, assignment.description, assignment.complexity,
        )

        while True:
            # Attach a cancellation token to the worker so that, when
            # the monitor decides to abandon ship, the worker's thread
            # exits cleanly at its next API boundary instead of
            # running to completion and racing with the replacement.
            cancel_event = threading.Event()
            if hasattr(worker, "attach_cancel_event"):
                worker.attach_cancel_event(cancel_event)

            worker_task = asyncio.create_task(
                worker.execute_async(
                    assignment, prepared_context=prepared_context,
                )
                if hasattr(worker, "execute_async")
                else asyncio.to_thread(
                    worker.execute, assignment, prepared_context,
                )
            )
            monitor_task = asyncio.create_task(
                monitor.monitor_worker(
                    worker, assignment, self.blackboard, self._coordinator,
                )
            )

            done, _pending = await asyncio.wait(
                {worker_task, monitor_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if worker_task in done:
                # Worker finished — stop the monitor and review.
                monitor_task.cancel()
                try:
                    await monitor_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
                try:
                    worker_result: TaskResult = worker_task.result()
                except Exception as exc:  # noqa: BLE001
                    worker_result = self._async_failed_result(
                        assignment, f"worker raised: {exc}"
                    )
                if hasattr(worker, "detach_cancel_event"):
                    worker.detach_cancel_event()
                return await asyncio.to_thread(
                    self._review_after_async_worker,
                    assignment, worker, worker_result, worker_factory,
                )

            # Monitor finished first.
            try:
                verdict = monitor_task.result()
            except Exception:  # noqa: BLE001
                verdict = None
            if verdict is None or verdict.verdict != MonitorVerdictType.CANCELLED:
                # OK / TROUBLED — wait for worker normally.
                try:
                    worker_result = await worker_task
                except Exception as exc:  # noqa: BLE001
                    worker_result = self._async_failed_result(
                        assignment, f"worker raised: {exc}"
                    )
                if hasattr(worker, "detach_cancel_event"):
                    worker.detach_cancel_event()
                return await asyncio.to_thread(
                    self._review_after_async_worker,
                    assignment, worker, worker_result, worker_factory,
                )

            # Monitor said: cancel and restart.
            cancel_event.set()  # Stop the worker thread at its next API boundary.
            worker_task.cancel()
            try:
                await worker_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            if hasattr(worker, "detach_cancel_event"):
                worker.detach_cancel_event()

            self.record_decision(
                task_id=assignment.task_id,
                decision_type="INTERVENE",
                reasoning=(
                    f"Monitor cancelled worker: {verdict.final_recommendation}"
                ),
                context={"actions": list(verdict.actions_taken)},
            )

            attempts_used = self.blackboard.active.get_attempts(
                assignment.task_id,
            )
            max_attempts = self.blackboard.active.MAX_ATTEMPTS
            if attempts_used >= max_attempts or worker_factory is None:
                return self._escalate(
                    assignment,
                    reason=(
                        "monitor cancelled and max attempts reached"
                        if attempts_used >= max_attempts
                        else "monitor cancelled and no worker factory available"
                    ),
                )

            new_worker = worker_factory()
            self._reassign_task(assignment.task_id, new_worker.agent_id)
            worker = new_worker
            # Loop continues with the new worker.

    def _async_failed_result(
        self,
        assignment: TaskAssignment,
        reason: str,
    ) -> TaskResult:
        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.FAILED,
            output={"error": reason},
            quality_score=0.0,
        )

    def _review_after_async_worker(
        self,
        assignment: TaskAssignment,
        worker: Any,
        result: TaskResult,
        worker_factory: Optional[WorkerFactory],
    ) -> TaskResult:
        """Apply the supervisor's review path to a worker result that
        was produced via the async flow. Returns the final TaskResult.

        For Phase 5 we treat this as a single-shot review (no retry
        loop) — the async monitor already had its chance to intercept
        trouble. If the engine's verdict says retry, we honour it once
        more by going through the standard sync ``oversee`` plumbing.
        """
        # Worker hit the anti-loop fuse — propagate up immediately.
        if (
            result.status == TaskStatus.FAILED
            and isinstance(result.output, dict)
            and result.output.get("reason") == "MAX_ATTEMPTS_REACHED"
        ):
            return self._escalate(
                assignment,
                reason="MAX_ATTEMPTS_REACHED",
                last_result=result,
            )

        if self._coordinator is not None:
            max_attempts = self.blackboard.active.MAX_ATTEMPTS
            final, next_worker, retry_context = self._engine_review(
                assignment=assignment,
                worker=worker,
                result=result,
                worker_factory=worker_factory,
                max_attempts=max_attempts,
            )
            if final is not None:
                return final
            if next_worker is not None:
                # Same propagation rule as the sync ``oversee`` loop:
                # the retry worker must see what the supervisor flagged
                # so it doesn't repeat the rejected attempt.
                retry_assignment = (
                    _augment_assignment_for_retry(assignment, retry_context)
                    if retry_context else assignment
                )
                return next_worker.execute(retry_assignment)
            return self._escalate(
                assignment,
                reason="engine review returned no actionable outcome",
                last_result=result,
            )

        # Legacy yes/no review (no engine wired in).
        try:
            accepted = self._review_result(result, assignment)
        except AgentAPIError:
            accepted = result.status == TaskStatus.COMPLETED
        if accepted:
            self.record_decision(
                task_id=assignment.task_id,
                decision_type="COMPLETE",
                reasoning="Supervisor accepted async worker result",
                context={"quality_score": result.quality_score},
            )
            return result
        return self._escalate(
            assignment,
            reason="legacy review rejected async worker result",
            last_result=result,
        )

    async def decide_on_sibling_failure(
        self,
        failed_task: TaskResult,
        sibling_tasks: list[TaskAssignment],
        blackboard: Any,
    ) -> SiblingFailureDecision:
        """Decide whether sibling tasks should keep running after one
        fails.

        Heuristic:

        * If at least one sibling lists the failed task in its
          ``parent_task_id`` chain or in its
          ``context['depends_on']``, the failure is upstream →
          ``CANCEL_ALL``.
        * Otherwise → ``CONTINUE``.

        ``REDIRECT`` is reserved for a future phase that has real
        bus-level reassignment.
        """
        del blackboard  # accepted for API parity, not yet used
        failed_id = failed_task.task_id
        for sibling in sibling_tasks:
            if sibling.task_id == failed_id:
                continue
            ctx = sibling.context or {}
            depends_on = (
                ctx.get("depends_on") if isinstance(ctx, dict) else None
            )
            if isinstance(depends_on, list) and failed_id in depends_on:
                return SiblingFailureDecision.CANCEL_ALL
            if sibling.parent_task_id == failed_id:
                return SiblingFailureDecision.CANCEL_ALL
        return SiblingFailureDecision.CONTINUE


__all__ = ["SUPERVISOR_SYSTEM_PROMPT", "Supervisor"]
