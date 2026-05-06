"""Decision coordinator — the engine façade agents call.

The :class:`DecisionCoordinator` ties planner, decomposer, evaluator
and tracker into one decision flow. Agents pass a context, get back a
:class:`DecisionResult`, and act on the action enum. They never reach
into the individual engine pieces.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import AgentRole, TaskComplexity
from apex.engine.decision_tracker import DecisionTracker
from apex.engine.decomposer import DecomposedTask, TaskDecomposer
from apex.engine.evaluator import (
    EvalRecommendation,
    ResultEvaluator,
    SelfEvaluation,
    SupervisorEvaluation,
    SupervisorVerdict,
)
from apex.engine.planner import (
    CLARIFY_BELOW,
    TaskPlan,
    TaskPlanner,
)
from apex.memory import Blackboard
from apex.memory.models import DecisionRecord

ApiCaller = Callable[[str, str], str]


class DecisionAction(str, Enum):
    """What the agent should do next."""

    EXECUTE_ALONE = "EXECUTE_ALONE"
    DELEGATE = "DELEGATE"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    ESCALATE = "ESCALATE"


class DecisionContext(BaseModel):
    """Inputs the coordinator needs to make a decision."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    task_id: str = Field(..., min_length=1)
    task_description: str = Field(..., min_length=1)
    complexity: TaskComplexity = Field(default=TaskComplexity.MODERATE)
    agent_id: str = Field(..., min_length=1)
    agent_role: AgentRole
    prior_knowledge: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)


class DecisionResult(BaseModel):
    """Output of :meth:`DecisionCoordinator.decide`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    action: DecisionAction
    plan: Optional[TaskPlan] = None
    decomposition: Optional[DecomposedTask] = None
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


class DecisionCoordinator:
    """Single entry point for engine-driven decisions.

    The coordinator owns its own :class:`DecisionTracker` so callers
    don't need to wire one. Agents typically construct one per session
    and reuse it; the orchestrator's factory does this implicitly.
    """

    def __init__(
        self,
        tracker: Optional[DecisionTracker] = None,
    ) -> None:
        self.tracker: DecisionTracker = tracker or DecisionTracker()

    # ------------------------------------------------------------------
    # Pre-execution decision
    # ------------------------------------------------------------------
    def decide(
        self,
        ctx: DecisionContext,
        api_caller: ApiCaller,
        blackboard: Blackboard,
    ) -> DecisionResult:
        """Walk the full decision flow and return what to do next."""
        # 1. Consult prior decision outcomes for this kind of task.
        prior_outcomes = self.tracker.get_similar_decision_outcomes(
            decision_type="EXECUTION_PLAN",
            context_keywords=[ctx.task_description, ctx.complexity.value],
            limit=5,
        )

        # 2. Build a plan.
        plan = TaskPlanner.create_plan(
            task_description=ctx.task_description,
            context=ctx.context,
            prior_knowledge=ctx.prior_knowledge,
            agent_id=ctx.agent_id,
            task_id=ctx.task_id,
            api_caller=api_caller,
        )

        # 3. Clarification gate — anything below CLARIFY_BELOW or with
        # explicit needs_clarification stops here.
        if TaskPlanner.should_clarify(plan):
            result = DecisionResult(
                action=DecisionAction.ASK_CLARIFICATION,
                plan=plan,
                needs_clarification=True,
                clarification_questions=plan.clarification_questions
                or [f"Clarify scope for: {ctx.task_description!r}"],
                confidence=plan.confidence,
                reasoning=self._reason_text(
                    "needs clarification before executing",
                    prior_outcomes,
                    plan,
                ),
            )
            self._persist_decision(blackboard, ctx, result)
            return result

        # 4. Decompose? Rule-based first; LLM only if rules say yes.
        should_split = TaskDecomposer.should_decompose(
            task_description=ctx.task_description,
            complexity=ctx.complexity,
            prior_knowledge=ctx.prior_knowledge,
        )

        if should_split:
            decomposition = TaskDecomposer.decompose(
                task_description=ctx.task_description,
                context=ctx.context,
                agent_id=ctx.agent_id,
                parent_task_id=ctx.task_id,
                api_caller=api_caller,
            )
            # If the decomposer returned a single subtask, the model
            # decided NOT to split — execute alone with the plan.
            if len(decomposition.subtasks) <= 1:
                result = DecisionResult(
                    action=DecisionAction.EXECUTE_ALONE,
                    plan=plan,
                    decomposition=None,
                    confidence=plan.confidence,
                    reasoning=self._reason_text(
                        "rules suggested split but model declined",
                        prior_outcomes,
                        plan,
                    ),
                )
            else:
                result = DecisionResult(
                    action=DecisionAction.DELEGATE,
                    plan=plan,
                    decomposition=decomposition,
                    confidence=plan.confidence,
                    reasoning=self._reason_text(
                        "task split into independent parts",
                        prior_outcomes,
                        plan,
                    ),
                )
            self._persist_decision(blackboard, ctx, result)
            return result

        # 5. Default: execute alone with the plan in hand.
        result = DecisionResult(
            action=DecisionAction.EXECUTE_ALONE,
            plan=plan,
            decomposition=None,
            confidence=plan.confidence,
            reasoning=self._reason_text(
                "task fits within solo execution",
                prior_outcomes,
                plan,
            ),
        )
        self._persist_decision(blackboard, ctx, result)
        return result

    # ------------------------------------------------------------------
    # Explicit escalation
    # ------------------------------------------------------------------
    def escalate(
        self,
        ctx: DecisionContext,
        reason: str,
        blackboard: Blackboard,
    ) -> DecisionResult:
        """Build and persist an explicit ESCALATE decision."""
        result = DecisionResult(
            action=DecisionAction.ESCALATE,
            confidence=0.0,
            reasoning=f"escalate: {reason}",
        )
        self._persist_decision(blackboard, ctx, result, override_type="ESCALATE")
        return result

    # ------------------------------------------------------------------
    # Post-execution evaluation
    # ------------------------------------------------------------------
    def evaluate_and_recommend(
        self,
        task_description: str,
        expected_output: str,
        result: dict[str, Any],
        agent_id: str,
        agent_role: AgentRole,
        task_id: str,
        api_caller: ApiCaller,
    ) -> SelfEvaluation:
        """Run a self-evaluation and record the outcome for future learning."""
        evaluation = ResultEvaluator.self_evaluate(
            task_description=task_description,
            expected_output=expected_output,
            result=result,
            agent_id=agent_id,
            task_id=task_id,
            api_caller=api_caller,
        )

        # The worker's recommendation is its own assessment, not proof
        # of correctness. Only the supervisor's verdict (or downstream
        # feedback) can confirm correctness. Always mark None here so
        # the quality stats reflect ground truth, not self-reports.
        # Phase 10.0: still record the worker's advertised
        # ``confidence_score`` for traceability, even though it does
        # not feed calibration buckets (those need ``was_correct`` too).
        self.tracker.record_outcome(
            decision_id=evaluation.eval_id,
            decision_type="SELF_EVALUATION",
            was_correct=None,
            confidence=evaluation.confidence_score,
            outcome=evaluation.result_summary or "(no summary)",
            lessons=evaluation.what_could_be_better,
            keywords=[task_description, agent_role.value, evaluation.recommendation.value],
        )
        return evaluation

    def supervisor_review(
        self,
        task_description: str,
        expected_output: str,
        worker_result: dict[str, Any],
        worker_eval: Optional[SelfEvaluation],
        supervisor_id: str,
        task_id: str,
        api_caller: ApiCaller,
    ) -> SupervisorEvaluation:
        """Run a supervisor evaluation and record the outcome."""
        evaluation = ResultEvaluator.supervisor_evaluate(
            task_description=task_description,
            expected_output=expected_output,
            worker_result=worker_result,
            worker_self_eval=worker_eval,
            supervisor_id=supervisor_id,
            task_id=task_id,
            api_caller=api_caller,
        )

        was_correct = evaluation.verdict == SupervisorVerdict.APPROVED
        # Phase 10.0: ``quality_score`` is the supervisor's own confidence
        # in its evaluation (range 0..1). Pairing it with ``was_correct``
        # is what feeds :meth:`DecisionTracker.get_calibration` — over
        # time we can see whether high-quality-score approvals correlate
        # with downstream success and whether the supervisor is well
        # calibrated.
        self.tracker.record_outcome(
            decision_id=evaluation.eval_id,
            decision_type="SUPERVISOR_REVIEW",
            was_correct=was_correct,
            confidence=evaluation.quality_score,
            outcome=", ".join(evaluation.gaps) or "no gaps reported",
            lessons=evaluation.gaps,
            keywords=[task_description, evaluation.verdict.value],
        )
        return evaluation

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _reason_text(
        headline: str,
        prior_outcomes: list[Any],
        plan: TaskPlan,
    ) -> str:
        bits = [headline]
        if plan.confidence < CLARIFY_BELOW:
            bits.append(f"low confidence ({plan.confidence:.2f})")
        if plan.assumptions:
            bits.append(f"assumed: {'; '.join(plan.assumptions[:2])}")
        if prior_outcomes:
            bits.append(f"considered {len(prior_outcomes)} prior outcomes")
        return "; ".join(bits)

    def _persist_decision(
        self,
        blackboard: Blackboard,
        ctx: DecisionContext,
        result: DecisionResult,
        *,
        override_type: Optional[str] = None,
    ) -> None:
        decision_type = override_type or self._decision_type_for(result.action)
        try:
            blackboard.record_decision(
                DecisionRecord(
                    agent_id=ctx.agent_id,
                    agent_role=ctx.agent_role,
                    decision_type=decision_type,
                    reasoning=result.reasoning or "(no reasoning)",
                    context={
                        "task_id": ctx.task_id,
                        "complexity": ctx.complexity.value,
                        "confidence": result.confidence,
                    },
                    task_id=ctx.task_id,
                )
            )
        except Exception:  # noqa: BLE001 — recording is best-effort
            pass

    @staticmethod
    def _decision_type_for(action: DecisionAction) -> str:
        return {
            DecisionAction.EXECUTE_ALONE: "EXECUTE_ALONE",
            DecisionAction.DELEGATE: "DELEGATE",
            DecisionAction.ASK_CLARIFICATION: "BLOCK",
            DecisionAction.ESCALATE: "ESCALATE",
        }.get(action, "EXECUTE_ALONE")


__all__ = [
    "ApiCaller",
    "DecisionAction",
    "DecisionContext",
    "DecisionCoordinator",
    "DecisionResult",
]
