"""Self-evaluation for workers and quality review for supervisors.

The :class:`ResultEvaluator` is the engine's "honesty layer". A worker
that just produced an output is asked to grade it before delivering;
a supervisor that received a worker output makes the final call.

Both prompts emphasise honesty over appearance. A worker that hides
problems from itself helps no one; a supervisor that approves to keep
peace defeats the point of having one.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Callable, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

ApiCaller = Callable[[str, str], str]


class EvalRecommendation(str, Enum):
    """What the worker recommends to do with its own output."""

    DELIVER = "DELIVER"
    DELIVER_WITH_CAVEAT = "DELIVER_WITH_CAVEAT"
    RETRY = "RETRY"
    ASK_SUPERVISOR = "ASK_SUPERVISOR"


class SupervisorVerdict(str, Enum):
    """The supervisor's final call on a worker output."""

    APPROVED = "APPROVED"
    NEEDS_REVISION = "NEEDS_REVISION"
    REJECT_AND_RETRY = "REJECT_AND_RETRY"
    ESCALATE = "ESCALATE"


SELF_EVAL_SYSTEM_PROMPT = (
    "Evaluate your own work honestly. Distinguish between essential "
    "gaps (the result cannot be used as-is) and polish (could be more "
    "detailed but the work is usable). Do not exaggerate problems and "
    "do not pretend the work is perfect. Reply with a single "
    "```json``` fenced object."
)

SELF_EVAL_USER_TEMPLATE = (
    "TASK\n{description}\n\n"
    "EXPECTED OUTPUT\n{expected}\n\n"
    "MY RESULT\n{result}\n\n"
    "Pick the recommendation by this rubric:\n"
    "- DELIVER:               result meets the essential requirements; ready to ship.\n"
    "- DELIVER_WITH_CAVEAT:   meets essentials but has noted limitations the user should know about.\n"
    "- RETRY:                 a real error or critical missing piece — the result CANNOT be used as-is.\n"
    "- ASK_SUPERVISOR:        the task itself is ambiguous and you need scope clarification.\n"
    "When in doubt and the work is functionally usable, pick DELIVER or DELIVER_WITH_CAVEAT, not RETRY.\n\n"
    "Reply with JSON:\n"
    "{{\n"
    '  "result_summary": "<one short sentence>",\n'
    '  "confidence_score": <0.0..1.0>,\n'
    '  "quality_assessment": "<honest description>",\n'
    '  "what_went_well": ["<text>", ...],\n'
    '  "what_could_be_better": ["<text>", ...],\n'
    '  "recommendation": "<DELIVER|DELIVER_WITH_CAVEAT|RETRY|ASK_SUPERVISOR>"\n'
    "}}"
)

SUPERVISOR_EVAL_SYSTEM_PROMPT = (
    "You are a demanding but fair project manager. Approve work that "
    "meets the essential requirements, even if it is not perfect. "
    "Block work only when something essential is missing — gaps that "
    "prevent the deliverable from being used as-is. The worker's own "
    "self-criticism is a signal, not the ceiling: workers often "
    "under-rate their own output. Reply with a single ```json``` "
    "fenced object."
)

SUPERVISOR_EVAL_USER_TEMPLATE = (
    "TASK\n{description}\n\n"
    "EXPECTED OUTPUT\n{expected}\n\n"
    "WORKER RESULT\n{result}\n\n"
    "WORKER SELF-EVALUATION\n{self_eval}\n\n"
    "Pick the verdict by this rubric:\n"
    "- APPROVED:           meets the essential requirements; usable as-is. Note polish in 'gaps' if you want.\n"
    "- NEEDS_REVISION:     something essential is missing — list it specifically in 'gaps'. The deliverable CANNOT be used as-is.\n"
    "- REJECT_AND_RETRY:   the worker fundamentally misunderstood the task; start over.\n"
    "- ESCALATE:           the task is out of scope or beyond your authority to judge.\n"
    "When in doubt and the deliverable is usable, pick APPROVED. Polish suggestions belong in 'gaps' but do not require revision.\n"
    "set ``meets_requirements`` to true iff verdict is APPROVED.\n\n"
    "Reply with JSON:\n"
    "{{\n"
    '  "meets_requirements": <bool>,\n'
    '  "quality_score": <0.0..1.0>,\n'
    '  "gaps": ["<specific missing piece or polish note>", ...],\n'
    '  "verdict": "<APPROVED|NEEDS_REVISION|REJECT_AND_RETRY|ESCALATE>"\n'
    "}}"
)


class SelfEvaluation(BaseModel):
    """The worker's verdict on its own output."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    task_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    result_summary: str = Field(default="")
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    quality_assessment: str = Field(default="")
    what_went_well: list[str] = Field(default_factory=list)
    what_could_be_better: list[str] = Field(default_factory=list)
    recommendation: EvalRecommendation = Field(
        default=EvalRecommendation.DELIVER
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SupervisorEvaluation(BaseModel):
    """The supervisor's final verdict on a worker output."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    task_id: str = Field(..., min_length=1)
    supervisor_id: str = Field(..., min_length=1)
    worker_result: dict[str, Any] = Field(default_factory=dict)
    expected_output: str = Field(default="")
    meets_requirements: bool = Field(default=False)
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    gaps: list[str] = Field(default_factory=list)
    verdict: SupervisorVerdict = Field(default=SupervisorVerdict.NEEDS_REVISION)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Recommendation → action mapping (public for callers and tests)
# ---------------------------------------------------------------------------

RECOMMENDATION_ACTIONS: dict[EvalRecommendation, str] = {
    EvalRecommendation.DELIVER: "proceed_to_delivery",
    EvalRecommendation.DELIVER_WITH_CAVEAT: "deliver_with_warning",
    EvalRecommendation.RETRY: "retry_before_delivery",
    EvalRecommendation.ASK_SUPERVISOR: "request_supervisor_review",
}


class ResultEvaluator:
    """Honesty layer: workers grade themselves, supervisors grade workers."""

    @classmethod
    def self_evaluate(
        cls,
        task_description: str,
        expected_output: str,
        result: dict[str, Any],
        agent_id: str,
        task_id: str,
        api_caller: ApiCaller,
    ) -> SelfEvaluation:
        """Worker assesses its own output and returns a recommendation.

        On any failure (API exhaust, JSON unparseable, validation
        failure) we degrade to ``ASK_SUPERVISOR`` — when in doubt,
        push the decision up.
        """
        user_message = SELF_EVAL_USER_TEMPLATE.format(
            description=task_description,
            expected=expected_output,
            result=cls._summarise(result),
        )
        try:
            raw = api_caller(SELF_EVAL_SYSTEM_PROMPT, user_message)
        except Exception:  # noqa: BLE001
            return cls._degraded_self_eval(
                task_id=task_id, agent_id=agent_id,
                reason="self-evaluation API call failed",
            )

        parsed = cls._parse_json(raw)
        if parsed is None:
            return cls._degraded_self_eval(
                task_id=task_id, agent_id=agent_id,
                reason="self-evaluation returned non-JSON",
            )

        try:
            return SelfEvaluation(
                task_id=task_id,
                agent_id=agent_id,
                result_summary=str(parsed.get("result_summary") or ""),
                confidence_score=cls._coerce_float(
                    parsed.get("confidence_score"), default=0.5
                ),
                quality_assessment=str(parsed.get("quality_assessment") or ""),
                what_went_well=cls._coerce_str_list(parsed.get("what_went_well")),
                what_could_be_better=cls._coerce_str_list(
                    parsed.get("what_could_be_better")
                ),
                recommendation=cls._coerce_recommendation(
                    parsed.get("recommendation")
                ),
            )
        except Exception:  # noqa: BLE001
            return cls._degraded_self_eval(
                task_id=task_id, agent_id=agent_id,
                reason="self-evaluation failed validation",
            )

    @classmethod
    def supervisor_evaluate(
        cls,
        task_description: str,
        expected_output: str,
        worker_result: dict[str, Any],
        worker_self_eval: Optional[SelfEvaluation],
        supervisor_id: str,
        task_id: str,
        api_caller: ApiCaller,
    ) -> SupervisorEvaluation:
        """Supervisor delivers the final verdict on the worker's output."""
        self_eval_text = (
            cls._summarise(worker_self_eval.to_dict())
            if isinstance(worker_self_eval, SelfEvaluation)
            else "(none)"
        )
        user_message = SUPERVISOR_EVAL_USER_TEMPLATE.format(
            description=task_description,
            expected=expected_output,
            result=cls._summarise(worker_result),
            self_eval=self_eval_text,
        )
        try:
            raw = api_caller(SUPERVISOR_EVAL_SYSTEM_PROMPT, user_message)
        except Exception:  # noqa: BLE001
            return cls._degraded_supervisor_eval(
                task_id=task_id, supervisor_id=supervisor_id,
                expected=expected_output, worker_result=worker_result,
                reason="supervisor evaluation API call failed",
            )

        parsed = cls._parse_json(raw)
        if parsed is None:
            return cls._degraded_supervisor_eval(
                task_id=task_id, supervisor_id=supervisor_id,
                expected=expected_output, worker_result=worker_result,
                reason="supervisor evaluation returned non-JSON",
            )

        try:
            return SupervisorEvaluation(
                task_id=task_id,
                supervisor_id=supervisor_id,
                worker_result=worker_result if isinstance(worker_result, dict) else {},
                expected_output=expected_output,
                meets_requirements=bool(parsed.get("meets_requirements", False)),
                quality_score=cls._coerce_float(
                    parsed.get("quality_score"), default=0.0
                ),
                gaps=cls._coerce_str_list(parsed.get("gaps")),
                verdict=cls._coerce_verdict(parsed.get("verdict")),
            )
        except Exception:  # noqa: BLE001
            return cls._degraded_supervisor_eval(
                task_id=task_id, supervisor_id=supervisor_id,
                expected=expected_output, worker_result=worker_result,
                reason="supervisor evaluation failed validation",
            )

    @staticmethod
    def get_recommendation_action(
        evaluation: SelfEvaluation,
    ) -> str:
        """Translate :class:`EvalRecommendation` to a concrete action label."""
        return RECOMMENDATION_ACTIONS.get(
            evaluation.recommendation, "request_supervisor_review"
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _summarise(value: Any) -> str:
        try:
            return json.dumps(value, default=str)[:600]
        except Exception:  # noqa: BLE001
            return str(value)[:600]

    @staticmethod
    def _parse_json(raw: str) -> Optional[dict[str, Any]]:
        from apex.utils.json_parsing import extract_json_object

        return extract_json_object(raw)

    @staticmethod
    def _coerce_float(value: Any, *, default: float) -> float:
        try:
            f = float(value)
        except (TypeError, ValueError):
            return default
        if f < 0.0:
            return 0.0
        if f > 1.0:
            return 1.0
        return f

    @staticmethod
    def _coerce_str_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @staticmethod
    def _coerce_recommendation(value: Any) -> EvalRecommendation:
        if isinstance(value, EvalRecommendation):
            return value
        if isinstance(value, str):
            try:
                return EvalRecommendation(value.upper())
            except ValueError:
                return EvalRecommendation.ASK_SUPERVISOR
        return EvalRecommendation.ASK_SUPERVISOR

    @staticmethod
    def _coerce_verdict(value: Any) -> SupervisorVerdict:
        if isinstance(value, SupervisorVerdict):
            return value
        if isinstance(value, str):
            try:
                return SupervisorVerdict(value.upper())
            except ValueError:
                return SupervisorVerdict.NEEDS_REVISION
        return SupervisorVerdict.NEEDS_REVISION

    @classmethod
    def _degraded_self_eval(
        cls,
        *,
        task_id: str,
        agent_id: str,
        reason: str,
    ) -> SelfEvaluation:
        return SelfEvaluation(
            task_id=task_id,
            agent_id=agent_id,
            result_summary="(self-evaluation degraded)",
            confidence_score=0.4,
            quality_assessment=f"degraded: {reason}",
            what_went_well=[],
            what_could_be_better=[reason],
            recommendation=EvalRecommendation.ASK_SUPERVISOR,
        )

    @classmethod
    def _degraded_supervisor_eval(
        cls,
        *,
        task_id: str,
        supervisor_id: str,
        expected: str,
        worker_result: Any,
        reason: str,
    ) -> SupervisorEvaluation:
        # Conservative default: NEEDS_REVISION rather than approve blindly.
        return SupervisorEvaluation(
            task_id=task_id,
            supervisor_id=supervisor_id,
            worker_result=worker_result if isinstance(worker_result, dict) else {},
            expected_output=expected,
            meets_requirements=False,
            quality_score=0.0,
            gaps=[reason],
            verdict=SupervisorVerdict.NEEDS_REVISION,
        )


__all__ = [
    "EvalRecommendation",
    "RECOMMENDATION_ACTIONS",
    "ResultEvaluator",
    "SELF_EVAL_SYSTEM_PROMPT",
    "SUPERVISOR_EVAL_SYSTEM_PROMPT",
    "SelfEvaluation",
    "SupervisorEvaluation",
    "SupervisorVerdict",
]
