"""Pre-execution planner — written plans before any work happens.

The :class:`TaskPlanner` asks the model for a small, honest plan: at
most three concrete steps plus a self-reported ``confidence`` and a
``needs_clarification`` flag. The agent uses these to decide whether
to proceed, ask the supervisor, or escalate.

The planner is API-agnostic: callers pass an ``api_caller`` callable
``(system: str, user: str) -> str`` so the engine does not depend on
:class:`BaseAgent`. This keeps it unit-testable with simple stubs.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import TaskComplexity

ApiCaller = Callable[[str, str], str]

#: System prompt baked into every planner call.  The honesty wording is
#: deliberate — APEX agents must surface uncertainty rather than fake
#: confidence.  Changes here propagate to every agent that plans.
PLANNER_SYSTEM_PROMPT = (
    "You are an honest APEX planner. If the task is unclear, set "
    "needs_clarification=true and list the questions you would ask. "
    "If you are not confident you can do the task, lower the confidence "
    "score (0.0..1.0). Never fake certainty you do not have. Use at most "
    "three steps; pick the natural division of the problem, not the "
    "convenient one. Reply with a single ```json``` fenced object."
)

PLANNER_USER_TEMPLATE = (
    "TASK\n{description}\n\n"
    "CONTEXT\n{context}\n\n"
    "PRIOR KNOWLEDGE\n{prior}\n\n"
    "Reply with JSON:\n"
    "{{\n"
    '  "steps": [{{"step_number": 1, "description": "<text>",'
    '              "expected_output": "<text>", "can_fail": <bool>}}, ...],\n'
    '  "estimated_complexity": "<TRIVIAL|SIMPLE|MODERATE|COMPLEX|CRITICAL>",\n'
    '  "confidence": <0.0..1.0>,\n'
    '  "assumptions": ["<text>", ...],\n'
    '  "needs_clarification": <bool>,\n'
    '  "clarification_questions": ["<text>", ...]\n'
    "}}"
)

#: Below this confidence the agent must clarify with its supervisor.
CLARIFY_BELOW: float = 0.4
#: Between this and :data:`CONFIDENT_AT_OR_ABOVE` is the grey zone — the
#: agent should still deliver but flag the result as uncertain.
GREY_ZONE_LOW: float = 0.4
GREY_ZONE_HIGH: float = 0.6
#: At or above this the agent is confident enough to deliver normally.
CONFIDENT_AT_OR_ABOVE: float = 0.6


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PlanStep(BaseModel):
    """One concrete step inside a :class:`TaskPlan`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step_number: int = Field(..., ge=1)
    description: str = Field(..., min_length=1)
    expected_output: str = Field(default="")
    can_fail: bool = Field(default=False)


class TaskPlan(BaseModel):
    """The written plan an agent produces before executing.

    Plans are immutable once produced; downstream tweaks should build a
    new plan rather than mutate this one.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    plan_id: str = Field(default_factory=lambda: str(uuid4()))
    task_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    steps: list[PlanStep] = Field(default_factory=list, max_length=3)
    estimated_complexity: TaskComplexity = Field(
        default=TaskComplexity.MODERATE
    )
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=_utcnow)
    assumptions: list[str] = Field(default_factory=list)
    needs_clarification: bool = Field(default=False)
    clarification_questions: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class TaskPlanner:
    """Builds :class:`TaskPlan` instances via the model."""

    @classmethod
    def create_plan(
        cls,
        task_description: str,
        context: dict[str, Any],
        prior_knowledge: dict[str, Any],
        agent_id: str,
        task_id: str,
        api_caller: ApiCaller,
    ) -> TaskPlan:
        """Ask the model to produce a plan, then validate and return it.

        On any error (API exhausted, JSON unparseable, validation
        failure) we return a degraded plan with a low confidence and
        ``needs_clarification=False`` — the calling agent decides what
        to do next based on those fields, never on exceptions.
        """
        prior_summary = cls._summarise_prior(prior_knowledge)
        user_message = PLANNER_USER_TEMPLATE.format(
            description=task_description,
            context=cls._summarise_dict(context),
            prior=prior_summary,
        )

        try:
            raw = api_caller(PLANNER_SYSTEM_PROMPT, user_message)
        except Exception:  # noqa: BLE001 — degrade rather than crash
            return cls._degraded_plan(
                task_id=task_id, agent_id=agent_id,
                description=task_description,
                reason="planner API call failed",
            )

        parsed = cls._parse_json(raw)
        if parsed is None:
            return cls._degraded_plan(
                task_id=task_id, agent_id=agent_id,
                description=task_description,
                reason="planner returned non-JSON",
            )

        return cls._build_plan(
            parsed,
            task_id=task_id,
            agent_id=agent_id,
            description=task_description,
        )

    # ------------------------------------------------------------------
    # Confidence helpers
    # ------------------------------------------------------------------
    @staticmethod
    def should_clarify(plan: TaskPlan) -> bool:
        """The agent should ask the supervisor before doing anything."""
        return plan.needs_clarification or plan.confidence < CLARIFY_BELOW

    @staticmethod
    def should_ask_supervisor(plan: TaskPlan) -> bool:
        """Grey zone — the agent should deliver but warn the supervisor."""
        return GREY_ZONE_LOW <= plan.confidence < GREY_ZONE_HIGH

    @staticmethod
    def is_confident(plan: TaskPlan) -> bool:
        """The agent can proceed normally."""
        return plan.confidence >= CONFIDENT_AT_OR_ABOVE

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _summarise_prior(prior: dict[str, Any]) -> str:
        """Render the most relevant prior content for the planner prompt.

        The planner needs to *see* what worked and what failed before,
        not just be told a count. We serialise up to 3 stories (with
        approach + what_worked + what_failed) and 3 pitfalls.
        """
        if not isinstance(prior, dict) or not prior:
            return "(none)"
        stories = prior.get("similar_stories") or []
        pitfalls = prior.get("known_pitfalls") or []
        if not stories and not pitfalls:
            return "(none)"

        lines: list[str] = []
        if stories:
            lines.append("Past stories:")
            for entry in stories[:3]:
                if not isinstance(entry, dict):
                    continue
                summary = str(entry.get("task_description_summary") or "").strip()
                if not summary:
                    continue
                approach = str(entry.get("approach_used") or "").strip()
                worked = str(entry.get("what_worked") or "").strip()
                failed = str(entry.get("what_failed") or "").strip()
                bits = [f"- {summary}"]
                if approach:
                    bits.append(f"approach: {approach}")
                if worked:
                    bits.append(f"worked: {worked}")
                if failed:
                    bits.append(f"failed: {failed}")
                lines.append(" | ".join(bits))
        if pitfalls:
            lines.append("Known pitfalls:")
            for entry in pitfalls[:3]:
                if isinstance(entry, dict):
                    description = str(
                        entry.get("description")
                        or entry.get("name")
                        or entry
                    ).strip()
                else:
                    description = str(entry).strip()
                if description:
                    lines.append(f"- {description}")
        return "\n".join(lines) if lines else "(none)"

    @staticmethod
    def _summarise_dict(data: dict[str, Any]) -> str:
        if not isinstance(data, dict) or not data:
            return "(none)"
        try:
            return json.dumps(data, default=str)[:400]
        except Exception:  # noqa: BLE001
            return "(unserialisable context)"

    @staticmethod
    def _parse_json(raw: str) -> Optional[dict[str, Any]]:
        from apex.utils.json_parsing import extract_json_object

        return extract_json_object(raw)

    @classmethod
    def _build_plan(
        cls,
        parsed: dict[str, Any],
        *,
        task_id: str,
        agent_id: str,
        description: str,
    ) -> TaskPlan:
        steps = cls._coerce_steps(parsed.get("steps"))
        confidence = cls._coerce_float(parsed.get("confidence"), default=0.5)
        complexity = cls._coerce_complexity(parsed.get("estimated_complexity"))
        assumptions = cls._coerce_str_list(parsed.get("assumptions"))
        questions = cls._coerce_str_list(parsed.get("clarification_questions"))
        needs_clarification = bool(
            parsed.get("needs_clarification", False)
        )
        # If the model marked clarification but gave no questions, infer one.
        if needs_clarification and not questions:
            questions = [f"What does success look like for: {description}?"]

        try:
            return TaskPlan(
                task_id=task_id,
                agent_id=agent_id,
                steps=steps[:3],
                estimated_complexity=complexity,
                confidence=confidence,
                assumptions=assumptions,
                needs_clarification=needs_clarification,
                clarification_questions=questions,
            )
        except Exception:  # noqa: BLE001 — pydantic validation failure
            return cls._degraded_plan(
                task_id=task_id, agent_id=agent_id,
                description=description,
                reason="planner JSON failed validation",
            )

    @staticmethod
    def _coerce_steps(raw: Any) -> list[PlanStep]:
        if not isinstance(raw, list):
            return []
        steps: list[PlanStep] = []
        for index, entry in enumerate(raw, start=1):
            if not isinstance(entry, dict):
                continue
            description = str(entry.get("description") or "").strip()
            if not description:
                continue
            try:
                steps.append(
                    PlanStep(
                        step_number=int(entry.get("step_number") or index),
                        description=description,
                        expected_output=str(entry.get("expected_output") or ""),
                        can_fail=bool(entry.get("can_fail", False)),
                    )
                )
            except Exception:  # noqa: BLE001
                continue
            if len(steps) >= 3:
                break
        return steps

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
    def _coerce_complexity(value: Any) -> TaskComplexity:
        if isinstance(value, TaskComplexity):
            return value
        if isinstance(value, str):
            try:
                return TaskComplexity(value.upper())
            except ValueError:
                return TaskComplexity.MODERATE
        return TaskComplexity.MODERATE

    @staticmethod
    def _coerce_str_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @classmethod
    def _degraded_plan(
        cls,
        *,
        task_id: str,
        agent_id: str,
        description: str,
        reason: str,
    ) -> TaskPlan:
        """Return a plan that lets the caller proceed while flagging risk.

        We do NOT set ``needs_clarification`` here because the failure
        was on our side, not the task's. Confidence is intentionally
        on the optimistic side of the grey zone (0.5) so the agent
        stays in "deliver with caveat" mode rather than blocking.
        """
        return TaskPlan(
            task_id=task_id,
            agent_id=agent_id,
            steps=[],
            estimated_complexity=TaskComplexity.MODERATE,
            confidence=0.5,
            assumptions=[f"planner degraded: {reason}"],
            needs_clarification=False,
            clarification_questions=[],
        )


__all__ = [
    "CLARIFY_BELOW",
    "CONFIDENT_AT_OR_ABOVE",
    "GREY_ZONE_HIGH",
    "GREY_ZONE_LOW",
    "PLANNER_SYSTEM_PROMPT",
    "PlanStep",
    "TaskPlan",
    "TaskPlanner",
]
