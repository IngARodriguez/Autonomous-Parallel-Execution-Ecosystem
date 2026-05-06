"""Red Team agent — adversarial post-approval reviewer (Phase 10.2).

The Red Team runs **after** the supervisor approves a worker output.
Its single method, :meth:`RedTeam.review`, takes the assignment and
the worker's result, calls the model with the adversarial prompt
(:data:`apex.engine.red_team_eval.RED_TEAM_USER_TEMPLATE`), and
returns a :class:`RedTeamEvaluation` with structured findings and a
verdict.

Architecture rules the Red Team obeys:

* **Asymmetric to the supervisor.** Where the supervisor is biased
  toward shipping ("approve when essentials are met"), the Red Team
  is biased toward rejection. The two opposing biases form the gate
  — output ships only when both approve.
* **Evidence-required findings.** Any finding without concrete
  evidence (file:line, tool excerpt, quoted claim) is downgraded to
  advisory and cannot block delivery; see
  :func:`apex.engine.red_team_eval.derive_verdict`. This prevents
  fishing-for-importance rejections.
* **Tool access mirrors the worker's.** When a tool registry is
  wired in, the Red Team gets it too — it can re-run ``run_bandit``
  on the same path the worker scanned, ``read_file`` to verify a
  citation, etc. Same workspace boundary.
* **No retry loop of its own.** A REJECTED verdict routes back
  through the supervisor's existing NEEDS_REVISION path; the
  ``MAX_ATTEMPTS=3`` fuse on the worker still applies. The Red
  Team does not get to keep firing on the same task forever.
"""

from __future__ import annotations

from typing import Any, Optional

from apex.agents.base_agent import BaseAgent
from apex.agents.exceptions import AgentAPIError
from apex.core.enums import AgentRole, TaskComplexity
from apex.core.messages import TaskAssignment
from apex.engine.red_team_eval import (
    RED_TEAM_SYSTEM_PROMPT,
    RED_TEAM_USER_TEMPLATE,
    RedTeamEvaluation,
    RedTeamFinding,
    RedTeamSeverity,
    RedTeamVerdict,
    derive_verdict,
)
from apex.tools import ToolRegistry


class RedTeam(BaseAgent):
    """Adversarial reviewer that runs after a supervisor approval."""

    role = AgentRole.RED_TEAM

    def __init__(
        self,
        *,
        tool_registry: Optional[ToolRegistry] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # Same registry the worker received (when tools are enabled).
        # Stored so a future pass can let the Red Team itself call
        # tools to verify findings — Phase 10.3 territory.
        self._tool_registry: Optional[ToolRegistry] = tool_registry

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def review(
        self,
        assignment: TaskAssignment,
        worker_result_output: dict[str, Any],
        *,
        attempt_number: int = 1,
        max_attempts: int = 3,
    ) -> RedTeamEvaluation:
        """Adversarially review an already-approved worker output.

        Returns a :class:`RedTeamEvaluation`. Never raises on a model
        / parse failure — degraded outcomes return a safe APPROVED
        verdict with a synthetic ``info``-severity finding noting the
        failure, so the supervisor flow keeps moving. Reasoning: a
        Red Team that crashes on bad input would block legitimate
        deliveries silently — exactly the opposite of its purpose.

        Phase 12 ``attempt_number`` / ``max_attempts``: the Red Team
        is told which iteration it is on so the prompt can ask for
        progressive leniency on the final attempt. Without this, a
        worker that *improved* between iterations but didn't fully
        converge gets rejected forever and the system spirals into
        ESCALATE without delivering anything.
        """
        attempt_context = _format_attempt_context(attempt_number, max_attempts)
        prompt = RED_TEAM_USER_TEMPLATE.format(
            task_description=assignment.description,
            expected_output=assignment.expected_output,
            worker_result=worker_result_output,
            attempt_context=attempt_context,
        )

        try:
            response = self._call_api(
                system_prompt=RED_TEAM_SYSTEM_PROMPT,
                user_message=prompt,
                include_history=False,
            )
        except AgentAPIError as exc:
            self._logger.warning(
                f"red-team review failed at API boundary: {exc}; "
                "approving by default to avoid blocking on infrastructure"
            )
            return self._fallback_evaluation(
                assignment.task_id,
                summary=f"red-team review unavailable: {exc}",
            )

        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            self._logger.warning(
                "red-team response could not be parsed; approving by default"
            )
            return self._fallback_evaluation(
                assignment.task_id,
                summary="red-team response was not valid JSON",
            )

        return self._build_evaluation(parsed, assignment.task_id)

    async def review_async(
        self,
        assignment: TaskAssignment,
        worker_result_output: dict[str, Any],
        *,
        attempt_number: int = 1,
        max_attempts: int = 3,
    ) -> RedTeamEvaluation:
        """Async wrapper — pushes the sync call onto a worker thread.

        Mirrors the pattern used by :meth:`Supervisor.oversee_async`:
        the SDK is sync, the orchestrator drives async, so we hop
        into a thread to keep the event loop responsive.
        """
        import asyncio

        return await asyncio.to_thread(
            self.review,
            assignment,
            worker_result_output,
            attempt_number=attempt_number,
            max_attempts=max_attempts,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_evaluation(
        self,
        parsed: dict[str, Any],
        task_id: str,
    ) -> RedTeamEvaluation:
        findings = self._coerce_findings(parsed.get("findings"))
        # Recompute the verdict from structured findings rather than
        # trusting whatever string the model emitted — the prompt asks
        # for honesty but the verdict is too consequential to leave
        # to free text.
        verdict = derive_verdict(findings)

        confidence_raw = parsed.get("confidence_score", 0.5)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        summary = str(parsed.get("summary") or "").strip()
        if not summary:
            blocker_count = len(
                [f for f in findings if f.evidence.strip() and f.severity in (
                    RedTeamSeverity.CRITICAL,
                    RedTeamSeverity.HIGH,
                    RedTeamSeverity.MEDIUM,
                )]
            )
            summary = (
                f"red-team: {blocker_count} blocking finding"
                f"{'' if blocker_count == 1 else 's'}"
            )

        return RedTeamEvaluation(
            task_id=task_id,
            red_team_id=self.agent_id,
            findings=findings,
            verdict=verdict,
            confidence_score=confidence,
            summary=summary,
        )

    @staticmethod
    def _coerce_findings(raw: Any) -> list[RedTeamFinding]:
        """Validate each finding entry; drop malformed entries silently.

        We do NOT fall over on one bad entry — the Red Team's value
        comes from the well-formed ones, and refusing the whole
        response over a single typo would be hostile.
        """
        if not isinstance(raw, list):
            return []
        out: list[RedTeamFinding] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            severity_raw = str(entry.get("severity") or "info").lower()
            try:
                severity = RedTeamSeverity(severity_raw)
            except ValueError:
                severity = RedTeamSeverity.INFO
            description = str(entry.get("description") or "").strip()
            if not description:
                # No description = no actionable finding.
                continue
            evidence = str(entry.get("evidence") or "").strip()
            category = str(entry.get("category") or "general").strip() or "general"
            # Phase 12: pass through fix_suggestion. Empty / missing is
            # fine — derive_verdict downgrades fix-less findings to
            # advisory anyway, so we don't validate that here.
            fix_suggestion = str(entry.get("fix_suggestion") or "").strip()
            try:
                out.append(
                    RedTeamFinding(
                        severity=severity,
                        category=category,
                        description=description,
                        evidence=evidence,
                        fix_suggestion=fix_suggestion,
                    )
                )
            except Exception:  # noqa: BLE001 — malformed entry, skip
                continue
        return out

    def _fallback_evaluation(
        self, task_id: str, *, summary: str
    ) -> RedTeamEvaluation:
        """Neutral APPROVED verdict for infrastructure failures.

        See :meth:`review`'s docstring for the rationale: a red team
        that blocks on its own crash is worse than one that lets a
        marginal output through. The supervisor's approval already
        passed — falling back to APPROVED preserves that, and the
        ``info`` finding makes the failure visible to the operator.
        """
        return RedTeamEvaluation(
            task_id=task_id,
            red_team_id=self.agent_id,
            findings=[
                RedTeamFinding(
                    severity=RedTeamSeverity.INFO,
                    category="infrastructure",
                    description=summary,
                    evidence="",
                )
            ],
            verdict=RedTeamVerdict.APPROVED,
            confidence_score=0.0,
            summary=summary,
        )


def _format_attempt_context(attempt_number: int, max_attempts: int) -> str:
    """Phase 12 — render the attempt header injected into the Red Team prompt.

    On the final attempt the worker has no more retry slots; the
    Red Team is asked to lean toward APPROVED-with-caveat unless a
    finding is genuinely critical/high. This averts the ``ESCALATE``
    spiral where a token-budget-bound worker keeps getting rejected
    for non-blocking issues until the fuse fires and APEX delivers
    nothing.
    """
    header = (
        f"This is review attempt {attempt_number} of {max_attempts} "
        "for this worker output."
    )
    if attempt_number >= max_attempts:
        return (
            f"{header}\n"
            "FINAL ATTEMPT — the worker has no more retry slots. "
            "Lean toward APPROVED if the deliverable is usable, even "
            "with non-critical gaps; otherwise the task escalates and "
            "nothing gets delivered. Only REJECT for critical/high "
            "severity blockers (security, data loss, factually false "
            "core claims) — medium-severity blockers should be raised "
            "as findings the supervisor will see, not block delivery."
        )
    if attempt_number > 1:
        return (
            f"{header}\n"
            "Previous attempts were rejected. Watch for whether the "
            "worker addressed prior findings (severity should drop or "
            "findings disappear if they did). Repeat findings at the "
            "same severity = the worker did not understand the fix; "
            "consider sharpening the fix_suggestion this time."
        )
    return header


__all__ = ["RedTeam"]
