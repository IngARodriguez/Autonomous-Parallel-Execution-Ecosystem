"""Red Team evaluation schema and prompts (Phase 10.2).

The Red Team is APEX's adversarial second reviewer: it runs **after**
the supervisor approves a worker output and asks the inverse
question. Where the supervisor's mandate is "approve when essentials
are met", the Red Team's mandate is "find what breaks".

The two roles are deliberately asymmetric — they share the data
they review (worker output + task description) but their prompts
push them in opposite directions:

* Supervisor — confirmation bias toward shipping. APPROVE unless
  something essential is missing. Polish goes in ``gaps`` but does
  not block.
* Red Team   — confirmation bias toward rejection. REJECT unless
  the output is sound across security, factual claims, and silent
  regressions. The agent is rewarded for finding weakness, not
  for blessing the work.

Together they form a two-reviewer-with-opposing-incentives gate:
output ships only when both approve. A Red Team rejection routes
back through the same NEEDS_REVISION path the supervisor uses, and
the same ``MAX_ATTEMPTS=3`` fuse applies — a confused agent cannot
loop the work forever.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class RedTeamVerdict(str, Enum):
    """Outcome of one Red Team review.

    Only two terminal states — APPROVED (no critical issues) or
    REJECTED (at least one issue blocks delivery). Unlike the
    supervisor, the Red Team does **not** have ``REJECT_AND_RETRY``
    or ``ESCALATE``; if the output is salvageable, the supervisor's
    NEEDS_REVISION path absorbs the Red Team's findings via merged
    gaps. If the output is unsalvageable, the supervisor itself
    escalates on the next pass.
    """

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class RedTeamSeverity(str, Enum):
    """Severity of a single Red Team finding.

    ``critical`` and ``high`` always block delivery. ``medium`` blocks
    by default but can be downgraded by the operator (Phase 10.3+).
    ``low`` and ``info`` are advisory; they appear in the report but
    do not flip the verdict to REJECTED on their own.
    """

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class RedTeamFinding(BaseModel):
    """One concrete weakness identified by the Red Team.

    Findings are not "code smells you might want to address" — every
    finding must be backed by an ``evidence`` string the operator can
    use to verify it (a file:line reference, a tool output excerpt,
    a quoted claim from the worker's result). Findings without
    evidence are downgraded to INFO automatically by
    :func:`derive_verdict` so unverifiable suspicion can never block
    delivery.

    Phase 12 adds ``fix_suggestion``: a one-sentence prescriptive
    instruction telling the worker **what to do**, not just what is
    wrong. Without it, a Red Team rejection forces an "ESCALATE
    spiral" where the worker re-tries without knowing what to change.
    A finding without a non-empty ``fix_suggestion`` is downgraded
    to INFO by :func:`derive_verdict` for the same reason as missing
    evidence: a critic that doesn't tell you how to fix it cannot
    block delivery on its own.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    severity: RedTeamSeverity = Field(default=RedTeamSeverity.INFO)
    category: str = Field(default="general", min_length=1)
    description: str = Field(..., min_length=1)
    evidence: str = Field(default="")
    fix_suggestion: str = Field(default="")


class RedTeamEvaluation(BaseModel):
    """Aggregate result of a single Red Team review pass."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    task_id: str = Field(..., min_length=1)
    red_team_id: str = Field(..., min_length=1)
    findings: list[RedTeamFinding] = Field(default_factory=list)
    verdict: RedTeamVerdict = Field(default=RedTeamVerdict.APPROVED)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    summary: str = Field(default="")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def blocking_findings(self) -> list[RedTeamFinding]:
        """Return findings that justify a REJECTED verdict.

        Phase 12: in addition to severity ≥ medium and non-empty
        evidence, blocking findings now also need a non-empty
        ``fix_suggestion``. A criticism that doesn't tell the worker
        how to fix it cannot block delivery — that was the
        engineering bug behind the "ESCALATE spiral" failure mode.
        """
        blockers = (RedTeamSeverity.CRITICAL, RedTeamSeverity.HIGH, RedTeamSeverity.MEDIUM)
        return [
            f for f in self.findings
            if f.severity in blockers
            and f.evidence.strip()
            and f.fix_suggestion.strip()
        ]

    def gaps_for_supervisor_retry(self) -> list[str]:
        """Render blocking findings as actionable retry instructions.

        Phase 12 changes the rendering: the worker now sees a
        prioritised, fix-first block per finding. Format::

            [red-team CRITICAL #1 — security]
              ISSUE: <description>
              EVIDENCE: <ref>
              FIX: <fix_suggestion>

        Findings are emitted in severity order (critical → medium)
        so the worker's attention lands on the blockers first. This
        is what a constructive critic produces, not just a list of
        complaints.
        """
        ordered = sorted(
            self.blocking_findings(),
            key=lambda f: _SEVERITY_ORDER.get(f.severity, 99),
        )
        rendered: list[str] = []
        for index, f in enumerate(ordered, start=1):
            rendered.append(
                f"[red-team {f.severity.value.upper()} #{index} — {f.category}]\n"
                f"  ISSUE: {f.description}\n"
                f"  EVIDENCE: {f.evidence}\n"
                f"  FIX: {f.fix_suggestion}"
            )
        return rendered


#: Lower number = higher priority. Used by ``gaps_for_supervisor_retry``
#: so blockers land at the top of the worker's PRIOR SUPERVISOR FEEDBACK
#: block.
_SEVERITY_ORDER: dict[RedTeamSeverity, int] = {
    RedTeamSeverity.CRITICAL: 0,
    RedTeamSeverity.HIGH: 1,
    RedTeamSeverity.MEDIUM: 2,
    RedTeamSeverity.LOW: 3,
    RedTeamSeverity.INFO: 4,
}


def derive_verdict(findings: list[RedTeamFinding]) -> RedTeamVerdict:
    """Compute REJECTED iff at least one blocking finding has BOTH
    evidence AND a fix suggestion.

    Honesty principle is unchanged: a Red Team that says "REJECTED"
    with zero evidence is fishing for importance. Phase 12 adds the
    constructive principle: a Red Team that rejects without telling
    the worker HOW to fix it cannot block either — otherwise the
    worker re-tries blind and the system spirals into ESCALATE
    without convergence.

    Both gates together: a finding blocks delivery only when it has
    severity ≥ medium AND non-empty ``evidence`` AND non-empty
    ``fix_suggestion``. Findings missing either are still recorded
    for transparency but do not flip the verdict.
    """
    blockers = (RedTeamSeverity.CRITICAL, RedTeamSeverity.HIGH, RedTeamSeverity.MEDIUM)
    has_blocker = any(
        f.severity in blockers
        and f.evidence.strip()
        and f.fix_suggestion.strip()
        for f in findings
    )
    return RedTeamVerdict.REJECTED if has_blocker else RedTeamVerdict.APPROVED


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

RED_TEAM_SYSTEM_PROMPT = (
    "You are an APEX Red Team reviewer. Your job is to find what the "
    "supervisor missed AND tell the worker exactly how to fix it. "
    "You are not just a critic — you are a constructive critic. "
    "A finding without a concrete fix is useless to the worker; on "
    "the next iteration they will guess, you will reject again, and "
    "we will hit max attempts without convergence.\n\n"
    "TWO HARD RULES for every finding you raise:\n"
    "1. EVIDENCE: a file:line reference, a quoted excerpt from the "
    "   worker's result, or a tool output line — something the "
    "   operator can verify. Findings without evidence are auto-"
    "   downgraded to advisory and cannot block delivery.\n"
    "2. FIX: a one-sentence prescriptive instruction telling the "
    "   worker WHAT TO DO to resolve this finding. Not 'add proper "
    "   validation' — say 'wrap user_input in `bleach.clean(...)` "
    "   before passing to the template'. Findings without a fix are "
    "   also auto-downgraded — a critic who can't tell you how to "
    "   fix the problem cannot block delivery.\n\n"
    "Approving weak output is failure for your role; finding nothing "
    "on truly clean output is the only honest reason to APPROVE."
)

RED_TEAM_USER_TEMPLATE = (
    "TASK\n{task_description}\n\n"
    "EXPECTED OUTPUT\n{expected_output}\n\n"
    "WORKER RESULT\n{worker_result}\n\n"
    "ATTEMPT CONTEXT\n{attempt_context}\n\n"
    "SUPERVISOR ALREADY APPROVED THIS OUTPUT. Your job is to "
    "challenge that approval — find anything the supervisor's "
    "essentials-vs-polish bias may have let through. If you genuinely "
    "find nothing, report APPROVED with zero findings; do NOT invent "
    "issues to look diligent.\n\n"
    "Look for, in priority order:\n"
    "1. Security: injection, weak crypto, hardcoded secrets, unsafe "
    "   deserialisation, command-injection patterns.\n"
    "2. Factual claims that are NOT cited (or cited as 'model_prior') "
    "   — those are unverified by tools and must be flagged.\n"
    "3. Silent regressions or incorrect logic the supervisor may have "
    "   approved on the surface.\n"
    "4. Missing edge cases that would cause real-world failure.\n"
    "5. Style / polish — INFO severity only, never blocking.\n\n"
    "Severity rules:\n"
    "- critical: data loss, security breach, undefined behaviour\n"
    "- high: incorrect output for documented inputs, missing validation\n"
    "- medium: gap likely to cause future bugs, unverified factual claim\n"
    "- low: code smell with no functional impact\n"
    "- info: style preference\n\n"
    "Reply with JSON:\n"
    "{{\n"
    '  "findings": [\n'
    '    {{"severity": "<critical|high|medium|low|info>",\n'
    '      "category": "<security|correctness|claim|edge_case|style|...>",\n'
    '      "description": "<what is wrong>",\n'
    '      "evidence": "<file:line, tool output, or quoted excerpt>",\n'
    '      "fix_suggestion": "<one prescriptive sentence the worker can act on>"}}\n'
    "  ],\n"
    '  "verdict": "<APPROVED|REJECTED>",\n'
    '  "confidence_score": <0.0..1.0>,\n'
    '  "summary": "<one sentence>"\n'
    "}}\n"
    "Recompute the verdict honestly: REJECTED iff any finding with "
    "severity >= medium has BOTH evidence AND fix_suggestion. "
    "Otherwise APPROVED."
)


__all__ = [
    "RED_TEAM_SYSTEM_PROMPT",
    "RED_TEAM_USER_TEMPLATE",
    "RedTeamEvaluation",
    "RedTeamFinding",
    "RedTeamSeverity",
    "RedTeamVerdict",
    "derive_verdict",
]
