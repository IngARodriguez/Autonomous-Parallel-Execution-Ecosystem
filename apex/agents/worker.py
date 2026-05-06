"""The Worker — the specialist that actually executes a task."""

from __future__ import annotations

import asyncio
from typing import Any, Optional
from uuid import uuid4

from apex.agents.base_agent import BaseAgent
from apex.agents.exceptions import AgentAPIError, DelegationError
from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.core.messages import (
    DelegationRequest,
    TaskAssignment,
    TaskResult,
)
from apex.engine import (
    DecisionAction,
    DecisionContext,
    DecisionCoordinator,
    DecisionResult,
    EvalRecommendation,
    SelfEvaluation,
    TaskPlan,
)
from apex.tools import ToolRegistry, parse_worker_response

WORKER_SYSTEM_PROMPT = (
    "You are a focused APEX specialist. You execute one task well. "
    "Use the supplied context and prior knowledge faithfully — never "
    "invent missing facts. When asked for structured output, respond "
    "with a single JSON object inside a ```json``` fenced block."
)

#: Hard cap on tool-call iterations within a single :meth:`Worker._execute_task`.
#: This is **per task**, distinct from the task-level anti-loop fuse
#: (:data:`apex.memory.ActiveMemory.MAX_ATTEMPTS` = 3). A worker may call
#: many tools in one attempt; this cap stops a confused model from
#: looping on tool calls forever and burning the token budget.
MAX_TOOL_CALLS_PER_TASK: int = 10

CAN_DO_ALONE_PROMPT = (
    "Decide whether you can handle the task alone with the resources "
    "provided. Reply with JSON: "
    '{"can_alone": <true|false>, "reason": "<short>"}.'
)

DELEGATION_PROMPT = (
    "Decompose the task into independent subtasks. Reply with JSON: "
    '{"subtasks": [{"description": "<text>", "complexity": '
    '"<TRIVIAL|SIMPLE|MODERATE|COMPLEX|CRITICAL>", '
    '"parallelizable": <true|false>}], "reason": "<short>"}. '
    "Always return at least one subtask."
)


class Worker(BaseAgent):
    """A specialist agent that runs tasks via the active backend client.

    The Worker enforces the **anti-loop** invariant on its first line of
    business: before it does any work it reserves an attempt slot in the
    blackboard via :meth:`apex.memory.ActiveMemory.attempt_task`. If
    the task has already exhausted its
    :data:`~apex.memory.ActiveMemory.MAX_ATTEMPTS` slots, the Worker
    returns a ``FAILED`` :class:`TaskResult` immediately, *without
    invoking the model*.

    When a :class:`apex.engine.DecisionCoordinator` is wired in, the
    Worker uses it to plan, decide, and self-evaluate. Without one,
    it falls back to the Phase 3 rule-based flow (kept for backwards
    compatibility with the prior test suites).
    """

    role = AgentRole.WORKER

    def __init__(
        self,
        *,
        coordinator: Optional[DecisionCoordinator] = None,
        tool_registry: Optional[ToolRegistry] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._coordinator: Optional[DecisionCoordinator] = coordinator
        # Phase 9: when a registry is supplied, ``_execute_task`` runs a
        # tool-call loop instead of a single API call. ``None`` keeps the
        # legacy single-shot behaviour intact for the 351 existing tests.
        self._tool_registry: Optional[ToolRegistry] = tool_registry

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def execute(
        self,
        assignment: TaskAssignment,
        prepared_context: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        """Run the assignment end-to-end and return a :class:`TaskResult`.

        ``prepared_context`` (Phase 5) is whatever
        :meth:`_prepare_while_waiting` produced before this run was
        unblocked. It's merged into the prior-knowledge bundle so the
        agent's prompts include the head start it gave itself.
        """
        task_id = assignment.task_id
        conv_id = assignment.conversation_id

        # 0. Anti-loop guard — must be the very first step. No API call
        # may happen if the cap has been reached.
        if not self.blackboard.active.attempt_task(task_id, self.agent_id):
            # Bind this snapshot to the task even on the no-run path so
            # metrics and the supervisor monitor see "worker hit the
            # cap" instead of an orphan agent with ``task_id=None``.
            # Best-effort: never mask the original FAILED reason if the
            # checkin itself blows up.
            try:
                self.checkin(
                    task_id, assignment.description, assignment.complexity,
                )
            except Exception as exc:  # noqa: BLE001 — observability only
                self._logger.warning(
                    f"checkin failed on max-attempts path: {exc!r}"
                )
            self._logger.warning(
                f"max attempts reached for task {task_id}; refusing to run"
            )
            return self._terminal_result(
                conv_id=conv_id,
                task_id=task_id,
                status=TaskStatus.FAILED,
                output={
                    "reason": "MAX_ATTEMPTS_REACHED",
                    "max_attempts": self.blackboard.active.MAX_ATTEMPTS,
                },
                quality=0.0,
            )

        # Associate this snapshot with the task — the factory created it
        # with task_id=None. Without this, metrics and debugging show
        # "orphan" workers.
        self.checkin(task_id, assignment.description, assignment.complexity)

        # 1. Knowledge query — read-only blackboard call.
        prior_knowledge = self.blackboard.what_do_i_know_about(
            assignment.description, self.role
        )

        # Phase 5: fold any preparation work the agent did while waiting
        # on dependencies into prior_knowledge so the prompt sees it.
        if isinstance(prepared_context, dict) and prepared_context:
            prior_knowledge = {
                **prior_knowledge,
                "prepared_context": prepared_context,
            }

        if self._coordinator is not None:
            return self._execute_with_engine(
                assignment, prior_knowledge
            )

        # Legacy path (Phase 3). Kept for tests that don't pass an engine.
        try:
            do_alone = self._can_do_alone(assignment, prior_knowledge)
        except AgentAPIError as exc:
            return self._fail_and_result(
                assignment, error=f"reasoning failed: {exc}"
            )

        if do_alone:
            return self._do_alone(assignment, prior_knowledge)
        return self._do_delegate(assignment)

    # ------------------------------------------------------------------
    # Async entry point (Phase 5)
    # ------------------------------------------------------------------
    async def execute_async(
        self,
        assignment: TaskAssignment,
        prepared_context: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        """Awaitable wrapper around :meth:`execute`.

        The whole sync flow runs on a worker thread so the event loop
        can drive other agents at the same time. ``prepared_context``
        propagates through unchanged.
        """
        return await asyncio.to_thread(
            self.execute, assignment, prepared_context,
        )

    # ------------------------------------------------------------------
    # Engine-driven execution (Phase 4)
    # ------------------------------------------------------------------
    def _execute_with_engine(
        self,
        assignment: TaskAssignment,
        prior_knowledge: dict[str, Any],
    ) -> TaskResult:
        """Run the assignment using the decision engine for planning,
        decomposition decisions, and self-evaluation."""
        coordinator = self._coordinator
        assert coordinator is not None  # narrowed for type checkers

        ctx = DecisionContext(
            task_id=assignment.task_id,
            task_description=assignment.description,
            complexity=assignment.complexity,
            agent_id=self.agent_id,
            agent_role=self.role,
            prior_knowledge=prior_knowledge,
            context=assignment.context or {},
        )
        api_caller = self._engine_api_caller()
        decision: DecisionResult = coordinator.decide(
            ctx, api_caller, self.blackboard
        )

        if decision.action == DecisionAction.ASK_CLARIFICATION:
            # No live message bus yet — record the assumption and
            # proceed as solo. The supervisor can pick this up via
            # the agent snapshot's metadata.
            return self._do_alone_with_plan(
                assignment, prior_knowledge, decision,
                clarification_pending=True,
            )

        if decision.action == DecisionAction.DELEGATE:
            return self._do_delegate_from_decision(assignment, decision)

        # EXECUTE_ALONE (and any unexpected action) — proceed with plan.
        return self._do_alone_with_plan(assignment, prior_knowledge, decision)

    def _do_alone_with_plan(
        self,
        assignment: TaskAssignment,
        prior_knowledge: dict[str, Any],
        decision: DecisionResult,
        *,
        clarification_pending: bool = False,
    ) -> TaskResult:
        """Solo execution path that uses the engine's plan and self-eval."""
        coordinator = self._coordinator
        assert coordinator is not None

        try:
            output = self._execute_task(
                assignment, prior_knowledge, plan=decision.plan,
            )
        except AgentAPIError as exc:
            return self._fail_and_result(
                assignment, error=f"API exhausted: {exc}"
            )

        lessons: list[str] = []
        approach = ""
        if isinstance(output, dict):
            raw_lessons = output.get("lessons_learned") or output.get("lessons")
            if isinstance(raw_lessons, list):
                lessons = [str(item) for item in raw_lessons if item]
            raw_approach = output.get("approach_used") or output.get("approach")
            if isinstance(raw_approach, str):
                approach = raw_approach.strip()

        if approach:
            self._record_approach(approach)

        # Self-evaluation BEFORE delivery — the heart of Phase 4 honesty.
        self_eval = coordinator.evaluate_and_recommend(
            task_description=assignment.description,
            expected_output=assignment.expected_output,
            result=output if isinstance(output, dict) else {"output": output},
            agent_id=self.agent_id,
            agent_role=self.role,
            task_id=assignment.task_id,
            api_caller=self._engine_api_caller(),
        )

        # Surface the self-eval and any pending clarification to the
        # supervisor by embedding them in the result envelope.
        envelope: dict[str, Any] = (
            output if isinstance(output, dict) else {"output": output}
        )
        envelope = {**envelope, "self_evaluation": self_eval.to_dict()}
        if clarification_pending:
            envelope["clarification_pending"] = True
            envelope["clarification_questions"] = list(
                decision.clarification_questions
            )
            envelope["assumptions"] = (
                list(decision.plan.assumptions) if decision.plan else []
            )

        recommendation = self_eval.recommendation

        # RETRY recommendation — if we still have headroom we get one
        # more shot WITHIN the same Worker instance (this does NOT
        # consume an extra attempt_task slot — the slot for this
        # worker has already been counted).
        if (
            recommendation == EvalRecommendation.RETRY
            and not envelope.get("_retried_once")
        ):
            self._logger.warning(
                f"self-eval recommended retry for task {assignment.task_id}; "
                "trying once more before delivery"
            )
            try:
                second_output = self._execute_task(
                    assignment, prior_knowledge, plan=decision.plan,
                )
            except AgentAPIError as exc:
                self._logger.warning(f"retry API call failed: {exc}")
                second_output = output

            # Re-record the approach if the second attempt produced a
            # new one — without this the AgentStory keeps the FIRST
            # attempt's approach even though we delivered the second.
            if isinstance(second_output, dict):
                second_approach = (
                    second_output.get("approach_used")
                    or second_output.get("approach")
                )
                if isinstance(second_approach, str) and second_approach.strip():
                    self._record_approach(second_approach.strip())

            second_self_eval = coordinator.evaluate_and_recommend(
                task_description=assignment.description,
                expected_output=assignment.expected_output,
                result=second_output if isinstance(second_output, dict) else {"output": second_output},
                agent_id=self.agent_id,
                agent_role=self.role,
                task_id=assignment.task_id,
                api_caller=self._engine_api_caller(),
            )
            envelope = (
                second_output if isinstance(second_output, dict)
                else {"output": second_output}
            )
            envelope = {
                **envelope,
                "self_evaluation": second_self_eval.to_dict(),
                "_retried_once": True,
            }
            recommendation = second_self_eval.recommendation
            self_eval = second_self_eval

        try:
            self.complete(assignment.task_id, envelope, lessons=lessons)
        except (KeyError, PermissionError) as exc:
            # Honesty rule: if the blackboard refused to persist the
            # result (auth check, missing task, state inconsistency)
            # the worker MUST NOT report COMPLETED upstream. Returning
            # COMPLETED with no persistence is structural dishonesty —
            # the orchestrator would treat the task as done while the
            # blackboard has no record of the work or its lessons.
            self._logger.error(
                f"complete() rejected for task {assignment.task_id}: "
                f"{exc!r}; returning FAILED so the orchestrator does "
                "not trust an unpersisted result"
            )
            return self._terminal_result(
                conv_id=assignment.conversation_id,
                task_id=assignment.task_id,
                status=TaskStatus.FAILED,
                output={**envelope, "_persistence_error": str(exc)},
                quality=0.0,
            )

        # Record decision flag so the supervisor's review can act on it.
        delivered_with_caveat = recommendation in (
            EvalRecommendation.DELIVER_WITH_CAVEAT,
            EvalRecommendation.ASK_SUPERVISOR,
        )

        quality = (
            0.8 if recommendation == EvalRecommendation.DELIVER
            else 0.55 if delivered_with_caveat
            else 0.4
        )

        return self._terminal_result(
            conv_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.COMPLETED,
            output=envelope,
            quality=quality,
        )

    def _do_delegate_from_decision(
        self,
        assignment: TaskAssignment,
        decision: DecisionResult,
    ) -> TaskResult:
        """Delegate using the coordinator's pre-computed decomposition."""
        decomposition = decision.decomposition
        if decomposition is None or not decomposition.subtasks:
            # Defensive: should not happen because decide() would have
            # returned EXECUTE_ALONE in that case, but handle anyway.
            return self._do_alone_with_plan(assignment, {}, decision)

        subtasks = [
            {
                "task_id": s.subtask_id,
                "description": s.description,
                "expected_output": s.expected_output,
                "complexity": s.complexity.value,
                "depends_on": list(s.depends_on),
                "parallelizable": decomposition.can_parallelize and not s.depends_on,
            }
            for s in decomposition.subtasks
        ]

        try:
            self.delegate(assignment.task_id, subtasks=subtasks, lessons=[])
        except (KeyError, PermissionError) as exc:
            # Same honesty rule as the COMPLETED path: if the
            # blackboard didn't accept the DELEGATED transition, do
            # not report DELEGATED upstream — the orchestrator would
            # try to dispatch sub-tasks against a task the blackboard
            # still has in another state.
            self._logger.error(
                f"delegate() rejected for task {assignment.task_id}: "
                f"{exc!r}; returning FAILED so the orchestrator does "
                "not act on an unpersisted delegation"
            )
            return self._terminal_result(
                conv_id=assignment.conversation_id,
                task_id=assignment.task_id,
                status=TaskStatus.FAILED,
                output={
                    "subtasks_intended": subtasks,
                    "_persistence_error": str(exc),
                },
                quality=0.0,
            )

        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.DELEGATED,
            output={
                "delegated": True,
                "subtasks": subtasks,
                "parallelizable": decomposition.can_parallelize,
                "division_reasoning": decomposition.division_reasoning,
            },
            quality_score=0.5,
        )


    # ------------------------------------------------------------------
    # Decision: can the worker handle it alone?
    # ------------------------------------------------------------------
    def _can_do_alone(
        self,
        assignment: TaskAssignment,
        prior_knowledge: dict[str, Any],
    ) -> bool:
        """Return ``True`` if the worker should proceed solo."""
        complexity = assignment.complexity
        if complexity in (TaskComplexity.TRIVIAL, TaskComplexity.SIMPLE):
            return True
        if complexity in (TaskComplexity.COMPLEX, TaskComplexity.CRITICAL):
            return False

        # MODERATE — ask the model.
        situation = (
            f"Task: {assignment.description}\n"
            f"Expected output: {assignment.expected_output}\n"
            f"Known prior stories: "
            f"{len(prior_knowledge.get('similar_stories', []))}\n\n"
            + CAN_DO_ALONE_PROMPT
        )
        response = self._think(situation)
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            # Default to "needs help" when the model can't decide cleanly.
            return False
        return bool(parsed.get("can_alone", False))

    # ------------------------------------------------------------------
    # Solo execution path
    # ------------------------------------------------------------------
    def _do_alone(
        self,
        assignment: TaskAssignment,
        prior_knowledge: dict[str, Any],
    ) -> TaskResult:
        try:
            output = self._execute_task(assignment, prior_knowledge)
        except AgentAPIError as exc:
            return self._fail_and_result(
                assignment, error=f"API exhausted: {exc}"
            )

        lessons: list[str] = []
        approach = ""
        if isinstance(output, dict):
            raw_lessons = output.get("lessons_learned") or output.get("lessons")
            if isinstance(raw_lessons, list):
                lessons = [str(item) for item in raw_lessons if item]
            raw_approach = output.get("approach_used") or output.get("approach")
            if isinstance(raw_approach, str):
                approach = raw_approach.strip()

        # Persist the approach on the agent's snapshot so that the
        # AgentStory built by Blackboard.agent_complete picks it up.
        # Without this, every story has approach_used="" and the
        # institutional memory grows but never learns.
        if approach:
            self._record_approach(approach)

        envelope_out = (
            output if isinstance(output, dict) else {"output": output}
        )
        try:
            self.complete(assignment.task_id, envelope_out, lessons=lessons)
        except (KeyError, PermissionError) as exc:
            self._logger.error(
                f"complete() rejected for task {assignment.task_id}: "
                f"{exc!r}; returning FAILED so the orchestrator does "
                "not trust an unpersisted result (legacy path)"
            )
            return self._terminal_result(
                conv_id=assignment.conversation_id,
                task_id=assignment.task_id,
                status=TaskStatus.FAILED,
                output={**envelope_out, "_persistence_error": str(exc)},
                quality=0.0,
            )

        return self._terminal_result(
            conv_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.COMPLETED,
            output=envelope_out,
            quality=0.8,
        )

    def _execute_task(
        self,
        assignment: TaskAssignment,
        prior_knowledge: dict[str, Any],
        plan: Optional[TaskPlan] = None,
    ) -> dict[str, Any]:
        """Build a rich prompt and call the model to do the work.

        When ``plan`` is supplied (Phase 4 engine path), its steps and
        assumptions are included in the prompt — otherwise the model
        ignores the plan we paid the planner to produce.
        """
        prompt_parts = [
            f"TASK\n{assignment.description}",
            f"EXPECTED OUTPUT\n{assignment.expected_output}",
        ]

        # Pull supervisor feedback out of ``context`` BEFORE we dump the
        # rest of the dict, then surface it as a dedicated, prominent
        # block. Without this carve-out the retry worker would see the
        # feedback buried in a generic ``CONTEXT`` blob and ignore it.
        retry_keys = {
            "supervisor_feedback",
            "supervisor_verdict",
            "previous_attempt_failed",
        }
        supervisor_feedback = (assignment.context or {}).get("supervisor_feedback")
        supervisor_verdict = (assignment.context or {}).get("supervisor_verdict")
        previous_failed = bool(
            (assignment.context or {}).get("previous_attempt_failed")
        )
        cleaned_context = {
            k: v for k, v in (assignment.context or {}).items()
            if k not in retry_keys
        }

        if cleaned_context:
            prompt_parts.append(f"CONTEXT\n{cleaned_context}")

        if previous_failed:
            block_lines = [
                "This is a RETRY. The previous attempt was rejected by the "
                "supervisor."
            ]
            if supervisor_verdict:
                block_lines.append(f"Verdict: {supervisor_verdict}.")
            if isinstance(supervisor_feedback, list) and supervisor_feedback:
                block_lines.append("Specific gaps to address this time:")
                for gap in supervisor_feedback[:8]:
                    block_lines.append(f"  - {gap}")
                block_lines.append(
                    "Address every gap explicitly. Do not just rephrase "
                    "the previous answer."
                )
            prompt_parts.append("PRIOR SUPERVISOR FEEDBACK\n" + "\n".join(block_lines))

        if plan is not None and plan.steps:
            steps_text = "\n".join(
                f"  {step.step_number}. {step.description}"
                + (
                    f" → {step.expected_output}"
                    if step.expected_output
                    else ""
                )
                for step in plan.steps
            )
            prompt_parts.append("PLANNED STEPS:\n" + steps_text)
        if plan is not None and plan.assumptions:
            assumptions_text = "\n".join(f"- {a}" for a in plan.assumptions)
            prompt_parts.append(
                "PLAN ASSUMPTIONS (call them out if relevant):\n"
                + assumptions_text
            )

        # Phase 5: surface the preparation the agent did while waiting
        # on dependencies. This is what makes prepared_context worth
        # the round-trip — without it, the model never sees what the
        # agent already figured out.
        prepared = prior_knowledge.get("prepared_context")
        if isinstance(prepared, dict) and prepared.get("prepared"):
            seed_pieces: list[str] = []
            seed = prepared.get("context_seed")
            if isinstance(seed, dict) and seed:
                seed_pieces.append(f"context I already gathered: {seed}")
            dep_results = prepared.get("dependency_results")
            if isinstance(dep_results, dict) and dep_results:
                seed_pieces.append(
                    "results from upstream tasks I depended on: "
                    f"{dep_results}"
                )
            if seed_pieces:
                prompt_parts.append(
                    "PREPARED WHILE WAITING:\n" + "\n".join(seed_pieces)
                )

        # Phase 11 — apply salience-gated capacity filter to the prior
        # knowledge. With ``APEX_WORKSPACE_CAPACITY`` unset (default 7)
        # this lightly trims the per-category lists; raise the env var
        # for high-context tasks, lower it to cut tokens. The downstream
        # ``[:3]`` / ``[:5]`` slices are kept as belt-and-braces so the
        # prompt shape is bounded even if the salience filter is bypassed.
        from apex.memory.salience import rank_workspace_items

        ranked_knowledge = rank_workspace_items(
            assignment.description, prior_knowledge,
        )
        similar = ranked_knowledge.get("similar_stories") or []
        pitfalls = ranked_knowledge.get("known_pitfalls") or []

        if similar:
            formatted = self._format_stories(similar[:3])
            if formatted:
                prompt_parts.append("PRIOR STORIES (most relevant):\n" + formatted)
        if pitfalls:
            formatted = self._format_pitfalls(pitfalls[:5])
            if formatted:
                prompt_parts.append("KNOWN PITFALLS:\n" + formatted)

        # When a tool registry is wired in (Phase 9), enter the tool
        # loop. Otherwise fall back to the single-shot behaviour the
        # rest of the suite was built against.
        if self._tool_registry is not None:
            return self._execute_with_tools(prompt_parts)

        prompt_parts.append(
            "Reply with a single ```json``` block containing:\n"
            '- "result": <the deliverable>\n'
            '- "approach_used": <one short sentence describing how you did it>\n'
            '- "lessons_learned": <list of strings, may be empty>'
        )

        response = self._call_api(
            system_prompt=WORKER_SYSTEM_PROMPT,
            user_message="\n\n".join(prompt_parts),
            include_history=True,
        )
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            return {"output": response, "structured": False}
        return parsed

    def _execute_with_tools(self, prompt_parts: list[str]) -> dict[str, Any]:
        """Run the tool-call loop until the worker delivers a final answer.

        At each iteration the worker either:

        * emits a ``tool_call`` JSON, in which case we run the tool
          via :class:`ToolRegistry` and feed the result back as the
          next user turn; or
        * emits a final answer JSON, which we return verbatim; or
        * fails to produce parseable JSON, in which case we degrade
          to the same ``{"output": raw, "structured": False}`` payload
          the legacy path uses.

        The loop is capped at :data:`MAX_TOOL_CALLS_PER_TASK` calls.
        On the very last allowed iteration we tell the model "no more
        tools, deliver now" instead of executing another call — this
        guarantees forward progress even if the model keeps asking
        for more tools.
        """
        registry = self._tool_registry
        assert registry is not None  # narrowed by caller

        catalogue = registry.render_catalogue()
        prompt_parts.append(
            "AVAILABLE TOOLS\n"
            f"{catalogue}\n\n"
            "You may call tools to gather information BEFORE producing your "
            "final answer. To call a tool, reply with a single ```json``` "
            "block containing:\n"
            '  {"tool_call": {"tool": "<name>", "args": {...}}}\n'
            "The tool result will be appended to this conversation; then call "
            "another tool or produce your final answer.\n\n"
            "When you have enough information, deliver your final answer "
            "with a single ```json``` block:\n"
            '  {\n'
            '    "result": <deliverable>,\n'
            '    "approach_used": "<one sentence>",\n'
            '    "lessons_learned": [<strings>],\n'
            '    "citations": [\n'
            '      {"claim": "<the factual claim>", '
            '"source": "<tool_name|model_prior>", '
            '"ref": "<file:line for tool sources, omit for model_prior>"}\n'
            '    ]\n'
            '  }\n'
            "RULES FOR CITATIONS — these are the honesty contract of this "
            "system, not optional decoration:\n"
            "- Every concrete factual claim in your result must appear in "
            "citations. If a value or quote came from a tool call, cite the "
            "tool and the location (e.g. 'apex/agents/factory.py:44').\n"
            "- If a claim came from your training rather than a tool call, "
            "cite it as 'model_prior' so the operator knows it was not "
            "verified in this workspace.\n"
            "- If you cannot back a claim, REMOVE the claim from the result. "
            "Do NOT cite a tool you did not actually call.\n"
            f"You may call up to {MAX_TOOL_CALLS_PER_TASK} tools in total. "
            "Be efficient — call only the tools you actually need."
        )

        user_message = "\n\n".join(prompt_parts)
        # We allow MAX_TOOL_CALLS_PER_TASK actual tool calls plus two
        # extra turns: one to inject the "deliver now" instruction
        # when the cap is hit, and one for the model to actually
        # produce its final answer in response. Without that headroom
        # the loop would exit while the worker is mid-handover.
        tool_calls_done = 0
        for iteration in range(MAX_TOOL_CALLS_PER_TASK + 2):
            try:
                response = self._call_api(
                    system_prompt=WORKER_SYSTEM_PROMPT,
                    user_message=user_message,
                    include_history=True,
                )
            except AgentAPIError as exc:
                self._logger.error(
                    f"tool loop API call exhausted at iter={iteration}: {exc}"
                )
                return {
                    "error": str(exc),
                    "tool_iterations": iteration,
                }

            parsed = parse_worker_response(response)

            if parsed.tool_call is not None:
                if tool_calls_done >= MAX_TOOL_CALLS_PER_TASK:
                    # Cap reached but model still wants to call tools —
                    # one last turn forced into deliver-final mode.
                    user_message = (
                        f"You have reached the {MAX_TOOL_CALLS_PER_TASK} "
                        "tool-call limit. Produce your final answer NOW in "
                        "the JSON format described earlier. Do not call "
                        "any more tools."
                    )
                    continue
                result = registry.run(parsed.tool_call)
                tool_calls_done += 1
                self._logger.info(
                    f"tool_call {parsed.tool_call.tool} -> "
                    f"ok={result.ok} truncated={result.truncated}"
                )
                user_message = (
                    f"[tool_call] {parsed.tool_call.tool}({parsed.tool_call.args})\n\n"
                    + result.to_message()
                )
                continue

            if parsed.final is not None:
                # Final answer — done. Tag the call count for
                # observability without polluting the schema.
                final = dict(parsed.final)
                final.setdefault("tool_iterations", tool_calls_done)
                return final

            # Parse error: no tool_call, no recognisable final shape.
            self._logger.warning(
                f"tool loop got unparseable response at iter={iteration}; "
                "delivering raw text"
            )
            return {
                "output": parsed.raw,
                "structured": False,
                "tool_iterations": tool_calls_done,
            }

        # Loop exhausted without reaching a final answer (the model
        # kept calling tools even after the deliver-now instruction).
        return {
            "error": "tool loop exhausted without final answer",
            "tool_iterations": tool_calls_done,
        }

    @staticmethod
    def _format_stories(stories: list[Any]) -> str:
        """Render the most relevant stories as compact bullet points."""
        lines: list[str] = []
        for entry in stories:
            if not isinstance(entry, dict):
                continue
            summary = str(entry.get("task_description_summary") or "").strip()
            if not summary:
                continue
            approach = str(entry.get("approach_used") or "").strip()
            worked = str(entry.get("what_worked") or "").strip()
            failed = str(entry.get("what_failed") or "").strip()
            bits: list[str] = [f"- {summary}"]
            if approach:
                bits.append(f"  approach: {approach}")
            if worked:
                bits.append(f"  worked: {worked}")
            if failed:
                bits.append(f"  failed: {failed}")
            lines.append("\n".join(bits))
        return "\n".join(lines)

    @staticmethod
    def _format_pitfalls(pitfalls: list[Any]) -> str:
        """Render known pitfalls as compact bullet points."""
        lines: list[str] = []
        for entry in pitfalls:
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
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Delegation path — worker decomposes and asks for a sub-team.
    # ------------------------------------------------------------------
    def _do_delegate(self, assignment: TaskAssignment) -> TaskResult:
        try:
            request = self._request_delegation(assignment)
        except (AgentAPIError, DelegationError) as exc:
            return self._fail_and_result(
                assignment, error=f"delegation failed: {exc}"
            )

        # Mark our own task as DELEGATED — actual sub-team execution is
        # the orchestrator's responsibility. Use the dedicated path so
        # the blackboard's task status reflects DELEGATED, not COMPLETED.
        try:
            self.delegate(
                assignment.task_id,
                subtasks=request.subtasks,
                lessons=[],
            )
        except (KeyError, PermissionError) as exc:
            self._logger.warning(f"delegate() rejected: {exc}")

        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.DELEGATED,
            output={
                "delegated": True,
                "subtasks": request.subtasks,
                "parallelizable": request.parallelizable,
            },
            quality_score=0.5,
        )

    def _request_delegation(self, assignment: TaskAssignment) -> DelegationRequest:
        """Use the model to decompose and return a :class:`DelegationRequest`."""
        situation = (
            f"Task too big to handle alone:\n{assignment.description}\n"
            f"Expected output: {assignment.expected_output}\n\n"
            + DELEGATION_PROMPT
        )
        response = self._think(situation)
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            raise DelegationError(
                assignment.task_id,
                "model did not return parseable JSON for subtasks",
            )

        raw_subtasks = parsed.get("subtasks") or []
        if not isinstance(raw_subtasks, list) or not raw_subtasks:
            raise DelegationError(
                assignment.task_id, "no subtasks returned"
            )

        subtasks: list[dict[str, Any]] = []
        any_parallel = False
        for entry in raw_subtasks:
            if not isinstance(entry, dict):
                continue
            description = str(entry.get("description") or "").strip()
            if not description:
                continue
            complexity = self._coerce_complexity(entry.get("complexity"))
            parallelizable = bool(entry.get("parallelizable", True))
            any_parallel = any_parallel or parallelizable
            subtasks.append(
                {
                    "task_id": str(uuid4()),
                    "description": description,
                    "complexity": complexity.value,
                    "parallelizable": parallelizable,
                }
            )
        if not subtasks:
            raise DelegationError(
                assignment.task_id, "no valid subtask entries"
            )

        return DelegationRequest(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=assignment.conversation_id,
            parent_task_id=assignment.task_id,
            subtasks=subtasks,
            needs_supervisor=True,
            parallelizable=any_parallel,
        )

    def _record_approach(self, approach: str) -> None:
        """Stash the approach on this agent's snapshot.

        Read by :meth:`apex.memory.Blackboard._finalise_agent` when the
        :class:`AgentStory` is built. Failure to update is logged and
        swallowed — it must not abort task completion.
        """
        snap = self.blackboard.active.get_agent(self.agent_id)
        if snap is None:
            return
        merged = {**(snap.metadata or {}), "approach": approach}
        try:
            self.blackboard.active.update_agent(
                self.agent_id, metadata=merged
            )
        except KeyError as exc:
            self._logger.warning(f"could not record approach: {exc}")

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

    # ------------------------------------------------------------------
    # Result helpers
    # ------------------------------------------------------------------
    def _fail_and_result(
        self,
        assignment: TaskAssignment,
        *,
        error: str,
    ) -> TaskResult:
        """Mark the agent failed in the blackboard and return a FAILED result."""
        try:
            self.fail(assignment.task_id, error=error or "unknown error")
        except (KeyError, PermissionError) as exc:
            self._logger.warning(f"fail() rejected: {exc}")
        return self._terminal_result(
            conv_id=assignment.conversation_id,
            task_id=assignment.task_id,
            status=TaskStatus.FAILED,
            output={"error": error},
            quality=0.0,
        )

    def _terminal_result(
        self,
        *,
        conv_id: str,
        task_id: str,
        status: TaskStatus,
        output: Any,
        quality: float,
    ) -> TaskResult:
        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=conv_id,
            task_id=task_id,
            status=status,
            output=output,
            quality_score=quality,
        )


__all__ = ["WORKER_SYSTEM_PROMPT", "Worker"]
