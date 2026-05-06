"""The Orchestrator — entry point of the ecosystem."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from apex.agents.base_agent import BaseAgent
from apex.agents.exceptions import AgentAPIError
from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.core.messages import TaskAssignment, TaskResult
from apex.engine import (
    DecisionAction,
    DecisionContext,
    DecisionCoordinator,
    ParallelExecutor,
    ProgressEvent,
    ProgressEventType,
)
from apex.memory.models import TaskSnapshot
from apex.utils.model_selector import ModelSelector

ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are the APEX brain. You receive a task from the user and "
    "decide what to do yourself and what to delegate. Be decisive and "
    "concrete. When asked for a structured plan, reply with a single "
    "JSON object inside a ```json``` block."
)

ANALYZE_PROMPT_TEMPLATE = (
    "USER TASK\n{description}\n\n"
    "Decide how to handle it. Reply with JSON:\n"
    "{{\n"
    '  "own_part": "<text or null if you delegate everything>",\n'
    '  "delegated_parts": [\n'
    '    {{"description": "<text>", '
    '"complexity": "<TRIVIAL|SIMPLE|MODERATE|COMPLEX|CRITICAL>", '
    '"expected_output": "<text>"}}\n'
    "  ]\n"
    "}}\n"
    "Rules:\n"
    "- Use \"own_part\" only if you can sensibly do part of it yourself.\n"
    "- Keep \"delegated_parts\" empty if you handle it all yourself.\n"
    "- Always return the field, even if empty."
)

SYNTHESIZE_PROMPT_TEMPLATE = (
    "You delegated and/or executed pieces of: {description}\n\n"
    "Here are the partial outputs:\n{partials}\n\n"
    "Synthesise them into a single, DETAILED response. Do not "
    "summarise or omit information — preserve every relevant fact and "
    "piece of analysis the worker(s) produced. The user wants the full "
    "detail, not an abstract.\n\n"
    "Reply with JSON: "
    '{{"final": "<full detailed response>", '
    '"summary": "<one sentence overview>", '
    '"parts_included": <int — how many parts you incorporated>}}.'
)

#: Maximum number of recursive delegation levels the orchestrator
#: will follow. Each level still respects the per-task anti-loop cap
#: (:data:`apex.memory.ActiveMemory.MAX_ATTEMPTS`); this cap is the
#: defence against pyramid blow-ups where every worker just delegates.
MAX_DELEGATION_DEPTH: int = 3


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Orchestrator(BaseAgent):
    """Top-level agent — divides the user's task and aggregates results.

    The orchestrator never spawns more workers than the user's task
    requires, and the anti-loop fuse on each delegated subtask still
    applies (capped by :data:`apex.memory.ActiveMemory.MAX_ATTEMPTS`).
    The orchestrator itself does not retry — if a delegated subtask
    cannot be saved by its supervisor, its FAILED result is folded into
    the final synthesis as-is.

    With a :class:`apex.engine.DecisionCoordinator` injected, the
    orchestrator uses it to decide own_part vs. delegated_parts. The
    coordinator is propagated to every Worker and Supervisor it spawns
    so the engine drives the whole tree.
    """

    role = AgentRole.ORCHESTRATOR

    def __init__(
        self,
        *,
        coordinator: Optional[DecisionCoordinator] = None,
        tool_registry: Any = None,
        red_team_enabled: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._coordinator: Optional[DecisionCoordinator] = coordinator
        # Phase 9: registry forwarded to every Worker the orchestrator
        # spawns. The orchestrator itself does NOT use tools (see
        # CLAUDE.md — supervisor/orchestrator are read-only of agent
        # output, not tool-using participants).
        self._tool_registry = tool_registry
        # Phase 10.2: when True, every supervisor the orchestrator
        # spawns receives a ``red_team_factory`` so an adversarial
        # second-pass review runs after each APPROVED verdict.
        # Default ``False`` keeps the legacy supervisor-only flow.
        self._red_team_enabled: bool = red_team_enabled
        # Phase 10.0: planner confidence captured at analyze time so the
        # synthesis step can include it in the confidence chain. A
        # single-run instance, so this is safe — each ``run_async``
        # call resets it before analyze.
        self._last_planner_confidence: Optional[float] = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self, task_description: str) -> dict[str, Any]:
        """Drive an APEX execution end-to-end and return the final dict."""
        if not task_description or not task_description.strip():
            raise ValueError("task_description must be non-empty")

        conversation_id = str(uuid4())
        root_task_id = str(uuid4())
        complexity = ModelSelector.estimate_complexity(task_description)
        final_result: dict[str, Any] = {"status": "in_progress"}

        try:
            # Register self and the root task in the blackboard.
            self.checkin(root_task_id, task_description, complexity)
            self._register_root_task(
                root_task_id, task_description, complexity
            )

            # 2. Knowledge + analysis.
            knowledge = self.blackboard.what_do_i_know_about(
                task_description, self.role
            )
            try:
                plan = self._analyze_task(
                    task_description,
                    knowledge,
                    root_task_id=root_task_id,
                    complexity=complexity,
                )
            except AgentAPIError as exc:
                self._logger.error(f"analysis failed: {exc}")
                plan = {"own_part": task_description, "delegated_parts": []}

            own_part: Optional[str] = plan.get("own_part") if isinstance(plan, dict) else None
            delegated_parts: list[dict[str, Any]] = (
                plan.get("delegated_parts") or [] if isinstance(plan, dict) else []
            )

            collected: list[dict[str, Any]] = []

            # 4A. Run the orchestrator's own slice if any.
            if isinstance(own_part, str) and own_part.strip():
                own_outcome = self._execute_own_part(
                    own_part, conversation_id, root_task_id, knowledge
                )
                collected.append({"part": "own", "output": own_outcome})

            # 4B. Delegate the rest, sequentially in Phase 3.
            for index, part in enumerate(delegated_parts):
                if not isinstance(part, dict):
                    continue
                description = str(part.get("description") or "").strip()
                if not description:
                    continue
                complexity_value = self._coerce_complexity(part.get("complexity"))
                expected = (
                    str(part.get("expected_output") or description).strip()
                )
                child_result = self._dispatch_part(
                    description=description,
                    expected=expected,
                    complexity=complexity_value,
                    conversation_id=conversation_id,
                    parent_task_id=root_task_id,
                    index=index,
                )
                collected.append(
                    {
                        "part": description,
                        "status": child_result.status.value,
                        "output": child_result.output,
                    }
                )

            # 5. Synthesis.
            try:
                final_result = self._synthesize_results(
                    task_description, collected
                )
            except AgentAPIError as exc:
                self._logger.error(f"synthesis failed: {exc}")
                final_result = {
                    "status": "partial",
                    "error": f"synthesis failed: {exc}",
                    "parts": collected,
                }

            # Mark the root task COMPLETED or FAILED based on the
            # actual content of final_result — see
            # :meth:`_close_orchestrator_root`.
            self._close_orchestrator_root(root_task_id, final_result)

            return final_result
        finally:
            try:
                self.blackboard.close_execution(
                    task_description, final_result
                )
            except Exception as exc:  # noqa: BLE001 — close is best-effort
                self._logger.error(f"close_execution failed: {exc}")

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def _analyze_task(
        self,
        description: str,
        prior_knowledge: dict[str, Any],
        *,
        root_task_id: Optional[str] = None,
        complexity: Optional[TaskComplexity] = None,
    ) -> dict[str, Any]:
        """Decide what the orchestrator does itself vs. delegates.

        With a :class:`DecisionCoordinator` wired in, the engine drives
        the call. Without one, falls back to the Phase 3 prompt.
        """
        if (
            self._coordinator is not None
            and root_task_id is not None
            and complexity is not None
        ):
            return self._analyze_task_with_engine(
                description=description,
                root_task_id=root_task_id,
                complexity=complexity,
                prior_knowledge=prior_knowledge,
            )

        prompt = ANALYZE_PROMPT_TEMPLATE.format(description=description)
        if prior_knowledge.get("similar_stories"):
            prompt += (
                f"\n\nPrior stories available: "
                f"{len(prior_knowledge['similar_stories'])}."
            )
        response = self._call_api(
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            user_message=prompt,
            include_history=False,
        )
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            return {"own_part": description, "delegated_parts": []}
        return parsed

    def _analyze_task_with_engine(
        self,
        *,
        description: str,
        root_task_id: str,
        complexity: TaskComplexity,
        prior_knowledge: dict[str, Any],
    ) -> dict[str, Any]:
        """Engine-driven version of :meth:`_analyze_task`.

        When a tool registry is wired in (Phase 9), the engine is told
        explicitly that workers — and only workers — have access to
        the read-only tools. Without this hint the orchestrator
        regularly chose ``own_part`` for filesystem-inspection tasks,
        which then ran in the orchestrator (which has no tools) and
        produced an honest "I cannot read files" answer instead of
        delegating to a worker that *can*.
        """
        coordinator = self._coordinator
        assert coordinator is not None

        augmented_description = description
        if self._tool_registry is not None:
            tool_names = ", ".join(self._tool_registry.names())
            augmented_description = (
                f"{description}\n\n"
                f"[ENVIRONMENT NOTE] Workers in this run can call the "
                f"following read-only tools: {tool_names}. The "
                f"orchestrator (you) does NOT have tool access — if "
                f"the task requires reading files, listing directories "
                f"or searching the workspace, delegate it to a worker."
            )

        ctx = DecisionContext(
            task_id=root_task_id,
            task_description=augmented_description,
            complexity=complexity,
            agent_id=self.agent_id,
            agent_role=self.role,
            prior_knowledge=prior_knowledge,
            context={},
        )
        decision = coordinator.decide(
            ctx, self._engine_api_caller(), self.blackboard
        )

        # Phase 10.0 — capture planner confidence so the synthesis step
        # can fold it into the confidence chain. ``decision.plan`` is
        # the TaskPlan produced upstream; its ``confidence`` field
        # records how sure the planner is. ``None`` when no plan was
        # generated (degenerate paths) — surfaced as such, never faked.
        plan = getattr(decision, "plan", None)
        if plan is not None and hasattr(plan, "confidence"):
            self._last_planner_confidence = float(plan.confidence)
        else:
            self._last_planner_confidence = None

        if (
            decision.action == DecisionAction.DELEGATE
            and decision.decomposition is not None
            and decision.decomposition.subtasks
        ):
            delegated = []
            for sub in decision.decomposition.subtasks:
                delegated.append(
                    {
                        "description": sub.description,
                        "complexity": sub.complexity.value,
                        "expected_output": (
                            sub.expected_output or sub.description
                        ),
                    }
                )
            return {"own_part": None, "delegated_parts": delegated}

        # EXECUTE_ALONE / ASK_CLARIFICATION / unexpected → normally the
        # orchestrator runs ``own_part`` itself.
        #
        # Phase 9 exception: when a tool registry is wired in, ``own_part``
        # would run inside the orchestrator (which has NO tool access by
        # design). Instead, delegate the whole task as a single subtask
        # to a worker — workers DO have tools, so the task can actually
        # be served. Without this, an enabled-tools run on a task the
        # engine considers EXECUTE_ALONE produces an honest-but-useless
        # "I cannot read files" answer.
        if self._tool_registry is not None:
            return {
                "own_part": None,
                "delegated_parts": [
                    {
                        "description": description,
                        "complexity": complexity.value,
                        "expected_output": description,
                    }
                ],
            }

        return {"own_part": description, "delegated_parts": []}


    # ------------------------------------------------------------------
    # Own-part execution
    # ------------------------------------------------------------------
    def _execute_own_part(
        self,
        own_part: str,
        conversation_id: str,
        parent_task_id: str,
        knowledge: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute the slice the orchestrator chose to handle itself."""
        prompt_parts = [f"OWN SLICE\n{own_part}"]
        if knowledge.get("known_pitfalls"):
            prompt_parts.append(
                f"KNOWN PITFALLS: {knowledge['known_pitfalls']}"
            )
        prompt_parts.append(
            'Reply with JSON: {"output": "<text>", '
            '"lessons_learned": [<strings>]}.'
        )
        try:
            response = self._call_api(
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
                user_message="\n\n".join(prompt_parts),
                include_history=True,
            )
        except AgentAPIError as exc:
            self._logger.error(f"own-part API call exhausted: {exc}")
            return {"error": str(exc)}
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            return {"output": response, "structured": False}
        return parsed

    # ------------------------------------------------------------------
    # Delegation
    # ------------------------------------------------------------------
    def _dispatch_part(
        self,
        *,
        description: str,
        expected: str,
        complexity: TaskComplexity,
        conversation_id: str,
        parent_task_id: str,
        index: int,
        depth: int = 0,
    ) -> TaskResult:
        """Build the sub-team for one delegated part and run it.

        When the worker returns ``status=DELEGATED`` (i.e. it decomposed
        the task instead of executing it), we recurse on each subtask.
        Recursion stops at :data:`MAX_DELEGATION_DEPTH` to prevent
        pyramid blow-ups.
        """
        # Local import to avoid a startup-time circular dependency.
        from apex.agents.factory import create_supervisor, create_worker

        sub_task_id = str(uuid4())

        worker = create_worker(
            self.blackboard,
            complexity=complexity,
            parent_id=self.agent_id,
            client=self._client,
            coordinator=self._coordinator,
            tool_registry=self._tool_registry,
        )
        supervisor = create_supervisor(
            self.blackboard,
            parent_id=self.agent_id,
            client=self._client,
            coordinator=self._coordinator,
            red_team_factory=self._build_red_team_factory(),
        )

        # Register the child task in active memory so attempt tracking,
        # ownership and metrics are coherent.
        self.blackboard.active.register_task(
            TaskSnapshot(
                task_id=sub_task_id,
                description=description,
                complexity=complexity,
                status=TaskStatus.IN_PROGRESS,
                assigned_to=worker.agent_id,
                supervisor_id=supervisor.agent_id,
                parent_task_id=parent_task_id,
                started_at=_utcnow(),
            )
        )

        assignment = TaskAssignment(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=worker.agent_id,
            conversation_id=conversation_id,
            task_id=sub_task_id,
            description=description,
            context={
                "index": index,
                "parent_task_id": parent_task_id,
                "delegation_depth": depth,
            },
            expected_output=expected,
            complexity=complexity,
            parent_task_id=parent_task_id,
            requires_supervisor=True,
        )

        worker_factory = self._make_worker_factory(
            complexity=complexity, sub_task_id=sub_task_id
        )

        result = supervisor.oversee(
            assignment, worker, worker_factory=worker_factory
        )

        # Recursive delegation: if the worker decomposed the task and
        # the supervisor accepted the decomposition (status=DELEGATED),
        # dispatch each subtask too — this is what makes APEX a
        # multi-level delegation system rather than a one-shot
        # orchestrator.
        if (
            result.status == TaskStatus.DELEGATED
            and depth + 1 < MAX_DELEGATION_DEPTH
            and isinstance(result.output, dict)
            and result.output.get("delegated")
        ):
            return self._expand_delegation(
                parent_result=result,
                conversation_id=conversation_id,
                parent_task_id=sub_task_id,
                depth=depth + 1,
            )

        if (
            result.status == TaskStatus.DELEGATED
            and depth + 1 >= MAX_DELEGATION_DEPTH
        ):
            self._logger.warning(
                f"max delegation depth ({MAX_DELEGATION_DEPTH}) reached "
                f"on task {sub_task_id}; not recursing further"
            )

        return result

    def _expand_delegation(
        self,
        *,
        parent_result: TaskResult,
        conversation_id: str,
        parent_task_id: str,
        depth: int,
    ) -> TaskResult:
        """Dispatch each subtask in a worker's delegation request.

        Returns a single aggregate :class:`TaskResult` whose ``output``
        carries the per-subtask results. Status is ``COMPLETED`` if at
        least one subtask completed and none failed catastrophically;
        ``FAILED`` if every subtask failed.
        """
        subtasks = parent_result.output.get("subtasks") or []
        if not isinstance(subtasks, list) or not subtasks:
            return parent_result

        sub_results: list[dict[str, Any]] = []
        any_completed = False
        all_failed = True

        for sub_index, sub in enumerate(subtasks):
            if not isinstance(sub, dict):
                continue
            sub_description = str(sub.get("description") or "").strip()
            if not sub_description:
                continue
            sub_complexity = self._coerce_complexity(sub.get("complexity"))
            sub_expected = str(
                sub.get("expected_output") or sub_description
            ).strip()

            sub_outcome = self._dispatch_part(
                description=sub_description,
                expected=sub_expected,
                complexity=sub_complexity,
                conversation_id=conversation_id,
                parent_task_id=parent_task_id,
                index=sub_index,
                depth=depth,
            )
            if sub_outcome.status == TaskStatus.COMPLETED:
                any_completed = True
                all_failed = False
            elif sub_outcome.status != TaskStatus.FAILED:
                all_failed = False

            sub_results.append(
                {
                    "task_id": sub_outcome.task_id,
                    "description": sub_description,
                    "status": sub_outcome.status.value,
                    "output": sub_outcome.output,
                }
            )

        aggregate_status = (
            TaskStatus.FAILED if all_failed and sub_results else
            TaskStatus.COMPLETED if any_completed else
            TaskStatus.DELEGATED
        )
        aggregate_quality = 0.7 if any_completed else 0.0

        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=conversation_id,
            task_id=parent_task_id,
            status=aggregate_status,
            output={
                "delegated": True,
                "depth": depth,
                "sub_results": sub_results,
            },
            quality_score=aggregate_quality,
        )

    def _build_red_team_factory(self):
        """Phase 10.2 — closure that creates a fresh ``RedTeam`` per review.

        Returns ``None`` when red-team is not enabled, so the
        supervisor's ``red_team_factory`` slot stays ``None`` and the
        legacy single-reviewer flow runs unchanged. When enabled, the
        closure captures the orchestrator's ``client``, ``blackboard``
        and ``tool_registry`` so each spawned RedTeam shares the same
        backend client (saves construction cost) and operates inside
        the same workspace as its sibling worker.
        """
        if not self._red_team_enabled:
            return None
        from apex.agents.factory import create_red_team

        blackboard = self.blackboard
        parent_id = self.agent_id
        client = self._client
        tool_registry = self._tool_registry

        def factory():
            return create_red_team(
                blackboard,
                parent_id=parent_id,
                client=client,
                tool_registry=tool_registry,
            )

        return factory

    def _make_worker_factory(
        self,
        *,
        complexity: TaskComplexity,
        sub_task_id: str,
    ):
        """Produce a closure that creates a fresh worker for the same sub-task."""
        from apex.agents.factory import create_worker

        blackboard = self.blackboard
        parent_id = self.agent_id
        client = self._client
        coordinator = self._coordinator
        tool_registry = self._tool_registry

        def factory():
            new_worker = create_worker(
                blackboard,
                complexity=complexity,
                parent_id=parent_id,
                client=client,
                coordinator=coordinator,
                tool_registry=tool_registry,
            )
            return new_worker

        return factory

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def _synthesize_results(
        self,
        description: str,
        collected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate every part into one coherent return value."""
        if not collected:
            return {"status": "noop", "summary": "No parts produced output."}

        partials_str = "\n".join(
            f"- {item}" for item in collected
        )
        prompt = SYNTHESIZE_PROMPT_TEMPLATE.format(
            description=description, partials=partials_str
        )
        response = self._call_api(
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            user_message=prompt,
            include_history=False,
        )
        parsed = self._parse_json_response(response)
        if parsed.get("parse_error"):
            # Common cause: the model wrapped JSON in nested fences,
            # added prose preamble, or mixed in Python triple-quotes.
            # The tolerant parser already tries several recoveries; a
            # single retry with an explicit "raw JSON only" system
            # prompt usually rescues these cases without resorting to
            # a degraded ``partial`` result.
            retry_response, retry_parsed = self._retry_synthesis_strict(prompt)
            if not retry_parsed.get("parse_error"):
                retry_parsed.setdefault("status", "ok")
                retry_parsed.setdefault("parts", collected)
                retry_parsed.setdefault(
                    "confidence_chain", self._build_confidence_chain(collected)
                )
                return retry_parsed
            # Both attempts failed — preserve both raw payloads so the
            # operator can still recover the answer manually.
            return {
                "status": "ok",
                "summary": "Synthesis returned non-JSON.",
                "raw": response,
                "raw_retry": retry_response,
                "parts": collected,
                "confidence_chain": self._build_confidence_chain(collected),
            }
        parsed.setdefault("status", "ok")
        parsed.setdefault("parts", collected)
        parsed.setdefault(
            "confidence_chain", self._build_confidence_chain(collected)
        )
        return parsed

    def _build_confidence_chain(
        self,
        collected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Assemble the per-execution confidence chain (Phase 10.0).

        Pulls together what's already accessible at synthesis time:

        * ``planner``: confidence the planner had in its decomposition
          (captured by :meth:`_analyze_task_with_engine`).
        * ``parts``: per-delegated-part summary including the worker's
          self-evaluation confidence (when present in ``output``)
          and the supervisor's terminal status (COMPLETED → approved,
          FAILED → rejected).

        Honesty principle: every field that we cannot back is left
        as ``None`` rather than padded. The operator can read the
        chain and tell at a glance "the planner was at 0.45 — treat
        this output with caveats."
        """
        parts_chain: list[dict[str, Any]] = []
        for entry in collected:
            if not isinstance(entry, dict):
                continue
            output = entry.get("output")
            self_eval_conf: Optional[float] = None
            if isinstance(output, dict):
                self_eval = output.get("self_evaluation")
                if isinstance(self_eval, dict):
                    raw = self_eval.get("confidence_score")
                    if isinstance(raw, (int, float)):
                        self_eval_conf = float(raw)
            parts_chain.append(
                {
                    "part": entry.get("part"),
                    "supervisor_status": entry.get("status"),
                    "worker_self_eval_confidence": self_eval_conf,
                }
            )

        return {
            "planner": self._last_planner_confidence,
            "parts": parts_chain,
        }

    def _retry_synthesis_strict(
        self,
        user_prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        """One extra attempt at the synthesis call with a strict prompt.

        Returns ``(raw_response, parsed_or_error_dict)``. The strict
        prompt explicitly forbids fences, prose preamble, and any
        wrapping — the failure modes we have observed in the wild
        with smaller / quantised models. If the retry itself raises
        (network error, exhausted retries inside ``_call_api``), the
        caller falls back to its degraded ``partial`` path.
        """
        strict_system = (
            ORCHESTRATOR_SYSTEM_PROMPT
            + " CRITICAL: reply with RAW JSON only. Do not wrap your "
            "answer in code fences, do not add prose before or after, "
            "do not use triple-quoted strings. Your response must "
            "start with `{` and end with `}`."
        )
        try:
            response = self._call_api(
                system_prompt=strict_system,
                user_message=user_prompt,
                include_history=False,
            )
        except Exception:  # noqa: BLE001 — retry is best-effort
            return ("", {"raw": "", "parse_error": True})
        return (response, self._parse_json_response(response))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _register_root_task(
        self,
        task_id: str,
        description: str,
        complexity: TaskComplexity,
    ) -> None:
        self.blackboard.active.register_task(
            TaskSnapshot(
                task_id=task_id,
                description=description,
                complexity=complexity,
                status=TaskStatus.IN_PROGRESS,
                assigned_to=self.agent_id,
                started_at=_utcnow(),
            )
        )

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
    def _final_result_has_error(final_result: Any) -> tuple[bool, str]:
        """Return ``(had_error, error_message)`` for ``final_result``.

        We treat a result as failing when:

        * it carries an explicit ``"error"`` field, OR
        * its ``"status"`` is anything other than ``"ok"`` /
          ``"completed"`` (e.g. ``"partial"``), OR
        * any entry in ``"parts"`` carries an ``"error"`` field.

        This is what the orchestrator uses to decide whether to call
        :meth:`complete` or :meth:`fail` on the root task — without
        this check, an execution that silently swallowed API errors
        would still archive as ``success=True``.
        """
        if not isinstance(final_result, dict):
            return False, ""

        if final_result.get("error"):
            return True, str(final_result["error"])

        status = str(final_result.get("status") or "").lower()
        if status and status not in ("ok", "completed", "in_progress"):
            return True, f"status={status}"

        parts = final_result.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict) and part.get("error"):
                    return True, str(part["error"])

        return False, ""

    def _close_orchestrator_root(
        self,
        root_task_id: str,
        final_result: dict[str, Any],
    ) -> None:
        """Mark the orchestrator's root task COMPLETED or FAILED honestly.

        Replaces the unconditional ``self.complete(...)`` so that
        :class:`ExecutionSummary.success` reflects reality. When the
        synthesis or any sub-part swallowed an API error, we record
        the run as failed rather than pretending it worked.
        """
        had_error, error_msg = self._final_result_has_error(final_result)
        if had_error:
            try:
                self.fail(root_task_id, error_msg, lessons=[])
            except (KeyError, PermissionError) as exc:
                self._logger.warning(
                    f"orchestrator fail() rejected: {exc}"
                )
            return
        try:
            self.complete(root_task_id, final_result, lessons=[])
        except (KeyError, PermissionError) as exc:
            self._logger.warning(
                f"orchestrator complete() rejected: {exc}"
            )

    # ------------------------------------------------------------------
    # Async batch helpers (Phase 5 + recursive delegation)
    # ------------------------------------------------------------------
    def _build_assignments(
        self,
        parts: list[dict[str, Any]],
        *,
        conversation_id: str,
        parent_task_id: str,
    ) -> list[TaskAssignment]:
        """Turn raw delegated_parts dicts into ``TaskAssignment`` objects.

        Each assignment is also registered in the blackboard's active
        memory so attempt tracking and ownership are coherent. Used by
        ``run_async`` and by the recursive expansion path so both go
        through identical bookkeeping.
        """
        assignments: list[TaskAssignment] = []
        for index, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            description = str(part.get("description") or "").strip()
            if not description:
                continue
            sub_complexity = self._coerce_complexity(part.get("complexity"))
            expected = str(
                part.get("expected_output") or description
            ).strip()
            sub_task_id = str(uuid4())
            assignments.append(
                TaskAssignment(
                    sender_id=self.agent_id,
                    sender_role=self.role,
                    receiver_id=None,
                    conversation_id=conversation_id,
                    task_id=sub_task_id,
                    description=description,
                    context={
                        "index": index,
                        "parent_task_id": parent_task_id,
                    },
                    expected_output=expected,
                    complexity=sub_complexity,
                    parent_task_id=parent_task_id,
                    requires_supervisor=True,
                )
            )
        for assignment in assignments:
            self.blackboard.active.register_task(
                TaskSnapshot(
                    task_id=assignment.task_id,
                    description=assignment.description,
                    complexity=assignment.complexity,
                    status=TaskStatus.IN_PROGRESS,
                    parent_task_id=parent_task_id,
                    started_at=_utcnow(),
                )
            )
        return assignments

    async def _run_delegated_batch_async(
        self,
        assignments: list[TaskAssignment],
        *,
        conversation_id: str,
        depth: int,
        on_progress: Any,
    ) -> list[TaskResult]:
        """Run a batch of delegated assignments and recursively expand.

        Mirrors the sync ``_dispatch_part`` / ``_expand_delegation``
        recursion: when a worker returns ``status=DELEGATED`` (i.e.
        decomposed its task instead of executing it), the subtasks are
        dispatched too — bounded by :data:`MAX_DELEGATION_DEPTH`. Without
        this, the documented "delegation is recursive" promise was only
        true on the sync ``run`` path; ``run_apex`` (production) uses
        ``run_async`` and was missing the recursion entirely.
        """
        if not assignments:
            return []

        def worker_factory_for(assignment: TaskAssignment):
            from apex.agents.factory import create_worker

            worker = create_worker(
                self.blackboard,
                complexity=assignment.complexity,
                parent_id=self.agent_id,
                client=self._client,
                coordinator=self._coordinator,
                tool_registry=self._tool_registry,
            )
            self.blackboard.active.update_task(
                assignment.task_id,
                caller_id=None,
                assigned_to=worker.agent_id,
            )
            return worker

        def supervisor_factory_for(assignment: TaskAssignment):
            from apex.agents.factory import create_supervisor

            supervisor = create_supervisor(
                self.blackboard,
                parent_id=self.agent_id,
                client=self._client,
                coordinator=self._coordinator,
                red_team_factory=self._build_red_team_factory(),
            )
            self.blackboard.active.update_task(
                assignment.task_id,
                caller_id=None,
                supervisor_id=supervisor.agent_id,
            )
            return supervisor

        executor = ParallelExecutor()
        results = await executor.run_parallel(
            assignments,
            worker_factory=worker_factory_for,
            supervisor_factory=supervisor_factory_for,
            blackboard=self.blackboard,
            on_progress=on_progress,
        )

        # Expand any worker that returned DELEGATED into a real subtree.
        expanded: list[TaskResult] = []
        for assignment, result in zip(assignments, results):
            if (
                result.status == TaskStatus.DELEGATED
                and depth + 1 < MAX_DELEGATION_DEPTH
                and isinstance(result.output, dict)
                and result.output.get("delegated")
            ):
                raw_subtasks = result.output.get("subtasks") or []
                if isinstance(raw_subtasks, list) and raw_subtasks:
                    sub_assignments = self._build_assignments(
                        [s for s in raw_subtasks if isinstance(s, dict)],
                        conversation_id=conversation_id,
                        parent_task_id=assignment.task_id,
                    )
                    sub_results = await self._run_delegated_batch_async(
                        sub_assignments,
                        conversation_id=conversation_id,
                        depth=depth + 1,
                        on_progress=on_progress,
                    )
                    expanded.append(
                        self._aggregate_subresults(
                            assignment=assignment,
                            sub_assignments=sub_assignments,
                            sub_results=sub_results,
                            depth=depth + 1,
                            conversation_id=conversation_id,
                        )
                    )
                    continue
            if (
                result.status == TaskStatus.DELEGATED
                and depth + 1 >= MAX_DELEGATION_DEPTH
            ):
                self._logger.warning(
                    f"max delegation depth ({MAX_DELEGATION_DEPTH}) reached "
                    f"on task {assignment.task_id}; not recursing further"
                )
            expanded.append(result)
        return expanded

    def _aggregate_subresults(
        self,
        *,
        assignment: TaskAssignment,
        sub_assignments: list[TaskAssignment],
        sub_results: list[TaskResult],
        depth: int,
        conversation_id: str,
    ) -> TaskResult:
        """Fold expanded subtask results into a single ``TaskResult``.

        Async counterpart of :meth:`_expand_delegation`. The aggregate's
        status is COMPLETED if at least one subtask completed,
        FAILED if every subtask failed, DELEGATED otherwise.
        """
        sub_payloads: list[dict[str, Any]] = []
        any_completed = False
        all_failed = True
        for sub_assignment, sub_result in zip(sub_assignments, sub_results):
            if sub_result.status == TaskStatus.COMPLETED:
                any_completed = True
                all_failed = False
            elif sub_result.status != TaskStatus.FAILED:
                all_failed = False
            sub_payloads.append(
                {
                    "task_id": sub_result.task_id,
                    "description": sub_assignment.description,
                    "status": sub_result.status.value,
                    "output": sub_result.output,
                }
            )
        aggregate_status = (
            TaskStatus.FAILED if all_failed and sub_payloads else
            TaskStatus.COMPLETED if any_completed else
            TaskStatus.DELEGATED
        )
        aggregate_quality = 0.7 if any_completed else 0.0
        return TaskResult(
            sender_id=self.agent_id,
            sender_role=self.role,
            receiver_id=None,
            conversation_id=conversation_id,
            task_id=assignment.task_id,
            status=aggregate_status,
            output={
                "delegated": True,
                "depth": depth,
                "sub_results": sub_payloads,
            },
            quality_score=aggregate_quality,
        )

    # ------------------------------------------------------------------
    # Async / parallel surface (Phase 5)
    # ------------------------------------------------------------------
    async def run_async(self, task_description: str) -> dict[str, Any]:
        """Async, parallel version of :meth:`Orchestrator.run`.

        The own_part and the delegated parts run concurrently. Delegated
        parts go through :class:`ParallelExecutor` so they respect the
        ``MAX_CONCURRENT`` cap.
        """
        if not task_description or not task_description.strip():
            raise ValueError("task_description must be non-empty")

        conversation_id = str(uuid4())
        root_task_id = str(uuid4())
        complexity = ModelSelector.estimate_complexity(task_description)
        final_result: dict[str, Any] = {"status": "in_progress"}
        on_progress = _print_progress_event

        try:
            self.checkin(root_task_id, task_description, complexity)
            self._register_root_task(root_task_id, task_description, complexity)

            knowledge = self.blackboard.what_do_i_know_about(
                task_description, self.role,
            )
            try:
                plan = await asyncio.to_thread(
                    self._analyze_task,
                    task_description,
                    knowledge,
                    root_task_id=root_task_id,
                    complexity=complexity,
                )
            except AgentAPIError as exc:
                self._logger.error(f"analysis failed: {exc}")
                plan = {"own_part": task_description, "delegated_parts": []}

            own_part: Optional[str] = (
                plan.get("own_part") if isinstance(plan, dict) else None
            )
            delegated_parts: list[dict[str, Any]] = (
                plan.get("delegated_parts") or []
                if isinstance(plan, dict) else []
            )

            delegated_assignments = self._build_assignments(
                delegated_parts,
                conversation_id=conversation_id,
                parent_task_id=root_task_id,
            )

            coroutines: list[Any] = []
            if isinstance(own_part, str) and own_part.strip():
                coroutines.append(
                    asyncio.to_thread(
                        self._execute_own_part,
                        own_part, conversation_id, root_task_id, knowledge,
                    )
                )

            if delegated_assignments:
                coroutines.append(
                    self._run_delegated_batch_async(
                        delegated_assignments,
                        conversation_id=conversation_id,
                        depth=0,
                        on_progress=on_progress,
                    )
                )

            gathered: list[Any] = []
            if coroutines:
                gathered = await asyncio.gather(
                    *coroutines, return_exceptions=True,
                )

            collected: list[dict[str, Any]] = []
            cursor = 0
            if isinstance(own_part, str) and own_part.strip():
                own_outcome = gathered[cursor] if cursor < len(gathered) else None
                cursor += 1
                if isinstance(own_outcome, BaseException):
                    collected.append({"part": "own", "error": str(own_outcome)})
                else:
                    collected.append({"part": "own", "output": own_outcome})

            if delegated_assignments and cursor < len(gathered):
                delegated_outcomes = gathered[cursor]
                if isinstance(delegated_outcomes, BaseException):
                    for assignment in delegated_assignments:
                        collected.append({
                            "part": assignment.description,
                            "status": "FAILED",
                            "error": str(delegated_outcomes),
                        })
                else:
                    for assignment, result in zip(
                        delegated_assignments, delegated_outcomes,
                    ):
                        collected.append({
                            "part": assignment.description,
                            "status": result.status.value,
                            "output": result.output,
                        })

            try:
                final_result = await asyncio.to_thread(
                    self._synthesize_results, task_description, collected,
                )
            except AgentAPIError as exc:
                self._logger.error(f"synthesis failed: {exc}")
                final_result = {
                    "status": "partial",
                    "error": f"synthesis failed: {exc}",
                    "parts": collected,
                }

            self._close_orchestrator_root(root_task_id, final_result)

            return final_result
        finally:
            try:
                self.blackboard.close_execution(task_description, final_result)
            except Exception as exc:  # noqa: BLE001
                self._logger.error(f"close_execution failed: {exc}")

    async def _resolve_contradiction(
        self,
        result_a: TaskResult,
        result_b: TaskResult,
        original_task: TaskAssignment,
    ) -> TaskResult:
        """When two agents disagreed, the supervisor (engine) picks.

        Calls :meth:`DecisionCoordinator.supervisor_review` with the
        two results glued together so the engine can see both. The
        higher-quality one is returned; the verdict is folded into
        its output as ``contradiction_resolved=True``.
        """
        if self._coordinator is None:
            return (
                result_a
                if result_a.quality_score >= result_b.quality_score
                else result_b
            )

        combined = {
            "result_a": result_a.output,
            "result_b": result_b.output,
            "quality_a": result_a.quality_score,
            "quality_b": result_b.quality_score,
        }
        evaluation = await asyncio.to_thread(
            self._coordinator.supervisor_review,
            original_task.description,
            original_task.expected_output,
            combined,
            None,
            self.agent_id,
            original_task.task_id,
            self._engine_api_caller(),
        )
        chosen = (
            result_a
            if result_a.quality_score >= result_b.quality_score
            else result_b
        )
        new_output = (
            chosen.output if isinstance(chosen.output, dict)
            else {"output": chosen.output}
        )
        new_output = {
            **new_output,
            "contradiction_resolved": True,
            "verdict": evaluation.verdict.value,
            "gaps": evaluation.gaps,
        }
        return chosen.model_copy(update={"output": new_output})


# ---------------------------------------------------------------------------
# Module-level helpers used by Orchestrator.run_async
# ---------------------------------------------------------------------------

#: ASCII markers for ``on_progress`` console output. Plain ASCII to
#: avoid encoding issues on Windows terminals.
_PROGRESS_MARKERS: dict[str, str] = {
    ProgressEventType.AGENT_STARTED.value: "[start]",
    ProgressEventType.AGENT_COMPLETED.value: "[done] ",
    ProgressEventType.AGENT_FAILED.value: "[fail] ",
    ProgressEventType.DEPENDENCY_WAITING.value: "[wait] ",
    ProgressEventType.DEPENDENCY_RESOLVED.value: "[resolved]",
    ProgressEventType.SUPERVISOR_INTERVENED.value: "[interv]",
    ProgressEventType.CONTRADICTION_DETECTED.value: "[!]    ",
    ProgressEventType.CONTRADICTION_RESOLVED.value: "[->]   ",
    ProgressEventType.PARALLEL_BATCH_COMPLETE.value: "[batch]",
}


def _print_progress_event(event: ProgressEvent) -> None:
    """Default ``on_progress`` handler — one short line per event.

    Goes straight to stdout via :func:`print` so it doesn't compete
    with the structured logger. The orchestrator passes this when no
    custom callback is supplied.
    """
    marker = _PROGRESS_MARKERS.get(
        event.event_type.value
        if hasattr(event.event_type, "value") else str(event.event_type),
        "[evt]  ",
    )
    short_id = (event.agent_id or "")[:8]
    print(f"[APEX] {marker} {short_id} {event.message}")


__all__ = ["ORCHESTRATOR_SYSTEM_PROMPT", "Orchestrator"]
