"""Task decomposition — split honestly, never by convenience.

The :class:`TaskDecomposer` produces up to four subtasks per call. If
the task does not split into independent natural parts, it returns a
single subtask whose description is the original task. The rule is on
purpose: APEX prefers escalating complexity over fake division.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.core.enums import TaskComplexity
from apex.memory._text import keyword_similarity, tokenize

ApiCaller = Callable[[str, str], str]

DECOMPOSER_SYSTEM_PROMPT = (
    "You divide tasks into their natural parts — never for convenience. "
    "Up to four parts. Use as many as the task naturally has, and no "
    "more. If the task does not split into independent natural parts, "
    "return ONE subtask containing the whole task. Do not invent parts "
    "that do not exist. Reply with a single ```json``` fenced object."
)

DECOMPOSER_USER_TEMPLATE = (
    "TASK\n{description}\n\n"
    "CONTEXT\n{context}\n\n"
    "Reply with JSON:\n"
    "{{\n"
    '  "subtasks": [\n'
    '    {{"description": "<text>", "expected_output": "<text>",\n'
    '      "complexity": "<TRIVIAL|SIMPLE|MODERATE|COMPLEX|CRITICAL>",\n'
    '      "depends_on": []}}\n'
    "  ],\n"
    '  "division_reasoning": "<short>",\n'
    '  "can_parallelize": <bool>\n'
    "}}"
)

#: Maximum number of subtasks the decomposer is allowed to return.
MAX_SUBTASKS: int = 4

#: A success rate above this threshold across recent prior stories
#: indicates the agent should NOT decompose — solo execution worked.
SUCCESS_THRESHOLD: float = 0.6


class SubTask(BaseModel):
    """One subtask inside a :class:`DecomposedTask`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    subtask_id: str = Field(default_factory=lambda: str(uuid4()))
    description: str = Field(..., min_length=1)
    expected_output: str = Field(default="")
    complexity: TaskComplexity = Field(default=TaskComplexity.MODERATE)
    depends_on: list[str] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)


class DecomposedTask(BaseModel):
    """The output of :meth:`TaskDecomposer.decompose`."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    original_task_id: str = Field(..., min_length=1)
    subtasks: list[SubTask] = Field(default_factory=list, max_length=MAX_SUBTASKS)
    division_reasoning: str = Field(default="")
    can_parallelize: bool = Field(default=False)
    created_by: str = Field(..., min_length=1)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class TaskDecomposer:
    """Decides whether a task should be split, and how."""

    @classmethod
    def should_decompose(
        cls,
        task_description: str,
        complexity: TaskComplexity,
        prior_knowledge: dict[str, Any],
    ) -> bool:
        """Should the agent split this task?

        Rules first, then institutional knowledge:

        * ``TRIVIAL`` / ``SIMPLE`` → always ``False`` (do it solo).
        * ``COMPLEX`` / ``CRITICAL`` → ``True`` unless prior solo runs
          succeeded for this kind of task.
        * ``MODERATE`` → consult prior stories. If most relevant
          stories ended in success, do it solo; if they ended in
          failure, decompose.
        """
        if complexity in (TaskComplexity.TRIVIAL, TaskComplexity.SIMPLE):
            return False

        relevance = cls._story_signal(task_description, prior_knowledge)

        if complexity in (TaskComplexity.COMPLEX, TaskComplexity.CRITICAL):
            # COMPLEX defaults to decomposition; only a strong solo
            # success record reverses it.
            if relevance.get("solo_success_rate", 0.0) >= SUCCESS_THRESHOLD:
                return False
            return True

        # MODERATE — neutral default; tip toward whatever past evidence shows.
        if relevance["sample_size"] == 0:
            return False  # no history → trust the rule (do alone)
        if relevance["solo_success_rate"] >= SUCCESS_THRESHOLD:
            return False
        if relevance["solo_failure_rate"] >= SUCCESS_THRESHOLD:
            return True
        return False

    @classmethod
    def decompose(
        cls,
        task_description: str,
        context: dict[str, Any],
        agent_id: str,
        parent_task_id: str,
        api_caller: ApiCaller,
    ) -> DecomposedTask:
        """Ask the model for a decomposition and validate it.

        On any error or unparseable answer, returns a one-subtask
        decomposition that just re-states the original task. Callers
        should treat that as "the model declined to split" and
        proceed accordingly.
        """
        user_message = DECOMPOSER_USER_TEMPLATE.format(
            description=task_description,
            context=cls._summarise(context),
        )
        try:
            raw = api_caller(DECOMPOSER_SYSTEM_PROMPT, user_message)
        except Exception:  # noqa: BLE001 — degrade gracefully
            return cls._single_subtask(
                task_description, parent_task_id, agent_id,
                reason="decomposer API call failed",
            )

        parsed = cls._parse_json(raw)
        if parsed is None:
            return cls._single_subtask(
                task_description, parent_task_id, agent_id,
                reason="decomposer returned non-JSON",
            )

        return cls._build(
            parsed,
            task_description=task_description,
            parent_task_id=parent_task_id,
            agent_id=agent_id,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _story_signal(
        description: str,
        prior_knowledge: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute a simple solo-success / solo-failure signal.

        We treat each prior story as one data point: an entry with
        non-empty ``what_worked`` and empty ``what_failed`` is a solo
        success; an entry with non-empty ``what_failed`` is a solo
        failure. Stories irrelevant to ``description`` are ignored
        (Jaccard similarity below 0.2).
        """
        if not isinstance(prior_knowledge, dict):
            return {"sample_size": 0, "solo_success_rate": 0.0, "solo_failure_rate": 0.0}
        stories = prior_knowledge.get("similar_stories") or []
        if not isinstance(stories, list) or not stories:
            return {"sample_size": 0, "solo_success_rate": 0.0, "solo_failure_rate": 0.0}

        success = 0
        failure = 0
        relevant = 0
        target_tokens = tokenize(description)
        for entry in stories:
            if not isinstance(entry, dict):
                continue
            haystack = str(entry.get("task_description_summary") or "")
            if not haystack:
                continue
            sim = keyword_similarity(description, haystack) if target_tokens else 0.0
            if sim < 0.2:
                continue
            relevant += 1
            failed = str(entry.get("what_failed") or "").strip()
            worked = str(entry.get("what_worked") or "").strip()
            if failed:
                failure += 1
            elif worked:
                success += 1
        if relevant == 0:
            return {
                "sample_size": 0,
                "solo_success_rate": 0.0,
                "solo_failure_rate": 0.0,
            }
        return {
            "sample_size": relevant,
            "solo_success_rate": success / relevant,
            "solo_failure_rate": failure / relevant,
        }

    @staticmethod
    def _summarise(data: dict[str, Any]) -> str:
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
    def _build(
        cls,
        parsed: dict[str, Any],
        *,
        task_description: str,
        parent_task_id: str,
        agent_id: str,
    ) -> DecomposedTask:
        raw_subtasks = parsed.get("subtasks") or []
        if not isinstance(raw_subtasks, list) or not raw_subtasks:
            return cls._single_subtask(
                task_description, parent_task_id, agent_id,
                reason="model returned no subtasks",
            )

        subtasks: list[SubTask] = []
        for entry in raw_subtasks:
            if not isinstance(entry, dict):
                continue
            description = str(entry.get("description") or "").strip()
            if not description:
                continue
            try:
                subtasks.append(
                    SubTask(
                        description=description,
                        expected_output=str(entry.get("expected_output") or ""),
                        complexity=cls._coerce_complexity(entry.get("complexity")),
                        depends_on=cls._coerce_str_list(entry.get("depends_on")),
                        context=entry.get("context") if isinstance(entry.get("context"), dict) else {},
                    )
                )
            except Exception:  # noqa: BLE001 — pydantic validation
                continue
            if len(subtasks) >= MAX_SUBTASKS:
                break

        if not subtasks:
            return cls._single_subtask(
                task_description, parent_task_id, agent_id,
                reason="no valid subtask entries",
            )

        return DecomposedTask(
            original_task_id=parent_task_id,
            subtasks=subtasks,
            division_reasoning=str(parsed.get("division_reasoning") or "").strip(),
            can_parallelize=bool(parsed.get("can_parallelize", False))
            and all(not s.depends_on for s in subtasks),
            created_by=agent_id,
        )

    @staticmethod
    def _single_subtask(
        task_description: str,
        parent_task_id: str,
        agent_id: str,
        *,
        reason: str,
    ) -> DecomposedTask:
        """Return a no-op decomposition: one subtask = original task."""
        return DecomposedTask(
            original_task_id=parent_task_id,
            subtasks=[
                SubTask(
                    description=task_description,
                    expected_output="",
                    complexity=TaskComplexity.MODERATE,
                )
            ],
            division_reasoning=f"no natural split ({reason})",
            can_parallelize=False,
            created_by=agent_id,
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
    def _coerce_str_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]


__all__ = [
    "DECOMPOSER_SYSTEM_PROMPT",
    "DecomposedTask",
    "MAX_SUBTASKS",
    "SUCCESS_THRESHOLD",
    "SubTask",
    "TaskDecomposer",
]
