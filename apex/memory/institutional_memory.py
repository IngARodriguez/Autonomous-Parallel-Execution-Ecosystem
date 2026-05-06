"""Layer 3 of the APEX blackboard — long-term institutional knowledge.

:class:`InstitutionalMemoryStore` persists :class:`AgentStory` objects
plus open-ended ``known_patterns`` and ``known_pitfalls`` to a single
JSON file on disk (``.apex/institutional_memory.json`` by default).

The store is loaded once and held in memory; mutations write the file
back atomically. This is fine for Phase 2 — Phase 5 will revisit
concurrency and storage if volume grows.

Phase 2 deliberately keeps retrieval simple and deterministic: we use
keyword overlap (Jaccard) over the story summary, the task type and
the tags. No embeddings, no LLM rerank, no fuzzy matching.

The guidance helpers (``get_supervisor_guidance``,
``query_similar_stories``) NEVER fabricate content: when there is no
matching story, they return empty structures rather than synthetic
text.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from apex.core.enums import AgentRole, TaskComplexity
from apex.memory._text import overlap_score, tokenize
from apex.memory.models import AgentStory, InstitutionalMemory

# Stdlib logger so the memory layer does not couple to ``apex.utils``
# (matches the pattern used in :mod:`apex.engine.decision_tracker` and
# :mod:`apex.core.protocols`).
_logger = logging.getLogger(__name__)

DEFAULT_INSTITUTIONAL_PATH = Path(".apex/institutional_memory.json")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class InstitutionalMemoryStore:
    """Persistent store for the third memory layer."""

    def __init__(self, storage_path: Path | str = DEFAULT_INSTITUTIONAL_PATH) -> None:
        self._path = Path(storage_path)
        self._memory: InstitutionalMemory = InstitutionalMemory()
        self._lock = RLock()
        self._loaded = False

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------
    def load(self) -> InstitutionalMemory:
        """Read the JSON file from disk (or start empty if missing/corrupt).

        If the file exists but cannot be parsed, it is renamed to
        ``<original>.corrupt-<timestamp>`` so the original bytes survive
        for forensics and the next save does not silently overwrite
        them. The store starts with an empty in-memory state and a
        ``WARNING`` is logged.
        """
        with self._lock:
            if self._path.exists():
                try:
                    raw = self._path.read_text(encoding="utf-8")
                    self._memory = InstitutionalMemory.from_dict(json.loads(raw))
                except Exception as exc:  # noqa: BLE001 — corrupt → start over
                    self._quarantine_corrupt_file(reason=str(exc))
                    self._memory = InstitutionalMemory()
            else:
                self._memory = InstitutionalMemory()
            self._loaded = True
            return self._memory

    def _quarantine_corrupt_file(self, *, reason: str) -> None:
        """Move the unreadable JSON aside before we lose its bytes.

        Same pattern as :meth:`apex.engine.decision_tracker.DecisionTracker
        ._quarantine_corrupt_file`. The backup is best-effort; if even
        the rename fails we log and continue with an empty store. The
        next ``save()`` will then overwrite the corrupt file — that is
        consistent with prior behaviour and at least the failure path
        is visible in logs now.
        """
        try:
            stamp = _utcnow().strftime("%Y%m%dT%H%M%S")
            quarantine = self._path.with_suffix(
                self._path.suffix + f".corrupt-{stamp}"
            )
            self._path.replace(quarantine)
            _logger.warning(
                "InstitutionalMemoryStore: %s could not be parsed (%s); "
                "moved aside to %s and starting with an empty store.",
                self._path, reason, quarantine,
            )
        except Exception as move_exc:  # noqa: BLE001
            _logger.warning(
                "InstitutionalMemoryStore: %s could not be parsed (%s); "
                "also failed to move it aside (%s). Starting empty; the "
                "next save will overwrite the corrupt file.",
                self._path, reason, move_exc,
            )

    def save(self, memory: Optional[InstitutionalMemory] = None) -> None:
        """Write the in-memory state (or the supplied one) to disk atomically."""
        with self._lock:
            if memory is not None:
                self._memory = memory
            self._memory.last_updated = _utcnow()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(self._memory.to_json(), encoding="utf-8")
            tmp.replace(self._path)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    # ------------------------------------------------------------------
    # Stories
    # ------------------------------------------------------------------
    def add_agent_story(self, story: AgentStory) -> None:
        """Append a story and persist immediately."""
        with self._lock:
            self._ensure_loaded()
            self._memory.agent_stories.append(story)
            self.save()

    def query_similar_stories(
        self,
        task_description: str,
        role: Optional[AgentRole] = None,
        limit: int = 5,
    ) -> list[AgentStory]:
        """Return up to ``limit`` stories most relevant to ``task_description``.

        Relevance is keyword overlap with the story's summary, type and
        tags. ``role``, when provided, filters to that agent role.
        Returns an empty list when there are no candidates at all.
        """
        with self._lock:
            self._ensure_loaded()
            stories = list(self._memory.agent_stories)

        if not stories:
            return []

        target_tokens = tokenize(task_description)

        if not target_tokens:
            # No usable signal — fall back to most recent first, optionally filtered.
            candidates = stories
            if role is not None:
                candidates = [s for s in candidates if s.agent_role == role]
            return list(reversed(candidates))[:limit]

        scored: list[tuple[float, int, AgentStory]] = []
        for idx, story in enumerate(stories):
            if role is not None and story.agent_role != role:
                continue
            haystack = " ".join(
                [
                    story.task_description_summary,
                    story.task_type,
                    " ".join(story.tags),
                ]
            )
            story_tokens = tokenize(haystack)
            for tag in story.tags:
                story_tokens |= tokenize(tag)
            score = overlap_score(target_tokens, story_tokens)
            if score > 0:
                scored.append((score, idx, story))

        # Highest score first; preserve insertion order on ties (negative idx).
        scored.sort(key=lambda triple: (-triple[0], -triple[1]))
        return [s for _, _, s in scored[:limit]]

    # ------------------------------------------------------------------
    # Supervisor-facing guidance
    # ------------------------------------------------------------------
    def get_supervisor_guidance(
        self,
        task_description: str,
        complexity: TaskComplexity,
    ) -> dict[str, Any]:
        """Return a small bundle of context for a supervisor about to brief a worker.

        The contract is: NEVER invent. If there is no relevant story
        and no recorded pitfalls, return ``{}`` so callers can branch
        cleanly. The ``complexity`` argument is accepted for forward
        compatibility — Phase 2 does not yet weight by it.
        """
        with self._lock:
            self._ensure_loaded()
            pitfalls = list(self._memory.known_pitfalls)

        relevant = self.query_similar_stories(task_description, limit=3)

        if not relevant and not pitfalls:
            return {}

        suggested = next(
            (s.approach_used for s in relevant if s.approach_used),
            "",
        )

        return {
            "relevant_stories": [s.to_dict() for s in relevant],
            "known_pitfalls": pitfalls,
            "suggested_approach": suggested,
        }

    # ------------------------------------------------------------------
    # Patterns / pitfalls
    # ------------------------------------------------------------------
    def add_pattern(self, pattern: dict[str, Any]) -> None:
        with self._lock:
            self._ensure_loaded()
            self._memory.known_patterns.append(pattern)
            self.save()

    def add_pitfall(self, pitfall: dict[str, Any]) -> None:
        with self._lock:
            self._ensure_loaded()
            self._memory.known_pitfalls.append(pitfall)
            self.save()

    def get_patterns(self, tag: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_loaded()
            patterns = list(self._memory.known_patterns)
        if tag is None:
            return patterns
        return [p for p in patterns if tag in (p.get("tags") or [])]

    def get_pitfalls(self, tag: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_loaded()
            pitfalls = list(self._memory.known_pitfalls)
        if tag is None:
            return pitfalls
        return [p for p in pitfalls if tag in (p.get("tags") or [])]

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    @property
    def memory(self) -> InstitutionalMemory:
        """Expose the in-memory model (read-only conceptually; do not mutate)."""
        self._ensure_loaded()
        return self._memory


__all__ = ["DEFAULT_INSTITUTIONAL_PATH", "InstitutionalMemoryStore"]
