"""Persistent record of decision outcomes — the system learns over time.

Every "decision worth keeping" gets a paired :class:`DecisionOutcome`
that says *what happened next*. Subsequent agents can look up similar
prior decisions and use them as evidence when they face their own.

This is intentionally simple: a JSON file under ``.apex/`` plus
keyword-overlap retrieval. No embeddings, no ML, deterministic.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from apex.memory._text import overlap_score, tokenize

# Use the stdlib logger here (not :mod:`apex.utils.logger`) for the
# same reason :mod:`apex.core.protocols` does — keeping the engine
# layer free of dependencies on ``apex.utils`` avoids cyclic import
# risk and matches the pattern used elsewhere in the project.
_logger = logging.getLogger(__name__)

DEFAULT_OUTCOMES_PATH = Path(".apex/decision_outcomes.json")

#: Below this number of recorded outcomes, ``get_decision_quality_stats``
#: returns ``{}`` because the sample is too small to be informative.
MIN_OUTCOMES_FOR_STATS: int = 5


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DecisionOutcome(BaseModel):
    """What happened after a recorded decision.

    ``was_correct`` may be ``None`` to mean "we don't know yet" — a
    decision can be archived before its outcome materialises.

    ``confidence`` (Phase 10.0) records the agent's advertised
    self-confidence at decision time, so calibration analysis can ask
    "when the planner claimed 0.9 confidence, was it actually right
    90 % of the time?". ``None`` means the call site did not record a
    confidence — calibration buckets ignore those entries rather than
    inventing a fake number.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    outcome_id: str = Field(default_factory=lambda: str(uuid4()))
    decision_id: str = Field(..., min_length=1)
    decision_type: str = Field(..., min_length=1)
    was_correct: Optional[bool] = Field(default=None)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    outcome_description: str = Field(default="")
    lessons: list[str] = Field(default_factory=list)
    recorded_at: datetime = Field(default_factory=_utcnow)
    keywords: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class DecisionTracker:
    """Thin persistence layer for :class:`DecisionOutcome` records.

    The store is a single JSON file. We load lazily on first access
    and write on every :meth:`record_outcome`. Reads are in-memory
    after load so retrieval is fast.
    """

    def __init__(self, storage_path: Path | str = DEFAULT_OUTCOMES_PATH) -> None:
        self._path = Path(storage_path)
        self._outcomes: list[DecisionOutcome] = []
        self._lock = RLock()
        self._loaded = False

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------
    def load(self) -> list[DecisionOutcome]:
        with self._lock:
            if self._path.exists():
                try:
                    raw = self._path.read_text(encoding="utf-8")
                    payload = json.loads(raw)
                except Exception as exc:  # noqa: BLE001 — corrupt → start over
                    self._quarantine_corrupt_file(reason=str(exc))
                    payload = []
                self._outcomes = []
                if isinstance(payload, list):
                    for index, entry in enumerate(payload):
                        if not isinstance(entry, dict):
                            _logger.warning(
                                "DecisionTracker: ignoring entry #%d "
                                "(not a JSON object) in %s",
                                index, self._path,
                            )
                            continue
                        try:
                            self._outcomes.append(
                                DecisionOutcome.model_validate(entry)
                            )
                        except Exception as exc:  # noqa: BLE001
                            _logger.warning(
                                "DecisionTracker: ignoring entry #%d in %s "
                                "(schema validation failed: %s)",
                                index, self._path, exc,
                            )
                else:
                    _logger.warning(
                        "DecisionTracker: %s does not contain a JSON list "
                        "(got %s); starting with an empty store.",
                        self._path, type(payload).__name__,
                    )
            else:
                self._outcomes = []
            self._loaded = True
            return list(self._outcomes)

    def _quarantine_corrupt_file(self, *, reason: str) -> None:
        """Move the unreadable JSON aside so it can be inspected later.

        The corrupt file is renamed to ``<original>.corrupt-<timestamp>``
        in the same directory. The tracker then proceeds with an empty
        store rather than raising, but the operator gets a clear log
        line and the original bytes are not overwritten silently.
        """
        try:
            stamp = _utcnow().strftime("%Y%m%dT%H%M%S")
            quarantine = self._path.with_suffix(
                self._path.suffix + f".corrupt-{stamp}"
            )
            self._path.replace(quarantine)
            _logger.warning(
                "DecisionTracker: %s could not be parsed (%s); "
                "moved aside to %s and starting with an empty store.",
                self._path, reason, quarantine,
            )
        except Exception as move_exc:  # noqa: BLE001 — backup is best-effort
            _logger.warning(
                "DecisionTracker: %s could not be parsed (%s); also failed "
                "to move it aside (%s). Starting with an empty store; the "
                "next save will overwrite the corrupt file.",
                self._path, reason, move_exc,
            )

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        payload = [o.to_dict() for o in self._outcomes]
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def record_outcome(
        self,
        decision_id: str,
        decision_type: str,
        was_correct: Optional[bool],
        outcome: str,
        lessons: Optional[list[str]] = None,
        keywords: Optional[list[str]] = None,
        confidence: Optional[float] = None,
    ) -> DecisionOutcome:
        """Persist one outcome and return the saved object.

        ``confidence`` (Phase 10.0) is the agent's advertised confidence
        at decision time, range ``[0.0, 1.0]``. Pass ``None`` (the
        default) when the call site does not have a confidence number
        — calibration analysis then ignores this entry rather than
        treating "no information" as "0.5".
        """
        with self._lock:
            self._ensure_loaded()
            record = DecisionOutcome(
                decision_id=decision_id,
                decision_type=decision_type,
                was_correct=was_correct,
                confidence=confidence,
                outcome_description=outcome,
                lessons=list(lessons or []),
                keywords=list(keywords or []),
            )
            self._outcomes.append(record)
            self._save()
            return record

    def get_similar_decision_outcomes(
        self,
        decision_type: str,
        context_keywords: list[str],
        limit: int = 5,
    ) -> list[DecisionOutcome]:
        """Find outcomes of decisions similar to the one being made.

        Filters by ``decision_type`` first, then orders by Jaccard
        overlap of ``context_keywords`` against each record's stored
        keywords. Ties broken by recency (newest first).
        """
        with self._lock:
            self._ensure_loaded()
            same_type = [
                o for o in self._outcomes if o.decision_type == decision_type
            ]

        if not same_type:
            return []

        target = set(
            tok
            for kw in (context_keywords or [])
            for tok in tokenize(kw)
        )
        if not target:
            # No signal → return most recent of the same type.
            return list(reversed(same_type))[:limit]

        scored: list[tuple[float, int, DecisionOutcome]] = []
        for index, record in enumerate(same_type):
            record_tokens = set(
                tok for kw in record.keywords for tok in tokenize(kw)
            )
            score = overlap_score(target, record_tokens)
            if score > 0:
                scored.append((score, index, record))

        if not scored:
            return list(reversed(same_type))[:limit]

        scored.sort(key=lambda triple: (-triple[0], -triple[1]))
        return [r for _, _, r in scored[:limit]]

    def get_decision_quality_stats(self) -> dict[str, Any]:
        """Return aggregate stats per decision type, or ``{}`` if too few."""
        with self._lock:
            self._ensure_loaded()
            outcomes = list(self._outcomes)

        if len(outcomes) < MIN_OUTCOMES_FOR_STATS:
            return {}

        by_type: dict[str, dict[str, int]] = {}
        for o in outcomes:
            slot = by_type.setdefault(
                o.decision_type,
                {"total": 0, "correct": 0, "incorrect": 0, "unknown": 0},
            )
            slot["total"] += 1
            if o.was_correct is True:
                slot["correct"] += 1
            elif o.was_correct is False:
                slot["incorrect"] += 1
            else:
                slot["unknown"] += 1

        per_type: dict[str, Any] = {}
        problematic: list[tuple[str, float]] = []
        for kind, slot in by_type.items():
            evaluated = slot["correct"] + slot["incorrect"]
            success_rate = (
                slot["correct"] / evaluated if evaluated > 0 else None
            )
            per_type[kind] = {
                "total": slot["total"],
                "correct": slot["correct"],
                "incorrect": slot["incorrect"],
                "unknown": slot["unknown"],
                "success_rate": success_rate,
            }
            if success_rate is not None and success_rate < 0.5:
                problematic.append((kind, success_rate))

        # Trend: compare first half vs second half of recorded outcomes.
        evaluated_outcomes = [o for o in outcomes if o.was_correct is not None]
        trend = "stable"
        if len(evaluated_outcomes) >= MIN_OUTCOMES_FOR_STATS * 2:
            mid = len(evaluated_outcomes) // 2
            old_rate = sum(
                1 for o in evaluated_outcomes[:mid] if o.was_correct
            ) / mid
            new_rate = sum(
                1 for o in evaluated_outcomes[mid:] if o.was_correct
            ) / (len(evaluated_outcomes) - mid)
            if new_rate > old_rate + 0.1:
                trend = "improving"
            elif new_rate < old_rate - 0.1:
                trend = "declining"

        problematic.sort(key=lambda pair: pair[1])

        return {
            "total_outcomes": len(outcomes),
            "per_type": per_type,
            "trend": trend,
            "problematic_types": [kind for kind, _ in problematic[:3]],
        }

    def get_calibration(
        self, *, min_per_bucket: int = 3
    ) -> dict[str, Any]:
        """Phase 10.0 — bucket recorded outcomes by advertised confidence.

        For every outcome where both ``confidence`` and ``was_correct``
        are populated, slot it into a bucket and compute the empirical
        success rate. The four buckets are:

        * ``low``       — confidence in ``[0.00, 0.30)``
        * ``medium_lo`` — confidence in ``[0.30, 0.60)``
        * ``medium_hi`` — confidence in ``[0.60, 0.85)``
        * ``high``      — confidence in ``[0.85, 1.00]``

        A well-calibrated agent has buckets whose ``success_rate``
        approximates the bucket midpoint (e.g. the ``high`` bucket
        sits around 0.92, the ``low`` bucket around 0.15). Large gaps
        in either direction are signals: overconfident (claiming high
        and being wrong) or underconfident (claiming low and being
        right).

        Buckets with fewer than ``min_per_bucket`` evaluated outcomes
        return ``None`` for ``success_rate`` so the operator can tell
        "not enough data" apart from "data says 0 %". Returns ``{}``
        when there isn't a single confidence-tagged outcome — keeps
        the surface honest about absence of data.
        """
        with self._lock:
            self._ensure_loaded()
            outcomes = list(self._outcomes)

        evaluable = [
            o for o in outcomes
            if o.confidence is not None and o.was_correct is not None
        ]
        if not evaluable:
            return {}

        bands: list[tuple[str, float, float]] = [
            ("low", 0.00, 0.30),
            ("medium_lo", 0.30, 0.60),
            ("medium_hi", 0.60, 0.85),
            ("high", 0.85, 1.00 + 1e-9),  # closed at 1.0
        ]
        buckets: dict[str, dict[str, Any]] = {}
        for name, low, high in bands:
            entries = [
                o for o in evaluable
                if low <= float(o.confidence) < high
            ]
            total = len(entries)
            correct = sum(1 for o in entries if o.was_correct)
            success_rate = (
                correct / total if total >= min_per_bucket else None
            )
            buckets[name] = {
                "range": [low, min(high, 1.0)],
                "total": total,
                "correct": correct,
                "success_rate": success_rate,
            }

        return {
            "evaluated_outcomes": len(evaluable),
            "buckets": buckets,
        }

    @property
    def outcomes(self) -> list[DecisionOutcome]:
        """Read-only view of all outcomes (for tests/debugging)."""
        with self._lock:
            self._ensure_loaded()
            return list(self._outcomes)


__all__ = [
    "DEFAULT_OUTCOMES_PATH",
    "DecisionOutcome",
    "DecisionTracker",
    "MIN_OUTCOMES_FOR_STATS",
]
