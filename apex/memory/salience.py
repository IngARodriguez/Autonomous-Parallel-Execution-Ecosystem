"""Salience-gated, capacity-limited workspace context (Phase 11).

Inspired by Global Workspace Theory's bottleneck principle (Baars
1988, Dehaene 2014) and Bengio's Consciousness Prior (2017): the
"conscious state" available to an agent at any moment is a small,
salience-ranked subset of everything the system *could* surface.

This module reduces the ``prior_knowledge`` bundle the blackboard
returns from :meth:`Blackboard.what_do_i_know_about` to its top-K
most relevant items per category, ranked by a transparent score.
The Worker (and any other agent that wants to honour the workspace
capacity) calls :func:`rank_workspace_items` once at the top of
``_execute_task``; the rest of the prompt-building code stays
unchanged because the dict shape is preserved.

What this is **not**:

* A claim that APEX is conscious. It isn't.
* A reimplementation of GWT's ignition / broadcast dynamics in full.
  That's separate (Phase 11.B candidate).
* Magic. The score is plain jaccard with two multiplicative
  bonuses; the operator can read it in the debug log and tune
  capacity if the model seems starved or distracted.

What this is:

* A token-cost reduction for high-context tasks.
* An honesty mechanism: lower-salience items are explicitly
  dropped, not silently buried.
* Backed by a configurable capacity (``APEX_WORKSPACE_CAPACITY``,
  default 7 — the classical Miller's bound that GWT references).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

from apex.memory._text import keyword_similarity, tokenize

_logger = logging.getLogger(__name__)

#: Workspace items per call. Default 7 keeps the prompt small but
#: leaves room for the worker's mix of stories + pitfalls + guidance.
DEFAULT_CAPACITY: int = 7

#: Minimum capacity. Below this the worker has so little prior
#: knowledge it's effectively running cold; we clamp to keep the
#: feature useful.
MIN_CAPACITY: int = 2

#: Items with a zero relevance score still earn a tiny floor so they
#: are tie-broken deterministically by order. The floor is small
#: enough that any real overlap dominates.
_ZERO_FLOOR: float = 1e-6

#: Bonus applied when an :class:`AgentStory` has no recorded failure
#: (i.e. the supervisor approved). Multiplicative — caps at +50 %
#: relative weight, enough to bias toward proven approaches but not
#: so much that an irrelevant approved story wins over a relevant
#: failed one.
_APPROVED_STORY_BONUS: float = 0.5


def resolve_capacity(explicit: int | None = None) -> int:
    """Pick the workspace capacity.

    Resolution order:

    1. ``explicit`` argument if provided (tests / programmatic callers).
    2. ``APEX_WORKSPACE_CAPACITY`` env var if numeric and > 0.
    3. :data:`DEFAULT_CAPACITY`.

    Values below :data:`MIN_CAPACITY` are clamped up.
    """
    if explicit is not None:
        capacity = int(explicit)
    else:
        raw = os.environ.get("APEX_WORKSPACE_CAPACITY", "")
        try:
            capacity = int(raw) if raw else DEFAULT_CAPACITY
        except ValueError:
            capacity = DEFAULT_CAPACITY
    return max(MIN_CAPACITY, capacity)


def rank_workspace_items(
    task_description: str,
    prior_knowledge: dict[str, Any],
    *,
    capacity: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return a copy of ``prior_knowledge`` trimmed to its salient core.

    The returned dict has the same keys as the input (so the caller's
    formatting code is untouched), but ``similar_stories`` and
    ``known_pitfalls`` are sorted by descending salience and trimmed
    to fit the capacity budget. ``guidance`` is kept verbatim — it's
    already a small per-task summary from institutional memory and
    truncating it is more harmful than helpful.

    Parameters
    ----------
    task_description:
        The task the worker is about to execute. Source of the
        keyword set used for jaccard scoring.
    prior_knowledge:
        Whatever :meth:`Blackboard.what_do_i_know_about` returned.
    capacity:
        Target total of stories + pitfalls. ``None`` reads
        ``APEX_WORKSPACE_CAPACITY`` (default 7).
    now:
        Override for ``datetime.utcnow()``. Tests inject a fixed
        timestamp so recency scoring is deterministic.

    Score layout
    ------------

    For each story::

        salience = jaccard(task, story.summary + story.approach)
                 * (1 + recency_boost)
                 * (1 + approved_bonus)

    For each pitfall::

        salience = jaccard(task, pitfall.description)
                 * (1 + recency_boost)

    The two collections share the budget proportionally — at the
    default capacity 7 we aim for roughly 4 stories + 3 pitfalls,
    but if either side has nothing salient we hand the slack to the
    other.
    """
    if not isinstance(prior_knowledge, dict):
        return {}

    cap = resolve_capacity(capacity)
    if now is None:
        now_ts = datetime.now(timezone.utc).replace(tzinfo=None)
    else:
        now_ts = now.replace(tzinfo=None) if now.tzinfo is not None else now
    task_tokens = tokenize(task_description)

    stories = prior_knowledge.get("similar_stories") or []
    pitfalls = prior_knowledge.get("known_pitfalls") or []

    scored_stories = [
        (_score_story(story, task_tokens, now_ts), story)
        for story in stories
        if isinstance(story, dict)
    ]
    scored_pitfalls = [
        (_score_pitfall(pitfall, task_tokens, now_ts), pitfall)
        for pitfall in pitfalls
        if isinstance(pitfall, (dict, str))
    ]

    # Sort descending by score; stable ties keep insertion order.
    scored_stories.sort(key=lambda pair: -pair[0])
    scored_pitfalls.sort(key=lambda pair: -pair[0])

    # Proportional split: stories get the larger share since they
    # carry more context (approach + outcome) than pitfalls (one
    # warning each). Round so totals never exceed ``cap``.
    story_budget = max(1, (cap * 4) // 7)
    pitfall_budget = cap - story_budget

    # If one side has fewer items than its budget, give the slack
    # to the other side. Simple, deterministic, no looping.
    available_stories = len(scored_stories)
    available_pitfalls = len(scored_pitfalls)
    if available_stories < story_budget:
        pitfall_budget += story_budget - available_stories
        story_budget = available_stories
    if available_pitfalls < pitfall_budget:
        story_budget = min(
            available_stories, story_budget + (pitfall_budget - available_pitfalls)
        )
        pitfall_budget = available_pitfalls

    selected_stories = [s for _score, s in scored_stories[:story_budget]]
    selected_pitfalls = [p for _score, p in scored_pitfalls[:pitfall_budget]]

    if scored_stories or scored_pitfalls:
        _logger.debug(
            "salience: stories %d->%d, pitfalls %d->%d (capacity=%d)",
            len(scored_stories), len(selected_stories),
            len(scored_pitfalls), len(selected_pitfalls), cap,
        )

    return {
        **prior_knowledge,
        "similar_stories": selected_stories,
        "known_pitfalls": selected_pitfalls,
    }


def _score_story(
    story: dict[str, Any], task_tokens: set[str], now_ts: datetime
) -> float:
    """Salience score for one :class:`AgentStory` dict."""
    summary = str(story.get("task_description_summary") or "")
    approach = str(story.get("approach_used") or "")
    text = f"{summary} {approach}".strip()

    base = (
        keyword_similarity(" ".join(task_tokens), text)
        if task_tokens and text
        else _ZERO_FLOOR
    )

    recency_boost = _recency_boost(story.get("created_at"), now_ts)
    approved_bonus = (
        _APPROVED_STORY_BONUS
        if not (story.get("what_failed") or "").strip()
        else 0.0
    )

    return base * (1.0 + recency_boost) * (1.0 + approved_bonus)


def _score_pitfall(
    pitfall: Any, task_tokens: set[str], now_ts: datetime
) -> float:
    """Salience score for one pitfall (dict or bare string)."""
    if isinstance(pitfall, dict):
        text = str(
            pitfall.get("description")
            or pitfall.get("name")
            or ""
        )
        recency_boost = _recency_boost(
            pitfall.get("first_seen") or pitfall.get("last_seen"),
            now_ts,
        )
    else:
        text = str(pitfall)
        recency_boost = 0.0

    base = (
        keyword_similarity(" ".join(task_tokens), text)
        if task_tokens and text
        else _ZERO_FLOOR
    )
    return base * (1.0 + recency_boost)


def _recency_boost(raw: Any, now_ts: datetime) -> float:
    """Map an item's age to a multiplicative boost in ``[0.0, 0.5]``.

    The half-life is roughly 30 days — items older than a couple
    months still count, but recent ones are nudged upward.
    Non-parseable timestamps return zero (no boost, no penalty).
    """
    if raw is None:
        return 0.0
    try:
        if isinstance(raw, datetime):
            ts = raw
        else:
            ts = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return 0.0
    if ts.tzinfo is not None:
        ts = ts.astimezone(timezone.utc).replace(tzinfo=None)

    age_seconds = max(0.0, (now_ts - ts).total_seconds())
    age_days = age_seconds / 86_400.0
    # Exponential decay with a half-life of 30 days, clipped at
    # +0.5 boost for very fresh items.
    import math

    return 0.5 * math.exp(-age_days / 30.0)


__all__ = [
    "DEFAULT_CAPACITY",
    "MIN_CAPACITY",
    "rank_workspace_items",
    "resolve_capacity",
]
