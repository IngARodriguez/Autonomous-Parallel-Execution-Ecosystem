"""Tests for the Phase 11 salience-gated workspace context.

Covers:

* :func:`resolve_capacity` — explicit > env > default, clamping at
  :data:`MIN_CAPACITY`.
* :func:`rank_workspace_items` — relevance ordering, top-K cap,
  recency boost, supervisor-approval bonus, proportional split
  between stories and pitfalls, slack reallocation, edge cases
  (empty input, malformed entries, non-dict prior_knowledge).
* Determinism: identical inputs at a fixed ``now`` produce
  identical orderings — required for testable behaviour and for
  honest debug-log replay.

No real model is touched; the module is pure CPU-bound logic over
plain dicts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from apex.memory.salience import (
    DEFAULT_CAPACITY,
    MIN_CAPACITY,
    rank_workspace_items,
    resolve_capacity,
)


_FIXED_NOW = datetime(2026, 5, 5, 12, 0, 0)


def _story(
    summary: str,
    *,
    approach: str = "",
    failed: str = "",
    age_days: int = 30,
) -> dict[str, Any]:
    """Produce an :class:`AgentStory`-shaped dict for tests."""
    created = datetime(2026, 5, 5, 12, 0, 0).replace(
        day=max(1, 5 - (age_days % 28))
    )
    # Use a simple subtraction-based date instead of timedelta to keep
    # the test fixture self-contained.
    return {
        "task_description_summary": summary,
        "approach_used": approach,
        "what_failed": failed,
        "created_at": created.isoformat(),
    }


def _pitfall(description: str, *, age_days: int = 30) -> dict[str, Any]:
    return {
        "description": description,
        "first_seen": datetime(2026, 5, 5, 12, 0, 0)
        .replace(day=max(1, 5 - (age_days % 28)))
        .isoformat(),
    }


# ────────────────────────────────────────────────────────────────────
# resolve_capacity
# ────────────────────────────────────────────────────────────────────


class TestResolveCapacity:
    def test_default_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_WORKSPACE_CAPACITY", raising=False)
        assert resolve_capacity() == DEFAULT_CAPACITY

    def test_env_var_wins(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_WORKSPACE_CAPACITY", "12")
        assert resolve_capacity() == 12

    def test_explicit_overrides_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_WORKSPACE_CAPACITY", "12")
        assert resolve_capacity(20) == 20

    def test_invalid_env_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_WORKSPACE_CAPACITY", "not-a-number")
        assert resolve_capacity() == DEFAULT_CAPACITY

    def test_clamped_to_minimum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_WORKSPACE_CAPACITY", raising=False)
        assert resolve_capacity(0) == MIN_CAPACITY
        assert resolve_capacity(1) == MIN_CAPACITY


# ────────────────────────────────────────────────────────────────────
# rank_workspace_items — happy path + ordering
# ────────────────────────────────────────────────────────────────────


class TestRankWorkspaceItems:
    def test_relevant_stories_outrank_irrelevant(self) -> None:
        prior = {
            "similar_stories": [
                _story("connect to mongodb", approach="pymongo"),
                _story("parse json file", approach="json.load"),
                _story("send email via smtp", approach="smtplib"),
            ],
            "known_pitfalls": [],
        }
        ranked = rank_workspace_items(
            "parse a JSON document and validate fields",
            prior, capacity=7, now=_FIXED_NOW,
        )
        ordered = [s["task_description_summary"] for s in ranked["similar_stories"]]
        assert ordered[0] == "parse json file"
        # Email story should be last (no overlap).
        assert ordered[-1] == "send email via smtp"

    def test_capacity_respected(self) -> None:
        prior = {
            "similar_stories": [
                _story(f"task number {i}", approach=f"approach {i}")
                for i in range(20)
            ],
            "known_pitfalls": [
                _pitfall(f"pitfall about task number {i}") for i in range(20)
            ],
        }
        ranked = rank_workspace_items(
            "task number 1", prior, capacity=4, now=_FIXED_NOW,
        )
        total = (
            len(ranked["similar_stories"]) + len(ranked["known_pitfalls"])
        )
        assert total <= 4

    def test_supervisor_approval_bonus(self) -> None:
        # Two stories with identical relevance — only difference is one
        # has a recorded failure. The approved one must rank first.
        prior = {
            "similar_stories": [
                _story(
                    "deploy code to production",
                    approach="ssh + pm2",
                    failed="connection dropped mid-deploy",
                ),
                _story(
                    "deploy code to production",
                    approach="systemd unit",
                    failed="",  # approved
                ),
            ],
            "known_pitfalls": [],
        }
        ranked = rank_workspace_items(
            "deploy code to production",
            prior, capacity=7, now=_FIXED_NOW,
        )
        approaches = [s["approach_used"] for s in ranked["similar_stories"]]
        assert approaches[0] == "systemd unit"

    def test_recency_boost(self) -> None:
        # Two equally-relevant stories, both approved. Recent one wins.
        prior = {
            "similar_stories": [
                {
                    "task_description_summary": "render a PDF report",
                    "approach_used": "weasyprint",
                    "what_failed": "",
                    "created_at": "2025-01-01T00:00:00",  # very old
                },
                {
                    "task_description_summary": "render a PDF report",
                    "approach_used": "playwright headless",
                    "what_failed": "",
                    "created_at": "2026-05-04T00:00:00",  # yesterday
                },
            ],
            "known_pitfalls": [],
        }
        ranked = rank_workspace_items(
            "render a PDF report", prior, capacity=7, now=_FIXED_NOW,
        )
        assert (
            ranked["similar_stories"][0]["approach_used"] == "playwright headless"
        )

    def test_proportional_split_between_categories(self) -> None:
        prior = {
            "similar_stories": [
                _story(f"story {i}") for i in range(10)
            ],
            "known_pitfalls": [
                _pitfall(f"pitfall {i}") for i in range(10)
            ],
        }
        ranked = rank_workspace_items(
            "anything", prior, capacity=7, now=_FIXED_NOW,
        )
        # Default split at cap=7 is 4 stories + 3 pitfalls.
        assert len(ranked["similar_stories"]) == 4
        assert len(ranked["known_pitfalls"]) == 3

    def test_slack_reallocates_to_other_category(self) -> None:
        # Only 1 story available; pitfall budget should absorb the slack.
        prior = {
            "similar_stories": [_story("only one")],
            "known_pitfalls": [_pitfall(f"p{i}") for i in range(20)],
        }
        ranked = rank_workspace_items(
            "irrelevant", prior, capacity=7, now=_FIXED_NOW,
        )
        assert len(ranked["similar_stories"]) == 1
        # 4 - 1 = 3 unused → pitfalls go from 3 to 6.
        assert len(ranked["known_pitfalls"]) == 6

    def test_non_dict_prior_returns_empty(self) -> None:
        assert rank_workspace_items("x", "not a dict", now=_FIXED_NOW) == {}

    def test_empty_prior_passes_through(self) -> None:
        out = rank_workspace_items(
            "anything", {"similar_stories": [], "known_pitfalls": []},
            now=_FIXED_NOW,
        )
        assert out["similar_stories"] == []
        assert out["known_pitfalls"] == []

    def test_malformed_story_entries_skipped(self) -> None:
        # A non-dict entry shouldn't crash the ranker — it's silently
        # dropped while well-formed entries continue.
        prior = {
            "similar_stories": [
                "this is a plain string, not a dict",
                _story("real story about parsing"),
            ],
            "known_pitfalls": [],
        }
        ranked = rank_workspace_items(
            "parsing", prior, capacity=7, now=_FIXED_NOW,
        )
        assert len(ranked["similar_stories"]) == 1
        assert (
            ranked["similar_stories"][0]["task_description_summary"]
            == "real story about parsing"
        )

    def test_guidance_preserved_verbatim(self) -> None:
        guidance = {"tip": "always log decisions"}
        ranked = rank_workspace_items(
            "x",
            {
                "similar_stories": [],
                "known_pitfalls": [],
                "guidance": guidance,
            },
            capacity=7,
            now=_FIXED_NOW,
        )
        assert ranked["guidance"] is guidance

    def test_deterministic_at_fixed_now(self) -> None:
        prior = {
            "similar_stories": [
                _story("alpha"), _story("beta"), _story("gamma"),
            ],
            "known_pitfalls": [
                _pitfall("p alpha"), _pitfall("p beta"),
            ],
        }
        first = rank_workspace_items(
            "alpha", prior, capacity=4, now=_FIXED_NOW,
        )
        second = rank_workspace_items(
            "alpha", prior, capacity=4, now=_FIXED_NOW,
        )
        assert (
            [s["task_description_summary"] for s in first["similar_stories"]]
            == [s["task_description_summary"] for s in second["similar_stories"]]
        )

    def test_pitfall_as_bare_string(self) -> None:
        prior = {
            "similar_stories": [],
            "known_pitfalls": [
                "string pitfall about parsing",
                _pitfall("dict pitfall about parsing"),
            ],
        }
        ranked = rank_workspace_items(
            "parsing", prior, capacity=7, now=_FIXED_NOW,
        )
        # Both should pass the relevance bar; the dict's recency boost
        # may reorder them, but neither is dropped.
        assert len(ranked["known_pitfalls"]) == 2
