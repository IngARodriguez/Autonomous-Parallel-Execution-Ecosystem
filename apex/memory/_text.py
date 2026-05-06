"""Lightweight text-similarity helpers shared across the memory layer.

Phase 2 deliberately uses simple keyword overlap (Jaccard) rather than
embeddings or any ML. The goal is determinism and zero extra
dependencies; later phases may layer richer retrieval on top.
"""

from __future__ import annotations

import re
from typing import Final, Iterable

_STOPWORDS_EN: Final[frozenset[str]] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "of", "in",
        "on", "at", "to", "for", "with", "by", "from", "is", "are",
        "was", "were", "be", "been", "being", "do", "does", "did",
        "this", "that", "these", "those", "it", "its", "as", "we",
        "you", "they", "them", "their", "our", "your", "i", "me",
        "have", "has", "had", "will", "would", "should", "could",
        "into", "out", "up", "down", "off", "over", "under",
    }
)

_STOPWORDS_ES: Final[frozenset[str]] = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "y",
        "o", "pero", "si", "de", "del", "en", "a", "al", "para",
        "por", "con", "es", "son", "fue", "fueron", "ser", "estar",
        "está", "están", "que", "qué", "su", "sus", "como", "se",
        "lo", "esto", "eso", "esta", "este", "estos", "estas", "ya",
        "muy", "más", "mas", "no", "sí", "si", "yo", "tú", "tu",
        "él", "ella", "ellos", "ellas", "nos", "les", "le", "me",
        "te", "ha", "han", "haya", "hay",
    }
)

_STOPWORDS: Final[frozenset[str]] = _STOPWORDS_EN | _STOPWORDS_ES

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-záéíóúñü]+")


def tokenize(text: str) -> set[str]:
    """Return a set of lowercase, stopword-free tokens (length > 1)."""
    if not text:
        return set()
    return {
        t for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS and len(t) > 1
    }


def keyword_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the keyword sets of ``a`` and ``b``.

    Returns ``0.0`` when either side has no eligible tokens.
    """
    ta = tokenize(a)
    tb = tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def overlap_score(target: set[str], candidate: set[str]) -> float:
    """Asymmetric Jaccard between two pre-tokenized sets."""
    if not target or not candidate:
        return 0.0
    return len(target & candidate) / len(target | candidate)


def extract_tags(text: str, extra: Iterable[str] = ()) -> list[str]:
    """Return the most salient tokens to use as story tags.

    Up to 8 tokens are returned, ordered by their first appearance in
    the source text. ``extra`` items are appended afterwards (de-duped,
    lowercased).
    """
    seen: list[str] = []
    if text:
        for token in _TOKEN_RE.findall(text.lower()):
            if token in _STOPWORDS or len(token) <= 2:
                continue
            if token not in seen:
                seen.append(token)
            if len(seen) >= 8:
                break
    for item in extra:
        token = item.strip().lower()
        if token and token not in seen:
            seen.append(token)
    return seen
