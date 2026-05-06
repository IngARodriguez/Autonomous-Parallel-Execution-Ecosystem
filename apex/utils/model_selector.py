"""Map task complexity to a concrete model id, per active backend.

The mapping is declarative and keyword-driven so callers never
hardcode model strings. The :class:`ModelSelector` class is the
public API; the module-level functions are kept as a thin
convenience layer.

Tier defaults
-------------

The active defaults depend on ``APEX_BACKEND`` (see
:mod:`apex.utils.client`):

OpenAI backend (default — gpt-4.1 family, non-reasoning):

| Tier      | Model id          | Use case                         |
| --------- | ----------------- | -------------------------------- |
| FAST      | ``gpt-4.1-nano``  | Trivial tasks, classification    |
| BALANCED  | ``gpt-4.1-mini``  | Moderate analysis, code          |
| POWERFUL  | ``gpt-4.1``       | Complex reasoning, architecture  |

Anthropic backend (when ``APEX_BACKEND=anthropic``):

| Tier      | Model id                       |
| --------- | ------------------------------ |
| FAST      | ``claude-haiku-4-5-20251001``  |
| BALANCED  | ``claude-sonnet-4-6``          |
| POWERFUL  | ``claude-opus-4-7``            |

Complexity routing
------------------

* ``TRIVIAL``, ``SIMPLE``       → ``FAST``
* ``MODERATE``                  → ``BALANCED``
* ``COMPLEX``, ``CRITICAL``     → ``POWERFUL``

Override priority (highest wins)
--------------------------------

1. ``APEX_MODEL`` — universal pin (ignores tier; useful for benchmarks).
2. Per-backend per-tier env var:
   * ``APEX_OPENAI_MODEL_FAST`` / ``..._BALANCED`` / ``..._POWERFUL``
   * ``APEX_ANTHROPIC_MODEL_FAST`` / ``..._BALANCED`` / ``..._POWERFUL``
3. Legacy single override:
   * ``APEX_OPENAI_MODEL`` (replaces every OpenAI tier)
   * ``APEX_ANTHROPIC_MODEL`` (replaces every Anthropic tier)
4. The hard-coded default for the active backend's tier.
"""

from __future__ import annotations

import os
import re
from typing import Final, Optional

from apex.core.enums import ModelTier, TaskComplexity
from apex.utils.client import BACKEND_ANTHROPIC, BACKEND_OPENAI, resolve_backend

#: Per-tier defaults for the OpenAI backend.
DEFAULT_MODEL_FAST: Final[str] = "gpt-4.1-nano"
DEFAULT_MODEL_BALANCED: Final[str] = "gpt-4.1-mini"
DEFAULT_MODEL_POWERFUL: Final[str] = "gpt-4.1"

#: Per-tier defaults for the Anthropic backend.
DEFAULT_ANTHROPIC_MODEL_FAST: Final[str] = "claude-haiku-4-5-20251001"
DEFAULT_ANTHROPIC_MODEL_BALANCED: Final[str] = "claude-sonnet-4-6"
DEFAULT_ANTHROPIC_MODEL_POWERFUL: Final[str] = "claude-opus-4-7"

#: Backward-compat alias used by older callers / docs.
DEFAULT_MODEL: Final[str] = DEFAULT_MODEL_BALANCED

_TIER_BY_COMPLEXITY: Final[dict[TaskComplexity, ModelTier]] = {
    TaskComplexity.TRIVIAL: ModelTier.FAST,
    TaskComplexity.SIMPLE: ModelTier.FAST,
    TaskComplexity.MODERATE: ModelTier.BALANCED,
    TaskComplexity.COMPLEX: ModelTier.POWERFUL,
    TaskComplexity.CRITICAL: ModelTier.POWERFUL,
}

_OPENAI_DEFAULT_BY_TIER: Final[dict[ModelTier, str]] = {
    ModelTier.FAST: DEFAULT_MODEL_FAST,
    ModelTier.BALANCED: DEFAULT_MODEL_BALANCED,
    ModelTier.POWERFUL: DEFAULT_MODEL_POWERFUL,
}

_ANTHROPIC_DEFAULT_BY_TIER: Final[dict[ModelTier, str]] = {
    ModelTier.FAST: DEFAULT_ANTHROPIC_MODEL_FAST,
    ModelTier.BALANCED: DEFAULT_ANTHROPIC_MODEL_BALANCED,
    ModelTier.POWERFUL: DEFAULT_ANTHROPIC_MODEL_POWERFUL,
}

#: Per-backend lookup of ``(per-tier env var, legacy single env var,
#: defaults table)``. Adding another backend is a one-line entry here.
_BACKEND_TABLE: Final[dict[str, tuple[dict[ModelTier, str], str, dict[ModelTier, str]]]] = {
    BACKEND_OPENAI: (
        {
            ModelTier.FAST: "APEX_OPENAI_MODEL_FAST",
            ModelTier.BALANCED: "APEX_OPENAI_MODEL_BALANCED",
            ModelTier.POWERFUL: "APEX_OPENAI_MODEL_POWERFUL",
        },
        "APEX_OPENAI_MODEL",
        _OPENAI_DEFAULT_BY_TIER,
    ),
    BACKEND_ANTHROPIC: (
        {
            ModelTier.FAST: "APEX_ANTHROPIC_MODEL_FAST",
            ModelTier.BALANCED: "APEX_ANTHROPIC_MODEL_BALANCED",
            ModelTier.POWERFUL: "APEX_ANTHROPIC_MODEL_POWERFUL",
        },
        "APEX_ANTHROPIC_MODEL",
        _ANTHROPIC_DEFAULT_BY_TIER,
    ),
}

#: Kept for backward compatibility — older imports referenced these
#: directly. They reflect the OpenAI backend (the historical default).
_DEFAULT_BY_TIER: Final[dict[ModelTier, str]] = _OPENAI_DEFAULT_BY_TIER
_TIER_ENV_VAR: Final[dict[ModelTier, str]] = _BACKEND_TABLE[BACKEND_OPENAI][0]


def _model_for_tier(tier: ModelTier) -> str:
    """Resolve the active model id for ``tier``.

    Resolution order (each step short-circuits):

    1. ``APEX_MODEL`` (universal pin, ignores tier and backend).
    2. Per-backend per-tier env var (e.g. ``APEX_OPENAI_MODEL_FAST``
       or ``APEX_ANTHROPIC_MODEL_FAST``).
    3. Per-backend legacy single override (``APEX_OPENAI_MODEL`` or
       ``APEX_ANTHROPIC_MODEL``).
    4. Hard-coded default for the active backend's tier.
    """
    universal = os.environ.get("APEX_MODEL")
    if universal:
        return universal

    backend = resolve_backend()
    per_tier_vars, legacy_var, defaults = _BACKEND_TABLE[backend]

    per_tier = os.environ.get(per_tier_vars[tier])
    if per_tier:
        return per_tier

    legacy = os.environ.get(legacy_var)
    if legacy:
        return legacy

    return defaults[tier]


_COMPLEX_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        # English
        "architect",
        "architecture",
        "design",
        "refactor",
        "migrate",
        "migration",
        "optimize",
        "optimization",
        "security",
        "audit",
        "research",
        "investigate",
        "diagnose",
        "debug",
        "complex",
        "system",
        "distributed",
        "concurrency",
        "concurrent",
        "performance",
        "predictions",
        "forecast",
        "strategy",
        "strategies",
        # Spanish
        "arquitectura",
        "arquitecto",
        "diseñar",
        "diseno",
        "diseño",
        "refactorizar",
        "migrar",
        "migración",
        "optimizar",
        "optimización",
        "seguridad",
        "auditoría",
        "auditoria",
        "investigar",
        "investigación",
        "investigacion",
        "diagnosticar",
        "depurar",
        "complejo",
        "compleja",
        "sistema",
        "distribuido",
        "concurrencia",
        "rendimiento",
        "predicciones",
        "predicción",
        "prediccion",
        "estrategia",
        "estrategias",
        "patrones",
        "comportamiento",
        "analiza",
        "analizar",
        "análisis",
        "analisis",
        "identifica",
        "identificar",
        "intervalos",
        "confianza",
        "segmentadas",
        "segmentar",
        "cohort",
        "cohorte",
        "churn",
    }
)

_TRIVIAL_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        # English
        "rename",
        "format",
        "lint",
        "typo",
        "comment",
        "docstring",
        "spelling",
        "whitespace",
        "indent",
        # Spanish
        "renombrar",
        "formato",
        "saluda",
        "saludar",
    }
)


class ModelSelector:
    """Static helpers that pick a model for a given task.

    The class deliberately holds no state — every method is a
    ``classmethod``. Use the class as a namespace::

        model = ModelSelector.select_model(TaskComplexity.MODERATE)
        tier  = ModelSelector.tier_for(TaskComplexity.CRITICAL)
        complexity = ModelSelector.estimate_complexity("Resume this text")
    """

    @classmethod
    def select_model(
        cls,
        complexity: TaskComplexity,
        override: Optional[str] = None,
    ) -> str:
        """Return the model id appropriate for ``complexity``.

        ``override``, if provided, is returned verbatim — useful when
        an operator wants to force a specific model. Otherwise the
        per-tier default (or env-var override) is returned.
        """
        if override is not None:
            if not override:
                raise ValueError("override must be a non-empty string")
            return override

        if complexity not in _TIER_BY_COMPLEXITY:
            raise ValueError(f"Unknown TaskComplexity: {complexity!r}")

        return _model_for_tier(_TIER_BY_COMPLEXITY[complexity])

    @classmethod
    def tier_for(cls, complexity: TaskComplexity) -> ModelTier:
        """Return the :class:`ModelTier` chosen for ``complexity``."""
        if complexity not in _TIER_BY_COMPLEXITY:
            raise ValueError(f"Unknown TaskComplexity: {complexity!r}")
        return _TIER_BY_COMPLEXITY[complexity]

    @classmethod
    def model_for_tier(cls, tier: ModelTier) -> str:
        """Return the model id for a given :class:`ModelTier`."""
        if tier not in _DEFAULT_BY_TIER:
            raise ValueError(f"Unknown ModelTier: {tier!r}")
        return _model_for_tier(tier)

    @classmethod
    def estimate_complexity(cls, task_description: str) -> TaskComplexity:
        """Cheap heuristic estimate of a task's complexity.

        The heuristic is intentionally crude — it does not call the
        LLM. It looks at length and English/Spanish keyword hints.
        Later phases will replace this with a small classifier.
        """
        if not isinstance(task_description, str):
            raise TypeError("task_description must be a string")

        text = task_description.strip().lower()
        if not text:
            return TaskComplexity.TRIVIAL

        tokens = re.findall(r"[a-záéíóúñü]+", text)
        word_count = len(tokens)
        token_set = set(tokens)

        has_complex_kw = bool(token_set & _COMPLEX_KEYWORDS)
        has_trivial_kw = bool(token_set & _TRIVIAL_KEYWORDS)

        if has_complex_kw and word_count >= 50:
            return TaskComplexity.CRITICAL
        if has_complex_kw and word_count >= 20:
            return TaskComplexity.COMPLEX
        if has_complex_kw:
            return TaskComplexity.COMPLEX
        if word_count >= 60:
            return TaskComplexity.COMPLEX
        if word_count >= 25:
            return TaskComplexity.MODERATE
        if has_trivial_kw or word_count <= 5:
            return TaskComplexity.TRIVIAL
        return TaskComplexity.SIMPLE


# ---------------------------------------------------------------------------
# Module-level convenience wrappers.
# ---------------------------------------------------------------------------


def select_model(complexity: TaskComplexity, override: Optional[str] = None) -> str:
    """Module-level shortcut for :meth:`ModelSelector.select_model`."""
    return ModelSelector.select_model(complexity, override=override)


def model_for_tier(tier: ModelTier) -> str:
    """Module-level shortcut for :meth:`ModelSelector.model_for_tier`."""
    return ModelSelector.model_for_tier(tier)


def estimate_complexity(task_description: str) -> TaskComplexity:
    """Module-level shortcut for :meth:`ModelSelector.estimate_complexity`."""
    return ModelSelector.estimate_complexity(task_description)


# ---------------------------------------------------------------------------
# Internal — used by ``scripts/local_smoke.py`` to print the active model.
# ---------------------------------------------------------------------------


def _model_for_runtime() -> str:
    """Return the BALANCED-tier model id (the smoke script's default)."""
    return _model_for_tier(ModelTier.BALANCED)


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_BALANCED",
    "DEFAULT_MODEL_FAST",
    "DEFAULT_MODEL_POWERFUL",
    "ModelSelector",
    "estimate_complexity",
    "model_for_tier",
    "select_model",
]
