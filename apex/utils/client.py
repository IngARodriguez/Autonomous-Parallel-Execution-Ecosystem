"""Single dispatcher returning the active backend client.

APEX supports two backends with the same Anthropic-shaped surface:

* ``openai`` (default) — :class:`apex.utils.openai_client.OpenAIChatClient`
  on top of the OpenAI Chat Completions API (or any OpenAI-compatible
  proxy). Best for the deployment proxy when its sync pool has saldo,
  or for direct OpenAI / OpenRouter access.
* ``anthropic`` — :class:`apex.utils.anthropic_client.AnthropicStreamClient`
  on top of the :mod:`anthropic` SDK, with streaming forced under the
  hood. Use this when the deployment proxy's sync quota is exhausted
  but the streaming endpoint still serves traffic — same path Claude
  Code itself takes.

Selection
---------

Set ``APEX_BACKEND=openai`` or ``APEX_BACKEND=anthropic``. Default is
``openai`` so existing deployments and the 330-test acceptance suite
keep their behaviour intact.

Tests do not call this dispatcher — they pass a mock client through
each agent's ``client=...`` kwarg so :meth:`BaseAgent._get_client`
never reaches the production import path.
"""

from __future__ import annotations

import os
from typing import Any, Final, Optional

#: Names accepted by ``APEX_BACKEND``.
BACKEND_OPENAI: Final[str] = "openai"
BACKEND_ANTHROPIC: Final[str] = "anthropic"
_VALID_BACKENDS: Final[frozenset[str]] = frozenset(
    {BACKEND_OPENAI, BACKEND_ANTHROPIC}
)

#: Default backend when ``APEX_BACKEND`` is unset.
DEFAULT_BACKEND: Final[str] = BACKEND_OPENAI


def resolve_backend(explicit: Optional[str] = None) -> str:
    """Return the active backend name.

    Resolution order: explicit kwarg > ``APEX_BACKEND`` env var >
    :data:`DEFAULT_BACKEND`. Unknown names fall back to the default
    rather than raising — operators set this in shells, and a typo
    blocking every run of APEX would be hostile.
    """
    raw = (
        explicit
        if explicit is not None
        else os.environ.get("APEX_BACKEND", "")
    )
    name = (raw or "").strip().lower()
    if name in _VALID_BACKENDS:
        return name
    return DEFAULT_BACKEND


def build_apex_client(backend: Optional[str] = None) -> Any:
    """Construct the active backend's client.

    The factory imports lazily so absence of one SDK does not block
    using the other.
    """
    name = resolve_backend(backend)
    if name == BACKEND_ANTHROPIC:
        from apex.utils.anthropic_client import build_anthropic_client

        return build_anthropic_client()
    from apex.utils.openai_client import build_openai_client

    return build_openai_client()


__all__ = [
    "BACKEND_ANTHROPIC",
    "BACKEND_OPENAI",
    "DEFAULT_BACKEND",
    "build_apex_client",
    "resolve_backend",
]
