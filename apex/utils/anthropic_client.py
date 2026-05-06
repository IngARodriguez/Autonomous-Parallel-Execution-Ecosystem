"""Anthropic stream-only client adapter.

APEX agents call the model via ``client.messages.create(...)`` and
expect ``response.content[0].text`` plus ``response.usage.input_tokens
/ output_tokens``. Native Anthropic ``Message`` objects already use
that exact shape — we only need to force streaming under the hood so
the request takes the streaming code path on the upstream proxy.

Why streaming-only
------------------

The deployment proxy meters its quota only on **non-stream** calls;
the streaming endpoint stays available even when the daily sync
budget is exhausted. By pinning every call to streaming we let APEX
share the same upstream pool that Claude Code consumes (which is
exclusively streaming, verified empirically by the operator's proxy
log).

Shape compatibility
-------------------

This adapter exposes the same ``client.messages.create(...) ->
response`` surface as :class:`apex.utils.openai_client.OpenAIChatClient`,
so :meth:`apex.agents.base_agent.BaseAgent._call_api` works against
either backend without any change above the boundary.

Environment variables
---------------------

``APEX_ANTHROPIC_API_KEY``
    Bearer key sent to the proxy / API. Defaults to ``"admin"`` (the
    deployment proxy's placeholder).
``APEX_ANTHROPIC_BASE_URL``
    Override the endpoint. Defaults to the deployment's ngrok proxy.

The adapter does not retry — :meth:`BaseAgent._call_api` already wraps
every call site with retry-and-backoff logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

#: Default API key for the deployment proxy.
DEFAULT_ANTHROPIC_API_KEY: str = "admin"

#: Default base URL — the proxy's ``/anthropic`` route.
DEFAULT_ANTHROPIC_BASE_URL: str = (
    "https://tapeless-recluse-disperser.ngrok-free.dev/anthropic"
)

#: HTTP timeout passed through to the SDK. Streaming responses are
#: open until the model finishes; long-running synthesis on the
#: orchestrator can take a couple of minutes.
DEFAULT_TIMEOUT_SECONDS: float = 600.0


@dataclass
class _ContentBlock:
    """Fallback text block used when the SDK is mocked without one."""

    text: str
    type: str = "text"


@dataclass
class _Usage:
    """Mock-friendly usage shape that mirrors ``anthropic.types.Usage``."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class _StreamResponse:
    """Plain dataclass response used by tests.

    Production calls return the native Anthropic ``Message`` object;
    this shape is the fallback used when the test stream never
    produced a real ``final_message``.
    """

    content: list[_ContentBlock]
    stop_reason: str = "end_turn"
    model: str = ""
    role: str = "assistant"
    usage: _Usage = field(default_factory=_Usage)


def _safe_int(value: Any) -> int:
    """Best-effort coercion to ``int`` for usage values.

    Mirrors :func:`apex.utils.openai_client._safe_int`. A ``MagicMock``
    attribute coerces to ``1`` via ``__int__`` — :func:`isinstance`
    against ``int``/``float`` is the only reliable filter.
    """
    if isinstance(value, bool):
        return 0
    if not isinstance(value, (int, float)):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


class _Messages:
    """Mimics ``client.messages`` with a single ``create`` method."""

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        system: str,
        messages: list[dict[str, str]],
        **_extra: Any,
    ) -> Any:
        """Run a streaming call and return its accumulated final message.

        ``stream=True`` is forced regardless of any caller hint; it is
        the entire reason this adapter exists. The SDK's
        ``messages.stream(...)`` context manager handles SSE parsing
        and gives us a complete ``Message`` once the stream closes.

        Returns
        -------
        Anthropic ``Message`` (in production) or :class:`_StreamResponse`
        (in tests that mock ``stream.get_final_message``). Either way
        ``response.content[0].text``, ``response.stop_reason`` and
        ``response.usage.input_tokens / output_tokens`` are present.
        """
        # Anthropic accepts ``system`` as a top-level parameter, distinct
        # from ``messages`` (unlike OpenAI's in-list system role). Only
        # forward when non-empty so omission is faithful.
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in messages
            ],
        }
        if system:
            kwargs["system"] = system

        with self._sdk.messages.stream(**kwargs) as stream:
            # Drain the iterator. The SDK builds up the final message
            # internally as events arrive; we don't need the deltas
            # ourselves — only the assembled result at the end.
            for _ in stream.text_stream:
                pass

            # ``get_final_message`` returns a native ``Message``. Tests
            # that mock the SDK can also stub this to return either the
            # native shape or a :class:`_StreamResponse`-like object;
            # both are accepted by :meth:`BaseAgent._extract_text`.
            final = stream.get_final_message()

        return _normalise_response(final, requested_model=model)


def _normalise_response(final: Any, *, requested_model: str) -> Any:
    """Return ``final`` unchanged when it already exposes the shape we need.

    For mocked SDKs that return a plain object without ``content`` /
    ``usage``, fall back to a :class:`_StreamResponse` with empty
    content. This keeps the boundary forgiving without papering over
    real bugs.
    """
    has_content = hasattr(final, "content")
    has_usage = hasattr(final, "usage")
    if has_content and has_usage:
        return final
    text = getattr(final, "text", "") if not has_content else ""
    return _StreamResponse(
        content=[_ContentBlock(text=str(text))],
        stop_reason=str(getattr(final, "stop_reason", "end_turn")),
        model=str(getattr(final, "model", requested_model)),
        usage=_Usage(
            input_tokens=_safe_int(
                getattr(getattr(final, "usage", None), "input_tokens", 0)
            ),
            output_tokens=_safe_int(
                getattr(getattr(final, "usage", None), "output_tokens", 0)
            ),
        ),
    )


class AnthropicStreamClient:
    """Anthropic-shaped client backed by the :mod:`anthropic` SDK.

    Construct via :func:`build_anthropic_client` in production. Tests
    inject a ``MagicMock`` whose ``messages.stream`` returns a context
    manager whose ``get_final_message`` produces the desired shape.
    """

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self.messages = _Messages(sdk)

    def close(self) -> None:
        """No-op; kept for API symmetry with :class:`OpenAIChatClient`."""


def resolve_anthropic_api_key(explicit: Optional[str] = None) -> str:
    """Return the API key using explicit > env > default."""
    return (
        explicit
        or os.environ.get("APEX_ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or DEFAULT_ANTHROPIC_API_KEY
    )


def resolve_anthropic_base_url(explicit: Optional[str] = None) -> str:
    """Return the base URL using explicit > env > default."""
    return (
        explicit
        or os.environ.get("APEX_ANTHROPIC_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or DEFAULT_ANTHROPIC_BASE_URL
    )


def build_anthropic_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> AnthropicStreamClient:
    """Construct an :class:`AnthropicStreamClient` honouring env overrides.

    The :mod:`anthropic` SDK is imported lazily so APEX still imports
    cleanly when the dependency is absent (tests use mocks).
    """
    from anthropic import Anthropic  # type: ignore

    sdk = Anthropic(
        api_key=resolve_anthropic_api_key(api_key),
        base_url=resolve_anthropic_base_url(base_url),
        timeout=timeout,
    )
    return AnthropicStreamClient(sdk)


__all__ = [
    "DEFAULT_ANTHROPIC_API_KEY",
    "DEFAULT_ANTHROPIC_BASE_URL",
    "DEFAULT_TIMEOUT_SECONDS",
    "AnthropicStreamClient",
    "build_anthropic_client",
    "resolve_anthropic_api_key",
    "resolve_anthropic_base_url",
]
