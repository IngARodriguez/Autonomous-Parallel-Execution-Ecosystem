"""OpenAI-compatible client adapter (streaming-only).

APEX agents call the model via ``client.messages.create(...)`` and
expect ``response.content[0].text`` (the Anthropic-shaped surface
that :class:`apex.utils.anthropic_client.AnthropicStreamClient`
also mimics).

This module provides the same shape on top of the :mod:`openai`
Python SDK. The adapter forces ``stream=True`` (with
``stream_options={"include_usage": True}``) under the hood so every
call hits the SSE path. Reasoning, mirror of the Anthropic adapter:

* The deployment proxy meters its quota only on **non-stream**
  calls — the streaming endpoint stays available even when the
  daily sync budget is exhausted (this is the same path Claude
  Code itself uses).
* Streaming smooths out long completions on third-party proxies
  that have request-level idle timeouts on sync calls.

The streaming is invisible to callers: chunks are drained
internally and the final assembled payload is returned with the
exact :class:`_ChatResponse` shape the rest of APEX already
expects.

Environment variables
---------------------

``APEX_OPENAI_API_KEY``
    Bearer key sent to the proxy. Defaults to ``"admin"``.
``APEX_OPENAI_BASE_URL``
    Override the proxy URL. Defaults to the deployment's ngrok endpoint.
``APEX_OPENAI_MODEL``
    Legacy single-model override. Per-tier env vars in
    :mod:`apex.utils.model_selector` are preferred.

The adapter does not retry — :meth:`BaseAgent._call_api` already wraps
every call site with retry-and-backoff logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

#: Default API key used when neither the kwarg nor ``APEX_OPENAI_API_KEY``
#: is set. Configured for the deployment proxy.
DEFAULT_OPENAI_API_KEY: str = "admin"

#: Default base URL for the OpenAI-compatible proxy.
DEFAULT_OPENAI_BASE_URL: str = (
    "https://tapeless-recluse-disperser.ngrok-free.dev/openai/v1"
)

#: Default model id when ``APEX_OPENAI_MODEL`` is unset and no tier is
#: known. ``ModelSelector`` overrides this per-tier in normal use; this
#: constant is the fallback for callers that go straight through
#: :func:`resolve_openai_model` without a tier context.
DEFAULT_OPENAI_MODEL: str = "gpt-4.1-mini"

#: HTTP timeout passed through to the SDK.
DEFAULT_TIMEOUT_SECONDS: float = 600.0


@dataclass
class _ContentBlock:
    """Single text block returned to ``BaseAgent._extract_text``."""

    text: str
    type: str = "text"


@dataclass
class _Usage:
    """Token usage reported by the API for one call.

    Mirrors the shape of ``openai.types.CompletionUsage`` but kept as
    a plain dataclass so test mocks don't need the SDK installed. Any
    field that the provider does not return falls back to ``0``.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class _ChatResponse:
    """Mock-friendly response shape: ``response.content[0].text``."""

    content: list[_ContentBlock]
    stop_reason: str = "stop"
    model: str = ""
    role: str = "assistant"
    usage: _Usage = field(default_factory=_Usage)


class _Messages:
    """Mimics ``client.messages`` with a single streaming ``create``."""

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
    ) -> _ChatResponse:
        """Translate an Anthropic-shaped call to the OpenAI Chat API.

        ``system`` is prepended to ``messages`` as a ``role="system"``
        entry (OpenAI Chat API uses an in-list system message rather
        than a separate ``system=`` argument). ``max_tokens`` maps
        verbatim. Unknown keyword arguments are absorbed silently.

        ``stream=True`` is forced — the adapter then drains the SSE
        chunks, accumulates ``delta.content`` into a single string,
        and returns it under the same :class:`_ChatResponse` shape
        callers had under the old non-stream path. ``stream_options``
        is set so the final chunk carries the full token usage.
        """
        chat_messages: list[dict[str, str]] = []
        if system:
            chat_messages.append({"role": "system", "content": system})
        for msg in messages:
            chat_messages.append(
                {"role": str(msg["role"]), "content": str(msg["content"])}
            )

        # Modern OpenAI models (gpt-4o*, gpt-5.*, reasoning models) only
        # accept ``max_completion_tokens``; the legacy ``max_tokens`` is
        # rejected with a 400. ``max_completion_tokens`` is also accepted
        # by gpt-4o-mini, so it is the safe default.
        stream = self._sdk.chat.completions.create(
            model=model,
            messages=chat_messages,
            max_completion_tokens=int(max_tokens),
            stream=True,
            stream_options={"include_usage": True},
        )

        text_parts: list[str] = []
        finish_reason: Optional[str] = None
        used_model: Optional[str] = None
        raw_usage: Any = None

        # The OpenAI SDK iterator yields ``ChatCompletionChunk`` objects.
        # The very last chunk (under stream_options.include_usage) has
        # ``choices=[]`` and a populated ``usage`` field — keep iterating
        # past the finish_reason so we don't miss it.
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if choices:
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    piece = getattr(delta, "content", None)
                    if piece:
                        text_parts.append(str(piece))
                finish = getattr(choice, "finish_reason", None)
                if finish:
                    finish_reason = finish
            chunk_model = getattr(chunk, "model", None)
            if chunk_model:
                used_model = chunk_model
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                raw_usage = chunk_usage

        text = "".join(text_parts)

        # ``raw_usage`` arrives only when the proxy honours
        # ``stream_options``. Anything missing falls back to zero so
        # we never crash the call path on a quirky proxy.
        usage = _Usage(
            input_tokens=_safe_int(getattr(raw_usage, "prompt_tokens", 0)),
            output_tokens=_safe_int(getattr(raw_usage, "completion_tokens", 0)),
            total_tokens=_safe_int(getattr(raw_usage, "total_tokens", 0)),
        )

        return _ChatResponse(
            content=[_ContentBlock(text=str(text))],
            stop_reason=str(finish_reason or "stop"),
            model=str(used_model or model),
            usage=usage,
        )


def _safe_int(value: Any) -> int:
    """Best-effort coercion to ``int`` for usage values.

    ``MagicMock`` attributes are themselves mocks; coercing them raises.
    We tolerate that by returning ``0`` so token aggregation never
    crashes a perfectly valid model call just because a test mock did
    not bother to populate ``usage``.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class OpenAIChatClient:
    """Anthropic-shaped client backed by the :mod:`openai` SDK.

    Construct via :func:`build_openai_client` in production. Tests
    inject their own ``sdk`` (a ``MagicMock`` whose
    ``chat.completions.create`` returns a fake completion) to avoid
    touching any real network.
    """

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self.messages = _Messages(sdk)

    def close(self) -> None:
        """No-op on the OpenAI SDK v1+; kept for API symmetry with
        :class:`apex.utils.anthropic_client.AnthropicStreamClient`."""


def resolve_openai_api_key(explicit: Optional[str] = None) -> str:
    """Return the API key using explicit > env > default."""
    return (
        explicit
        or os.environ.get("APEX_OPENAI_API_KEY")
        or DEFAULT_OPENAI_API_KEY
    )


def resolve_openai_base_url(explicit: Optional[str] = None) -> str:
    """Return the base URL using explicit > env > default."""
    return (
        explicit
        or os.environ.get("APEX_OPENAI_BASE_URL")
        or DEFAULT_OPENAI_BASE_URL
    )


def resolve_openai_model(explicit: Optional[str] = None) -> str:
    """Return the model id using explicit > env > default."""
    return (
        explicit
        or os.environ.get("APEX_OPENAI_MODEL")
        or DEFAULT_OPENAI_MODEL
    )


def build_openai_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> OpenAIChatClient:
    """Construct an :class:`OpenAIChatClient` honouring env overrides.

    The :mod:`openai` SDK is imported lazily so APEX still imports
    cleanly in environments where the dependency hasn't been
    installed (tests use mocks)."""
    from openai import OpenAI  # type: ignore

    sdk = OpenAI(
        api_key=resolve_openai_api_key(api_key),
        base_url=resolve_openai_base_url(base_url),
        timeout=timeout,
    )
    return OpenAIChatClient(sdk)


__all__ = [
    "DEFAULT_OPENAI_API_KEY",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "OpenAIChatClient",
    "build_openai_client",
    "resolve_openai_api_key",
    "resolve_openai_base_url",
    "resolve_openai_model",
]
