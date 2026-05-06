"""Tests for the Anthropic stream adapter and the backend dispatcher.

Covers:

* :class:`apex.utils.anthropic_client.AnthropicStreamClient` — request
  shape, stream draining, response normalisation, against a mocked
  :mod:`anthropic` SDK.
* :func:`apex.utils.anthropic_client.resolve_anthropic_*` — env-var
  resolution.
* :func:`apex.utils.client.resolve_backend` and
  :func:`apex.utils.client.build_apex_client`.
* :class:`apex.utils.model_selector.ModelSelector` with
  ``APEX_BACKEND=anthropic``.

No real network calls are made; the :mod:`anthropic` SDK is replaced
with a :class:`unittest.mock.MagicMock`.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.core.enums import ModelTier, TaskComplexity
from apex.utils.anthropic_client import (
    DEFAULT_ANTHROPIC_API_KEY,
    DEFAULT_ANTHROPIC_BASE_URL,
    AnthropicStreamClient,
    resolve_anthropic_api_key,
    resolve_anthropic_base_url,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────


class _FakeStreamCM:
    """Mimics ``with client.messages.stream(...) as s`` shape.

    ``text_stream`` is iterable so the adapter's drain loop produces
    something. ``get_final_message`` returns whatever the test set up.
    """

    def __init__(
        self,
        *,
        text_chunks: list[str],
        final_message: Any,
        kwargs_capture: dict[str, Any],
    ) -> None:
        self.text_stream = iter(text_chunks)
        self._final = final_message
        self._captured = kwargs_capture

    def __enter__(self) -> "_FakeStreamCM":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def get_final_message(self) -> Any:
        return self._final


def _native_message(
    text: str,
    *,
    stop_reason: str = "end_turn",
    model: str = "claude-sonnet-4-6",
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> Any:
    """Build the shape the real Anthropic SDK returns."""
    block = MagicMock()
    block.text = text
    block.type = "text"
    msg = MagicMock()
    msg.content = [block]
    msg.stop_reason = stop_reason
    msg.model = model
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    msg.usage = usage
    return msg


def _make_client(
    captured: dict[str, Any],
    *,
    text_chunks: list[str] | None = None,
    final_message: Any = None,
) -> AnthropicStreamClient:
    sdk = MagicMock()

    def _stream(**kwargs: Any) -> _FakeStreamCM:
        captured["kwargs"] = kwargs
        return _FakeStreamCM(
            text_chunks=text_chunks if text_chunks is not None else ["hola, ", "mundo"],
            final_message=final_message
            if final_message is not None
            else _native_message(
                "hola, mundo", input_tokens=12, output_tokens=4
            ),
            kwargs_capture=captured,
        )

    sdk.messages.stream = _stream
    return AnthropicStreamClient(sdk)


# ─────────────────────────────────────────────
# AnthropicStreamClient.messages.create
# ─────────────────────────────────────────────


class TestAnthropicStreamCreate:
    def test_translates_to_messages_stream(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=128,
            system="be brief",
            messages=[{"role": "user", "content": "hi"}],
        )

        kw = captured["kwargs"]
        assert kw["model"] == "claude-sonnet-4-6"
        assert kw["max_tokens"] == 128
        # Anthropic uses ``system=`` (not an in-list system role).
        assert kw["system"] == "be brief"
        assert kw["messages"] == [{"role": "user", "content": "hi"}]

        assert response.content[0].text == "hola, mundo"
        assert response.stop_reason == "end_turn"
        assert response.usage.input_tokens == 12
        assert response.usage.output_tokens == 4

    def test_omits_system_when_empty(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=64,
            system="",
            messages=[{"role": "user", "content": "x"}],
        )

        # The adapter should not forward an empty ``system`` — the
        # Anthropic SDK would treat it differently from omission.
        assert "system" not in captured["kwargs"]

    def test_drains_text_stream_before_final_message(self) -> None:
        # ``text_stream`` is the SDK's signal that the response is in
        # progress. The adapter must consume it so the SDK actually
        # finishes assembling ``final_message``. Use a generator that
        # records its iteration to prove it was drained.
        consumed: list[str] = []

        def _gen():
            for chunk in ["he", "llo"]:
                consumed.append(chunk)
                yield chunk

        sdk = MagicMock()

        def _stream(**_kwargs: Any) -> _FakeStreamCM:
            cm = _FakeStreamCM(
                text_chunks=[],
                final_message=_native_message("hello"),
                kwargs_capture={},
            )
            cm.text_stream = _gen()  # type: ignore[assignment]
            return cm

        sdk.messages.stream = _stream
        client = AnthropicStreamClient(sdk)

        client.messages.create(
            model="m",
            max_tokens=8,
            system="",
            messages=[{"role": "user", "content": "x"}],
        )

        assert consumed == ["he", "llo"]

    def test_returns_native_message_when_shape_matches(self) -> None:
        # The adapter must NOT wrap a native Anthropic Message in its
        # fallback dataclass — agents use whatever native fields the
        # SDK exposes.
        captured: dict[str, Any] = {}
        native = _native_message("native body", input_tokens=5, output_tokens=7)
        client = _make_client(captured, final_message=native)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=64,
            system="",
            messages=[{"role": "user", "content": "x"}],
        )
        assert response is native


# ─────────────────────────────────────────────
# Env-var resolution
# ─────────────────────────────────────────────


class TestResolveAnthropic:
    def test_api_key_explicit_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_ANTHROPIC_API_KEY", "from-env")
        assert resolve_anthropic_api_key("explicit") == "explicit"

    def test_api_key_env_overrides_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("APEX_ANTHROPIC_API_KEY", "scoped")
        assert resolve_anthropic_api_key() == "scoped"

    def test_api_key_falls_back_to_anthropic_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "global")
        assert resolve_anthropic_api_key() == "global"

    def test_api_key_default_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert resolve_anthropic_api_key() == DEFAULT_ANTHROPIC_API_KEY

    def test_base_url_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APEX_ANTHROPIC_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        assert resolve_anthropic_base_url() == DEFAULT_ANTHROPIC_BASE_URL


# ─────────────────────────────────────────────
# Backend dispatcher
# ─────────────────────────────────────────────


class TestBackendDispatcher:
    def test_default_is_openai(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APEX_BACKEND", raising=False)
        from apex.utils.client import resolve_backend

        assert resolve_backend() == "openai"

    def test_anthropic_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        from apex.utils.client import resolve_backend

        assert resolve_backend() == "anthropic"

    def test_unknown_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_BACKEND", "made-up-name")
        from apex.utils.client import resolve_backend

        assert resolve_backend() == "openai"

    def test_explicit_overrides_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        from apex.utils.client import resolve_backend

        assert resolve_backend("openai") == "openai"

    def test_build_apex_client_picks_anthropic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stub the build functions to avoid touching either SDK.
        captured: dict[str, str] = {}

        def _fake_anthropic() -> str:
            captured["picked"] = "anthropic"
            return "anthropic-client"

        def _fake_openai() -> str:
            captured["picked"] = "openai"
            return "openai-client"

        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        monkeypatch.setattr(
            "apex.utils.anthropic_client.build_anthropic_client", _fake_anthropic
        )
        monkeypatch.setattr(
            "apex.utils.openai_client.build_openai_client", _fake_openai
        )
        from apex.utils.client import build_apex_client

        result = build_apex_client()
        assert result == "anthropic-client"
        assert captured["picked"] == "anthropic"

    def test_build_apex_client_picks_openai_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, str] = {}

        def _fake_anthropic() -> str:
            captured["picked"] = "anthropic"
            return "anthropic-client"

        def _fake_openai() -> str:
            captured["picked"] = "openai"
            return "openai-client"

        monkeypatch.delenv("APEX_BACKEND", raising=False)
        monkeypatch.setattr(
            "apex.utils.anthropic_client.build_anthropic_client", _fake_anthropic
        )
        monkeypatch.setattr(
            "apex.utils.openai_client.build_openai_client", _fake_openai
        )
        from apex.utils.client import build_apex_client

        result = build_apex_client()
        assert result == "openai-client"
        assert captured["picked"] == "openai"


# ─────────────────────────────────────────────
# ModelSelector under APEX_BACKEND=anthropic
# ─────────────────────────────────────────────


class TestModelSelectorAnthropicBackend:
    def test_tier_defaults_switch_to_claude(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        # Make sure no override leaks in from the developer's shell.
        for v in (
            "APEX_MODEL",
            "APEX_ANTHROPIC_MODEL",
            "APEX_ANTHROPIC_MODEL_FAST",
            "APEX_ANTHROPIC_MODEL_BALANCED",
            "APEX_ANTHROPIC_MODEL_POWERFUL",
        ):
            monkeypatch.delenv(v, raising=False)
        from apex.utils.model_selector import ModelSelector

        assert "haiku" in ModelSelector.select_model(TaskComplexity.SIMPLE)
        assert "sonnet" in ModelSelector.select_model(TaskComplexity.MODERATE)
        assert "opus" in ModelSelector.select_model(TaskComplexity.COMPLEX)

    def test_per_tier_env_var_wins_over_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        monkeypatch.setenv("APEX_ANTHROPIC_MODEL_BALANCED", "claude-pinned-mid")
        from apex.utils.model_selector import ModelSelector

        assert (
            ModelSelector.select_model(TaskComplexity.MODERATE)
            == "claude-pinned-mid"
        )

    def test_universal_apex_model_wins_for_anthropic_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_BACKEND", "anthropic")
        monkeypatch.setenv("APEX_MODEL", "global-pin")
        from apex.utils.model_selector import ModelSelector

        assert ModelSelector.select_model(TaskComplexity.COMPLEX) == "global-pin"

    def test_openai_defaults_unchanged_without_anthropic_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Sanity: switching APEX_BACKEND=anthropic away leaves OpenAI
        # routing exactly as it was — no regression for the existing
        # 330-test suite.
        for v in (
            "APEX_BACKEND",
            "APEX_MODEL",
            "APEX_OPENAI_MODEL",
            "APEX_OPENAI_MODEL_FAST",
            "APEX_OPENAI_MODEL_BALANCED",
            "APEX_OPENAI_MODEL_POWERFUL",
        ):
            monkeypatch.delenv(v, raising=False)
        from apex.utils.model_selector import ModelSelector

        assert "gpt-4.1-nano" == ModelSelector.select_model(TaskComplexity.SIMPLE)
        assert "gpt-4.1-mini" == ModelSelector.select_model(TaskComplexity.MODERATE)
        assert "gpt-4.1" == ModelSelector.select_model(TaskComplexity.COMPLEX)
