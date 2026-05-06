"""Tests for the OpenAI-shaped client adapter and ``APEX_MODEL`` resolution.

Covers:

* :class:`apex.utils.openai_client.OpenAIChatClient` — request mapping
  and response wrapping, against a mocked ``openai`` SDK client.
* :func:`apex.utils.openai_client.resolve_openai_*` — env-var resolution
  for the api key, base URL and model.
* :class:`apex.utils.model_selector.ModelSelector` with
  ``APEX_BACKEND=openai`` (the default).

No real network calls are made; the ``openai`` SDK is replaced with a
:class:`unittest.mock.MagicMock`.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.core.enums import ModelTier, TaskComplexity
from apex.utils.openai_client import (
    DEFAULT_OPENAI_API_KEY,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    OpenAIChatClient,
    resolve_openai_api_key,
    resolve_openai_base_url,
    resolve_openai_model,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────


def _chunk(
    *,
    delta_content: Any = None,
    finish_reason: Any = None,
    model: str | None = None,
    usage: Any = None,
):
    """Build a single SSE ``ChatCompletionChunk`` shape."""
    delta = MagicMock()
    delta.content = delta_content
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason
    chunk = MagicMock()
    chunk.choices = [choice] if (delta_content is not None or finish_reason) else []
    chunk.model = model
    chunk.usage = usage
    return chunk


def _completion(
    text: str | None,
    *,
    finish_reason: str = "stop",
    model: str = "gpt-4o-mini",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
):
    """Build a streamed completion as an iterable of chunks.

    The legacy adapter consumed a single non-stream completion; the
    streaming adapter iterates a generator. The helper returns a list
    that walks through:

    1. one or more content delta chunks,
    2. a chunk carrying ``finish_reason``,
    3. (optional) a final chunk with ``usage`` populated.
    """
    chunks: list[Any] = []
    if text:
        chunks.append(
            _chunk(delta_content=text, model=model, finish_reason=None)
        )
    # Empty content with the finish_reason is the signal "the model is done".
    chunks.append(
        _chunk(delta_content="", model=model, finish_reason=finish_reason)
    )
    if prompt_tokens or completion_tokens or total_tokens:
        usage = MagicMock()
        usage.prompt_tokens = prompt_tokens
        usage.completion_tokens = completion_tokens
        usage.total_tokens = total_tokens or (prompt_tokens + completion_tokens)
        # The SDK's terminal chunk under stream_options.include_usage
        # has ``choices=[]`` and ``usage`` populated.
        usage_chunk = MagicMock()
        usage_chunk.choices = []
        usage_chunk.model = model
        usage_chunk.usage = usage
        chunks.append(usage_chunk)
    return chunks


def _make_client(captured: dict[str, Any], *, completion=None) -> OpenAIChatClient:
    sdk = MagicMock()

    def _spy(**kwargs):
        captured["kwargs"] = kwargs
        return iter(completion if completion is not None else _completion("hola, mundo"))

    sdk.chat.completions.create = _spy
    return OpenAIChatClient(sdk)


# ─────────────────────────────────────────────
# OpenAIChatClient.messages.create
# ─────────────────────────────────────────────


class TestOpenAIChatCreate:
    def test_translates_to_chat_completions(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        response = client.messages.create(
            model="gpt-4o-mini",
            max_tokens=128,
            system="be brief",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert response.content[0].text == "hola, mundo"
        assert captured["kwargs"]["model"] == "gpt-4o-mini"
        assert captured["kwargs"]["max_completion_tokens"] == 128
        # Legacy ``max_tokens`` must NOT be sent — modern models reject it.
        assert "max_tokens" not in captured["kwargs"]
        # The adapter is stream-only by design; the SDK is asked to
        # stream and to include final usage in the SSE.
        assert captured["kwargs"]["stream"] is True
        assert captured["kwargs"]["stream_options"] == {"include_usage": True}

    def test_concatenates_multiple_delta_chunks(self) -> None:
        """Streamed responses arrive in pieces — the adapter must join them."""
        chunks = [
            _chunk(delta_content="ho", model="m"),
            _chunk(delta_content="la, ", model="m"),
            _chunk(delta_content="mundo", model="m"),
            _chunk(delta_content="", model="m", finish_reason="stop"),
        ]
        captured: dict[str, Any] = {}
        client = _make_client(captured, completion=chunks)

        response = client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.content[0].text == "hola, mundo"
        assert response.stop_reason == "stop"

    def test_reads_usage_from_terminal_chunk(self) -> None:
        """OpenAI emits usage in a final ``choices=[]`` chunk."""
        captured: dict[str, Any] = {}
        client = _make_client(
            captured,
            completion=_completion(
                "x", prompt_tokens=42, completion_tokens=7, total_tokens=49
            ),
        )

        response = client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.usage.input_tokens == 42
        assert response.usage.output_tokens == 7
        assert response.usage.total_tokens == 49

    def test_system_prepended_as_role_message(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        client.messages.create(
            model="m",
            max_tokens=64,
            system="you are concise",
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "again"},
            ],
        )

        sent = captured["kwargs"]["messages"]
        assert sent[0] == {"role": "system", "content": "you are concise"}
        assert sent[1] == {"role": "user", "content": "hello"}
        assert sent[-1] == {"role": "user", "content": "again"}

    def test_empty_system_is_not_prepended(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )

        sent = captured["kwargs"]["messages"]
        assert sent[0]["role"] == "user"

    def test_response_wraps_content_text_and_finish_reason(self) -> None:
        captured: dict[str, Any] = {}
        client = _make_client(
            captured,
            completion=_completion("the answer", finish_reason="length", model="gpt-4o"),
        )

        response = client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert response.content[0].text == "the answer"
        assert response.content[0].type == "text"
        assert response.stop_reason == "length"
        assert response.role == "assistant"
        assert response.model == "gpt-4o"

    def test_extra_kwargs_are_ignored(self) -> None:
        """Provider-specific options must not crash the adapter."""
        captured: dict[str, Any] = {}
        client = _make_client(captured)

        client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
        )

        # Adapter does not pass extra kwargs through (yet).
        assert "response_format" not in captured["kwargs"]

    def test_usage_is_extracted_when_present(self) -> None:
        captured: dict[str, Any] = {}
        comp = _completion(
            "hola", prompt_tokens=120, completion_tokens=45, total_tokens=165,
        )
        client = _make_client(captured, completion=comp)

        response = client.messages.create(
            model="m", max_tokens=200, system="",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.usage.input_tokens == 120
        assert response.usage.output_tokens == 45
        assert response.usage.total_tokens == 165

    def test_usage_is_zero_when_sdk_returns_none(self) -> None:
        """A bare-mock SDK that omits ``usage`` should not crash the adapter."""
        captured: dict[str, Any] = {}
        client = _make_client(captured)  # default completion has usage=None

        response = client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.usage.input_tokens == 0
        assert response.usage.output_tokens == 0
        assert response.usage.total_tokens == 0

    def test_handles_null_delta_content(self) -> None:
        """Some proxies emit chunks with ``delta.content`` as None — skip them."""
        chunks = [
            _chunk(delta_content=None, model="m"),
            _chunk(delta_content="", model="m", finish_reason="stop"),
        ]
        captured: dict[str, Any] = {}
        client = _make_client(captured, completion=chunks)

        response = client.messages.create(
            model="m", max_tokens=10, system="",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.content[0].text == ""


# ─────────────────────────────────────────────
# resolve_openai_*
# ─────────────────────────────────────────────


class TestResolveOpenAIApiKey:
    def test_explicit_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_API_KEY", "from-env")
        assert resolve_openai_api_key("explicit") == "explicit"

    def test_env_when_no_arg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_API_KEY", "from-env")
        assert resolve_openai_api_key() == "from-env"

    def test_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APEX_OPENAI_API_KEY", raising=False)
        assert resolve_openai_api_key() == DEFAULT_OPENAI_API_KEY


class TestResolveOpenAIBaseUrl:
    def test_explicit_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_BASE_URL", "https://from-env.test")
        assert (
            resolve_openai_base_url("https://explicit.test") == "https://explicit.test"
        )

    def test_env_when_no_arg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_BASE_URL", "https://from-env.test")
        assert resolve_openai_base_url() == "https://from-env.test"

    def test_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APEX_OPENAI_BASE_URL", raising=False)
        assert resolve_openai_base_url() == DEFAULT_OPENAI_BASE_URL


class TestResolveOpenAIModel:
    def test_explicit_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_MODEL", "from-env")
        assert resolve_openai_model("explicit") == "explicit"

    def test_env_when_no_arg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OPENAI_MODEL", "gpt-4o")
        assert resolve_openai_model() == "gpt-4o"

    def test_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APEX_OPENAI_MODEL", raising=False)
        assert resolve_openai_model() == DEFAULT_OPENAI_MODEL


# ─────────────────────────────────────────────
# ModelSelector — OpenAI backend (the default)
# ─────────────────────────────────────────────


def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "APEX_MODEL",
        "APEX_OPENAI_MODEL",
        "APEX_OPENAI_MODEL_FAST",
        "APEX_OPENAI_MODEL_BALANCED",
        "APEX_OPENAI_MODEL_POWERFUL",
    ):
        monkeypatch.delenv(var, raising=False)


class TestModelSelectorMultiTier:
    def test_each_tier_has_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from apex.utils.model_selector import (
            DEFAULT_MODEL_BALANCED,
            DEFAULT_MODEL_FAST,
            DEFAULT_MODEL_POWERFUL,
            ModelSelector,
        )

        _clear_model_env(monkeypatch)

        assert ModelSelector.model_for_tier(ModelTier.FAST) == DEFAULT_MODEL_FAST
        assert ModelSelector.model_for_tier(ModelTier.BALANCED) == DEFAULT_MODEL_BALANCED
        assert ModelSelector.model_for_tier(ModelTier.POWERFUL) == DEFAULT_MODEL_POWERFUL

    def test_complexity_routes_to_correct_tier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from apex.utils.model_selector import (
            DEFAULT_MODEL_BALANCED,
            DEFAULT_MODEL_FAST,
            DEFAULT_MODEL_POWERFUL,
            ModelSelector,
        )

        _clear_model_env(monkeypatch)

        assert ModelSelector.select_model(TaskComplexity.TRIVIAL) == DEFAULT_MODEL_FAST
        assert ModelSelector.select_model(TaskComplexity.SIMPLE) == DEFAULT_MODEL_FAST
        assert ModelSelector.select_model(TaskComplexity.MODERATE) == DEFAULT_MODEL_BALANCED
        assert ModelSelector.select_model(TaskComplexity.COMPLEX) == DEFAULT_MODEL_POWERFUL
        assert ModelSelector.select_model(TaskComplexity.CRITICAL) == DEFAULT_MODEL_POWERFUL

    def test_per_tier_env_var_overrides_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from apex.utils.model_selector import ModelSelector

        _clear_model_env(monkeypatch)
        monkeypatch.setenv("APEX_OPENAI_MODEL_FAST", "tiny-pinned")

        assert ModelSelector.select_model(TaskComplexity.SIMPLE) == "tiny-pinned"
        # Other tiers untouched.
        assert (
            ModelSelector.select_model(TaskComplexity.MODERATE)
            != "tiny-pinned"
        )

    def test_legacy_apex_openai_model_blanket_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``APEX_OPENAI_MODEL`` (no tier suffix) replaces every tier."""
        from apex.utils.model_selector import ModelSelector

        _clear_model_env(monkeypatch)
        monkeypatch.setenv("APEX_OPENAI_MODEL", "blanket-model")

        for complexity in TaskComplexity:
            assert ModelSelector.select_model(complexity) == "blanket-model"

    def test_apex_model_universal_override_beats_per_tier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``APEX_MODEL`` is the strongest pin — wins over per-tier vars."""
        from apex.utils.model_selector import ModelSelector

        _clear_model_env(monkeypatch)
        monkeypatch.setenv("APEX_OPENAI_MODEL_FAST", "tier-pin")
        monkeypatch.setenv("APEX_MODEL", "universal-pin")

        for complexity in TaskComplexity:
            assert ModelSelector.select_model(complexity) == "universal-pin"
