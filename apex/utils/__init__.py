"""APEX utilities: logging, model selection, OpenAI-compatible client."""

from apex.utils.logger import ApexLogger, get_logger, log_message
from apex.utils.model_selector import (
    ModelSelector,
    estimate_complexity,
    select_model,
)
from apex.utils.openai_client import (
    DEFAULT_OPENAI_API_KEY,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    OpenAIChatClient,
    build_openai_client,
    resolve_openai_api_key,
    resolve_openai_base_url,
    resolve_openai_model,
)

__all__ = [
    "ApexLogger",
    "DEFAULT_OPENAI_API_KEY",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "ModelSelector",
    "OpenAIChatClient",
    "build_openai_client",
    "estimate_complexity",
    "get_logger",
    "log_message",
    "resolve_openai_api_key",
    "resolve_openai_base_url",
    "resolve_openai_model",
    "select_model",
]
