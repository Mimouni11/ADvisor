"""Configuration: settings from the environment, and the chat model they name."""

from advisor.config.models import build_chat_model
from advisor.config.settings import (
    CONTEXT_WINDOWS,
    DEFAULT_MODELS,
    DEFAULT_PROVIDER,
    ConfigError,
    Settings,
    load_settings,
    require_api_key,
)

__all__ = [
    "CONTEXT_WINDOWS",
    "DEFAULT_MODELS",
    "DEFAULT_PROVIDER",
    "ConfigError",
    "Settings",
    "build_chat_model",
    "load_settings",
    "require_api_key",
]
