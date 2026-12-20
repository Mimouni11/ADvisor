"""Build the chat model named by the settings.

One function, so that every provider-specific argument lives in one place.
Above this module the agent sees a chat model with tools bound and does not know
whether it is talking to Gemini or to a local Ollama process.

Imports are deferred to the call: importing the agent must not pull in a
provider SDK that this run will not use.
"""

from __future__ import annotations

from advisor.config.settings import ConfigError, Settings, require_api_key


def build_chat_model(settings: Settings, **kwargs):
    """A chat model for ``settings.provider``, ready to bind tools to."""
    if settings.provider == "gemini":
        return _gemini(settings, **kwargs)
    if settings.provider == "ollama":
        return _ollama(settings, **kwargs)
    raise ConfigError(f"no chat model for provider {settings.provider!r}")


def _gemini(settings: Settings, **kwargs):
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415
    except ImportError as error:
        raise ConfigError(
            "langchain-google-genai is not installed. "
            "Run: uv add langchain-google-genai") from error

    return ChatGoogleGenerativeAI(
        model=settings.model,
        temperature=settings.temperature,
        google_api_key=require_api_key(settings),
        **kwargs,
    )


def _ollama(settings: Settings, **kwargs):
    try:
        from langchain_ollama import ChatOllama  # noqa: PLC0415
    except ImportError as error:
        raise ConfigError(
            "langchain-ollama is not installed. "
            "Run: uv add langchain-ollama") from error

    # num_ctx is passed explicitly because Ollama's default of 2048 silently
    # truncates a prompt holding four tool schemas and five retrieved chunks.
    return ChatOllama(
        model=settings.model,
        temperature=settings.temperature,
        base_url=settings.ollama_base_url,
        num_ctx=settings.ollama_num_ctx,
        **kwargs,
    )
