"""Build the chat model named by the settings.

One function, so that every provider-specific argument lives in one place.
Above this module the agent sees a chat model with tools bound and does not know
whether it is talking to Gemini or to a local Ollama process.

Imports are deferred to the call: importing the agent must not pull in a
provider SDK that this run will not use.
"""

from __future__ import annotations

from advisor.config.settings import ConfigError, Settings, require_api_key


# Errors that mean "this model will not serve you right now" rather than
# "your request is wrong". Only these are worth a second model: a 404 or a
# rejected key would fail identically on the fallback.
RETRYABLE = ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED",
             "RESOURCE_EXHAUSTED", "429", "overloaded", "ReadTimeout")


def build_chat_model(settings: Settings, **kwargs):
    """A chat model for ``settings.provider``, ready to bind tools to.

    With a fallback configured the result tries the first model and, when it is
    refused for a reason a different model could survive, tries the second.
    """
    primary = _one(settings, settings.model, **kwargs)
    if not settings.fallback_model:
        return primary
    return WithFallback(
        primary,
        lambda: _one(settings, settings.fallback_model, **kwargs),
        settings.model, settings.fallback_model)


def _one(settings: Settings, model: str, **kwargs):
    if settings.provider == "gemini":
        return _gemini(settings, model, **kwargs)
    if settings.provider == "ollama":
        return _ollama(settings, model, **kwargs)
    raise ConfigError(f"no chat model for provider {settings.provider!r}")


class WithFallback:
    """Try one model, then another, when the first is merely unavailable.

    A thin wrapper rather than something in the agent loop: the loop should not
    know that a provider can be overloaded, and a retry that silently swallows
    a real error would be worse than the outage. If both refuse, the second
    error is raised.

    The fallback is built lazily, so a run that never needs it never
    constructs it.
    """

    def __init__(self, primary, make_fallback, primary_name: str,
                 fallback_name: str):
        self._primary = primary
        self._make_fallback = make_fallback
        self._fallback = None
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.used_fallback = False
        self.last_primary_failure = None
        self._bound = None

    @property
    def fallback(self):
        if self._fallback is None:
            self._fallback = self._make_fallback()
            if self._bound is not None:
                self._fallback = self._fallback.bind_tools(self._bound)
        return self._fallback

    def bind_tools(self, tools, **kwargs):
        self._bound = tools
        self._primary = self._primary.bind_tools(tools, **kwargs)
        self._fallback = None           # rebuilt with the same tools on demand
        return self

    def start_run(self) -> None:
        """Forget the last question.

        `used_fallback` answers "did the fallback answer *this* run", and it was
        set once and never cleared: one agent serves every query of an
        evaluation, so the first outage marked every later query as
        fallback-answered and attributed its tokens to the wrong model.
        """
        self.used_fallback = False
        self.last_primary_failure = None

    def invoke(self, *args, **kwargs):
        import time  # noqa: PLC0415

        # Only ever hold this attempt's failure. When both models refuse, the
        # caller re-raises without reading the record, and the next question
        # inherited it — a stale 90-second timeout charged to a run that took
        # three seconds.
        self.last_primary_failure = None
        started = time.time()
        try:
            return self._primary.invoke(*args, **kwargs)
        except Exception as error:                      # noqa: BLE001
            if not any(token in str(error) or token == type(error).__name__
                       for token in RETRYABLE):
                raise
            # How long the primary took to fail, kept separately. Without it
            # the trace shows one long call attributed to the fallback, and a
            # primary that times out slowly looks like a slow fallback.
            self.last_primary_failure = {
                "model": self.primary_name,
                "seconds": round(time.time() - started, 3),
                "error": f"{type(error).__name__}: {str(error)[:120]}",
            }
            self.used_fallback = True
            return self.fallback.invoke(*args, **kwargs)


def _gemini(settings: Settings, model: str, **kwargs):
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415
    except ImportError as error:
        raise ConfigError(
            "langchain-google-genai is not installed. "
            "Run: uv add langchain-google-genai") from error

    # timeout: without one a stalled call blocks forever and is
    # indistinguishable from slow local retrieval.
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=settings.temperature,
        google_api_key=require_api_key(settings),
        timeout=settings.request_timeout,
        max_retries=1,
        **kwargs,
    )


def _ollama(settings: Settings, model: str, **kwargs):
    try:
        from langchain_ollama import ChatOllama  # noqa: PLC0415
    except ImportError as error:
        raise ConfigError(
            "langchain-ollama is not installed. "
            "Run: uv add langchain-ollama") from error

    # num_ctx is passed explicitly because Ollama's default of 2048 silently
    # truncates a prompt holding four tool schemas and five retrieved chunks.
    return ChatOllama(
        model=model,
        temperature=settings.temperature,
        base_url=settings.ollama_base_url,
        num_ctx=settings.ollama_num_ctx,
        # Without this the runtime's own cap applies, and a call truncated
        # mid-emission arrives as text rather than as a call.
        num_predict=settings.ollama_num_predict,
        timeout=settings.request_timeout,
        **kwargs,
    )
