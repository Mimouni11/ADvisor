"""Settings, read from the environment.

**The model is configuration, not a dependency.** Development runs against
Gemini because a 7B on a 4 GB card is too slow to iterate against, while Phase 6
still gates local models and the project may end up on either. Nothing above
this module may assume which, so provider-specific details stop here.

**The API key is read, never stored.** `.env` is gitignored; `.env.example`
documents the variables and is committed. A key that reaches a source file is a
key that reaches the remote.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Every runtime truncates a prompt that exceeds its context window, and most do
# it from the front — taking the system prompt and the tool schemas with it. The
# model then ignores its instructions for no visible reason. These are the
# numbers the budget is checked against, so the failure is an error instead.
CONTEXT_WINDOWS: dict[str, int] = {
    "gemini": 1_000_000,        # conservative for the flash tier
    "ollama": 4_096,            # whatever num_ctx is set to; see OLLAMA_NUM_CTX
}

DEFAULT_PROVIDER = "gemini"
# Model names are retired without warning: gemini-2.0-flash returned 404 with
# "no longer available, use gemini-3.8-flash". Treat this as a stale hint, not
# a fact — ADVISOR_LLM_MODEL is the real setting.
# Lite by default, and the reason is the quota rather than the quality.
# gemini-3.8-flash allows 20 requests per DAY on the free tier — about four
# questions, since each question is several model calls. The lite models are
# capped per MINUTE instead (15), which pacing can live with and a daily wall
# cannot.
DEFAULT_MODELS = {
    "gemini": "gemini-3.1-flash-lite",
    "ollama": "qwen2.5:7b",
}

# A second model to try when the first refuses. Free-tier capacity is shared
# and a popular model returns 503 or 504 under load — measured here as a whole
# comparison run collapsing into errors while the network was fine.
#
# The fallback is deliberately from a different generation: two models of the
# same family are likely to share capacity, so naming a sibling would buy
# nothing when that family is the thing under load.
DEFAULT_FALLBACK = {
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "qwen2.5:3b",
}

# Ollama's own default is 2048, which cannot hold four tool schemas, a system
# prompt and five retrieved chunks at once. Set explicitly per request.
#: Sized when nothing kept a conversation. A chat turn re-sends every earlier
#: question, answer and tool result, so the window a single question never came
#: near is reached by the third turn. Raised with the payload trimming in
#: ``Agent._for_the_model``, not instead of it: on a card with 3.2 GiB free the
#: KV cache competes with the weights, and a bigger window bought by pushing
#: layers onto the CPU is slower, not roomier.
DEFAULT_OLLAMA_NUM_CTX = 16_384

#: Ollama's default cap on generated tokens is small, and a reasoning model
#: spends its first tokens thinking. nemotron-3-nano ended two answers in
#: run-20261225T180144 at exactly "<function=search_directives>", with the
#: arguments never written — the shape of a generation that stopped rather than
#: a model that gave up. Raised so a call has room to finish.
DEFAULT_OLLAMA_NUM_PREDICT = 2_048


class ConfigError(RuntimeError):
    """A setting that must be fixed before anything can run."""


@dataclass(frozen=True)
class Settings:
    """Everything the agent needs that is not code."""

    provider: str = DEFAULT_PROVIDER
    model: str = ""
    temperature: float = 0.0
    max_steps: int = 6
    results_per_search: int = 5
    ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    ollama_num_predict: int = DEFAULT_OLLAMA_NUM_PREDICT
    ollama_base_url: str = "http://127.0.0.1:11434"
    context_window: int = 0
    request_timeout: float = 90.0
    fallback_model: str = ""
    input_rail: bool = True
    output_rail: bool = True
    extras: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.provider == "ollama"


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _flag(override, raw: str) -> bool:
    """A boolean setting, from an override or the environment."""
    if override is not None:
        return bool(override)
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


# --------------------------------------------------------------------------
# Asking the same question of the other provider
# --------------------------------------------------------------------------
# A local answer costs 40 to 60 seconds and a Gemini one about three, so the
# provider is switched several times an hour while a change is being checked.
# Doing it by exporting three variables is a step that gets half-done: with
# ADVISOR_LLM_PROVIDER changed and ADVISOR_LLM_MODEL left behind, the run asks
# Gemini for a model it does not have, and the error names neither mistake.
#
# These are read only when a caller asks for Gemini explicitly, so they can sit
# in the environment permanently beside the local settings.

GEMINI_MODEL_ENV = "ADVISOR_GEMINI_MODEL"
GEMINI_FALLBACK_ENV = "ADVISOR_GEMINI_FALLBACK_MODEL"


def gemini_overrides(env_file: str | None = ".env") -> dict:
    """Settings for Gemini, whatever the environment is set to otherwise.

    The fallback is only set when asked for: a run compared against a local
    model should be one model answering, not two.

    ``.env`` is loaded here as well as in ``load_settings``, because this runs
    *before* it: callers read these overrides and pass them in. Without it both
    variables were invisible whenever they were set in the file rather than
    exported in the shell, so ``--gemini`` silently ignored a configured model
    and ran with no fallback at all — which is how its first use timed out on
    the free tier. Loading twice is harmless; dotenv never overwrites a value
    already in the environment.
    """
    if env_file:
        _load_env_file(env_file)
    return {
        "provider": "gemini",
        "model": _env(GEMINI_MODEL_ENV) or DEFAULT_MODELS["gemini"],
        # Unset means no fallback, not the configured default: a run made to
        # compare against a local model should be one model answering, and a
        # silent switch to a second one puts two models in the same figures.
        # Name a model in ADVISOR_GEMINI_FALLBACK_MODEL to have one.
        "fallback_model": os.environ.get(GEMINI_FALLBACK_ENV, "").strip(),
    }


def load_settings(env_file: str | None = ".env", **overrides) -> Settings:
    """Read settings from the environment, with ``.env`` loaded first.

    Explicit arguments win over the environment, so a test can pin a provider
    without touching the machine's configuration.
    """
    if env_file:
        _load_env_file(env_file)

    provider = (overrides.get("provider") or _env("ADVISOR_LLM_PROVIDER")
                or DEFAULT_PROVIDER).lower()
    if provider not in DEFAULT_MODELS:
        raise ConfigError(
            f"unknown provider {provider!r}. "
            f"Set ADVISOR_LLM_PROVIDER to one of: "
            f"{', '.join(sorted(DEFAULT_MODELS))}")

    model = (overrides.get("model") or _env("ADVISOR_LLM_MODEL")
             or DEFAULT_MODELS[provider])

    fallback = overrides.get("fallback_model")
    if fallback is None:
        fallback = _env("ADVISOR_LLM_FALLBACK_MODEL") or DEFAULT_FALLBACK.get(
            provider, "")
    if fallback == model:
        fallback = ""           # no point failing over to the same model

    return Settings(
        provider=provider,
        model=model,
        fallback_model=fallback,
        temperature=float(overrides.get("temperature",
                                        _env("ADVISOR_TEMPERATURE", "0") or 0)),
        max_steps=int(overrides.get("max_steps",
                                    _env("ADVISOR_MAX_STEPS", "6") or 6)),
        results_per_search=int(overrides.get(
            "results_per_search", _env("ADVISOR_RESULTS", "5") or 5)),
        ollama_num_ctx=int(overrides.get(
            "ollama_num_ctx",
            _env("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX))
            or DEFAULT_OLLAMA_NUM_CTX)),
        ollama_num_predict=int(overrides.get(
            "ollama_num_predict",
            _env("OLLAMA_NUM_PREDICT", str(DEFAULT_OLLAMA_NUM_PREDICT))
            or DEFAULT_OLLAMA_NUM_PREDICT)),
        input_rail=_flag(overrides.get("input_rail"),
                         _env("ADVISOR_INPUT_RAIL", "1")),
        output_rail=_flag(overrides.get("output_rail"),
                          _env("ADVISOR_OUTPUT_RAIL", "1")),
        request_timeout=float(overrides.get(
            "request_timeout", _env("ADVISOR_REQUEST_TIMEOUT", "90") or 90)),
        ollama_base_url=overrides.get(
            "ollama_base_url",
            _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434")),
        context_window=int(overrides.get(
            "context_window",
            _env("ADVISOR_CONTEXT_WINDOW") or 0)) or _window_for(provider,
                                                                 overrides),
    )


def _window_for(provider: str, overrides: dict) -> int:
    if provider == "ollama":
        return int(overrides.get("ollama_num_ctx",
                                 _env("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX))
                                 or DEFAULT_OLLAMA_NUM_CTX))
    return CONTEXT_WINDOWS[provider]


def _load_env_file(path: str) -> None:
    """Load ``.env`` if python-dotenv is available and the file exists.

    Existing environment variables win: a value exported in the shell is a
    deliberate override and must not be replaced by a file.
    """
    try:
        from dotenv import load_dotenv  # noqa: PLC0415
    except ImportError:
        return
    load_dotenv(path, override=False)


def require_api_key(settings: Settings) -> str:
    """The key for this provider, or a message saying how to supply one."""
    if settings.provider == "ollama":
        return ""                       # local, no key
    key = _env("GOOGLE_API_KEY") or _env("GEMINI_API_KEY")
    if not key:
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Put it in .env (which is gitignored) "
            "as GOOGLE_API_KEY=..., or switch to a local model with "
            "ADVISOR_LLM_PROVIDER=ollama.")
    return key
