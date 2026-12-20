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
DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "ollama": "qwen2.5:7b",
}

# Ollama's own default is 2048, which cannot hold four tool schemas, a system
# prompt and five retrieved chunks at once. Set explicitly per request.
DEFAULT_OLLAMA_NUM_CTX = 8_192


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
    ollama_base_url: str = "http://127.0.0.1:11434"
    context_window: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.provider == "ollama"


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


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

    return Settings(
        provider=provider,
        model=model,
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
