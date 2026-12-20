"""Settings and the model factory.

No network and no provider SDK: what matters here is that the provider is a
setting rather than a dependency, and that a missing key is a clear message
rather than a failure at the first model call.
"""

from __future__ import annotations

import pytest

from advisor.config import (
    CONTEXT_WINDOWS,
    DEFAULT_MODELS,
    ConfigError,
    Settings,
    build_chat_model,
    load_settings,
    require_api_key,
)
from advisor.config.settings import DEFAULT_OLLAMA_NUM_CTX


def test_the_default_provider_is_gemini_for_development():
    """A 7B on a 4 GB card is too slow to iterate against. Phase 6 still gates
    local models; this is only the development default."""
    assert load_settings(env_file=None).provider == "gemini"


def test_each_provider_has_a_default_model():
    for provider, model in DEFAULT_MODELS.items():
        assert load_settings(env_file=None, provider=provider).model == model


def test_an_unknown_provider_is_refused_with_the_options():
    with pytest.raises(ConfigError, match="unknown provider"):
        load_settings(env_file=None, provider="openai")


def test_the_environment_supplies_the_provider(monkeypatch):
    monkeypatch.setenv("ADVISOR_LLM_PROVIDER", "ollama")
    assert load_settings(env_file=None).provider == "ollama"


def test_an_explicit_argument_beats_the_environment(monkeypatch):
    """A test must be able to pin a provider without touching the machine."""
    monkeypatch.setenv("ADVISOR_LLM_PROVIDER", "ollama")
    assert load_settings(env_file=None, provider="gemini").provider == "gemini"


def test_the_model_name_is_never_hardcoded_above_settings(monkeypatch):
    """Free-tier model names move. Whatever is current goes in the environment."""
    monkeypatch.setenv("ADVISOR_LLM_MODEL", "gemini-9.9-whatever")
    assert load_settings(env_file=None).model == "gemini-9.9-whatever"


# --------------------------------------------------------------------------
# The context window, which fails silently when it is wrong
# --------------------------------------------------------------------------

def test_a_local_window_follows_num_ctx():
    """Ollama's default of 2048 cannot hold four tool schemas, a system prompt
    and five retrieved chunks. The window the budget is checked against must be
    the one actually requested."""
    settings = load_settings(env_file=None, provider="ollama", ollama_num_ctx=16_384)
    assert settings.context_window == 16_384


def test_the_local_default_is_larger_than_ollamas_own():
    assert DEFAULT_OLLAMA_NUM_CTX > 2048
    assert load_settings(env_file=None, provider="ollama").context_window == \
        DEFAULT_OLLAMA_NUM_CTX


def test_a_remote_window_comes_from_the_table():
    assert load_settings(env_file=None, provider="gemini").context_window == \
        CONTEXT_WINDOWS["gemini"]


def test_the_window_can_be_overridden_explicitly(monkeypatch):
    monkeypatch.setenv("ADVISOR_CONTEXT_WINDOW", "32000")
    assert load_settings(env_file=None).context_window == 32_000


# --------------------------------------------------------------------------
# The key
# --------------------------------------------------------------------------

def test_a_missing_key_says_how_to_supply_one(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        require_api_key(Settings(provider="gemini"))


def test_a_local_provider_needs_no_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert require_api_key(Settings(provider="ollama")) == ""


def test_either_key_name_is_accepted(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    assert require_api_key(Settings(provider="gemini")) == "abc"


def test_building_a_gemini_model_without_a_key_fails_before_any_call(monkeypatch):
    """A missing key must surface as configuration, not as an authentication
    error on the first question someone asks."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        build_chat_model(Settings(provider="gemini", model="x"))


def test_no_chat_model_for_an_unknown_provider():
    with pytest.raises(ConfigError, match="no chat model"):
        build_chat_model(Settings(provider="made-up"))


# --------------------------------------------------------------------------
# The example file is the documentation
# --------------------------------------------------------------------------

def test_env_example_lists_every_variable_the_code_reads():
    """.env is gitignored, so .env.example is the only record of what is
    needed. A variable the code reads and the example omits is a variable
    nobody knows to set."""
    from pathlib import Path

    example = Path(".env.example").read_text(encoding="utf-8")
    for name in ("ADVISOR_LLM_PROVIDER", "ADVISOR_LLM_MODEL", "GOOGLE_API_KEY",
                 "ADVISOR_MAX_STEPS", "ADVISOR_RESULTS", "OLLAMA_NUM_CTX"):
        assert name in example, f"{name} is read by the code but not documented"


def test_env_example_carries_no_actual_key():
    from pathlib import Path

    for line in Path(".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith("GOOGLE_API_KEY"):
            assert line.strip() == "GOOGLE_API_KEY="
