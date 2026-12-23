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


def test_the_default_gemini_model_is_a_lite_one():
    """Quota, not quality. gemini-3.8-flash allows 20 requests per DAY on the
    free tier — about four questions, since each is several model calls. The
    lite models are capped per minute instead, which pacing can live with."""
    assert "lite" in load_settings(env_file=None, provider="gemini").model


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


# --------------------------------------------------------------------------
# The fallback model
# --------------------------------------------------------------------------

def test_a_fallback_is_configured_by_default():
    """Free-tier capacity is shared: a whole comparison run collapsed into
    503s and 504s while the network was fine."""
    settings = load_settings(env_file=None)
    assert settings.fallback_model
    assert settings.fallback_model != settings.model


def test_the_fallback_is_a_different_generation():
    """Two models of one family likely share capacity, so a sibling buys
    nothing when that family is what is overloaded."""
    settings = load_settings(env_file=None, provider="gemini")
    assert settings.model.split("-")[1] != settings.fallback_model.split("-")[1]


def test_the_fallback_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("ADVISOR_LLM_FALLBACK_MODEL", "gemini-3.6-flash")
    assert load_settings(env_file=None).fallback_model == "gemini-3.6-flash"


def test_a_fallback_equal_to_the_primary_is_dropped():
    settings = load_settings(env_file=None, model="same", fallback_model="same")
    assert settings.fallback_model == ""


def test_a_fallback_can_be_turned_off():
    assert load_settings(env_file=None, fallback_model="").fallback_model == ""


class Refuses:
    """A model that always fails with the given error."""

    def __init__(self, error):
        self.error = error
        self.bound = None

    def bind_tools(self, tools, **kwargs):
        self.bound = tools
        return self

    def invoke(self, *args, **kwargs):
        raise self.error


class Answers:
    def __init__(self, reply="ok"):
        self.reply = reply
        self.bound = None
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        self.bound = tools
        return self

    def invoke(self, *args, **kwargs):
        self.calls += 1
        return self.reply


def _wrapped(primary, fallback):
    from advisor.config.models import WithFallback

    return WithFallback(primary, lambda: fallback, "first", "second")


def test_an_overloaded_model_falls_through_to_the_second():
    second = Answers("from the fallback")
    model = _wrapped(Refuses(RuntimeError("503 UNAVAILABLE")), second)

    assert model.invoke("hello") == "from the fallback"
    assert model.used_fallback is True
    assert second.calls == 1


@pytest.mark.parametrize("message", [
    "503 UNAVAILABLE", "504 DEADLINE_EXCEEDED", "429 RESOURCE_EXHAUSTED",
    "model is overloaded"])
def test_every_unavailable_error_falls_through(message):
    model = _wrapped(Refuses(RuntimeError(message)), Answers("second"))
    assert model.invoke("hi") == "second"


def test_a_wrong_request_is_not_retried_on_another_model():
    """A 404 or a rejected key fails identically on the fallback. Retrying
    hides the real problem behind a second, identical failure."""
    second = Answers("second")
    model = _wrapped(Refuses(RuntimeError("404 NOT_FOUND")), second)

    with pytest.raises(RuntimeError, match="404"):
        model.invoke("hi")
    assert second.calls == 0
    assert model.used_fallback is False


def test_the_fallback_is_never_built_when_it_is_not_needed():
    """A run that never fails must not construct a second client."""
    built = []

    from advisor.config.models import WithFallback

    model = WithFallback(Answers("fine"),
                         lambda: built.append(1) or Answers("other"),
                         "first", "second")
    assert model.invoke("hi") == "fine"
    assert built == []


def test_tools_are_bound_to_whichever_model_answers():
    """The fallback is built after bind_tools has already been called, so it
    has to be given the same tools or it answers without any."""
    second = Answers("second")
    model = _wrapped(Refuses(RuntimeError("503")), second)
    model.bind_tools(["tool-a", "tool-b"])

    model.invoke("hi")
    assert second.bound == ["tool-a", "tool-b"]


# --------------------------------------------------------------------------
# The fallback keeps no state across questions
# --------------------------------------------------------------------------

class _Refusing:
    """A model that is merely unavailable."""

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        import time
        self.calls += 1
        if self.seconds:
            time.sleep(self.seconds)
        raise RuntimeError("503 UNAVAILABLE")


class _Answering:
    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        return "an answer"


def test_the_fallback_flag_is_about_one_question_not_the_process():
    """One agent serves every query of an evaluation. The flag was set once and
    never cleared, so the first outage marked every later query as
    fallback-answered and attributed its tokens to the wrong model."""
    from advisor.config.models import WithFallback

    model = WithFallback(_Refusing(), _Answering, "primary", "fallback")
    model.invoke("q1")
    assert model.used_fallback

    model.start_run()
    assert not model.used_fallback
    assert model.last_primary_failure is None


def test_a_refusal_does_not_follow_the_next_question():
    """When both models refuse, the caller re-raises without reading the
    record, and the next question inherited it — a stale timeout charged to a
    run that never waited for it."""
    from advisor.config.models import WithFallback

    model = WithFallback(_Refusing(seconds=0.05), _Refusing,
                         "primary", "fallback")
    with pytest.raises(RuntimeError):
        model.invoke("q1")
    assert model.last_primary_failure is not None, "recorded for this question"

    model_two = WithFallback(_Refusing(), _Answering, "primary", "fallback")
    model_two.last_primary_failure = {"model": "stale", "seconds": 90.0,
                                      "error": "from a previous question"}
    model_two.invoke("q2")
    assert model_two.last_primary_failure["seconds"] < 90.0, \
        "the stale record survived into this question"
