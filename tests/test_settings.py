

# --------------------------------------------------------------------------
# Asking the same question of the other provider
# --------------------------------------------------------------------------

def test_the_gemini_switch_sets_provider_and_model_together(monkeypatch):
    """Done by hand it is three variables and one gets forgotten: provider
    changed, model left behind, and the run asks Gemini for a local model."""
    from advisor.config.settings import gemini_overrides

    monkeypatch.delenv("ADVISOR_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("ADVISOR_GEMINI_FALLBACK_MODEL", raising=False)

    overrides = gemini_overrides(env_file=None)
    assert overrides["provider"] == "gemini"
    assert overrides["model"].startswith("gemini-")


def test_the_gemini_model_can_be_named(monkeypatch):
    from advisor.config.settings import gemini_overrides

    monkeypatch.setenv("ADVISOR_GEMINI_MODEL", "gemini-3.8-flash")
    assert gemini_overrides()["model"] == "gemini-3.8-flash"


def test_no_fallback_unless_one_is_named(monkeypatch):
    """A run made to compare against a local model should be one model
    answering. A silent switch to a second puts two in the same figures."""
    from advisor.config.settings import gemini_overrides

    # env_file=None, or this reads the project's own .env and sees the
    # fallback configured there. The claim is about an unset variable, not
    # about this machine.
    monkeypatch.delenv("ADVISOR_GEMINI_FALLBACK_MODEL", raising=False)
    assert gemini_overrides(env_file=None)["fallback_model"] == ""

    monkeypatch.setenv("ADVISOR_GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    assert gemini_overrides(env_file=None)["fallback_model"] \
        == "gemini-3.5-flash-lite"


def test_the_switch_overrides_whatever_the_environment_says(monkeypatch):
    """The point of the flag: a terminal set up for Ollama must not need
    unsetting first."""
    from advisor.config.settings import gemini_overrides

    monkeypatch.setenv("ADVISOR_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("ADVISOR_LLM_MODEL", "nemotron-3-nano:4b")
    assert gemini_overrides()["provider"] == "gemini"
    assert "nemotron" not in gemini_overrides()["model"]


def test_the_gemini_switch_reads_the_env_file(tmp_path, monkeypatch):
    """gemini_overrides runs *before* load_settings — its result is passed in —
    so it has to load .env itself. Without this both variables were invisible
    whenever they were set in the file rather than exported in the shell, and
    --gemini silently ignored a configured model and ran with no fallback,
    which is how its first use timed out on the free tier.
    """
    from advisor.config.settings import gemini_overrides

    monkeypatch.delenv("ADVISOR_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("ADVISOR_GEMINI_FALLBACK_MODEL", raising=False)
    env = tmp_path / ".env"
    env.write_text("ADVISOR_GEMINI_MODEL=gemini-from-the-file\n"
                   "ADVISOR_GEMINI_FALLBACK_MODEL=fallback-from-the-file\n",
                   encoding="utf-8")

    overrides = gemini_overrides(env_file=str(env))
    assert overrides["model"] == "gemini-from-the-file"
    assert overrides["fallback_model"] == "fallback-from-the-file"


def test_the_shell_still_wins_over_the_env_file(tmp_path, monkeypatch):
    """A value exported in the shell is a deliberate override for one run."""
    from advisor.config.settings import gemini_overrides

    monkeypatch.setenv("ADVISOR_GEMINI_MODEL", "gemini-from-the-shell")
    env = tmp_path / ".env"
    env.write_text("ADVISOR_GEMINI_MODEL=gemini-from-the-file\n",
                   encoding="utf-8")
    assert gemini_overrides(env_file=str(env))["model"] \
        == "gemini-from-the-shell"
