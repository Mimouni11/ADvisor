"""The page itself (T-90).

Skipped unless the ui group is installed. These cover the things that are
invisible without launching a browser, which is where the real bug was: Gradio
takes ``ChatMessage(content, role)``, and every call here passed them the other
way round. The page built, served and ran, and put the word "assistant" in the
message body with the answer as the role.
"""

from __future__ import annotations

import pytest

gr = pytest.importorskip("gradio", reason="uv sync --group ui")

from advisor.ui.app import answer_markdown, build, content_of, thinking_markdown  # noqa: E402
from advisor.ui.presenter import Step, Turn  # noqa: E402


class TestTheMessageFormat:
    def test_role_and_content_are_not_swapped(self):
        """The argument order that broke it. Keywords are used everywhere in
        the app now, so this guards the assumption rather than the call."""
        message = gr.ChatMessage(role="assistant", content="hello")
        assert message.role == "assistant"
        assert message.content == "hello"

    def test_content_is_read_from_both_forms(self):
        """Gradio returns dicts for messages it has already rendered and the
        objects made here are ChatMessage. Both arrive in the same list."""
        assert content_of({"role": "user", "content": "Does it apply?"}) \
            == "Does it apply?"
        assert content_of(gr.ChatMessage(role="user", content="Is it overdue?")) \
            == "Is it overdue?"
        assert content_of({}) == ""


class TestWhereTheWarningGoes:
    """The output rail exists to say an answer may be wrong. A reader who
    takes a deadline from a flagged answer because the flag was further down
    the page is the failure this is for."""

    WARNING = "UNSUPPORTED BASIS: counted from the aeroplane's first flight."

    def test_the_warning_comes_before_the_answer(self):
        rendered = answer_markdown(Turn(
            answer="Yes, AD 2020-0227R1 is overdue for TS-IMC.",
            warnings=[self.WARNING],
            sources=["AD 2020-0227R1, Required Action(S)"]))
        assert rendered.index(self.WARNING) < rendered.index("overdue")

    def test_the_warning_is_in_the_red_block(self):
        rendered = answer_markdown(Turn(answer="Overdue.",
                                        warnings=[self.WARNING]))
        assert f'<div class="advisor-warning">{self.WARNING}</div>' in rendered

    def test_every_warning_is_shown(self):
        rendered = answer_markdown(Turn(answer="...", warnings=["one", "two"]))
        assert "one" in rendered
        assert "two" in rendered


class TestWhatTheAnswerRestsOn:
    def test_the_sources_are_listed_with_a_count(self):
        rendered = answer_markdown(Turn(
            answer="It applies.",
            sources=["AD 2020-0227R1, Applicability", "TS-IMC (fleet registry)"]))
        assert "2 sources" in rendered
        assert "AD 2020-0227R1, Applicability" in rendered

    def test_one_source_is_not_called_sources(self):
        rendered = answer_markdown(Turn(answer="x", sources=["MPM-AD §3.1"]))
        assert "1 source<" in rendered or "1 source&" in rendered \
            or "1 source</strong>" in rendered

    def test_an_answer_with_nothing_behind_it_says_so(self):
        """Silence would read as "no sources needed" rather than "this came
        from the model"."""
        assert "No document was retrieved" in answer_markdown(
            Turn(answer="The AD requires a check every 500 hours."))

    def test_a_refusal_is_not_accused_of_having_no_evidence(self):
        """The refusal text came from the rail. Marking it evidence-free would
        put a complaint under every correct refusal."""
        rendered = answer_markdown(Turn(
            answer="I only answer questions about EASA ADs.", refused=True))
        assert "No document was retrieved" not in rendered


class TestTheOpenedThinking:
    def test_each_step_is_listed_with_its_timing(self):
        rendered = thinking_markdown(
            [Step("tool", "search_directives(ad_number='2020-0227R1')", 11.2),
             Step("tool", "get_aircraft(tail_number='TS-IMC')", 0.0)],
            done=True)
        assert "search_directives" in rendered
        assert "11.20s" in rendered

    def test_a_finished_run_does_not_say_it_is_working(self):
        rendered = thinking_markdown([Step("tool", "get_aircraft()")], done=True)
        assert "_working_" not in rendered

    def test_an_unfinished_run_says_it_is_working(self):
        rendered = thinking_markdown([Step("tool", "get_aircraft()")])
        assert "_working_" in rendered

    def test_nothing_having_run_is_said_rather_than_shown_blank(self):
        assert "nothing ran" in thinking_markdown([], done=True)


def test_the_page_builds():
    """Catches a Gradio signature change, which is how this broke: `type` was
    dropped from Chatbot, and theme and css moved to launch()."""
    assert type(build()).__name__ == "Blocks"


class TestChoosingAModel:
    """A switcher next to the box, as the chat products have. Switching is
    cheap because the retriever is cached in advisor.tools.search, so e5 and
    the reranker load once however many agents are built."""

    def test_the_models_offered_are_ones_that_exist(self):
        """Asked of Ollama rather than hardcoded: a list naming a model that
        was never pulled offers a choice that fails at the first question."""
        from advisor.ui.app import available_models, local_models

        offered = {label for label, _ in available_models()}
        for model in local_models():
            assert any(model in label for label in offered)

    def test_cloud_models_come_first(self):
        """A local turn costs 40-60s, which in a browser reads as broken. The
        page has to be usable before it is interesting."""
        from advisor.ui.app import available_models, split_key

        choices = available_models()
        providers = [split_key(key)[0] for _, key in choices]
        if "gemini" in providers and "ollama" in providers:
            assert providers.index("gemini") < providers.index("ollama")

    def test_a_model_name_containing_a_colon_survives_the_round_trip(self):
        """nemotron-3-nano:4b and mistral:latest both carry one, so the
        separator cannot be a colon."""
        from advisor.ui.app import model_key, split_key

        assert split_key(model_key("ollama", "nemotron-3-nano:4b")) \
            == ("ollama", "nemotron-3-nano:4b")
        assert split_key(model_key("gemini", "gemini-3.8-flash")) \
            == ("gemini", "gemini-3.8-flash")

    def test_asking_ollama_fails_quietly(self, monkeypatch):
        """Ollama not running must not take the page down with it."""
        import advisor.ui.app as app

        monkeypatch.setattr("ollama.list", self._refuse)
        assert app.pulled_models() == []

    @staticmethod
    def _refuse(*args, **kwargs):
        raise ConnectionError("Failed to connect to Ollama.")

    def test_the_local_model_is_offered_while_ollama_is_down(self, monkeypatch):
        """The failure that made this look like a Gemini-only picker: the local
        models were there and vanished when the server stopped between one
        check and the next. An option that disappears when the server is asleep
        is worse than one that is offered and says plainly why it will not run
        yet."""
        import advisor.ui.app as app

        monkeypatch.setattr("ollama.list", self._refuse)
        monkeypatch.setattr(app, "_env_model", lambda: "nemotron-3-nano:4b")

        labels = [label for label, _ in app.available_models()]
        assert any("nemotron-3-nano:4b" in label for label in labels)

    def test_a_model_offered_while_ollama_is_down_says_so(self, monkeypatch):
        """Offering it silently would move the confusion from the picker to the
        first question, which is worse: there it arrives as a failed answer."""
        import advisor.ui.app as app

        monkeypatch.setattr("ollama.list", self._refuse)
        monkeypatch.setattr(app, "_env_model", lambda: "nemotron-3-nano:4b")

        local = [label for label, key in app.available_models()
                 if app.split_key(key)[0] == "ollama"]
        assert local
        assert all("Ollama not running" in label for label in local)

    def test_both_providers_are_offered(self, monkeypatch):
        """The point of the picker: either Gemini model, and the local one."""
        import advisor.ui.app as app

        monkeypatch.setattr(app, "_env_model", lambda: "nemotron-3-nano:4b")
        providers = {app.split_key(key)[0]
                     for _, key in app.available_models()}
        assert providers == {"gemini", "ollama"}

    def test_a_model_is_not_offered_twice(self, monkeypatch):
        """The configured model is usually also one Ollama reports."""
        import advisor.ui.app as app

        monkeypatch.setattr(app, "pulled_models",
                            lambda: ["nemotron-3-nano:4b", "mistral:latest"])
        monkeypatch.setattr(app, "_env_model", lambda: "nemotron-3-nano:4b")
        keys = [key for _, key in app.available_models()]
        assert len(keys) == len(set(keys))

    def test_the_default_is_a_model_that_is_offered(self):
        from advisor.ui.app import available_models, default_model

        assert default_model() in {key for _, key in available_models()}

    def test_the_environment_chooses_the_default_provider(self, monkeypatch):
        from advisor.ui.app import default_model, split_key

        monkeypatch.setenv("ADVISOR_UI_PROVIDER", "ollama")
        if any(split_key(k)[0] == "ollama"
               for _, k in __import__("advisor.ui.app", fromlist=["x"])
               .available_models()):
            assert split_key(default_model())[0] == "ollama"
