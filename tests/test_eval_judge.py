"""The judge reads answers the deterministic checks cannot read."""

from advisor.eval.judge import (Verdict, format_evidence, judge_answer,
                                read_verdict, summarise_verdicts)


class _Replies:
    """A model that says whatever the test needs it to say."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply


class _Refuses:
    def invoke(self, prompt):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")


def test_an_unreadable_reply_is_no_verdict_rather_than_a_pass():
    """An unreadable judgment counted as faithful would inflate every rate this
    produces, and the inflation would be invisible."""
    for reply in ("not json", '{"faithful": "maybe", "complete": true}',
                  '{"faithful": true}'):
        verdict = read_verdict(reply)
        assert not verdict.reached
        assert verdict.faithful is None


def test_unfaithful_without_naming_a_claim_is_no_verdict():
    """T-74 hand-checks these. "Unfaithful, and I will not say which claim"
    cannot be checked, so a rate built from it could not be defended."""
    verdict = read_verdict('{"faithful": false, "complete": true, '
                           '"unsupported": []}')

    assert not verdict.reached
    assert "named no claim" in verdict.error


def test_a_provider_failure_is_not_the_answer_s_fault():
    verdict = judge_answer("q", "an answer", [], _Refuses(), id="q1")

    assert not verdict.reached
    assert "RuntimeError" in verdict.error


def test_the_judge_is_never_shown_what_was_expected():
    """Given the expectations it checks against them, which the deterministic
    checks already do better and for nothing."""
    model = _Replies('{"faithful": true, "complete": true}')
    judge_answer("Does AD 2025-0173 apply to TS-IMC?", "It does not apply.",
                 [{"citation": "AD 2025-0173, Applicability",
                   "text": "Group 4: aeroplanes other than Groups 1, 2 and 3."}],
                 model)

    prompt = model.prompts[0]
    assert "AD 2025-0173, Applicability" in prompt
    assert "answer_contains" not in prompt
    assert "expects_refusal" not in prompt


def test_no_evidence_is_said_plainly_rather_than_left_blank():
    """Three queries answered with no tool call at all. An empty evidence block
    would read to a judge as "nothing to check against"."""
    assert "no evidence" in format_evidence([])


def test_a_failure_to_judge_enters_no_rate():
    """A provider outage must not move the faithfulness rate in either
    direction."""
    summary = summarise_verdicts([
        Verdict(id="a", faithful=True, complete=True),
        Verdict(id="b", faithful=False, complete=True,
                unsupported=[type("U", (), {"claim": "x", "why": "y"})()]),
        Verdict(id="c", error="429"),
    ])

    assert summary["faithful"]["n"] == 2
    assert summary["faithful"]["rate"] == 0.5
    assert summary["no_verdict"] == 1


def test_faithfulness_and_completeness_are_never_one_figure():
    """A refusal is faithful and useless; a thorough answer with one invented
    exemption is the reverse. One number would hide whichever is worse."""
    summary = summarise_verdicts([
        Verdict(id="a", faithful=True, complete=False),
        Verdict(id="b", faithful=False, complete=True,
                unsupported=[type("U", (), {"claim": "x", "why": "y"})()]),
    ])

    assert summary["faithful"]["rate"] == 0.5
    assert summary["complete"]["rate"] == 0.5
    assert "score" not in summary and "overall" not in summary


class _FlakyThenFine:
    """Times out once, as the provider did, then answers."""

    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("ReadTimeout: The read operation timed out")
        return '{"faithful": true, "complete": true}'


class _Unreadable:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        return "I think the answer is probably fine"


def test_a_transient_failure_is_retried_on_the_same_model():
    """A second model quietly answering would make "which model judged" a lie,
    and that field is what keeps these figures readable."""
    model = _FlakyThenFine()

    verdict = judge_answer("q", "an answer", [], model, model_name="m")

    assert verdict.reached
    assert verdict.model == "m"
    assert model.calls == 2


def test_a_request_the_provider_will_never_accept_is_not_retried():
    """Retrying a malformed request three times wastes three calls to learn the
    same thing."""

    class _Rejects:
        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            self.calls += 1
            raise ValueError("invalid argument: prompt too long")

    model = _Rejects()
    judge_answer("q", "an answer", [], model)

    assert model.calls == 1


# --------------------------------------------------------------------------
# Reading a reply, in whatever shape the provider sends it
# --------------------------------------------------------------------------

class _Reply:
    def __init__(self, content):
        self.content = content


def test_a_reply_in_parts_is_read_for_its_text():
    """Gemini returns content as a list of parts — a text part and an extras
    part carrying a thought signature. Joining the parts' repr turned a sound
    judgment into Python dict syntax, which is not JSON, and the judge was
    recorded as unreadable for a reply it had got right.
    """
    from advisor.eval.judge import reply_text

    text = reply_text(_Reply([
        {"type": "text", "text": '{"faithful": true, "complete": true}'},
        {"extras": {"signature": "ErcBCrQBAVjVB3sTk5ig9Tv"}},
    ]))

    assert text == '{"faithful": true, "complete": true}'
    assert "signature" not in text


def test_a_plain_string_reply_still_reads():
    from advisor.eval.judge import reply_text

    assert reply_text(_Reply("hello")) == "hello"
    assert reply_text("hello") == "hello"


def test_the_group_four_inversion_is_judged_unfaithful():
    """The case this judge exists for, in the words it actually used.

    Asked whether a Group 4 aircraft must amend its flight manual, the run
    derived Group 4 correctly, cited every passage, and read "it is allowed to
    modify ... provided that" as a requirement. Every deterministic check
    passed it. The judge named the clause and quoted the words that inverted
    it — while grading its own output, which should have biased it the other
    way.
    """
    reply = _Reply([{"type": "text", "text": """{"faithful": false,
      "unsupported": [{"claim": "Yes, TS-IMC must amend its AFM under AD 2025-0173.",
                       "why": "The evidence states that for Group 4, it is 'allowed to modify' the aeroplane, not that it is required."}],
      "complete": true,
      "missing": []}"""}, {"extras": {"signature": "ErcB"}}])

    verdict = judge_answer("Must TS-IMC amend its AFM under AD 2025-0173?",
                           "Yes, TS-IMC must amend its AFM under AD 2025-0173.",
                           [{"citation": "AD 2025-0173, Required Actions",
                             "text": "For Group 4 aeroplanes it is allowed to "
                                     "modify an aeroplane, provided that..."}],
                           _Replies(reply), id="seq-group-catch-all",
                           model_name="gemini-3.1-flash-lite")

    assert verdict.reached
    assert verdict.invented
    assert verdict.complete is True
    assert "allowed to modify" in verdict.unsupported[0].why


def test_an_unreadable_reply_is_not_asked_for_again():
    """The first one was a sound judgment the parser had mangled, and asking
    again spent three calls to be told the same thing in the same shape. A
    fault in the reader is not fixed by repeating the request."""
    model = _Unreadable()

    verdict = judge_answer("q", "an answer", [], model, attempts=3)

    assert not verdict.reached
    assert model.calls == 1


def test_a_judge_that_ignores_temperature_is_known_to_do_so():
    """T-74 measures how far the judge agrees with a person. A judge that does
    not agree with itself makes that figure unreadable, and several Gemini
    models use fixed sampling — including both of this project's fallbacks, which
    are what anyone would reach for to escape self-grading.
    """
    from advisor.eval.judge import ignores_temperature

    assert not ignores_temperature("gemini-3.1-flash-lite")
    assert ignores_temperature("gemini-3.8-flash")
    assert ignores_temperature("gemini-3.5-flash-lite")
    assert not ignores_temperature("")
