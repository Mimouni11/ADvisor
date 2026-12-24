"""How far the judge agrees with a person, and what follows from that."""

from advisor.eval.agreement import (NOT_REPORTED, REPORTED, UNDECIDED,
                                    WITH_ITS_RATE, Scored, agree)


def test_a_judge_that_always_says_faithful_is_not_rescued_by_raw_agreement():
    """If most answers are faithful, saying "faithful" every time agrees with a
    person on most of them. Raw agreement would read as success, which is why
    it is reported and is not the headline.
    """
    scored = [Scored(id=f"q{i}", human_faithful=(i > 1), judge_faithful=True)
              for i in range(20)]

    result = agree(scored)

    assert result.raw == 0.9
    assert result.kappa == 0.0
    assert result.usable == NOT_REPORTED


def test_perfect_agreement_on_one_class_is_undecided_not_perfect():
    """Both calling everything faithful leaves no disagreement for chance to
    explain, so the correction is 0/0. Reporting 1.0 would claim a perfect
    judge on a sample containing nothing to be right about.
    """
    scored = [Scored(id=f"q{i}", human_faithful=True, judge_faithful=True)
              for i in range(20)]

    result = agree(scored)

    assert result.raw == 1.0
    assert result.kappa is None
    assert result.usable == UNDECIDED
    assert "no disagreement" in result.kappa_note


def test_the_dangerous_direction_is_named_as_such():
    """A judge that waves through an invention has failed at the one thing this
    system exists to prevent. A judge that objects to a supported claim costs a
    false alarm. They are counted apart.
    """
    scored = [
        Scored(id="waved", human_faithful=False, judge_faithful=True),
        Scored(id="fussy", human_faithful=True, judge_faithful=False),
        Scored(id="agreed", human_faithful=True, judge_faithful=True),
    ]

    result = agree(scored)

    assert result.judge_too_lenient == ["waved"]
    assert result.judge_too_strict == ["fussy"]


def test_a_skipped_answer_is_not_a_disagreement():
    """A sample the person did not reach must not count against the judge."""
    scored = [
        Scored(id="a", human_faithful=True, judge_faithful=True),
        Scored(id="b", human_faithful=None, judge_faithful=False),
    ]

    result = agree(scored)

    assert result.n == 1
    assert result.judge_too_strict == []


def _symmetric(disagreements: int, total: int = 20):
    """Ten faithful and ten not, with equal disagreement each way.

    Symmetric so both scorers call half of them faithful: the correction for
    chance then has no skew to exploit, and kappa is exactly 2*raw - 1, which
    makes a threshold testable rather than approximate.
    """
    scored = []
    half = total // 2
    for i in range(total):
        human = i < half
        flip = (i < disagreements) or (half <= i < half + disagreements)
        scored.append(Scored(id=f"q{i}", human_faithful=human,
                             judge_faithful=(not human) if flip else human))
    return scored


def test_the_thresholds_are_the_ones_fixed_before_scoring():
    """Keeping the judge must not be a decision taken after seeing the number,
    so the boundaries are pinned here rather than argued later."""
    four_wrong = agree(_symmetric(4))
    assert four_wrong.raw == 0.6 and four_wrong.kappa == 0.2
    assert four_wrong.usable == NOT_REPORTED

    three_wrong = agree(_symmetric(3))
    assert three_wrong.raw == 0.7 and three_wrong.kappa == 0.4
    assert three_wrong.usable == WITH_ITS_RATE      # exactly at the boundary

    two_wrong = agree(_symmetric(2))
    assert two_wrong.raw == 0.8 and two_wrong.kappa == 0.6
    assert two_wrong.usable == REPORTED             # exactly at the boundary

    one_wrong = agree(_symmetric(1))
    assert one_wrong.kappa == 0.8
    assert one_wrong.usable == REPORTED


def test_disagreement_is_counted_in_both_directions_at_once():
    """A judge can be lenient on some answers and strict on others, and a count
    of "disagreements" would hide which."""
    result = agree(_symmetric(3))

    assert len(result.judge_too_lenient) == 3
    assert len(result.judge_too_strict) == 3


def test_faithfulness_and_completeness_are_measured_apart():
    scored = [
        Scored(id="a", human_faithful=True, judge_faithful=True,
               human_complete=False, judge_complete=True),
        Scored(id="b", human_faithful=True, judge_faithful=True,
               human_complete=False, judge_complete=True),
    ]

    assert agree(scored, "faithful").raw == 1.0
    assert agree(scored, "complete").raw == 0.0


def test_nothing_scored_says_so_rather_than_reporting_zero():
    result = agree([], "faithful")

    assert result.n == 0
    assert result.raw is None
    assert result.kappa is None
    assert result.kappa_note == "nothing scored"
