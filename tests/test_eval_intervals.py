"""Margins for figures this set is too small to be sure about."""

import pytest

from advisor.eval.intervals import (NO_CONCLUSION, compare, mean_with_margin,
                                    wilson)


def test_everything_refused_is_not_a_certainty():
    """Five out-of-scope refusals out of five is not a 100% refusal rate. The
    normal approximation would give a margin of zero here, which is a false
    precision worse than no margin at all.
    """
    rate = wilson(5, 5)

    assert rate.rate == 1.0
    assert rate.high == 1.0
    assert 0.5 < rate.low < 0.6        # about 57%, not 100%


def test_nothing_succeeded_is_not_a_certainty_either():
    rate = wilson(0, 5)

    assert rate.rate == 0.0
    assert rate.low == 0.0
    assert 0.4 < rate.high < 0.5


def test_a_margin_is_the_wider_half():
    """Wilson's interval is not symmetric about the observed rate, and a margin
    understating one side would let a comparison claim more than the count
    allows."""
    rate = wilson(5, 5)

    assert rate.margin == pytest.approx(rate.rate - rate.low, abs=1e-4)
    assert rate.margin > rate.high - rate.rate


def test_no_count_is_not_a_rate_of_zero():
    rate = wilson(0, 0)

    assert rate.rate is None
    assert rate.margin is None
    assert str(rate) == "n=0"


def test_more_runs_narrow_the_interval():
    assert wilson(8, 10).margin > wilson(80, 100).margin


def test_an_impossible_proportion_is_refused():
    with pytest.raises(ValueError):
        wilson(6, 5)


def test_one_run_has_no_margin_rather_than_a_margin_of_zero():
    """A single run has no spread to estimate, and quoting it with a margin of
    zero would dress one measurement as a settled figure."""
    result = mean_with_margin([3.5])

    assert result.mean == 3.5
    assert result.margin is None
    assert "no margin" in str(result)


def test_no_runs_is_not_a_mean_of_zero():
    assert mean_with_margin([]).mean is None
    assert mean_with_margin([None, None]).mean is None


def test_a_difference_under_twice_the_margin_is_no_conclusion():
    """Not a tie, and not a smaller effect: a question this set cannot
    answer."""
    verdict = compare(wilson(12, 15), wilson(5, 5), "sequential", "out-of-scope")

    assert verdict.startswith(NO_CONCLUSION)
    assert "0.2" in verdict


def test_a_difference_the_counts_can_support_is_reported():
    verdict = compare(wilson(17, 17), wilson(2, 15), "exact", "parallel")

    assert NO_CONCLUSION not in verdict
    assert "exact is higher" in verdict


def test_a_comparison_needs_a_margin_on_both_sides():
    """One run against many is not a comparison, and saying so beats inventing
    a threshold for it."""
    verdict = compare(mean_with_margin([3.5]),
                      mean_with_margin([3.5, 4.1, 2.9]), "once", "often")

    assert verdict.startswith(NO_CONCLUSION)
    assert "too few runs" in verdict


def test_identical_rates_are_never_a_difference():
    assert compare(wilson(5, 10), wilson(5, 10)).startswith(NO_CONCLUSION)


def test_a_latency_interval_never_reaches_below_zero():
    """An interval reaching minus 18 seconds appeared in this project's own
    report. The normal interval knows nothing about time being positive, and a
    bound no measurement could take discredits every figure beside it."""
    result = mean_with_margin([0.1, 0.2, 60.0], floor=0.0)

    assert result.low == 0.0
    assert result.floored
    assert "*" in str(result)


def test_a_proportion_is_bounded_at_both_ends():
    result = mean_with_margin([0.9, 0.95, 1.0, 1.0], floor=0.0, ceiling=1.0)

    assert result.high == 1.0
    assert result.floored


def test_identical_observations_are_not_certainty():
    """Seven runs all at 1.0 bound the spread, not the truth. "±0" asserts
    certainty for the reader; "all 7 the same" lets them judge it."""
    result = mean_with_margin([1.0] * 7)

    assert result.margin == 0.0
    assert result.identical
    assert "all 7 the same" in str(result)
    assert "±0" not in str(result)
