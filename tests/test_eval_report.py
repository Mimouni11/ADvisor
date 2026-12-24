"""The per-type report, and what it may not print."""

from advisor.eval.metrics import QueryMetrics, Relevance
from advisor.eval.report import JUDGE_WITHHELD, by_type, lines


def _query(query_id, query_type, outcome, recall=None, seconds=1.0):
    return QueryMetrics(id=query_id, type=query_type, outcome=outcome,
                        seconds=seconds,
                        relevance=Relevance(expected=["x"], found=["x"],
                                            retrieved=["x"])
                        if recall else Relevance())


def test_a_provider_outage_is_not_a_regression():
    """A run the provider ate is not evidence about the system, and letting it
    into a pass rate would make an afternoon's outage look like a failure."""
    reports = by_type([_query("a", "one-tool", "pass"),
                       _query("b", "one-tool", "pass"),
                       _query("c", "one-tool", "no-result")])

    assert reports[0].n == 3
    assert reports[0].no_result == 1
    assert reports[0].counted == 2
    assert reports[0].passed.k == 2 and reports[0].passed.n == 2


def test_judge_figures_are_withheld_and_said_to_be_withheld():
    """Printing them early defeats the gate; omitting them quietly hides that
    there is a gate."""
    reports = by_type([_query("a", "one-tool", "pass")],
                      verdicts={"a": {"faithful": True, "complete": True}},
                      judge_validated=False)

    assert reports[0].faithful is None
    assert JUDGE_WITHHELD in "\n".join(lines(reports, judge_validated=False))


def test_judge_figures_appear_once_the_judge_is_validated():
    reports = by_type([_query("a", "one-tool", "pass"),
                       _query("b", "one-tool", "fail")],
                      verdicts={"a": {"faithful": True, "complete": True},
                                "b": {"faithful": False, "complete": True}},
                      judge_validated=True)

    assert reports[0].faithful.k == 1
    assert reports[0].faithful.n == 2


def test_every_rate_carries_its_count():
    """A rate without an n invites a reader to believe a handful of queries
    settled something."""
    reports = by_type([_query(f"q{i}", "out-of-scope", "pass")
                       for i in range(5)])

    assert "(5/5)" in str(reports[0].passed)
    assert reports[0].passed.low < 0.6        # not 100%


def test_a_cold_run_enters_no_latency_figure():
    """One query pays the index load, and averaging it in reported the rail as
    eighteen times slower than it is."""
    warm = _query("warm", "one-tool", "pass", seconds=1.0)
    cold = QueryMetrics(id="cold", type="one-tool", outcome="pass",
                        seconds=12.0, cold=True)

    reports = by_type([warm, cold])

    assert reports[0].seconds.n == 1
