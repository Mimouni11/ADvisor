"""The per-type report: every figure with the margin it can support.

An overall pass rate cannot distinguish "retrieval works and reasoning fails"
from "nothing works", and that distinction is the finding this evaluation
exists to make. Source recall is 1.0 while a clause inversion sits inside a
fully-cited answer; one number over the whole set would hide both halves of
that.

The judge's columns stay out until T-74 reports an agreement rate, and their
absence is stated rather than left as a gap. Printing them early would defeat
the gate, and quietly omitting them would hide that there is a gate at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from advisor.eval.intervals import Mean, Rate, mean_with_margin, wilson
from advisor.eval.score import NO_RESULT

JUDGE_WITHHELD = ("withheld: no agreement rate yet (T-74), so a judge figure "
                  "would be a number nobody has checked")


@dataclass
class TypeReport:
    """One query type, read with its margins."""

    type: str = ""
    n: int = 0
    no_result: int = 0
    passed: Rate = field(default_factory=Rate)
    recall: Mean = field(default_factory=Mean)
    precision: Mean = field(default_factory=Mean)
    seconds: Mean = field(default_factory=Mean)
    # Judge figures, present only once the judge has been validated.
    faithful: Rate | None = None
    complete: Rate | None = None

    @property
    def counted(self) -> int:
        """Runs that could be scored at all: a provider outage is not a run."""
        return self.n - self.no_result


def by_type(queries, verdicts: dict[str, dict] | None = None,
            judge_validated: bool = False) -> list[TypeReport]:
    """A report per query type, from a run already on disk.

    Provider losses are counted and then set aside. A run the provider ate is
    not evidence about the system, and letting it into a pass rate would make
    an afternoon's outage look like a regression.
    """
    groups: dict[str, list[Any]] = {}
    for query in queries:
        groups.setdefault(query.type or "unknown", []).append(query)

    reports = []
    for query_type, rows in sorted(groups.items()):
        lost = [q for q in rows if q.outcome == NO_RESULT]
        kept = [q for q in rows if q.outcome != NO_RESULT]

        report = TypeReport(type=query_type, n=len(rows), no_result=len(lost))
        report.passed = wilson(sum(1 for q in kept if q.outcome == "pass"),
                               len(kept))
        # Recall and precision are proportions: outside 0 and 1 is not a
        # value either can take. Latency is time, and an interval reaching
        # minus 18 seconds discredits every figure printed beside it.
        report.recall = mean_with_margin(
            [q.relevance.recall for q in kept
             if q.relevance.recall is not None], floor=0.0, ceiling=1.0)
        report.precision = mean_with_margin(
            [q.relevance.precision for q in kept
             if q.relevance.precision is not None], floor=0.0, ceiling=1.0)
        report.seconds = mean_with_margin(
            [q.seconds for q in kept if not q.cold and q.seconds], floor=0.0)

        if judge_validated and verdicts:
            judged = [verdicts[q.id] for q in kept if q.id in verdicts
                      and verdicts[q.id].get("faithful") is not None]
            if judged:
                report.faithful = wilson(
                    sum(1 for v in judged if v["faithful"]), len(judged))
                report.complete = wilson(
                    sum(1 for v in judged if v["complete"]), len(judged))
        reports.append(report)
    return reports


def lines(reports: list[TypeReport], judge_validated: bool = False) -> list[str]:
    """The report as text, every figure carrying its n and its margin."""
    out = [f"{'type':22} {'n':>3} {'passed':>22} {'recall':>14} "
           f"{'warm seconds':>22}"]
    out.append("-" * 88)
    for report in reports:
        out.append(f"{report.type:22} {report.counted:>3} "
                   f"{str(report.passed):>22} {str(report.recall):>14} "
                   f"{str(report.seconds):>22}"
                   + (f"   ({report.no_result} lost to the provider)"
                      if report.no_result else ""))

    out.append("")
    if judge_validated:
        out.append(f"{'type':22} {'faithful':>22} {'complete':>22}")
        out.append("-" * 68)
        for report in reports:
            out.append(f"{report.type:22} "
                       f"{str(report.faithful or 'not judged'):>22} "
                       f"{str(report.complete or 'not judged'):>22}")
    else:
        out.append(f"judge figures: {JUDGE_WITHHELD}")

    out.append("")
    out.append("Rates carry 95% Wilson intervals; means carry ±1.96 standard "
               "errors. A difference\nsmaller than twice the margin is no "
               "conclusion, not a tie. Runs lost to the\nprovider are counted "
               "apart and enter no figure. * marks an interval cut at a bound\n"
               "the quantity cannot pass, such as a latency below zero.")
    return out
