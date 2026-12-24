"""How much to trust a figure this set is too small to be sure about.

Per-type counts here run from 4 to 17. Five out-of-scope refusals out of five
is not a 100% refusal rate: it is consistent with anything from roughly 57%
upwards, and reporting it bare invites a reader to believe the system refuses
everything it should. The normal approximation is no help, because at 0 and 1
it gives a margin of zero — a false precision worse than no margin at all.

Comparisons follow the rule fixed in the backlog: a difference smaller than
twice the margin is reported as no conclusion. Not as a tie, and not as a
smaller effect, but as a question this set cannot answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 1.96 standard errors: the conventional 95%. Named rather than inlined so a
# report can say which interval it is quoting.
Z = 1.96
CONFIDENCE = "95%"

NO_CONCLUSION = "no conclusion"


@dataclass
class Rate:
    """A proportion with the interval the count can actually support."""

    k: int = 0
    n: int = 0
    rate: float | None = None
    low: float | None = None
    high: float | None = None

    @property
    def margin(self) -> float | None:
        """Half the interval's width.

        Wilson's interval is not symmetric about the observed rate, so this is
        the wider half: a margin that understated one side would make a
        comparison claim more than the count allows.
        """
        if self.rate is None or self.low is None or self.high is None:
            return None
        return round(max(self.rate - self.low, self.high - self.rate), 4)

    def __str__(self) -> str:
        if self.rate is None:
            return "n=0"
        return (f"{self.rate:.0%} [{self.low:.0%}–{self.high:.0%}] "
                f"({self.k}/{self.n})")


@dataclass
class Mean:
    """A mean with its standard error, or none when one run cannot have one."""

    n: int = 0
    mean: float | None = None
    sd: float | None = None
    margin: float | None = None
    low: float | None = None
    high: float | None = None
    identical: bool = False     # every observation the same value
    floored: bool = False       # the lower bound was cut at a floor

    def __str__(self) -> str:
        if self.mean is None:
            return "n=0"
        if self.margin is None:
            return f"{self.mean:.3g} (n=1, no margin)"
        if self.identical:
            # A margin of zero from identical observations is not certainty:
            # seven runs all at 1.0 bound the spread, not the truth. Saying
            # "all 7 at 1" invites the reader to judge that for themselves,
            # where "±0" asserts it for them.
            return f"{self.mean:.3g} (all {self.n} the same)"
        return (f"{self.mean:.3g} ±{self.margin:.3g} "
                f"[{self.low:.3g}–{self.high:.3g}]"
                + ("*" if self.floored else "") + f" (n={self.n})")


def wilson(k: int, n: int, z: float = Z) -> Rate:
    """The Wilson score interval for k successes in n.

    Chosen over the normal approximation because every awkward case in this
    project is one the approximation handles badly: a handful of queries per
    type, and proportions sitting exactly at 0 or 1. Five of five becomes
    [57%, 100%] rather than the [100%, 100%] the approximation would report.
    """
    if n <= 0:
        return Rate(k=k, n=n)
    if k < 0 or k > n:
        raise ValueError(f"{k} successes out of {n} is not a proportion")

    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = (z / denominator) * math.sqrt(p * (1 - p) / n
                                         + z * z / (4 * n * n))
    return Rate(k=k, n=n, rate=round(p, 4),
                low=round(max(0.0, centre - half), 4),
                high=round(min(1.0, centre + half), 4))


def mean_with_margin(values, z: float = Z, floor: float | None = None,
                     ceiling: float | None = None) -> Mean:
    """A mean and its margin, which one observation cannot have.

    A single run has no spread to estimate, and quoting it with a margin of
    zero would dress one measurement as a settled figure. It is reported as a
    mean of one instead, which is what it is.

    ``floor`` and ``ceiling`` bound quantities that cannot pass them. A latency
    interval reached minus 18 seconds on this project's own figures — the
    normal interval knows nothing about time being positive, and a bound no
    measurement could take undermines every honest figure beside it. Bounding
    is marked, because a cut interval is no longer symmetric and a reader is
    owed that.
    """
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return Mean()
    mean = sum(numbers) / len(numbers)
    if len(numbers) < 2:
        return Mean(n=1, mean=round(mean, 4))

    variance = sum((v - mean) ** 2 for v in numbers) / (len(numbers) - 1)
    sd = math.sqrt(variance)
    margin = z * sd / math.sqrt(len(numbers))
    low, high = mean - margin, mean + margin

    floored = False
    if floor is not None and low < floor:
        low, floored = floor, True
    if ceiling is not None and high > ceiling:
        high, floored = ceiling, True

    return Mean(n=len(numbers), mean=round(mean, 4), sd=round(sd, 4),
                margin=round(margin, 4), low=round(low, 4),
                high=round(high, 4), identical=(sd == 0.0), floored=floored)


def compare(a, b, a_name: str = "first", b_name: str = "second") -> str:
    """Whether a difference is one this set can support.

    The threshold is twice the larger of the two margins, which is the rule as
    it was written down, and stricter than requiring the intervals merely not
    to overlap. Erring towards "no conclusion" is the right direction: a claim
    this evaluation cannot support is worse than a finding it declines to make.
    """
    for side in (a, b):
        if getattr(side, "margin", None) is None:
            return (f"{NO_CONCLUSION}: {a_name} or {b_name} has too few runs "
                    f"for a margin")

    first = a.rate if isinstance(a, Rate) else a.mean
    second = b.rate if isinstance(b, Rate) else b.mean
    difference = abs(first - second)
    threshold = 2 * max(a.margin, b.margin)

    if difference < threshold:
        return (f"{NO_CONCLUSION}: they differ by {difference:.3g}, under the "
                f"{threshold:.3g} this many runs can resolve")
    higher = a_name if first > second else b_name
    return f"{higher} is higher by {difference:.3g}"
