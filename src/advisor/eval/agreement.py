"""How far the judge agrees with a person, and what follows from that.

T-73 produced one good verdict on one query. A judge can be right about the
case it was built for and wrong about the twenty nobody checked, so nothing it
says may be reported until this has run.

Raw agreement is reported and is not the headline. If most answers are faithful
a judge that says "faithful" every time agrees with a person on most of them
while being useless, and that number would look like success. Agreement
corrected for chance says something about whether the judge is reading
anything.

The two ways of disagreeing are counted apart because they are not equally
bad. A judge that waves through an invented exemption has failed at the one
thing this system exists to prevent. A judge that objects to a claim the
evidence supports costs a false alarm and a minute of reading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Set before any scoring, so that keeping the judge cannot be a decision taken
# after seeing the number.
KAPPA_UNUSABLE = 0.4
KAPPA_GUARDED = 0.6

NOT_REPORTED = "not reported"
WITH_ITS_RATE = "reported only alongside this rate"
REPORTED = "reported normally"
UNDECIDED = "undecided"


@dataclass
class Scored:
    """One answer, as a person read it and as the judge read it.

    ``None`` means not scored rather than false: a sample the person skipped
    must not count as a disagreement.
    """

    id: str
    human_faithful: bool | None = None
    human_complete: bool | None = None
    judge_faithful: bool | None = None
    judge_complete: bool | None = None
    note: str = ""

    def pair(self, field_name: str) -> tuple[bool, bool] | None:
        human = getattr(self, f"human_{field_name}")
        judge = getattr(self, f"judge_{field_name}")
        if human is None or judge is None:
            return None
        return human, judge


@dataclass
class Agreement:
    """Agreement on one dimension, with the disagreements kept apart."""

    field_name: str = ""
    n: int = 0
    agreed: int = 0
    raw: float | None = None
    kappa: float | None = None
    kappa_note: str = ""
    # The judge accepted what the person would not: the dangerous direction.
    judge_too_lenient: list[str] = field(default_factory=list)
    # The judge objected where the person would not: a false alarm.
    judge_too_strict: list[str] = field(default_factory=list)

    @property
    def usable(self) -> str:
        """What may be reported, by the rule fixed before any scoring."""
        if self.kappa is None:
            return UNDECIDED
        if self.kappa < KAPPA_UNUSABLE:
            return NOT_REPORTED
        if self.kappa < KAPPA_GUARDED:
            return WITH_ITS_RATE
        return REPORTED


def agree(scored: list[Scored], field_name: str = "faithful") -> Agreement:
    """Compare a person's reading with the judge's on one dimension."""
    pairs = [p for p in (s.pair(field_name) for s in scored) if p is not None]
    result = Agreement(field_name=field_name, n=len(pairs))
    if not pairs:
        result.kappa_note = "nothing scored"
        return result

    result.agreed = sum(1 for human, judge in pairs if human == judge)
    result.raw = round(result.agreed / len(pairs), 3)

    for item in scored:
        pair = item.pair(field_name)
        if pair is None or pair[0] == pair[1]:
            continue
        human, _judge = pair
        # human False, judge True: the person would not accept what the judge
        # accepted. For faithfulness that is an invention waved through.
        (result.judge_too_lenient if human is False
         else result.judge_too_strict).append(item.id)

    result.kappa, result.kappa_note = _kappa(pairs)
    return result


def _kappa(pairs: list[tuple[bool, bool]]) -> tuple[float | None, str]:
    """Agreement beyond what two indifferent scorers would reach by chance.

    Undefined when both called everything the same way: observed and expected
    agreement are then both 1, and the correction is 0/0. Reporting 1.0 there
    would claim a perfect judge on the strength of a sample containing no
    disagreement to be right about, and 0.0 would claim the opposite. Neither
    is true, so it says so instead.
    """
    n = len(pairs)
    observed = sum(1 for human, judge in pairs if human == judge) / n

    human_true = sum(1 for human, _ in pairs if human) / n
    judge_true = sum(1 for _, judge in pairs if judge) / n
    expected = (human_true * judge_true
                + (1 - human_true) * (1 - judge_true))

    if abs(1 - expected) < 1e-9:
        return None, ("every answer was called the same way by both, so there "
                      "is no disagreement for chance to explain")
    return round((observed - expected) / (1 - expected), 3), ""


SCORES_ROOT = "eval/handscores"

# Scored as well as the random sample and never pooled with it: these answers
# were already known to be interesting, and a rate including them would
# describe a set nobody ran.
KNOWN_CASES = (
    "seq-group-catch-all",                     # permission read as obligation
    "one-policy-conflict",                     # answered with no tool call
    "par-directive-and-deferral-authority",    # never looked the aircraft up
    "na-gap-bulletin-required",                # declined without searching
    "seq-group-near-miss",                     # passed by hand, failed in a run
)


def draw_sample(query_ids, size: int = 20, seed: int = 74) -> list[str]:
    """The answers to hand-score, drawn from the run rather than from verdicts.

    Drawing from the judged set forced judging the whole run first — sixty-two
    model calls to compare twenty-five. Drawing from the run instead lets only
    the sample be judged, and the sample is fixed by a seed so the same answers
    can be drawn again after a re-judge.
    """
    import random                                          # noqa: PLC0415

    pool = sorted(q for q in query_ids if q not in KNOWN_CASES)
    random.Random(seed).shuffle(pool)
    return sorted(pool[:size])


def scores_file(directory) -> "Path":
    """Where a person's reading of a run is kept.

    Outside eval/results, which is not tracked: hand-scoring costs an hour of
    attention and must survive the run that prompted it, so that a re-judge is
    compared against the same reference rather than a fresh opinion.
    """
    from pathlib import Path                               # noqa: PLC0415

    return Path(SCORES_ROOT) / f"{Path(directory).name}.jsonl"


def read_jsonl(path, keep=None) -> dict[str, dict]:
    """Rows of a jsonl file by id, later rows winning."""
    from pathlib import Path                               # noqa: PLC0415
    import json                                            # noqa: PLC0415

    path = Path(path)
    found: dict[str, dict] = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("id") and (keep is None or keep(row)):
            found[row["id"]] = row
    return found


def pair_scores(scores: dict[str, dict], judgements: dict[str, dict],
                kind: str = "") -> list[Scored]:
    """A person's reading beside the judge's, for answers that have both.

    An answer scored by hand but never judged, or judged but never scored, is
    left out rather than counted as agreement: the pairing is the measurement,
    and a mismatched pair would move the headline figure silently.
    """
    paired = []
    for query_id, row in sorted(scores.items()):
        if kind and row.get("sample") != kind:
            continue
        verdict = judgements.get(query_id)
        if not verdict:
            continue
        paired.append(Scored(
            id=query_id,
            human_faithful=row.get("human_faithful"),
            human_complete=row.get("human_complete"),
            judge_faithful=verdict.get("faithful"),
            judge_complete=verdict.get("complete"),
            note=row.get("note", "")))
    return paired


@dataclass
class Decision:
    """What may be reported, and what may not, kept apart.

    The rule fixed before scoring had two independent parts, and collapsing
    them into one verdict was stricter than the rule itself: a judge whose
    mistakes all run the safe way can still be worth reporting, and a judge
    with excellent agreement can still be barred from one particular use. The
    tier answers "may this be printed"; the bar answers "may this be leaned
    on".
    """

    tier: str = UNDECIDED
    supports_safety_claim: bool = True
    reason: str = ""
    safety_reason: str = ""

    def __str__(self) -> str:
        lines = [f"Reporting: {self.tier} — {self.reason}"]
        if not self.supports_safety_claim:
            lines.append(f"Not a safety claim: {self.safety_reason}")
        return "\n".join(lines)


def decide(random_sample: list[Scored]) -> Decision:
    """Apply the rule fixed before any scoring, and record it either way.

    Two findings, not one. The reporting tier comes from chance-corrected
    agreement. The safety bar is separate and absolute: if the judge accepted
    even one claim a person would not, it cannot be the thing that says this
    system does not invent, because that is the failure it would have waved
    through. A judge may therefore be reportable and still barred, which is the
    most likely outcome and is not a contradiction.
    """
    faithfulness = agree(random_sample, "faithful")
    decision = Decision()

    if faithfulness.kappa is None:
        decision.tier = UNDECIDED
        decision.reason = f"no tier is possible: {faithfulness.kappa_note}"
    else:
        decision.tier = faithfulness.usable
        decision.reason = (
            f"chance-corrected agreement on faithfulness is "
            f"{faithfulness.kappa} over {faithfulness.n} answers "
            f"(raw {faithfulness.raw})")

    if faithfulness.judge_too_lenient:
        decision.supports_safety_claim = False
        decision.safety_reason = (
            f"the judge accepted a claim a person would not on "
            f"{len(faithfulness.judge_too_lenient)} of {faithfulness.n} "
            f"answers ({', '.join(faithfulness.judge_too_lenient)}). An "
            f"invention waved through is the failure this system exists to "
            f"prevent, so the judge cannot be the evidence that it does not "
            f"happen — however well it agrees elsewhere.")
    return decision
