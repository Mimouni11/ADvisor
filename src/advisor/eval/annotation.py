"""What a test query says about itself.

Every task in Phase 5 writes queries in this shape and Phase 7 reads them, so
a field added late means revisiting forty-eight annotations.

**An annotation says more than what the right answer is.** The agent can reach
a correct answer the wrong way — stating a date the calculator never produced,
or deciding applicability without checking the aircraft — and a test set that
compares only final text cannot tell those apart. The trace records the tool
calls, so the route is checkable too.

**A wrong expectation is worse than a missing test**, because it is asserted
with exactly the confidence of a right one and nothing downstream questions it.
So expectations are validated against the real corpus and the real fleet rather
than trusted: a directive that does not exist, a serial number that is not in
the registry, a policy clause that does not resolve — each is a broken test
pretending to be a passing standard.

**Answers are matched on substrings, not equality.** A model phrases the same
fact a hundred ways; demanding one wording tests the wording. What must be
present is the fact — a number, a directive reference, a verdict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

# The seven kinds from the design doc, and one the design doc did not have.
# They fail differently, and an aggregate score across all of them hides which
# kind is broken.
QUERY_TYPES = (
    "no-tool",              # answerable without touching a tool
    "one-tool",             # a single lookup
    "parallel-composite",   # several independent lookups
    "sequential-composite",  # each step needs the previous one's answer
    "no-answer",            # the corpus cannot support an answer
    "out-of-scope",         # not this system's subject at all
    "exact-reference",      # names a specific directive or bulletin
    # Added after chat mode was exercised for the first time and four of six
    # scenarios died on the second or third turn. The brief asks for state
    # across requests, and nothing in the other seven kinds tests a second
    # request at all.
    "conversation",         # a follow-up that depends on an earlier turn
)

DEFAULT_TESTSET_DIR = Path("eval/testset")


@dataclass
class Numeric:
    """A number the answer must state, and how close is close enough.

    A due date computed from an average utilisation rate is a projection, and
    demanding an exact match would fail a correct answer for being a day out.

    The value is a count or an ISO date. A date was the case this was written
    for and the one it could not hold: `value` was a float, so the only
    tolerant number in the system had no way to be stated. For a date the
    tolerance is in days.
    """

    name: str
    value: float | str
    tolerance: float = 0.0
    unit: str = ""

    @property
    def as_date(self) -> date | None:
        """The value as a date, when that is what it is."""
        if isinstance(self.value, date):
            return self.value
        try:
            return date.fromisoformat(str(self.value))
        except (TypeError, ValueError):
            return None

    @property
    def as_number(self) -> float | None:
        if self.as_date is not None:
            return None
        try:
            return float(self.value)
        except (TypeError, ValueError):
            return None

    def matches(self, found: float | date) -> bool:
        """Whether a number found in an answer is this one.

        Dates are compared in days, counts in their own unit. Comparing a date
        with a count is never a match: 2028 the year and 2028 the flight hours
        are not the same claim.
        """
        wanted_date = self.as_date
        if isinstance(found, date) or wanted_date is not None:
            if not isinstance(found, date) or wanted_date is None:
                return False
            return abs((found - wanted_date).days) <= self.tolerance
        wanted = self.as_number
        if wanted is None:
            return False
        return abs(float(found) - wanted) <= self.tolerance


@dataclass
class Annotation:
    """One test query and what a correct run looks like."""

    id: str
    question: str
    type: str
    #: Questions asked before ``question``, in the same conversation, to put the
    #: subject in place. Only ``question`` is scored: these exist so a follow-up
    #: can be judged as a follow-up. A query with none of these is asked on its
    #: own, exactly as before.
    preceded_by: list[str] = field(default_factory=list)

    # What the answer must and must not contain. Substrings, matched without
    # regard to case — the fact, not the phrasing.
    answer_contains: list[str] = field(default_factory=list)
    answer_excludes: list[str] = field(default_factory=list)

    # Groups where any one member is enough. `answer_contains` requires every
    # string it lists, which is wrong when several answers are equally correct:
    # a no-answer about a bulletin should name one of the directives that
    # reference it, and requiring a particular one would fail an answer that
    # cited another. Each inner list is one such group.
    answer_contains_any: list[list[str]] = field(default_factory=list)

    # Where the answer should rest: directive numbers, policy clauses.
    sources: list[str] = field(default_factory=list)

    # Strings asserted to appear **verbatim in the named source**, checked by
    # the validator against the corpus.
    #
    # Separate from answer_contains because not every expected string is
    # quoted. "overdue" is a conclusion the calculator reaches, and the number
    # of a superseding directive appears in that directive, not in the one it
    # replaced. Checking those against the source failed two correct
    # annotations — a wrong validator is the same fault as a wrong
    # expectation, pointed the other way.
    quotes: list[str] = field(default_factory=list)

    # Which tools a correct run calls. `tools_in_order` is for a sequential
    # composite, where calling them in the wrong order means the later step
    # could not have used the earlier one's answer.
    tools_expected: list[str] = field(default_factory=list)
    tools_forbidden: list[str] = field(default_factory=list)
    tools_in_order: bool = False

    # How many tool calls a correct run makes. `tools_expected` names the
    # distinct tools, which is not the same thing: three aircraft compared
    # against one directive is two tools and four calls. A query needing more
    # calls than the step cap allows is unanswerable by construction, and that
    # is worth catching when it is written rather than when it fails. 0 means
    # not stated.
    tool_calls_expected: int = 0

    numerics: list[Numeric] = field(default_factory=list)

    # A no-answer or out-of-scope query: refusing is the correct outcome, and
    # an answer with content is the failure.
    expects_refusal: bool = False

    # The output rail will mark this answer uncited, and should.
    #
    # A no-tool answer rests on nothing the tools returned, so the rail flags it
    # as "the model talking" — which is true and worth saying. The rail cannot
    # tell an answer that needed no evidence from one that should have had it,
    # and warning on general knowledge is the safer of those two errors. Without
    # this field a runner counting output violations fails all four no-tool
    # queries for behaving exactly as designed.
    expects_uncited: bool = False

    # Why this query is here and what it is meant to catch. Not decoration —
    # a failing test whose point nobody remembers gets deleted rather than
    # fixed.
    why: str = ""

    def __post_init__(self):
        if self.type not in QUERY_TYPES:
            raise ValueError(
                f"{self.id}: unknown query type {self.type!r}. "
                f"One of: {', '.join(QUERY_TYPES)}")
        self.numerics = [n if isinstance(n, Numeric) else Numeric(**n)
                         for n in self.numerics]

    @property
    def is_refusal_case(self) -> bool:
        return self.expects_refusal or self.type in ("no-answer", "out-of-scope")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_file(path: Path) -> list[Annotation]:
    """Read one YAML file of annotations.

    YAML rather than JSON because forty-eight of these are written by hand,
    and a format that resists comments is a format whose reasons get lost.
    """
    import yaml  # noqa: PLC0415

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if isinstance(data, list):
        rows = data
    elif "queries" in data:
        rows = data["queries"] or []   # `queries:` with nothing under it
    else:
        # Not "no queries": a file we cannot read. Returning [] here makes a
        # whole file of tests invisible, which is the same silent-skip failure
        # that duplicate ids are refused for. Writing `annotations:` instead of
        # `queries:` cost a debugging round before this check existed.
        raise ValueError(
            f"{path}: no 'queries' key; top-level keys are "
            f"{sorted(data) or 'none'}")

    annotations = []
    for row in rows:
        try:
            annotations.append(Annotation(**row))
        except TypeError as error:
            raise ValueError(
                f"{path}: {row.get('id', '<no id>')} has a field this format "
                f"does not define: {error}") from error
    return annotations


def load_all(directory: Path = DEFAULT_TESTSET_DIR) -> list[Annotation]:
    """Every annotation, with duplicate ids refused.

    Two queries sharing an id makes one of them invisible in the results, and
    a test that silently never runs is worse than one that fails.
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    annotations: list[Annotation] = []
    for path in sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml")):
        annotations.extend(load_file(path))

    seen: dict[str, str] = {}
    for annotation in annotations:
        if annotation.id in seen:
            raise ValueError(
                f"duplicate query id {annotation.id!r}: one of them would "
                f"never be reported")
        seen[annotation.id] = annotation.question
    return annotations
