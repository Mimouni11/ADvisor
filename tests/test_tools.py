"""The agent's tools: their answers, their failures, and their descriptions.

An agent cannot catch an exception, so the failures matter as much as the
answers here. The sharpest distinction under test is between a tool that found
nothing and a tool that was asked wrongly — only the first means "no
requirement exists", and confusing them is this system's worst failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from advisor.retrieval.dense import CHUNKS_FILE, DEFAULT_INDEX_DIR
from advisor.tools import (
    SEARCH_DIRECTIVES_DESCRIPTION,
    SEARCH_POLICY_DESCRIPTION,
    ToolResult,
    get_aircraft,
    list_tail_numbers,
    search_directives,
    search_policy,
)
from advisor.tools.fleet import normalise_tail

slow = pytest.mark.slow


# --------------------------------------------------------------------------
# get_aircraft
# --------------------------------------------------------------------------

def test_a_known_tail_comes_back_with_its_counters():
    found = get_aircraft("TS-IMH")
    assert found.ok
    assert found.data["tail_number"] == "TS-IMH"
    assert found.data["counters"]["cycles"] == 24960
    assert found.data["as_of"] == "2026-12-01"


def test_counters_arrive_with_the_date_they_were_read():
    """Remaining hours cannot be checked without knowing when the counter was
    read, so the as-of date travels with it."""
    assert get_aircraft("TS-IMA").data["as_of"]


def test_a_tail_number_from_a_model_is_tidied_before_matching():
    """It arrives from model output. Failing on stray case or whitespace would
    be a parsing accident reported as a fleet fact."""
    assert get_aircraft("  ts-imh ").data["tail_number"] == "TS-IMH"
    assert normalise_tail(" ts-ima\n") == "TS-IMA"


def test_an_unknown_tail_is_returned_not_raised():
    missing = get_aircraft("TS-IMZ")
    assert missing.ok is False
    assert missing.error == "unknown_tail_number"
    assert "TS-IMA" in missing.message      # tells the agent what does exist


def test_an_empty_tail_is_its_own_error():
    blank = get_aircraft("   ")
    assert blank.error == "missing_tail_number"


def test_a_missing_registry_is_returned_not_raised(tmp_path):
    gone = get_aircraft("TS-IMA", path=tmp_path / "nope.json")
    assert gone.error == "registry_missing"


def test_an_unreadable_registry_is_returned_not_raised(tmp_path):
    broken = tmp_path / "fleet.json"
    broken.write_text("{not json", encoding="utf-8")
    assert get_aircraft("TS-IMA", path=broken, use_cache=False).error == \
        "registry_unreadable"


def test_the_registry_lists_ten_aircraft():
    assert len(list_tail_numbers()) == 10


def test_compliance_records_and_embodied_sbs_come_through():
    """The applicability question needs mods and SBs, not just counters."""
    data = get_aircraft("TS-IMH").data
    assert any(r["ad_reference"] == "2011-0229" for r in data["compliance_records"])
    assert isinstance(data["sbs_embodied"], list)
    assert isinstance(data["mods_embodied"], list)


# --------------------------------------------------------------------------
# Everything crosses into a model
# --------------------------------------------------------------------------

def test_a_result_survives_json():
    assert json.dumps(get_aircraft("TS-IMA").as_dict())
    assert json.dumps(get_aircraft("TS-IMZ").as_dict())


def test_a_failure_carries_a_code_and_a_sentence():
    """The code is what the agent branches on; the sentence is what a person
    reads. A traceback is neither."""
    failed = get_aircraft("TS-IMZ").as_dict()
    assert failed["ok"] is False
    assert failed["error"]
    assert failed["message"]


def test_finding_nothing_is_not_a_failure():
    """A search with no hits answered the question. A search with a bad filter
    did not. Only the first means no requirement exists."""
    nothing = ToolResult.empty("search_directives", "no match")
    assert nothing.ok is True
    assert nothing.found_nothing is True

    wrong = ToolResult.failed("search_directives", "invalid_filter", "bad")
    assert wrong.ok is False
    assert wrong.found_nothing is False


# --------------------------------------------------------------------------
# The search tools, without touching an index
# --------------------------------------------------------------------------

class FakeResult:
    def __init__(self, chunk_id, superseded=False, label=""):
        self.chunk_id = chunk_id
        self.text = f"text of {chunk_id}"
        self.citation = f"AD {chunk_id.split('::')[0]}, Applicability"
        self.ad_number = chunk_id.split("::")[0]
        self.section = "Applicability"
        self.superseded = superseded
        self.superseded_by = "2012-0064" if superseded else ""
        self.label = label
        self.metadata = {"type_family": "ATR 72", "effective_date": "2020-11-02",
                         "source_pdf": "x.pdf"}


class FakeRetriever:
    def __init__(self, results=()):
        self.results = list(results)
        self.calls = []

    def search_directives(self, query, k=5, **kwargs):
        self.calls.append(("directives", query, k, kwargs))
        return self.results[:k]

    def search_policy(self, query, k=5, **kwargs):
        self.calls.append(("policy", query, k, kwargs))
        return self.results[:k]


def test_an_empty_query_is_refused_before_the_index_loads():
    retriever = FakeRetriever()
    assert search_directives("   ", retriever=retriever).error == "empty_query"
    assert retriever.calls == []


def test_a_nonsense_result_count_is_refused():
    assert search_directives("rudder", k=0, retriever=FakeRetriever()).error == \
        "invalid_result_count"
    assert search_directives("rudder", k="five", retriever=FakeRetriever()).error == \
        "invalid_result_count"


def test_the_result_count_is_capped():
    retriever = FakeRetriever([FakeResult(f"{i}::x") for i in range(50)])
    search_directives("rudder", k=999, retriever=retriever)
    assert retriever.calls[0][2] == 20


def test_filters_reach_the_retriever():
    retriever = FakeRetriever([FakeResult("2020-0227R1::applicability")])
    search_directives("rudder", aircraft_type="ATR 72", target="aircraft",
                      retriever=retriever)
    _, _, _, kwargs = retriever.calls[0]
    assert kwargs["aircraft_type"] == "ATR 72"
    assert kwargs["target"] == "aircraft"
    assert kwargs["include_superseded"] is False


def test_an_invalid_filter_is_a_failure_not_an_empty_answer():
    """Returning nothing here would read as "no AD covers this", which an
    engineer takes to mean nothing applies."""
    result = search_directives("rudder", aircraft_type="A319")
    assert result.ok is False
    assert result.error == "invalid_filter"


def test_an_empty_answer_says_what_it_does_and_does_not_mean():
    result = search_directives("zzz", retriever=FakeRetriever([]))
    assert result.ok is True
    assert result.found_nothing
    assert "not that no requirement exists" in result.message


def test_a_superseded_label_travels_with_the_answer():
    """The boolean is invisible to a model composing a reply. The sentence
    is not."""
    label = "SUPERSEDED — 2010-0063-E was replaced by 2012-0064."
    retriever = FakeRetriever([FakeResult("2010-0063-E::x", True, label)])
    result = search_directives("rudder", include_superseded=True,
                               retriever=retriever)
    assert result.data[0]["superseded"] is True
    assert result.data[0]["label"] == label
    assert label in result.notes


def test_search_results_carry_a_citation_and_their_source():
    retriever = FakeRetriever([FakeResult("2020-0227R1::applicability")])
    row = search_directives("rudder", retriever=retriever).data[0]
    assert row["citation"].startswith("AD 2020-0227R1")
    assert row["source_pdf"] and row["chunk_id"]


def test_search_policy_calls_the_policy_side():
    retriever = FakeRetriever([FakeResult("MPM-AD::3.3")])
    search_policy("buffer", retriever=retriever)
    assert retriever.calls[0][0] == "policy"


def test_search_results_survive_json():
    retriever = FakeRetriever([FakeResult("2020-0227R1::x", True, "SUPERSEDED — x")])
    assert json.dumps(search_directives("rudder", retriever=retriever).as_dict())


# --------------------------------------------------------------------------
# The descriptions are how the agent chooses
# --------------------------------------------------------------------------

def _flat(text: str) -> str:
    """Descriptions are wrapped prose. A test must not depend on where the
    lines happen to break."""
    return " ".join(text.split())


@pytest.mark.parametrize("description", [SEARCH_DIRECTIVES_DESCRIPTION,
                                         SEARCH_POLICY_DESCRIPTION])
def test_every_description_says_when_not_to_use_the_tool(description):
    """The two search tools answer superficially similar questions, and the
    agent chooses from the descriptions alone. What it needs is the exclusion."""
    assert "Do NOT use for" in _flat(description)
    assert len(description.split()) > 40


def test_each_description_points_at_the_other_tool():
    assert "search_policy" in SEARCH_DIRECTIVES_DESCRIPTION
    assert "search_directives" in SEARCH_POLICY_DESCRIPTION


def test_the_directive_description_states_the_superseded_default():
    flat = _flat(SEARCH_DIRECTIVES_DESCRIPTION)
    assert "include_superseded" in flat
    assert "no current requirement" in flat


def test_the_policy_description_says_the_ad_prevails():
    """§6.1. A model must not quote the manual as if it set a compliance time."""
    assert "AD prevails" in _flat(SEARCH_POLICY_DESCRIPTION)


# --------------------------------------------------------------------------
# Against the real index
# --------------------------------------------------------------------------

def _index_exists() -> bool:
    return (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists()


@slow
def test_search_directives_against_the_real_index():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    result = search_directives("rudder pedal rod inspection",
                               aircraft_type="ATR 72", k=5)
    assert result.ok and result.data
    assert all(row["ad_number"] for row in result.data)
    assert not any(row["superseded"] for row in result.data)


@slow
def test_search_policy_against_the_real_index():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    result = search_policy("what buffer applies to an emergency AD", k=3)
    assert result.ok and result.data
    assert result.data[0]["citation"].startswith("MPM-AD")
    assert "15%" in result.data[0]["text"]


@slow
def test_superseded_directives_arrive_labelled_from_the_real_index():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    result = search_directives("rudder pedal rod inspection",
                               include_superseded=True, k=10)
    labelled = [row for row in result.data if row["superseded"]]
    if not labelled:
        pytest.skip("no superseded chunk in this result set")
    assert all(row["label"] for row in labelled)
    assert result.notes


# --------------------------------------------------------------------------
# Asking for one directive by number
# --------------------------------------------------------------------------

def test_ad_number_becomes_a_filter():
    retriever = FakeRetriever([FakeResult("2011-0229::applicability")])
    search_directives("required actions", ad_number="2011-0229",
                      retriever=retriever)
    _, _, _, kwargs = retriever.calls[0]
    assert kwargs["filters"] == {"ad_number": "2011-0229"}


def test_no_ad_number_sends_no_filter():
    retriever = FakeRetriever([FakeResult("x::y")])
    search_directives("rudder", retriever=retriever)
    assert retriever.calls[0][3]["filters"] is None


@slow
def test_naming_an_ad_returns_its_sections_not_just_its_header():
    """The AD number survives only in that AD's header — the page-header
    repeats are stripped from the body — so a query of the number alone
    retrieves the header and nothing else. Two agent runs hit the step cap
    re-searching for applicability text that no query could reach.

    Selecting by ad_number is what makes "what does AD X require?" answerable.
    """
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    result = search_directives("required actions", ad_number="2011-0229",
                               k=10, include_superseded=True)
    sections = {row["section"] for row in result.data}
    assert "Applicability" in sections
    assert any(s.startswith("Required Action") for s in sections)
    assert {row["ad_number"] for row in result.data} == {"2011-0229"}


@slow
def test_a_selective_filter_is_not_lost_to_over_fetching():
    """A flat index cannot filter during the scan, so a filtered search used
    to over-fetch k*10 and filter afterwards. An ad_number matches six chunks
    in 5,574 and that found only two of them."""
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    result = search_directives("anything at all", ad_number="2011-0229",
                               k=10, include_superseded=True)
    assert len(result.data) == 6


def test_naming_an_ad_without_a_query_is_a_real_request():
    """A model called search_directives(ad_number='2011-0229') with no query
    and was rejected by the schema. "What does AD X require?" wants the
    directive, not a search within it — requiring a query there makes the
    caller invent one, and a poor invented query ranks six passages it wanted
    all of."""
    retriever = FakeRetriever([FakeResult("2011-0229::applicability")])
    result = search_directives(ad_number="2011-0229", retriever=retriever)

    assert result.ok
    assert retriever.calls[0][1].strip(), "an empty query reached the retriever"


def test_an_empty_query_with_no_ad_number_is_still_refused():
    """The default is only sensible because the AD narrows it. Without one it
    is a search for nothing."""
    assert search_directives("", retriever=FakeRetriever()).error == "empty_query"


# --- T-54: a directive named without its revision marker must still be found --
#
# `ad_number` matched by exact string, so asking for 2017-0098 or 2017-0098R1
# found nothing although the corpus holds 2017-0098R2. The agent reported that
# absence as fact — the tool lied to it, and a false negative is worse here than
# a near miss because it cannot be told apart from the directive not existing.


def test_a_revision_marker_is_not_part_of_the_name():
    from advisor.retrieval import base_ad_number
    assert base_ad_number("2017-0098R2") == "2017-0098"
    assert base_ad_number("2017-0098") == "2017-0098"
    assert base_ad_number("2020-0227R1") == "2020-0227"


def test_an_emergency_suffix_is_not_a_revision():
    """2010-0063-E is the directive's name, not a revision of 2010-0063."""
    from advisor.retrieval import base_ad_number
    assert base_ad_number("2010-0063-E") == "2010-0063-E"


def test_the_filter_matches_another_revision_of_the_same_directive():
    from advisor.retrieval import matches_filters
    record = {"ad_number": "2017-0098R2"}
    for asked in ("2017-0098", "2017-0098R1", "2017-0098R2"):
        assert matches_filters(record, {"ad_number": asked}), asked


def test_the_filter_still_refuses_a_different_directive():
    from advisor.retrieval import matches_filters
    record = {"ad_number": "2017-0098R2"}
    assert not matches_filters(record, {"ad_number": "2017-0099"})


def test_other_filter_keys_stay_exact():
    """Only ad_number is revision-tolerant."""
    from advisor.retrieval import matches_filters
    record = {"ad_number": "2017-0098R2", "type_family": "A320"}
    assert not matches_filters(record, {"type_family": "A32"})


def test_a_substitution_is_reported_and_silence_is_not():
    from advisor.retrieval import revision_substituted
    assert revision_substituted("2017-0098R1", ["2017-0098R2"]) == "2017-0098R2"
    assert revision_substituted("2017-0098", ["2017-0098R2"]) == "2017-0098R2"
    # Asked for exactly what came back: nothing to report.
    assert revision_substituted("2017-0098R2", ["2017-0098R2"]) == ""
    # A different directive is not a substitution.
    assert revision_substituted("2017-0098R1", ["2015-0084"]) == ""


@pytest.mark.slow
def test_the_header_comes_back_when_another_revision_does():
    """The header is the only chunk carrying each revision's effective date.

    Asked for R1, the agent received five passages from R2 without the header
    and answered with R2's own effective date — true, and not the question.
    """
    from advisor.tools.search import search_directives

    rows = search_directives(ad_number="2017-0098R1").data or []
    sections = [r.get("section") for r in rows]
    assert "Header" in sections, sections
    assert "14 April 2025" in rows[0]["text"], "R1's own date is missing"


@pytest.mark.slow
def test_the_header_is_not_forced_when_the_revision_matches():
    """Only the case that needs it pays for it: widening the default query
    would cost applicability its place for the commoner question."""
    from advisor.tools.search import search_directives

    rows = search_directives(ad_number="2017-0098R2").data or []
    sections = [r.get("section") for r in rows]
    assert "Header" not in sections, sections
    assert "Applicability" in sections, sections


def test_the_fleet_registry_names_itself_as_a_source():
    """Found by the first full eval run.

    get_aircraft returned no citation at all, so a correct answer about an
    aircraft's hours or serial was recorded with no source and the output rail
    called it uncited. The registry is a source like any other.
    """
    from advisor.agent.loop import _citations_of

    citations = _citations_of({"data": {"tail_number": "TS-IMH",
                                        "as_of": "2026-12-01"}})

    assert citations == ["TS-IMH (fleet registry, as of 2026-12-01)"]


def test_a_directive_payload_still_cites_the_directive():
    from advisor.agent.loop import _citations_of

    assert _citations_of({"data": {"ad_number": "2011-0229"}}) == \
        ["AD 2011-0229"]
