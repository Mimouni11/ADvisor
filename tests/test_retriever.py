"""The retrieval interface: filter validation, labelling, and the facade.

Two of these guard failures that look like success. A misspelt filter key
returns nothing, which reads as "no such document". An unlabelled superseded AD
reads as a live requirement. Both are wrong answers that no exception marks.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from advisor.retrieval.dense import CHUNKS_FILE, DEFAULT_INDEX_DIR
from advisor.retrieval.retriever import (
    FilterError,
    Result,
    Retriever,
    labelled,
    validate_filters,
    widen_universal,
)

slow = pytest.mark.slow


def result(chunk_id="2016-0069::applicability", **metadata) -> Result:
    meta = {"ad_number": chunk_id.split("::")[0], "section": "Applicability",
            "doc_type": "ad", "superseded": False, "superseded_by": ""}
    meta.update(metadata)
    return Result(chunk_id=chunk_id, text="text", score=1.0, metadata=meta)


# --------------------------------------------------------------------------
# Filters that cannot match must fail, not return nothing
# --------------------------------------------------------------------------

def test_an_unknown_filter_key_raises():
    """A misspelt key matches no chunk, and an empty result is
    indistinguishable from "no AD covers this" — which an engineer reads as
    "nothing applies". That is the most dangerous answer this system can give."""
    with pytest.raises(FilterError, match="type_familly"):
        validate_filters({"type_familly": "A320"})


def test_an_unknown_filter_value_raises():
    with pytest.raises(FilterError, match="A319"):
        validate_filters({"type_family": "A319"})
    with pytest.raises(FilterError, match="rotor"):
        validate_filters({"target": "rotor"})


def test_known_filters_pass_through():
    filters = {"type_family": "ATR 72", "target": "aircraft", "doc_type": "ad"}
    assert validate_filters(filters) == filters


def test_a_list_of_values_is_validated_elementwise():
    assert validate_filters({"type_family": ["ATR 72", "A320"]})
    with pytest.raises(FilterError):
        validate_filters({"type_family": ["ATR 72", "Concorde"]})


def test_open_ended_filters_accept_anything():
    """ad_number and section have no closed set to check against."""
    assert validate_filters({"ad_number": "2020-0227R1"})
    assert validate_filters({"section": "Applicability"})


def test_no_filters_is_fine():
    assert validate_filters(None) == {}
    assert validate_filters({}) == {}


# --------------------------------------------------------------------------
# Documents that apply to everything
# --------------------------------------------------------------------------

def test_a_type_filter_still_admits_universal_documents():
    """The policy manual carries type_family "all" because it governs every
    aircraft. Without widening, a type-filtered policy search returns nothing."""
    assert widen_universal({"type_family": "ATR 72"}) == \
        {"type_family": ["ATR 72", "all"]}


def test_widening_does_not_duplicate_all():
    assert widen_universal({"type_family": ["A320", "all"]}) == \
        {"type_family": ["A320", "all"]}


def test_widening_leaves_other_filters_alone():
    assert widen_universal({"doc_type": "ad"}) == {"doc_type": "ad"}


def test_target_is_widened_too():
    assert "all" in widen_universal({"target": "engine"})["target"]


# --------------------------------------------------------------------------
# Superseded results carry their warning in words
# --------------------------------------------------------------------------

def test_a_current_ad_has_no_label():
    assert result().label == ""


def test_a_superseded_ad_is_labelled_with_its_replacement():
    """Policy §7.3: a superseded AD may be consulted, but any reference to one
    is labelled as superseded. A metadata flag does not reach whatever quotes
    the passage; the words must."""
    labelled_result = result(superseded=True, superseded_by="2016-0257")
    assert "SUPERSEDED" in labelled_result.label
    assert "2016-0069" in labelled_result.label
    assert "2016-0257" in labelled_result.label
    assert "no current requirement" in labelled_result.label


def test_a_superseded_ad_with_no_known_replacement_is_still_labelled():
    """57 of 257 superseded ADs point outside this corpus. Not knowing the
    replacement is no reason to present the AD as live."""
    unknown = result(superseded=True, superseded_by="")
    assert "SUPERSEDED" in unknown.label
    assert "not in this corpus" in unknown.label


def test_labelled_collects_only_the_warnings_that_apply():
    results = [result(), result("2009-0141::x", superseded=True,
                                superseded_by="2010-0164")]
    warnings = labelled(results)
    assert len(warnings) == 1
    assert "2010-0164" in warnings[0]


def test_citation_formats_an_ad():
    assert result().citation == "AD 2016-0069, Applicability"


def test_citation_formats_a_policy_clause():
    """Built from a real chunk, not a hand-written metadata dict.

    The first version of this test constructed the metadata itself and passed
    while `clause` and `procedure` lived in `Chunk.extras`, which never reaches
    the index — so every real policy citation came out as a bare "MPM-AD".
    A fixture that does not match what the system produces tests nothing.
    """
    from advisor.ingestion import (chunk_policy, extract_policy_metadata,
                                   iter_policy_documents)

    doc = next(iter_policy_documents())
    chunk = next(c for c in chunk_policy(doc, metadata=extract_policy_metadata(doc))
                 if c.clause == "3.3")
    policy = Result(chunk_id=chunk.chunk_id, text=chunk.text, score=1.0,
                    metadata=chunk.metadata())
    assert policy.citation == "MPM-AD §3.3 (PRO-AD-010)"


def test_policy_metadata_reaches_the_index_not_just_extras():
    """clause and procedure must be flat fields. extras is dropped at index
    time, so anything an answer needs to cite has to be in metadata()."""
    from advisor.ingestion import (chunk_policy, extract_policy_metadata,
                                   iter_policy_documents)

    doc = next(iter_policy_documents())
    for chunk in chunk_policy(doc, metadata=extract_policy_metadata(doc)):
        meta = chunk.metadata()
        assert "clause" in meta and "procedure" in meta
        if chunk.clause.startswith("3."):
            assert meta["procedure"] == "PRO-AD-010"


# --------------------------------------------------------------------------
# The facade
# --------------------------------------------------------------------------

class FakeHybrid:
    def __init__(self, hits=()):
        self.hits = list(hits)
        self.calls = []

    def search(self, query, k=5, filters=None, include_superseded=False):
        self.calls.append({"query": query, "k": k, "filters": filters,
                           "include_superseded": include_superseded})
        return self.hits[:k]


def retriever_with(hits=(), **kwargs) -> Retriever:
    retriever = Retriever(rerank=False, **kwargs)
    retriever._hybrid = FakeHybrid(hits)
    return retriever


def test_named_arguments_become_filters():
    retriever = retriever_with()
    retriever.search("q", aircraft_type="ATR 72", target="aircraft")
    sent = retriever._hybrid.calls[0]["filters"]
    assert sent["type_family"] == ["ATR 72", "all"]
    assert sent["target"] == ["aircraft", "all"]


def test_an_invalid_filter_is_rejected_before_the_index_is_touched():
    retriever = retriever_with()
    with pytest.raises(FilterError):
        retriever.search("q", aircraft_type="Concorde")
    assert retriever._hybrid.calls == []


def test_search_policy_never_asks_for_directives():
    retriever = retriever_with()
    retriever.search_policy("buffer")
    assert retriever._hybrid.calls[0]["filters"]["doc_type"] == "policy"


def test_search_directives_never_asks_for_policy():
    retriever = retriever_with()
    retriever.search_directives("rudder")
    assert retriever._hybrid.calls[0]["filters"]["doc_type"] == "ad"


def test_superseded_is_excluded_unless_asked_for():
    retriever = retriever_with()
    retriever.search("q")
    assert retriever._hybrid.calls[0]["include_superseded"] is False
    retriever.search("q", include_superseded=True)
    assert retriever._hybrid.calls[1]["include_superseded"] is True


def test_importing_the_interface_does_not_load_a_model():
    """The agent's startup must not pay for a search it may never make."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0,'src');"
         "import advisor.retrieval.retriever as r;"
         "print('torch' in sys.modules)"],
        capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stdout + out.stderr


# --------------------------------------------------------------------------
# Against the real index
# --------------------------------------------------------------------------

def _index_exists() -> bool:
    return (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists()


@slow
def test_policy_search_returns_only_policy():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    results = Retriever().search_policy("what buffer applies to an emergency AD", k=5)
    assert results
    assert {r.doc_type for r in results} == {"policy"}
    assert results[0].citation.startswith("MPM-AD")


@slow
def test_directive_search_returns_only_directives():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    results = Retriever().search_directives("rudder pedal rod inspection", k=5)
    assert results
    assert {r.doc_type for r in results} == {"ad"}


@slow
def test_a_type_filter_excludes_the_other_family_but_keeps_policy():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    results = Retriever().search("maintenance planning", k=10,
                                 aircraft_type="ATR 72")
    assert results
    assert {r.metadata["type_family"] for r in results} <= {"ATR 72", "all"}


@slow
def test_superseded_results_arrive_labelled():
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    results = Retriever().search("rudder pedal rod inspection", k=10,
                                 include_superseded=True)
    for found in results:
        if found.superseded:
            assert "SUPERSEDED" in found.label
            break
    else:
        pytest.skip("no superseded chunk in this result set")
