"""BM25 leg: tokenisation, alignment with the dense leg, and what it catches.

The last test here is the point of the task. Two retrieval legs are only worth
the complexity if one finds things the other misses, so a case where the dense
index fails and BM25 succeeds is kept as a test rather than asserted in prose.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from advisor.retrieval.dense import CHUNKS_FILE
from advisor.retrieval.lexical import (
    DEFAULT_LEXICAL_DIR,
    LexicalIndex,
    read_chunk_records,
    tokenize,
)

slow = pytest.mark.slow


def record(chunk_id: str, text: str, **metadata) -> dict:
    base = {
        "chunk_id": chunk_id,
        "text": text,
        "ad_number": chunk_id.split("::")[0],
        "section": "Required Action",
        "type_family": "A320",
        "doc_type": "ad",
        "superseded": False,
        "source_pdf": "x.pdf",
    }
    base.update(metadata)
    return base


@pytest.fixture
def records():
    return [
        record("2011-0229::required-action",
               "Required Action: accomplish Airbus Service Bulletin A320-57-1193 "
               "on the affected wing attachment."),
        record("2011-0230::required-action",
               "Required Action: accomplish Airbus Service Bulletin A320-57-1186 "
               "on the trailing edge."),
        record("2011-0231::required-action",
               "Required Action: accomplish Airbus Service Bulletin A320-57-1187 "
               "on the trailing edge."),
        record("2010-0164::appendix-a",
               "Appendix A: Rudder P/N D554 71000 010 00 TS-1069 TS-1090 TS-1227 "
               "TS-1350 TS-1366 TS-1371 TS-1383"),
        record("2020-0227R1::applicability",
               "Applicability: ATR 72-212A aeroplanes, MSN 1165 through 1627, "
               "except MSN 1589.", type_family="ATR 72"),
        record("MPM-AD::3.3",
               "MPM-AD 3.3 Planning buffer PRO-AD-010: 15% for an Emergency AD.",
               doc_type="policy", type_family="all", ad_number="MPM-AD"),
        record("2009-0141::applicability",
               "Applicability: A319 aeroplanes with Service Bulletin A320-57-1193.",
               superseded=True),
    ]


@pytest.fixture
def index(records):
    return LexicalIndex.build(records, source_chunks="test")


# --------------------------------------------------------------------------
# Tokenisation — the whole task
# --------------------------------------------------------------------------

def test_a_compound_reference_is_kept_whole():
    """Whitespace tokenising turns A320-57-1193 into a320/57/1193, and the
    corpus holds A320-57-1186 and A320-57-1187 as different bulletins one
    character apart. The whole form is what tells them apart."""
    tokens = tokenize("Airbus SB A320-57-1193")
    assert "a320-57-1193" in tokens


def test_a_compound_reference_is_also_split():
    """The parts are what let a query written differently still find it."""
    tokens = tokenize("A320-57-1193")
    assert {"a320", "57", "1193"} <= set(tokens)


def test_sentence_punctuation_is_not_glued_to_tokens():
    tokens = tokenize("inspect the rod. Then report.")
    assert "rod" in tokens and "rod." not in tokens
    assert "report" in tokens


def test_ad_numbers_and_procedure_codes_survive():
    assert "2020-0227r1" in tokenize("AD 2020-0227R1 applies")
    assert "pro-ad-010" in tokenize("see procedure PRO-AD-010")
    assert "ts-1069" in tokenize("rudder S/N TS-1069")


def test_part_numbers_split_by_spaces_still_tokenise():
    """"D554 71000 010 00" is one part number the PDF broke with spaces. It
    cannot be rejoined reliably, but each piece is rare enough that BM25's IDF
    does the work."""
    tokens = tokenize("P/N D554 71000 010 00")
    assert {"d554", "71000", "010"} <= set(tokens)


def test_tokenising_is_the_same_for_queries_and_documents(index):
    """A query and a document must tokenise identically or nothing matches."""
    assert tokenize("A320-57-1193") == tokenize("a320-57-1193")


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

def test_an_exact_reference_finds_its_chunk(index):
    hits = index.search("A320-57-1193", k=3)
    assert hits
    assert hits[0].chunk_id == "2011-0229::required-action"


def test_near_identical_references_are_not_confused(index):
    """A320-57-1186 and A320-57-1187 differ by one character and are different
    bulletins. This is the case the design doc calls out."""
    top = index.search("Service Bulletin A320-57-1186", k=1)[0]
    assert top.chunk_id == "2011-0230::required-action"

    other = index.search("Service Bulletin A320-57-1187", k=1)[0]
    assert other.chunk_id == "2011-0231::required-action"


def test_a_serial_number_in_an_appendix_is_findable(index):
    """An appendix of serial numbers has no semantics for an embedding model.
    It is retrievable lexically or not at all."""
    top = index.search("TS-1227", k=1)[0]
    assert top.chunk_id == "2010-0164::appendix-a"


def test_an_msn_is_findable(index):
    top = index.search("MSN 1589", k=1)[0]
    assert top.chunk_id == "2020-0227R1::applicability"


def test_nothing_in_common_returns_nothing(index):
    assert index.search("helicopter tail rotor gearbox lubrication") == []


# --------------------------------------------------------------------------
# Same filter semantics as the dense leg
# --------------------------------------------------------------------------

def test_superseded_is_excluded_by_default(index):
    ids = {h.chunk_id for h in index.search("A320-57-1193", k=5)}
    assert "2009-0141::applicability" not in ids

    ids = {h.chunk_id for h in index.search("A320-57-1193", k=5,
                                            include_superseded=True)}
    assert "2009-0141::applicability" in ids


def test_filters_apply(index):
    hits = index.search("aeroplanes MSN", k=5, filters={"type_family": "ATR 72"})
    assert hits
    assert {h.metadata["type_family"] for h in hits} == {"ATR 72"}


def test_doc_type_separates_policy(index):
    hits = index.search("planning buffer PRO-AD-010", k=5,
                        filters={"doc_type": "policy"})
    assert [h.chunk_id for h in hits] == ["MPM-AD::3.3"]


# --------------------------------------------------------------------------
# Alignment with the dense leg
# --------------------------------------------------------------------------

def test_round_trip_preserves_order(records, tmp_path):
    built = LexicalIndex.build(records, source_chunks="test")
    built.save(tmp_path)

    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    with (chunk_dir / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    loaded = LexicalIndex.load(tmp_path, index_dir=chunk_dir)
    assert loaded.manifest.count == len(records)
    assert loaded.search("A320-57-1193", k=1)[0].chunk_id == \
        "2011-0229::required-action"


def test_load_refuses_a_lexical_index_out_of_step(records, tmp_path):
    """If the two legs index different chunks, T-24 would merge scores against
    the wrong passages — and nothing about the output would look wrong."""
    LexicalIndex.build(records, source_chunks="test").save(tmp_path)

    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    with (chunk_dir / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        for item in records[:-1]:          # one fewer chunk than tokens
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with pytest.raises(ValueError, match="out of step"):
        LexicalIndex.load(tmp_path, index_dir=chunk_dir)


def test_staleness_is_detected(records):
    built = LexicalIndex.build(records, source_chunks="test")
    assert not built.is_stale_for(records)
    assert built.is_stale_for([*records, record("2024-0001::reason", "new text")])


def test_building_nothing_is_refused():
    with pytest.raises(ValueError, match="nothing to index"):
        LexicalIndex.build([])


# --------------------------------------------------------------------------
# Why two legs: the case dense gets wrong
# --------------------------------------------------------------------------

@slow
def test_bm25_finds_an_sb_reference_the_dense_leg_misses():
    """The justification for a second leg, measured on the real index.

    "A320-57-1193" is an SB reference. Dense retrieval returns five chunks that
    all *look* like SB references — A320-53-1542, A320-52-1203, A320-53-1292 —
    and not one of them contains the bulletin asked for. The embedding captures
    "this is an Airbus SB number" and discards which one, which is precisely the
    distinction the question turns on. BM25 puts the right chunk first.

    If this ever starts passing on the dense side, the hybrid is buying less
    than it costs and T-26 should say so.
    """
    from advisor.retrieval.dense import DEFAULT_INDEX_DIR, DenseIndex

    if not (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists():
        pytest.skip("no built index — run scripts/build_index.py")

    query = "A320-57-1193"
    dense = DenseIndex.load(DEFAULT_INDEX_DIR)
    lexical = LexicalIndex.load(DEFAULT_LEXICAL_DIR)

    def contains_it(hits):
        return any(query.lower() in h.text.lower() for h in hits)

    lexical_hits = lexical.search(query, k=5, include_superseded=True)
    assert contains_it(lexical_hits), "BM25 failed on a verbatim SB reference"
    assert query.lower() in lexical_hits[0].text.lower(), \
        "BM25 found it but not at rank 1"

    dense_hits = dense.search(query, k=5, include_superseded=True)
    assert not contains_it(dense_hits), (
        "dense found it too — the hybrid's justification needs re-examining, "
        "and T-26 should measure whether the lexical leg still earns its place")


@slow
def test_dense_and_lexical_both_handle_a_serial_number():
    """Recorded because it contradicts the obvious assumption.

    A bare serial number looks like the case dense should fail on, and it does
    not: "TS-2080" returns the appendix chunk containing it at rank 1. But the
    four hits below it are other serial-number tables that do *not* contain it,
    and the score gap is 0.839 to 0.810 — dense is matching the *shape* of a
    serial table, not the serial. BM25 ranks the same chunk first with a 20.2
    to 14.2 margin, which is a real separation rather than a near-tie.

    So the lexical leg's value here is confidence, not recall — and that is an
    argument for rank-based fusion at T-24 rather than for either leg alone.
    """
    from advisor.retrieval.dense import DEFAULT_INDEX_DIR, DenseIndex

    if not (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists():
        pytest.skip("no built index — run scripts/build_index.py")

    query = "TS-2080"
    dense_top = DenseIndex.load(DEFAULT_INDEX_DIR).search(
        query, k=1, include_superseded=True)[0]
    lexical_top = LexicalIndex.load(DEFAULT_LEXICAL_DIR).search(
        query, k=1, include_superseded=True)[0]

    assert query.lower() in lexical_top.text.lower()
    assert lexical_top.chunk_id == dense_top.chunk_id


@slow
def test_the_two_legs_index_the_same_corpus():
    """Both legs must be built from the same chunk file, or T-24 merges lists
    whose positions mean different things."""
    from advisor.retrieval.dense import DEFAULT_INDEX_DIR, DenseIndex

    if not (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists():
        pytest.skip("no built index — run scripts/build_index.py")

    dense = DenseIndex.load(DEFAULT_INDEX_DIR)
    lexical = LexicalIndex.load(DEFAULT_LEXICAL_DIR)
    assert dense.manifest.count == lexical.manifest.count
    assert dense.manifest.corpus_hash == lexical.manifest.corpus_hash
    assert not lexical.is_stale_for(read_chunk_records(DEFAULT_INDEX_DIR))
