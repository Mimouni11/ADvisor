"""Metadata extraction, measured against the real corpus.

Coverage is reported, not assumed: a field that quietly stops parsing would
still produce chunks, still index, and only show up as bad retrieval much later.
These tests pin the coverage so a regression fails here instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from advisor.ingestion.chunker import chunk_document
from advisor.ingestion.loaders import iter_ad_documents
from advisor.ingestion.metadata import (
    DocumentMetadata,
    build_supersedure_map,
    extract_ad_metadata,
    extract_policy_metadata,
)
from advisor.ingestion.policy import chunk_policy, iter_policy_documents

AD_DIRS = (Path("data/raw/ad/atr72"), Path("data/raw/ad/a320"))

requires_corpus = pytest.mark.skipif(
    not any(d.exists() and any(d.glob("*.pdf")) for d in AD_DIRS),
    reason="AD corpus not present (data/raw/ad/)",
)


@pytest.fixture(scope="module")
def corpus():
    docs = list(iter_ad_documents())
    supersedure = build_supersedure_map(docs)
    return docs, supersedure, [extract_ad_metadata(d, supersedure) for d in docs]


# --------------------------------------------------------------------------
# Coverage: the numbers that justify the extraction rules
# --------------------------------------------------------------------------

@requires_corpus
@pytest.mark.parametrize("fieldname,floor", [
    ("ata_chapter", 0.95),
    ("effective_date", 0.97),
])
def test_field_coverage_holds(corpus, fieldname, floor):
    _, _, metas = corpus
    filled = sum(1 for m in metas if getattr(m, fieldname))
    ratio = filled / len(metas)
    assert ratio >= floor, (
        f"{fieldname} coverage fell to {ratio:.0%} ({filled}/{len(metas)}), "
        f"floor is {floor:.0%}")


@requires_corpus
def test_effective_date_beats_the_naive_pattern(corpus):
    """A revised AD lists two dates.

        Effective Date: Revision 1: 14 October 2010  Original issue: 19 August 2009

    The date does not follow the label directly, so a pattern anchored on the
    label alone reaches 81%. Taking the first date in the window reaches 99% —
    and it takes the revision's date, which is the one that counts (§7.1).
    """
    _, _, metas = corpus
    filled = sum(1 for m in metas if m.effective_date)
    assert filled / len(metas) > 0.95


@requires_corpus
def test_dates_are_iso_and_plausible(corpus):
    _, _, metas = corpus
    for meta in metas:
        if not meta.effective_date:
            continue
        year, month, day = meta.effective_date.split("-")
        assert 2000 <= int(year) <= 2030, meta.effective_date
        assert 1 <= int(month) <= 12, meta.effective_date
        assert 1 <= int(day) <= 31, meta.effective_date


@requires_corpus
def test_target_is_mostly_resolved_and_never_invented(corpus):
    _, _, metas = corpus
    allowed = {"aircraft", "engine", "propeller", "appliance", "unknown"}
    assert {m.target for m in metas} <= allowed
    unknown = sum(1 for m in metas if m.target == "unknown")
    assert unknown / len(metas) < 0.10, f"{unknown} targets unresolved"


# --------------------------------------------------------------------------
# Supersedure: the two-pass part
# --------------------------------------------------------------------------

@requires_corpus
def test_supersedure_map_resolves_most_superseded_ads(corpus):
    docs, supersedure, _ = corpus
    superseded = {d.ad_number for d in docs if d.is_superseded}
    resolved = superseded & set(supersedure)
    assert len(resolved) / len(superseded) > 0.70, (
        f"only {len(resolved)}/{len(superseded)} superseded ADs name a replacement")


@requires_corpus
def test_an_ad_never_supersedes_itself(corpus):
    _, supersedure, _ = corpus
    assert not [k for k, v in supersedure.items() if k == v]


@requires_corpus
def test_an_ad_named_as_replaced_is_marked_superseded(corpus):
    """The filename flag and the Supersedure field are independent sources, and
    they do not always agree.

    AD 2008-0227-E carries one file, unmarked, yet AD 2008-0228-E states "This AD
    supersedes EASA AD 2008-0227-E". The field wins: it is the regulator's own
    words in the document, and leaving a dead AD in the live set is the one
    error here that reaches a maintenance decision.
    """
    docs, _, metas = corpus
    for doc, meta in zip(docs, metas):
        if meta.superseded_by:
            assert meta.superseded, (
                f"{doc.ad_number} names a replacement but is not flagged superseded")


@requires_corpus
def test_no_loaded_document_is_an_attachment(corpus):
    """Every ingested document must be the directive, not a file attached to it.

    An AFM Temporary Revision has no Applicability and no required actions, so
    it would sit in the index as an AD with none of an AD's content.
    """
    docs, _, _ = corpus
    attachments = [d.ad_number for d in docs
                   if "TEMPORARY REVISION" in d.text[:400].upper()]
    assert not attachments, f"attachments loaded as ADs: {attachments}"


def test_supersedure_map_needs_the_whole_corpus():
    """One document alone cannot resolve itself: its own field reads None.
    This is why the build is two-pass, and the test states it."""
    class FakeDoc:
        ad_number = "2016-0069"
        text = "Supersedure: None"

    assert build_supersedure_map([FakeDoc()]) == {}

    class Replacement:
        ad_number = "2016-0257"
        text = "Supersedure: This AD supersedes EASA 2016-0069 dated 11 April 2016."

    assert build_supersedure_map([FakeDoc(), Replacement()]) == {
        "2016-0069": "2016-0257"}


# --------------------------------------------------------------------------
# Stamping: metadata has to arrive on the chunks
# --------------------------------------------------------------------------

@requires_corpus
def test_metadata_reaches_every_chunk(corpus):
    docs, supersedure, _ = corpus
    doc = next(d for d in docs if d.ad_number == "2016-0069")
    chunks = chunk_document(doc, metadata=extract_ad_metadata(doc, supersedure))
    assert chunks
    for chunk in chunks:
        assert chunk.doc_type == "ad"
        assert chunk.ata_chapter == "71"
        assert chunk.effective_date == "2016-04-25"
        assert chunk.superseded is True
        assert chunk.superseded_by == "2016-0257"


@requires_corpus
def test_merged_short_sections_keep_their_metadata(corpus):
    """A short section is merged into the previous chunk. That path rebuilt the
    Chunk by hand once and silently dropped a field; it now copies."""
    docs, supersedure, _ = corpus
    for doc in docs[:120]:
        meta = extract_ad_metadata(doc, supersedure)
        if not meta.ata_chapter:
            continue
        for chunk in chunk_document(doc, metadata=meta):
            if chunk.extras.get("merged_sections"):
                assert chunk.ata_chapter == meta.ata_chapter
                assert chunk.effective_date == meta.effective_date
                return
    pytest.skip("no merged section in the sample")


def test_chunks_without_metadata_still_build():
    """T-20 called chunk_document with no metadata. That must keep working."""
    class FakeDoc:
        ad_number = "2024-0001"
        text = "Applicability: ATR 72-212A aeroplanes, all MSN.\n\nReason: Test."
        source_pdf = Path("x.pdf")
        type_family = "ATR 72"
        template = "2014"
        is_superseded = False

    chunks = chunk_document(FakeDoc())
    assert chunks
    assert chunks[0].doc_type == "ad"
    assert chunks[0].ata_chapter == ""


# --------------------------------------------------------------------------
# Policy shares the schema
# --------------------------------------------------------------------------

def test_policy_metadata_uses_the_same_fields():
    doc = next(iter_policy_documents())
    meta = extract_policy_metadata(doc)
    assert isinstance(meta, DocumentMetadata)
    assert meta.doc_type == "policy"
    assert meta.type_family == "all"
    assert meta.effective_date == "2026-01-01"
    assert meta.superseded is False


def test_policy_chunks_carry_the_filter_fields():
    doc = next(iter_policy_documents())
    chunks = chunk_policy(doc, metadata=extract_policy_metadata(doc))
    for chunk in chunks:
        assert chunk.doc_type == "policy"
        assert chunk.type_family == "all"
        assert chunk.target == "all"
        # The policy has no ATA chapter. It must stay empty, not be invented.
        assert chunk.ata_chapter == ""


def test_policy_and_ad_chunks_expose_identical_metadata_keys():
    """One index, one filter vocabulary. Differing keys would make a filter
    silently drop every chunk of the other kind."""
    policy_doc = next(iter_policy_documents())
    policy_chunk = chunk_policy(
        policy_doc, metadata=extract_policy_metadata(policy_doc))[0]

    class FakeDoc:
        ad_number = "2024-0001"
        text = "Applicability: ATR 72-212A aeroplanes, all MSN."
        source_pdf = Path("x.pdf")
        type_family = "ATR 72"
        template = "2014"
        is_superseded = False

    ad_chunk = chunk_document(FakeDoc())[0]
    assert policy_chunk.metadata().keys() == ad_chunk.metadata().keys()


def test_metadata_values_are_flat_scalars():
    """LangChain Document.metadata, and every vector store behind it, takes
    scalars. A list or dict here fails at index time, not here."""
    doc = next(iter_policy_documents())
    chunk = chunk_policy(doc, metadata=extract_policy_metadata(doc))[0]
    for key, value in chunk.metadata().items():
        assert isinstance(value, (str, int, float, bool)), f"{key} is {type(value)}"
