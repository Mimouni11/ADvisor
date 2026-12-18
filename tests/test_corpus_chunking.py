"""Chunk real ADs and assert the invariants, instead of hand-written fixtures.

Hand-written fixtures encode what I *expect* EASA text to look like, so they
cannot catch the ways the real text differs — line wraps mid-phrase, double
spaces at column breaks, section titles that vary by decade. Every boilerplate
bug so far got through a passing unit test for exactly that reason.

These tests run over the downloaded corpus and skip cleanly when it is absent,
so the suite still passes on a fresh clone.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from advisor.ingestion.chunker import DEFAULT_MAX_CHARS, chunk_document
from advisor.ingestion.loaders import iter_ad_documents

AD_DIRS = (Path("data/raw/ad/atr72"), Path("data/raw/ad/a320"))
SAMPLE_PER_TYPE = 40

# Text that must never survive into a chunk. Each entry is (label, pattern).
# These are EASA's page furniture and standard paragraphs: identical across the
# corpus, carrying nothing a query could want, and actively harmful because they
# make every chunk look alike in embedding space.
FORBIDDEN = (
    ("EASA copyright stamp", re.compile(r"TE\.CAP\.\d+", re.I)),
    ("ISO9001 footer", re.compile(r"ISO9001", re.I)),
    # "Page 3 of 7" in recent ADs, "Page 1/3" in the 2006-2010 running header.
    ("page number", re.compile(r"Page\s*\d+\s*(?:of|/)\s*\d+", re.I)),
    ("form stamp", re.compile(r"EASA Form \d+", re.I)),
    # Case-sensitive: the all-caps watermark only. Mixed-case "superseded" is
    # real supersedure prose and must survive.
    ("superseded watermark", re.compile(r"\bSUPERSEDED\b")),
    ("dangling title block", re.compile(r"EASA\s+EMERGENCY\s*(?:$|\n|Date)", re.I)),
    # The AD-number stamp is not listed here: one copy is kept on purpose, in the
    # header, for the lexical leg. test_ad_stamp_survives_only_in_the_header
    # checks that contract instead.
    ("agency footer", re.compile(r"An agency of the European Union", re.I)),
    ("issuing note", re.compile(r"Part 21\.?A\.3B", re.I)),
    # Narrow to the preamble's own wording. A bare "Part M.A.301" would also match
    # "complying with the approved AMP ... is required by Commission Regulation (EU)
    # No 1321/2014, Part M.A.301, paragraph 3" — a Note inside Required Actions that
    # is part of what the AD demands. Forbidding the cite outright would make this
    # test insist on deleting a requirement.
    ("legal preamble",
     re.compile(r"In accordance with[^.]{0,120}Part M\.A\.301", re.I)),
    # The operating prohibition. Checked separately from the Part M.A.301 cite
    # because the 2005-2008 template carries this sentence and no cite at all —
    # which is exactly how it slipped through the preamble check.
    ("operating prohibition",
     re.compile(r"No person may operate an aircraft to which an", re.I)),
    ("AMOC remark", re.compile(r"Alternative Methods of\s+Compliance", re.I)),
    ("EASA contact", re.compile(r"ADs@easa\.europa\.eu|AD Focal Point", re.I)),
    ("occurrence reporting", re.compile(r"Information about any failures,", re.I)),
    ("manufacturer contact", re.compile(r"For any question concerning the technical",
                                        re.I)),
)


def corpus_available() -> bool:
    return any(d.exists() and any(d.glob("*.pdf")) for d in AD_DIRS)


requires_corpus = pytest.mark.skipif(
    not corpus_available(),
    reason="AD corpus not present (data/raw/ad/) — run scripts/fetch_easa_ads.py",
)


def sample_chunks():
    """Chunk a sample from each aircraft type; both are formatted differently."""
    out = []
    for directory in AD_DIRS:
        if not directory.exists():
            continue
        for doc in iter_ad_documents(ad_dirs=[directory], limit=SAMPLE_PER_TYPE):
            out.append((doc, chunk_document(doc)))
    return out


@pytest.fixture(scope="module")
def chunked():
    return sample_chunks()


@requires_corpus
def test_sample_is_big_enough(chunked):
    assert len(chunked) >= 10, "too few ADs chunked to prove anything"


@requires_corpus
@pytest.mark.parametrize("label,pattern", FORBIDDEN, ids=[f[0] for f in FORBIDDEN])
def test_boilerplate_never_survives(chunked, label, pattern):
    offenders = []
    eras: Counter[str] = Counter()
    for doc, chunks in chunked:
        for chunk in chunks:
            m = pattern.search(chunk.text)
            if m:
                eras[doc.template] += 1
                start = max(0, m.start() - 60)
                offenders.append(
                    f"{doc.ad_number} [{doc.template}] [{chunk.section}]: "
                    f"...{chunk.text[start:m.end() + 60]!r}"
                )
    assert not offenders, (
        f"{label} survived in {len(offenders)} chunk(s) "
        f"across templates {dict(eras)}:\n  "
        + "\n  ".join(offenders[:5])
    )


@requires_corpus
def test_every_ad_yields_chunks(chunked):
    empty = [doc.ad_number for doc, chunks in chunked if not chunks]
    assert not empty, f"ADs chunked to nothing: {empty[:10]}"


@requires_corpus
def test_applicability_is_found_in_almost_every_ad(chunked):
    missing = [doc.ad_number for doc, chunks in chunked
               if not any(c.section == "Applicability" for c in chunks)]
    # A handful of older ADs word it differently; a systematic failure means the
    # section regex has stopped matching.
    assert len(missing) <= 0.05 * len(chunked), (
        f"{len(missing)}/{len(chunked)} ADs have no Applicability chunk: "
        f"{missing[:10]}"
    )


@requires_corpus
def test_stripping_does_not_delete_the_requirement(chunked):
    """Boilerplate removal must never take real content with it.

    Applicability says who the AD applies to; the Required Action / Compliance
    section says what to do and by when. If either is empty after stripping, a
    pattern has eaten the requirement itself — the one failure mode of this
    approach that would be invisible in a boilerplate test.
    """
    missing_applicability, missing_action, thin = [], [], []
    for doc, chunks in chunked:
        app = [c for c in chunks if c.section == "Applicability"]
        act = [c for c in chunks
               if c.section.startswith("Required Action") or c.section == "Compliance"]

        if not app:
            missing_applicability.append(f"{doc.ad_number} [{doc.template}]")
        elif not any(len(_body(c)) >= 40 for c in app):
            thin.append(f"{doc.ad_number} Applicability={_body(app[0])!r}")

        if not act:
            missing_action.append(f"{doc.ad_number} [{doc.template}]")
        elif not any(len(_body(c)) >= 40 for c in act):
            thin.append(f"{doc.ad_number} Action={_body(act[0])!r}")

    assert not thin, f"section present but emptied by stripping:\n  " + "\n  ".join(thin[:5])
    assert len(missing_applicability) <= 0.05 * len(chunked), (
        f"{len(missing_applicability)}/{len(chunked)} ADs lost Applicability: "
        f"{missing_applicability[:10]}")
    assert len(missing_action) <= 0.10 * len(chunked), (
        f"{len(missing_action)}/{len(chunked)} ADs have no action/compliance "
        f"section: {missing_action[:10]}")


def _body(chunk) -> str:
    """The chunk text without its leading 'Section:' label."""
    return chunk.text.split(":", 1)[-1].strip() if ":" in chunk.text else chunk.text


@requires_corpus
def test_no_chunk_exceeds_the_cap(chunked):
    """The cap is an invariant, not a target.

    e5-base-v2 truncates at 512 tokens. An oversized chunk is not merely large —
    its tail is never embedded, silently. The worst offenders were appendix
    serial-number tables, one of 7,069 characters, where the dropped tail is a
    list of affected serial numbers the system then cannot find.
    """
    offenders = [(c.chunk_id, len(c.text))
                 for _, chunks in chunked for c in chunks
                 if len(c.text) > DEFAULT_MAX_CHARS]
    assert not offenders, f"{len(offenders)} chunks over the cap: {offenders[:5]}"


@requires_corpus
def test_appendices_are_split_off_from_the_section_before_them(chunked):
    """An appendix carries no colon, so the section regex never saw it and it was
    swept into whichever section preceded it — in practice Remarks, which then
    held reporting forms and serial-number tables alongside real remarks."""
    appendices = [c for _, chunks in chunked for c in chunks
                  if c.section.lower().startswith("appendix")]
    assert appendices, "no appendix chunks — did RE_APPENDIX stop matching?"

    for _, chunks in chunked:
        for chunk in chunks:
            if chunk.section == "Remarks":
                # A stray "Appendix D" heading inside Remarks means the split missed.
                assert not re.search(r"^\s*Appendix\s+[A-Z0-9]{1,3}\b",
                                     chunk.text, re.M), chunk.chunk_id


@requires_corpus
def test_supersedure_prose_survives_the_watermark_strip(chunked):
    """Removing the all-caps watermark must not touch supersedure history.

    Superseded ADs carry a red diagonal SUPERSEDED watermark that pypdf extracts
    as text. The strip is case-sensitive for one reason: mixed-case "superseded"
    is content — "EASA AD 2006-0069-E superseded DGAC AD F-2005-035" — and it is
    what a question about an AD's revision history retrieves on. A case-insensitive
    strip would pass the boilerplate test and silently delete all of it.
    """
    prose = sum(len(re.findall(r"\b[Ss]uperseded\b", c.text))
                for _, chunks in chunked for c in chunks)
    assert prose > 0, "supersedure prose vanished — is the watermark strip case-insensitive?"


@requires_corpus
def test_ad_stamp_survives_only_in_the_header(chunked):
    """One AD-number stamp, in the header; none in the body.

    The 2006-2010 template repeats "EASA AD No : X" at the top of every page, so
    it lands mid-sentence in Reason and Required Actions. One copy is deliberately
    kept in the header to give the lexical leg an exact ID to match; every later
    copy is page furniture.
    """
    stamp = re.compile(r"EASA\s+AD\s+No\.?\s*:?\s*[\w\-.]+", re.I)
    in_body, repeated = [], []
    for doc, chunks in chunked:
        for chunk in chunks:
            hits = stamp.findall(chunk.text)
            if not hits:
                continue
            if chunk.section != "Header":
                in_body.append(f"{doc.ad_number} [{doc.template}] [{chunk.section}]")
            elif len(hits) > 1:
                repeated.append(f"{doc.ad_number} [{doc.template}] x{len(hits)}")

    assert not in_body, (f"AD stamp survived outside the header in "
                         f"{len(in_body)} chunk(s): {in_body[:5]}")
    assert not repeated, (f"AD stamp kept more than once in the header: "
                          f"{repeated[:5]}")


@requires_corpus
def test_template_eras_are_detected(chunked):
    eras = Counter(doc.template for doc, _ in chunked)
    assert eras, "no documents"
    # If almost everything is "unknown" the detector has stopped working, and the
    # per-era diagnostics in the other tests become useless.
    assert eras.get("unknown", 0) <= 0.10 * len(chunked), (
        f"template detection failing: {dict(eras)}")


@requires_corpus
def test_chunk_ids_are_unique_across_the_sample(chunked):
    seen: dict[str, str] = {}
    for doc, chunks in chunked:
        for chunk in chunks:
            assert chunk.chunk_id not in seen, (
                f"duplicate chunk id {chunk.chunk_id} "
                f"({doc.ad_number} and {seen[chunk.chunk_id]})"
            )
            seen[chunk.chunk_id] = doc.ad_number


@requires_corpus
def test_chunks_are_not_degenerately_small(chunked):
    """The cap itself is asserted in test_no_chunk_exceeds_the_cap. This guards
    the other end: splitting that produces slivers would mean a boundary rule
    firing on something that is not a boundary."""
    slivers = [(c.chunk_id, len(c.text))
               for _, chunks in chunked for c in chunks
               if c.is_split and len(c.text) < 40]
    assert not slivers, f"split produced slivers: {slivers[:5]}"


@requires_corpus
def test_applicability_clauses_keep_their_exclusions(chunked):
    """An exclusion must stay with the clause it qualifies.

    "MSN 1165 to 1627 inclusive, except those on which mod 10052 has been
    embodied" is one decision. Split across chunks, a retrieved passage says the
    AD applies when it does not.
    """
    checked = 0
    for _doc, chunks in chunked:
        for chunk in chunks:
            if chunk.section != "Applicability":
                continue
            if "except" not in chunk.text.lower():
                continue
            checked += 1
            # the clause and its exception are in the same chunk by construction;
            # assert the chunk was not split, which would break that guarantee
            assert not chunk.is_split, (
                f"{chunk.chunk_id}: an Applicability clause carrying an exception "
                f"was split across chunks"
            )
    assert checked > 0, "no exclusion clauses in the sample — widen it"
