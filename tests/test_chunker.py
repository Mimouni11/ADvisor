"""Chunker tests: section boundaries, whole-section rule, oversized splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from advisor.ingestion.chunker import (
    DEFAULT_MAX_CHARS,
    chunk_document,
    split_sections,
)
from advisor.ingestion.loaders import ADDocument

AD_TEXT = """EASA AD No.: 2024-0123
ATA 32 - Landing Gear - Main Landing Gear Rear Hinge Pin - Inspection

Manufacturer: ATR - GIE Avions de Transport Regional
Applicability: ATR 72-212A aeroplanes, manufacturer serial numbers (MSN) 1165 to
1627 inclusive, except those on which ATR modification (mod) 10052 has been
embodied in production, and except MSN 1589, 1591, 1592 and 1595.

Reason: Cases of rupture of the Main Landing Gear rear hinge pin were reported.
This condition, if not detected and corrected, could lead to collapse of the MLG.

Required Action(s) and Compliance Time(s): Within 600 flight hours (FH) or 12
months, whichever occurs first after the effective date of this AD, accomplish a
detailed visual inspection of the MLG rear hinge pin in accordance with the
instructions of the ATR SB.

Ref. Publications: ATR Service Bulletin ATR72-32-1089 original issue.

Remarks: Enquiries regarding this AD should be referred to EASA.

Effective Date: 12 May 2024
"""


def make_doc(text: str = AD_TEXT, ad_number: str = "2024-0123") -> ADDocument:
    return ADDocument(ad_number=ad_number, text=text,
                      source_pdf=Path("data/raw/ad/atr72/x.pdf"),
                      type_family="ATR 72")


def test_sections_are_found_by_title():
    names = [name for name, _, _ in split_sections(AD_TEXT)]
    assert "Header" in names
    assert "Applicability" in names
    assert "Reason" in names
    assert any(n.startswith("Required Action") for n in names)


def test_header_holds_the_ad_number_and_models():
    header = next(body for name, body, _ in split_sections(AD_TEXT)
                  if name == "Header")
    assert "2024-0123" in header
    assert "ATA 32" in header


def test_applicability_stays_in_one_chunk():
    chunks = chunk_document(make_doc())
    app = [c for c in chunks if c.section == "Applicability"]
    assert len(app) == 1, "a short Applicability section must not be split"
    text = app[0].text
    # The whole exclusion logic must survive together, or applicability cannot be
    # decided from a single retrieved passage.
    assert "1165 to" in text and "1627" in text
    assert "10052" in text
    assert "1589" in text and "1595" in text


def test_compliance_time_stays_with_its_action():
    chunks = chunk_document(make_doc())
    action = [c for c in chunks if c.section.startswith("Required Action")]
    assert len(action) == 1
    assert "600 flight hours" in action[0].text
    assert "detailed visual inspection" in action[0].text


def test_chunk_ids_are_unique_and_traceable():
    chunks = chunk_document(make_doc())
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.chunk_id.startswith("2024-0123::") for c in chunks)
    assert all(c.ad_number == "2024-0123" for c in chunks)
    assert all(c.type_family == "ATR 72" for c in chunks)


def test_short_trailing_section_is_merged_not_dropped():
    chunks = chunk_document(make_doc())
    joined = "\n".join(c.text for c in chunks)
    assert "12 May 2024" in joined, "Effective Date must survive somewhere"


def test_oversized_section_splits_at_paragraph_boundaries():
    para = ("Inspect the attachment fittings and report any finding to the "
            "manufacturer without delay. ") * 12          # ~1000 chars
    long_text = (
        "EASA AD No.: 2024-9999\n\n"
        "Applicability: ATR 72-212A aeroplanes, all MSN.\n\n"
        f"Required Action(s) and Compliance Time(s): {para}\n\n{para}\n\n{para}\n"
    )
    chunks = chunk_document(make_doc(long_text, "2024-9999"))
    action = [c for c in chunks if c.section.startswith("Required Action")]
    assert len(action) > 1, "an oversized section must be split"
    assert all(len(c.text) <= DEFAULT_MAX_CHARS + 200 for c in action)
    assert [c.part for c in action] == list(range(1, len(action) + 1))
    assert all(c.part_count == len(action) for c in action)
    assert all(c.is_split for c in action)
    # Each part must still name its section, or a retrieved part is unattributable.
    assert all(c.text.startswith("Required Action") for c in action)


def test_an_unsplittable_run_is_wrapped_on_words():
    """A serial-number table has no sentence ends. Before the word-boundary
    fallback it came out as one 7,069-character chunk whose tail the encoder
    would silently drop."""
    from advisor.ingestion.chunker import split_oversized

    serials = " ".join(f"TS-{n}" for n in range(1000, 1400))
    parts = split_oversized(serials, 300)
    assert len(parts) > 1
    assert all(len(p) <= 300 for p in parts)
    # Nothing invented, nothing lost.
    assert " ".join(parts).split() == serials.split()


def test_the_section_label_is_inside_the_size_budget():
    """The "Section: " prefix is added after splitting, so it has to be
    subtracted first — chunks of 1806 against a cap of 1800 came from this."""
    long_body = ". ".join(f"Sentence number {i} with some filler text" for i in range(60))
    chunks = chunk_document(make_doc(f"Required Action(s) and Compliance Time(s): {long_body}",
                                     "2024-0002"), max_chars=400)
    assert chunks
    for chunk in chunks:
        assert len(chunk.text) <= 400, (chunk.chunk_id, len(chunk.text))


def test_a_short_section_is_not_merged_when_it_would_burst_the_cap():
    """Merging a short section into a full chunk produced the last oversized
    chunks in the corpus. A small standalone chunk is the lesser evil."""
    body = "x" * 380
    doc = make_doc(f"Reason: {body}\n\nEffective Date: 21 March 2014", "2024-0003")
    chunks = chunk_document(doc, max_chars=400, min_chars=80)
    assert all(len(c.text) <= 400 for c in chunks)
    assert any("21 March 2014" in c.text for c in chunks), "the date was dropped"


def test_appendices_become_their_own_sections():
    # The appendix bodies have to clear min_chars, or they are merged back into
    # the previous section as short sections — which is correct behaviour, and
    # is what a 56-character fixture was testing by accident. Real appendices
    # are serial-number tables running to thousands of characters.
    serials_a = " ".join(f"D554 71000 010 00 TS-{n}" for n in range(1069, 1085))
    form_b = ("Inspection Reporting Form. A/C MSN: A/C Registration: "
              "Inspection date: LH Rod: RH Rod: Findings: Inspector signature: "
              "Return this form to the manufacturer within 10 days.")

    doc = make_doc(
        "Remarks: Contact the manufacturer for further information about the "
        "approved repair scheme referenced above.\n\n"
        f"Appendix A\nRudder P/N Affected rudder S/N {serials_a}\n\n"
        f"Appendix B\n{form_b}",
        "2024-0004")
    chunks = chunk_document(doc)

    sections = [c.section for c in chunks]
    assert "Appendix A" in sections, sections
    assert "Appendix B" in sections, sections

    remarks = next(c for c in chunks if c.section == "Remarks")
    assert "TS-1069" not in remarks.text
    assert "Reporting Form" not in remarks.text


def test_a_short_appendix_still_merges_rather_than_being_dropped():
    """Splitting appendices off must not create a way to lose one. An appendix
    under min_chars joins the section before it, as any short section does."""
    doc = make_doc(
        "Remarks: Contact the manufacturer for further information about the "
        "approved repair scheme referenced above.\n\n"
        "Appendix A\nRudder S/N TS-1069.",
        "2024-0005")
    chunks = chunk_document(doc)
    assert "TS-1069" in " ".join(c.text for c in chunks)


def test_exotic_line_breaks_are_normalised_away():
    """pypdf emits NEL (\\x85) and friends. They are invisible, tokenize as
    junk, and are treated as line ends by str.splitlines() — which broke the
    index's JSONL file apart mid-record."""
    doc = make_doc(
        "Applicability: ATR 72-212A aeroplanes,\x85all MSN below 1000.\n\n"
        "Reason: A defect\u2028was found during\x0ban inspection of the assembly.",
        "2024-0006")
    for chunk in chunk_document(doc):
        for bad in "\x85\x0b\x0c\u2028\u2029":
            assert bad not in chunk.text, repr(chunk.text[:80])


def test_page_furniture_is_stripped():
    noisy = (
        "EASA AD No.: 2024-0123\n"
        "ATA 32 - Landing Gear\n\n"
        "Applicability: ATR 72-212A aeroplanes, all MSN.\n\n"
        "Reason: Chafing was found on a harness bundle. "
        "EASA AD No.: 2024-0123 "
        "TE.CAP.00110-010 © European Union Aviation Safety Agency. All rights "
        "reserved. ISO9001 Certified. Proprietary document. Copies are not "
        "controlled. Confirm revision status through the EASA-Internet/Intranet. "
        "An agency of the European Union Page 2 of 3 "
        "The investigation showed insufficient clearance.\n"
    )
    chunks = chunk_document(make_doc(noisy, "2024-0123"))
    reason = next(c for c in chunks if c.section == "Reason")
    assert "TE.CAP" not in reason.text
    assert "ISO9001" not in reason.text
    assert "Page 2 of 3" not in reason.text
    assert "An agency of the European Union" not in reason.text
    # the actual content either side of the page break survives
    assert "Chafing was found" in reason.text
    assert "insufficient clearance" in reason.text
    # the repeated AD-number stamp is gone from the body...
    assert "EASA AD No." not in reason.text
    # ...but kept once in the header, where the lexical leg can match it
    header = next(c for c in chunks if c.section == "Header")
    assert "2024-0123" in header.text


def test_legal_preamble_and_standard_remarks_are_stripped():
    text = (
        "EASA AD No.: 2024-0123\n"
        "Issued: 01 March 2022 In accordance with Regulation (EU) 1321/2014 Annex "
        "I, Part M.A.301, the continuing airworthiness of an aircraft shall be "
        "ensured by accomplishing any applicable ADs. Consequently, no person may "
        "operate an aircraft to which an AD applies, except in accordance with the "
        "requirements of that AD, unless otherwise specified by the Agency "
        "[Regulation (EU) 1321/2014 Annex I, Part M.A.303] or agreed with the "
        "Authority of the State of Registry [Regulation (EU) 2018/1139, Article 71 "
        "exemption]. Type/Model designation(s): ATR 72 aeroplanes\n\n"
        "Applicability: ATR 72-212A aeroplanes, all MSN.\n\n"
        # Wrapped mid-phrase, exactly as pypdf returns it from a real AD: the
        # boilerplate patterns must survive line wrapping.
        # Double space at a column break, and a wrap mid-phrase: both occur in the
        # real corpus and both defeated earlier versions of these patterns.
        "Remarks: 1. If requested and appropriately substantiated, EASA can approve\n"
        "Alternative Methods of  Compliance for this AD.\n\n"
        "2. The original issue was posted as PAD 20-141.\n\n"
        "3. Enquiries regarding this AD should be referred to the EASA Safety\n"
        "Information Section, Certification Directorate.\n"
        "E-mail: ADs@easa.europa.eu.\n\n"
        "5. For any question concerning the technical content of the requirements "
        "in this AD, please contact: ATR - GIE Avions de Transport Regional, "
        "Continued Airworthiness Service, Telephone: +33 (0)5 62 21 62 21, "
        "E-mail: continued.airworthiness@atr-aircraft.com.\n"
    )
    chunks = chunk_document(make_doc(text, "2024-0123"))
    joined = "\n".join(c.text for c in chunks)
    assert "Part M.A.301" not in joined
    assert "Article 71 exemption" not in joined
    assert "Alternative Methods of Compliance" not in joined
    assert "ADs@easa.europa.eu" not in joined
    assert "continued.airworthiness@atr-aircraft.com" not in joined
    assert "Telephone" not in joined
    # type designation survives: it is what the type filter matches on
    assert "Type/Model designation(s)" in joined
    assert "ATR 72 aeroplanes" in joined
    # the AD-specific remark survives
    assert "PAD 20-141" in joined


def test_no_runs_of_blank_lines_after_stripping():
    text = (
        "EASA AD No.: 2024-0123\n\n"
        "Applicability: ATR 72-212A aeroplanes, all MSN.\n\n"
        "Reason: First part. EASA AD No.: 2024-0123 "
        "An agency of the European Union Page 2 of 3 Second part.\n"
    )
    chunks = chunk_document(make_doc(text, "2024-0123"))
    for c in chunks:
        assert "\n\n\n" not in c.text
        assert "  " not in c.text


def test_front_matter_stays_in_the_header_chunk():
    # Effective Date, TCDS, ATA and Manufacturer all appear BEFORE Applicability in
    # real EASA ADs; they belong to the header, not to a section of their own.
    text = (
        "EASA AD No.: 2020-0227R1\n"
        "Effective Date: Revision 1: 08 March 2022\n"
        "TCDS Number(s): EASA.A.084\n"
        "ATA 92 - Electrical Routing - Electrical Harness Routes\n"
        "Manufacturer(s): ATR-GIE Avions de Transport Regional\n\n"
        "Applicability: ATR 72-212A aeroplanes, MSN 1165 to 1627 inclusive.\n\n"
        "Reason: An occurrence has been reported of an electrical fault.\n"
    )
    chunks = chunk_document(make_doc(text, "2020-0227R1"))
    header = next(c for c in chunks if c.section == "Header")
    assert "ATA 92" in header.text
    assert "Manufacturer(s)" in header.text
    assert "EASA.A.084" in header.text
    assert "08 March 2022" in header.text
    # and no separate Effective Date chunk swallowed them
    assert not any(c.section == "Effective Date" for c in chunks)


def test_document_without_titles_yields_a_header_chunk():
    chunks = chunk_document(make_doc("Some unstructured text about an aeroplane.",
                                     "0000-0000"))
    assert len(chunks) == 1
    assert chunks[0].section == "Header"


@pytest.mark.parametrize("empty", ["", "   \n\n  "])
def test_empty_document_yields_no_chunks(empty):
    assert chunk_document(make_doc(empty, "0000-0001")) == []
