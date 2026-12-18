"""Chunk the real policy manual and assert what retrieval depends on.

The policy is tracked in git, so unlike the AD corpus it is always present and
these tests never skip.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from advisor.ingestion.policy import (
    chunk_policy,
    iter_policy_documents,
    load_policy_document,
)

POLICY = Path("data/policy/MPM-AD_maintenance_policy.md")


@pytest.fixture(scope="module")
def doc():
    return load_policy_document(POLICY)


@pytest.fixture(scope="module")
def chunks(doc):
    return chunk_policy(doc)


def test_front_matter_is_parsed(doc):
    assert doc.doc_id == "MPM-AD"
    assert doc.revision == "3"
    assert doc.effective_date == "2026-01-01"
    assert doc.status == "active"
    assert doc.document_family == "policy"
    assert doc.synthetic is True


def test_front_matter_never_leaks_into_chunk_text(chunks):
    """The YAML block is metadata. In chunk text it is noise that every chunk
    would share, which is exactly what makes passages look alike to an encoder."""
    for chunk in chunks:
        assert "document_id:" not in chunk.text
        assert "issuing_authority:" not in chunk.text
        assert not chunk.text.lstrip().startswith("---")


def test_every_clause_in_the_file_becomes_a_chunk(chunks):
    """Guards against a section being silently dropped by a heading-regex change."""
    source = POLICY.read_text(encoding="utf-8")
    numbers = set(re.findall(r"^###\s+([\d.]+)\s*$", source, re.M))
    chunked = {c.extras.get("clause") for c in chunks if c.extras.get("clause")}
    assert numbers, "no clauses found in the source file"
    assert numbers <= chunked, f"clauses lost: {sorted(numbers - chunked)}"


def test_a_section_without_clauses_is_still_chunked(chunks):
    """Section 10 (Roles) is a bare table with no ### subsections."""
    roles = [c for c in chunks if c.section.startswith("Roles")]
    assert roles, "section 10 Roles was dropped"
    assert "Accountable Manager" in roles[0].text


def test_procedure_code_rides_on_every_clause_of_its_section(chunks):
    """An answer has to cite the procedure, and the code lives in the ## heading,
    not in the ### clause the answer is actually built from."""
    buffer_clauses = [c for c in chunks if c.extras.get("clause", "").startswith("3.")]
    assert buffer_clauses
    for chunk in buffer_clauses:
        assert chunk.extras["procedure"] == "PRO-AD-010"
        assert "PRO-AD-010" in chunk.text


def test_clause_text_says_which_clause_it_is(chunks):
    """Clauses are short. Retrieved bare, "the buffer is 15%" does not say which
    manual, which section or which rule it belongs to."""
    emergency = next(c for c in chunks if c.extras.get("clause") == "3.3")
    assert emergency.text.startswith("MPM-AD §3.3")
    assert "Planning buffer" in emergency.text
    assert "15%" in emergency.text


def test_tables_are_not_split(chunks):
    """The buffer floor/ceiling table is the rule. Half of it is wrong, not partial."""
    floors = next(c for c in chunks if c.extras.get("clause") == "3.2")
    for row in ("25 FH", "200 FH", "25 FC", "200 FC", "7 days", "30 days"):
        assert row in floors.text, f"{row} lost from the buffer table"
    assert floors.part_count == 1


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_policy_is_not_excluded_by_an_aircraft_type_filter(chunks):
    """The policy governs every aircraft. If it carried a real type_family, the
    T-25 type filter would hide it from half the fleet's questions."""
    assert {c.type_family for c in chunks} == {"all"}


def test_active_policy_is_not_marked_superseded(chunks):
    assert not any(c.superseded for c in chunks)


def test_iter_policy_documents_finds_the_manual():
    docs = list(iter_policy_documents())
    assert [d.doc_id for d in docs] == ["MPM-AD"]
