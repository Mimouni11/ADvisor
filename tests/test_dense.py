"""Dense index: prefixes, round-trip, filtering, staleness.

Most of these run against a stub encoder rather than e5. The logic worth testing
here — that the right prefix is applied, that vector *i* maps to chunk *i*, that
a filter excludes what it should — is not the model's behaviour, and binding the
suite to a 440 MB download would mean it stops being run.

The one test that needs the real model is marked ``slow`` and skips unless
ADVISOR_SLOW_TESTS is set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from advisor.ingestion.chunker import Chunk
from advisor.retrieval.dense import (
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    DenseIndex,
    build_index,
    corpus_hash,
    encode_passages,
    encode_queries,
    save_index,
)

slow = pytest.mark.skipif(
    not os.environ.get("ADVISOR_SLOW_TESTS"),
    reason="needs the e5 model; set ADVISOR_SLOW_TESTS=1")


class StubEncoder:
    """Records what it was asked to encode, returns deterministic vectors.

    The vector depends on the text, so identical text gives identical vectors
    and different text does not — enough to test ordering and round-tripping
    without the real model.
    """

    def __init__(self, dimension: int = 8):
        self.dimension = dimension
        self.seen: list[str] = []

    def encode(self, texts, batch_size=32, convert_to_numpy=True,
               normalize_embeddings=True, show_progress_bar=False):
        self.seen.extend(texts)
        out = np.zeros((len(texts), self.dimension), dtype="float32")
        for row, text in enumerate(texts):
            for position, char in enumerate(text.encode("utf-8")):
                out[row, position % self.dimension] += char
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-12)
        return out


def make_chunk(chunk_id: str, text: str, **metadata) -> Chunk:
    defaults = dict(ad_number=chunk_id.split("::")[0], section="Applicability",
                    type_family="ATR 72", source_pdf="x.pdf")
    defaults.update(metadata)
    return Chunk(chunk_id=chunk_id, text=text, **defaults)


@pytest.fixture
def chunks():
    return [
        make_chunk("2010-0063-E::applicability",
                   "Applicability: ATR 72-212A aeroplanes, MSN 886, 897, 901."),
        make_chunk("2010-0063-E::reason",
                   "Reason: A rudder pedal rod was found broken in service.",
                   section="Reason"),
        make_chunk("2015-0084::applicability",
                   "Applicability: A320-211 aeroplanes, MSN 0001 to 0123.",
                   type_family="A320", ad_number="2015-0084"),
        make_chunk("2009-0141::applicability",
                   "Applicability: A319 aeroplanes, all serial numbers.",
                   type_family="A320", ad_number="2009-0141", superseded=True,
                   superseded_by="2010-0164"),
        make_chunk("MPM-AD::3.3",
                   "MPM-AD 3.3 Planning buffer: 15% for an Emergency AD.",
                   doc_type="policy", type_family="all", ad_number="MPM-AD",
                   section="Planning buffer"),
    ]


# --------------------------------------------------------------------------
# The e5 prefixes
# --------------------------------------------------------------------------

def test_indexing_uses_the_passage_prefix():
    encoder = StubEncoder()
    encode_passages(encoder, ["ATR 72 rudder pedal"])
    assert encoder.seen == [PASSAGE_PREFIX + "ATR 72 rudder pedal"]


def test_searching_uses_the_query_prefix():
    encoder = StubEncoder()
    encode_queries(encoder, ["ATR 72 rudder pedal"])
    assert encoder.seen == [QUERY_PREFIX + "ATR 72 rudder pedal"]


def test_the_two_prefixes_are_different():
    """e5 is asymmetric. Using one prefix for both does not raise — it just
    retrieves worse, which would surface at T-26 as an unexplained result."""
    assert QUERY_PREFIX != PASSAGE_PREFIX
    encoder = StubEncoder()
    passage = encode_passages(encoder, ["same text"])
    query = encode_queries(encoder, ["same text"])
    assert not np.allclose(passage, query)


def test_search_encodes_the_query_not_a_passage(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())
    loaded.search("rudder pedal", k=2)
    assert loaded._encoder.seen == [QUERY_PREFIX + "rudder pedal"]


# --------------------------------------------------------------------------
# Round-trip: a hit has to be traceable
# --------------------------------------------------------------------------

def test_vector_order_matches_chunk_order(chunks, tmp_path):
    """Row i of chunks.jsonl must be vector i. If these drift, every hit names
    the wrong AD — and nothing about the output looks wrong."""
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    rows = [json.loads(line) for line in
            (tmp_path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["chunk_id"] for r in rows] == [c.chunk_id for c in chunks]
    assert index.ntotal == len(chunks)


def test_records_survive_exotic_line_breaks_in_the_text(tmp_path):
    """JSONL must be split on \\n only.

    str.splitlines() also breaks on \\x85 (NEL), \\x0b, \\u2028 and others, which
    json.dumps(ensure_ascii=False) leaves unescaped. AD text extracted from PDFs
    contains \\x85, so splitlines() turned 164 records into 179 fragments and
    loading the index died with a JSONDecodeError.
    """
    nasty = [
        make_chunk("2024-0001::reason", "Reason: NEL\x85inside the text."),
        make_chunk("2024-0002::reason", "Reason: LS\u2028and PS\u2029here."),
        make_chunk("2024-0003::reason", "Reason: VT\x0band FF\x0cthere."),
    ]
    encoder = StubEncoder()
    index, manifest = build_index(nasty, encoder=encoder, show_progress=False)
    save_index(index, nasty, manifest, tmp_path)

    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())
    assert loaded.manifest.count == 3
    assert len(loaded._records) == index.ntotal


def test_the_chunks_file_uses_unix_newlines(chunks, tmp_path):
    """A reproducible build means a byte-identical file. On Windows the default
    newline translation would write \\r\\n."""
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    raw = (tmp_path / "chunks.jsonl").read_bytes()
    assert b"\r\n" not in raw


def test_a_hit_carries_its_provenance(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    hit = DenseIndex.load(tmp_path, encoder=StubEncoder()).search("anything", k=1)[0]
    assert hit.ad_number
    assert hit.metadata["source_pdf"]
    assert hit.chunk_id


def test_load_rejects_an_index_whose_chunks_do_not_match(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    # Drop a row: the index now has more vectors than chunks.
    path = tmp_path / "chunks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="out of step"):
        DenseIndex.load(tmp_path, encoder=StubEncoder())


# --------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------

def test_superseded_chunks_are_excluded_by_default(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)
    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())

    assert all(not h.metadata.get("superseded")
               for h in loaded.search("aeroplanes", k=5))
    ids = {h.chunk_id for h in loaded.search("aeroplanes", k=5,
                                             include_superseded=True)}
    assert "2009-0141::applicability" in ids


def test_a_type_filter_excludes_the_other_family(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)
    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())

    hits = loaded.search("aeroplanes", k=5, filters={"type_family": "ATR 72"})
    assert hits
    assert {h.metadata["type_family"] for h in hits} == {"ATR 72"}


def test_doc_type_separates_policy_from_directives(chunks, tmp_path):
    """One index holds both. doc_type is what keeps search_policy and
    search_directives from answering each other's questions."""
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)
    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())

    policy = loaded.search("planning buffer", k=5, filters={"doc_type": "policy"})
    assert [h.chunk_id for h in policy] == ["MPM-AD::3.3"]

    ads = loaded.search("planning buffer", k=5, filters={"doc_type": "ad"})
    assert all(h.metadata["doc_type"] == "ad" for h in ads)


def test_a_filter_accepts_several_values(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)
    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())

    hits = loaded.search("aeroplanes", k=5,
                         filters={"type_family": ["ATR 72", "all"]})
    assert {h.metadata["type_family"] for h in hits} <= {"ATR 72", "all"}


# --------------------------------------------------------------------------
# Staleness
# --------------------------------------------------------------------------

def test_corpus_hash_changes_with_the_text(chunks):
    before = corpus_hash(chunks)
    changed = [*chunks[:-1], make_chunk("MPM-AD::3.3", "different text",
                                        doc_type="policy")]
    assert corpus_hash(changed) != before
    assert corpus_hash(chunks) == before          # and it is stable


def test_a_rebuilt_corpus_is_detected_as_stale(chunks, tmp_path):
    """A boilerplate change rewrites chunk text. The index still loads, still
    searches, and is quietly wrong — the hash is the only thing that notices."""
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder, show_progress=False)
    save_index(index, chunks, manifest, tmp_path)
    loaded = DenseIndex.load(tmp_path, encoder=StubEncoder())

    assert not loaded.is_stale_for(chunks)
    assert loaded.is_stale_for([*chunks, make_chunk("2024-0001::reason", "new")])


def test_manifest_records_what_built_the_index(chunks, tmp_path):
    encoder = StubEncoder()
    index, manifest = build_index(chunks, encoder=encoder,
                                  model_name="stub-model", show_progress=False)
    save_index(index, chunks, manifest, tmp_path)

    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert stored["model"] == "stub-model"
    assert stored["count"] == len(chunks)
    assert stored["dimension"] == 8
    assert stored["normalised"] is True
    assert stored["corpus_hash"]


def test_building_an_empty_corpus_is_refused():
    with pytest.raises(ValueError, match="nothing to index"):
        build_index([], encoder=StubEncoder())


# --------------------------------------------------------------------------
# The real model, opt-in
# --------------------------------------------------------------------------

@slow
def test_e5_retrieves_a_known_item():
    """Known-item check with the real encoder: a query quoting an AD's own
    subject should return that AD's chunk first."""
    from advisor.retrieval.dense import build_index as real_build, load_encoder

    items = [
        make_chunk("2010-0063-E::reason",
                   "Reason: abnormal motion of the rudder pedal was observed, "
                   "one of the rudder pedal rods was found broken.",
                   section="Reason"),
        make_chunk("2015-0084::reason",
                   "Reason: cracks were found in the main landing gear support rib.",
                   section="Reason"),
        make_chunk("MPM-AD::3.3",
                   "Planning buffer: 15% of the interval for an Emergency AD.",
                   doc_type="policy", section="Planning buffer"),
    ]
    encoder = load_encoder()
    index, manifest = real_build(items, encoder=encoder, show_progress=False)
    dense = DenseIndex(index, [{"text": c.text, **c.metadata()} for c in items],
                       manifest, encoder)

    top = dense.search("broken rudder pedal rod", k=1)[0]
    assert top.chunk_id == "2010-0063-E::reason"

    top_policy = dense.search("what buffer applies to an emergency AD", k=1,
                              filters={"doc_type": "policy"})[0]
    assert top_policy.chunk_id == "MPM-AD::3.3"
