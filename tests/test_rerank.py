"""Cross-encoder reranking.

The arithmetic runs against a stub model, because what matters here is that the
reranker replaces the ordering, keeps provenance and respects the pool cut —
none of which is the model's behaviour. The slow tests ask the question this
step exists to answer: does reranking improve, preserve or undo what fusion
produced?
"""

from __future__ import annotations

from pathlib import Path

import pytest

from advisor.retrieval.dense import CHUNKS_FILE, DEFAULT_INDEX_DIR
from advisor.retrieval.fusion import FusedHit, HybridRetriever
from advisor.retrieval.rerank import CrossEncoderReranker, RerankedHit

slow = pytest.mark.slow


class StubModel:
    """Scores a pair by how many query words appear in the passage."""

    def __init__(self):
        self.seen: list[tuple[str, str]] = []

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        self.seen.extend(pairs)
        out = []
        for query, passage in pairs:
            words = set(query.lower().split())
            out.append(sum(1.0 for w in words if w in passage.lower()))
        return out


def fused(chunk_id: str, text: str, score: float = 0.01, **kw) -> FusedHit:
    meta = {"chunk_id": chunk_id, "ad_number": chunk_id.split("::")[0],
            "section": "Reason", "superseded": False}
    meta.update(kw.pop("metadata", {}))
    return FusedHit(chunk_id=chunk_id, text=text, score=score, metadata=meta,
                    legs=kw.pop("legs", {"dense": 1}),
                    leg_scores=kw.pop("leg_scores", {"dense": 0.8}))


def test_reranking_replaces_the_order_rather_than_adjusting_it():
    """The cross-encoder rescores from scratch. Nothing upstream survives into
    the final order — which is exactly why T-23b's pin comes after this step."""
    candidates = [
        fused("a::x", "unrelated text about landing gear", score=0.99),
        fused("b::x", "rudder pedal rod inspection required", score=0.01),
    ]
    out = CrossEncoderReranker(model=StubModel()).rerank(
        "rudder pedal rod", candidates, top_n=2)

    assert [h.chunk_id for h in out] == ["b::x", "a::x"]
    assert out[0].fused_rank == 2          # it was second before reranking
    assert out[0].rank == 1


def test_provenance_survives_reranking():
    """A reordering has to be explainable: which legs found it, where fusion
    had it, and how far the reranker moved it."""
    candidates = [
        fused("a::x", "nothing relevant"),
        fused("b::x", "rudder pedal rod", legs={"lexical": 1},
              leg_scores={"lexical": 20.1}),
    ]
    top = CrossEncoderReranker(model=StubModel()).rerank(
        "rudder pedal rod", candidates, top_n=1)[0]

    assert isinstance(top, RerankedHit)
    assert top.legs == {"lexical": 1}
    assert top.leg_scores == {"lexical": 20.1}
    assert top.fused_rank == 2
    assert top.moved == 1                  # promoted one place
    assert top.ad_number == "b"


def test_candidates_below_the_pool_cut_are_never_scored():
    """Reranking cannot recover what fusion did not deliver. Recall is the
    fusion step's job; this step only reorders what it is given."""
    model = StubModel()
    candidates = [fused(f"{i}::x", "filler") for i in range(10)]
    candidates.append(fused("gold::x", "rudder pedal rod"))

    out = CrossEncoderReranker(model=model).rerank(
        "rudder pedal rod", candidates, top_n=5, pool=5)

    assert len(model.seen) == 5
    assert "gold::x" not in [h.chunk_id for h in out]


def test_pool_and_top_n_are_independent():
    model = StubModel()
    candidates = [fused(f"{i:02d}::x", f"passage {i} rudder") for i in range(30)]
    out = CrossEncoderReranker(model=model).rerank(
        "rudder", candidates, top_n=3, pool=20)

    assert len(model.seen) == 20
    assert len(out) == 3


def test_the_query_is_paired_with_every_candidate():
    model = StubModel()
    candidates = [fused("a::x", "alpha"), fused("b::x", "beta")]
    CrossEncoderReranker(model=model).rerank("my query", candidates, top_n=2)
    assert model.seen == [("my query", "alpha"), ("my query", "beta")]


def test_reranking_nothing_gives_nothing():
    assert CrossEncoderReranker(model=StubModel()).rerank("q", [], top_n=5) == []


def test_ties_are_broken_deterministically():
    candidates = [fused("z::x", "same text"), fused("a::x", "same text")]
    out = CrossEncoderReranker(model=StubModel()).rerank("same", candidates, top_n=2)
    assert [h.chunk_id for h in out] == ["a::x", "z::x"]


def test_ranks_are_assigned_from_one():
    candidates = [fused(f"{i}::x", f"rudder {i}") for i in range(4)]
    out = CrossEncoderReranker(model=StubModel()).rerank("rudder", candidates, top_n=4)
    assert [h.rank for h in out] == [1, 2, 3, 4]


def test_the_model_is_not_loaded_until_it_is_used():
    """Importing the reranker must not pull in torch and a 90 MB download."""
    reranker = CrossEncoderReranker(model_name="does-not-exist")
    assert reranker._model is None


# --------------------------------------------------------------------------
# Against the real index and the real model
# --------------------------------------------------------------------------

def _index_exists() -> bool:
    return (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists()


def _rank_of(hits, chunk_id: str) -> int:
    ids = [h.chunk_id for h in hits]
    return ids.index(chunk_id) + 1 if chunk_id in ids else 999


@slow
@pytest.mark.parametrize("query,best", [
    ("broken rudder pedal rod",
     "2010-0063-E::required-action-s-and-compliance-time-s-p1"),
    ("what buffer applies to an emergency AD", "MPM-AD::3.3"),
])
def test_reranking_preserves_what_fusion_got_right(query, best):
    """Where fusion already put the answer first, reranking must not undo it."""
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    out = HybridRetriever.load().search_reranked(
        query, top_n=5, include_superseded=True)
    assert _rank_of(out, best) <= 3, f"{best} fell to {_rank_of(out, best)}"


@slow
def test_what_reranking_does_to_an_exact_reference_query():
    """The measurement T-23b's design hinges on.

    Fusion delivers A320-57-1193's correct chunk into the pool at rank 3, and
    the top of that pool does not contain the reference. ms-marco was trained on
    web search, where nothing turns on a 12-character part number, so it has no
    reason to treat the identifier as decisive.

    This test records what actually happens rather than asserting a hope: if the
    reranker promotes the chunk, T-23b's pin is cheap insurance; if it buries
    it, the pin is load-bearing. Either way the pool must still contain it,
    because nothing after this step can recover what reranking dropped.
    """
    if not _index_exists():
        pytest.skip("no built index — run scripts/build_index.py")

    query = "A320-57-1193"
    hybrid = HybridRetriever.load()
    pool = hybrid.search(query, k=20, include_superseded=True)
    assert any(query.lower() in h.text.lower() for h in pool), \
        "fusion failed to deliver the reference into the pool"

    out = hybrid.search_reranked(query, top_n=10, include_superseded=True)
    assert out, "reranking returned nothing"
    assert any(query.lower() in h.text.lower() for h in out), (
        "the cross-encoder dropped every chunk containing the reference — "
        "T-23b's pin is load-bearing, not insurance")
