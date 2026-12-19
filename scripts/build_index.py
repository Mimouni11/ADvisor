#!/usr/bin/env python3
"""Build the dense FAISS index from the AD corpus and the policy manual.

The first run downloads intfloat/e5-base-v2 (~440 MB) and encodes 5,574 chunks
on CPU, which takes minutes rather than seconds. Smoke-test with --limit first.

Usage:
    python scripts/build_index.py --limit 20     # ~1 minute, proves the chain
    python scripts/build_index.py                # the whole corpus
    python scripts/build_index.py --check        # is the existing index stale?
    python scripts/build_index.py --search "rudder pedal rod inspection"
    python scripts/build_index.py --lexical      # BM25 only, seconds, no model
    python scripts/build_index.py --refresh-metadata   # rewrite metadata, keep vectors
    python scripts/build_index.py --search "A320-57-1193" --leg lexical
    python scripts/build_index.py --search "A320-57-1193" --leg both
    python scripts/build_index.py --search "A320-57-1193" --leg hybrid
    python scripts/build_index.py --search "A320-57-1193" --compare
    python scripts/build_index.py --search "planning buffer" --retriever --policy-only
    python scripts/build_index.py --search "rudder" --retriever --type "ATR 72"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.ingestion import (  # noqa: E402
    build_supersedure_map,
    chunk_document,
    chunk_policy,
    extract_ad_metadata,
    extract_policy_metadata,
    iter_ad_documents,
    iter_policy_documents,
)
from advisor.retrieval.dense import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_INDEX_DIR,
    MODEL_NAME,
    DenseIndex,
    build_index,
    save_index,
)


def gather_chunks(limit: int = 0) -> list:
    """Chunk the AD corpus and the policy, with metadata stamped on."""
    docs = list(iter_ad_documents(limit=limit))
    # The supersedure map is built from whatever is loaded. Under --limit it is
    # necessarily partial, so a limited index must not be treated as complete.
    supersedure = build_supersedure_map(docs)

    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc, metadata=extract_ad_metadata(doc, supersedure)))
    for policy in iter_policy_documents():
        chunks.extend(chunk_policy(policy, metadata=extract_policy_metadata(policy)))
    return chunks


def show_fused(rank, hit, needle: str = "") -> None:
    """Print a fused hit with the per-leg ranks that produced it."""
    legs = ", ".join(f"{name}#{position}" for name, position in sorted(hit.legs.items()))
    flag = " [SUPERSEDED]" if hit.metadata.get("superseded") else ""
    if needle and needle in hit.text.lower():
        flag += "  <-- contains"
    print(f"{rank}. {hit.score:.5f}  {hit.chunk_id}  "
          f"[{hit.metadata.get('type_family', '?')}] {hit.section}{flag}")
    print(f"    found by: {legs}")
    print(f"    {hit.text[:180].strip()}")
    print()


def refresh_metadata(index_dir: Path) -> int:
    """Rewrite the chunk records without re-encoding anything.

    A metadata field added after the index was built leaves the vectors valid --
    the chunk text did not change -- but the stored records stale. Re-encoding
    5,574 chunks to add a column would cost 21 minutes for nothing.

    The chunk ids and their order are checked against what the vectors were
    built from. If those differ, the text changed too and only a real rebuild
    will do: writing new metadata against old vectors would silently attach
    every hit to the wrong passage.
    """
    from advisor.retrieval.dense import (  # noqa: PLC0415
        CHUNKS_FILE, MANIFEST_FILE, corpus_hash)
    from advisor.retrieval.lexical import LexicalIndex  # noqa: PLC0415

    index_dir = Path(index_dir)
    stored_path = index_dir / CHUNKS_FILE
    if not stored_path.exists():
        print(f"no index at {index_dir} -- nothing to refresh")
        return 1

    raw = stored_path.read_text(encoding="utf-8")
    stored = [json.loads(line) for line in raw.split("\n") if line.strip()]
    print(f"re-chunking to refresh {len(stored)} records ...")
    chunks = gather_chunks()

    if len(chunks) != len(stored):
        print(f"chunk count changed ({len(stored)} -> {len(chunks)}): "
              f"the corpus itself changed, so rebuild")
        return 1

    old_ids = [r.get("chunk_id") for r in stored]
    new_ids = [c.chunk_id for c in chunks]
    if old_ids != new_ids:
        at = next(i for i, (a, b) in enumerate(zip(old_ids, new_ids)) if a != b)
        print(f"chunk ids differ from position {at} "
              f"({old_ids[at]} -> {new_ids[at]}): rebuild")
        return 1

    manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if corpus_hash(chunks) != manifest["corpus_hash"]:
        print("chunk text changed, so the vectors are stale too: rebuild")
        return 1

    added = sorted(set(chunks[0].metadata()) - set(stored[0]))
    with stored_path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(
                {"text": chunk.text, **chunk.metadata()}, ensure_ascii=False))
            handle.write("\n")
    print(f"refreshed {len(chunks)} records, vectors untouched")
    if added:
        print(f"  new fields: {', '.join(added)}")

    lexical = LexicalIndex.build_from_index(index_dir)
    lexical.save()
    print(f"  BM25 rebuilt over the same {lexical.manifest.count} documents")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="index only the first N ADs (smoke test)")
    ap.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--device", default=None, help="cpu, cuda; default auto")
    ap.add_argument("--check", action="store_true",
                    help="report whether the existing index matches the corpus")
    ap.add_argument("--search", metavar="QUERY",
                    help="search the existing index and print the top hits")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--include-superseded", action="store_true")
    ap.add_argument("--lexical", action="store_true",
                    help="build only the BM25 index (seconds, no model)")
    ap.add_argument("--leg", choices=("dense", "lexical", "both", "hybrid"),
                    default="dense", help="which leg to search")
    ap.add_argument("--compare", action="store_true",
                    help="fused result side by side with each leg alone")
    ap.add_argument("--rrf-k", type=int, default=None,
                    help="RRF k: small favours a confident single leg, large averages")
    ap.add_argument("--depth", type=int, default=None,
                    help="candidates taken from each leg before fusing")
    ap.add_argument("--weight-lexical", type=float, default=1.0)
    ap.add_argument("--weight-dense", type=float, default=1.0)
    ap.add_argument("--contains", metavar="TEXT", default=None,
                    help="mark hits whose text contains TEXT, and report precision")
    ap.add_argument("--rerank", action="store_true",
                    help="cross-encoder rerank the fused candidates")
    ap.add_argument("--pool", type=int, default=None,
                    help="candidates handed to the reranker")
    ap.add_argument("--retriever", action="store_true",
                    help="search through the one retrieval interface the tools use")
    ap.add_argument("--type", dest="aircraft_type", default=None,
                    help="aircraft type filter, e.g. \"ATR 72\"")
    ap.add_argument("--target", default=None,
                    help="aircraft | engine | propeller | appliance")
    ap.add_argument("--policy-only", action="store_true")
    ap.add_argument("--directives-only", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--refresh-metadata", action="store_true",
                    help="rewrite chunk metadata without re-encoding")
    args = ap.parse_args()

    if args.refresh_metadata:
        return refresh_metadata(args.index_dir)

    if args.lexical:
        from advisor.retrieval.lexical import LexicalIndex  # noqa: PLC0415

        print("building BM25 from the chunk records the dense build wrote ...")
        started = time.time()
        lexical = LexicalIndex.build_from_index(args.index_dir)
        out = lexical.save()
        print(f"  {lexical.manifest.count} documents in {time.time() - started:.1f}s")
        print(f"  written to {out}")
        return 0

    if args.search and args.retriever:
        from advisor.retrieval.retriever import FilterError, Retriever  # noqa: PLC0415

        retriever = Retriever(args.index_dir, rerank=not args.no_rerank,
                              pool=args.pool)
        doc_type = ("policy" if args.policy_only
                    else "ad" if args.directives_only else None)
        try:
            results = retriever.search(
                args.search, k=args.k, aircraft_type=args.aircraft_type,
                target=args.target, doc_type=doc_type,
                include_superseded=args.include_superseded)
        except FilterError as error:
            print(f"filter rejected: {error}")
            return 2

        if not results:
            print("no results")
            return 0
        for found in results:
            print(f"{found.rank}. {found.score:8.4f}  {found.citation}")
            if found.label:
                print(f"    !! {found.label}")
            print(f"    {found.chunk_id}  [{found.metadata.get('type_family','?')}]")
            print(f"    {found.text[:180].strip()}")
            print()
        return 0

    if args.search and (args.compare or args.leg == "hybrid"):
        from advisor.retrieval.fusion import HybridRetriever  # noqa: PLC0415

        from advisor.retrieval.fusion import DEFAULT_DEPTH, DEFAULT_RRF_K  # noqa: PLC0415

        hybrid = HybridRetriever.load(
            args.index_dir,
            k=args.rrf_k if args.rrf_k is not None else DEFAULT_RRF_K,
            depth=args.depth if args.depth is not None else DEFAULT_DEPTH,
            weights={"dense": args.weight_dense, "lexical": args.weight_lexical})
        print(f"RRF k={hybrid.k}  depth={hybrid.depth}  weights={hybrid.weights}")
        needle = (args.contains or "").lower()

        def tally(label, hits):
            if not needle:
                return
            n = sum(1 for x in hits if needle in x.text.lower())
            print(f"    [{label}: {n}/{len(hits)} contain {args.contains!r}]")
        if args.rerank:
            import time as _time  # noqa: PLC0415

            from advisor.retrieval.rerank import (  # noqa: PLC0415
                DEFAULT_POOL, CrossEncoderReranker)

            pool = args.pool or DEFAULT_POOL
            reranker = CrossEncoderReranker(pool=pool)
            fused = hybrid.search(args.search, k=pool,
                                  include_superseded=args.include_superseded)
            reranker.model                      # load before timing
            started = _time.time()
            hits = reranker.rerank(args.search, fused, top_n=args.k, pool=pool)
            elapsed = _time.time() - started

            print(f"--- reranked (pool {pool}, {elapsed * 1000:.0f} ms) ---")
            for hit in hits:
                legs = ", ".join(f"{n}#{r}" for n, r in sorted(hit.legs.items()))
                mark = ""
                if needle and needle in hit.text.lower():
                    mark = "  <-- contains"
                arrow = f"fused#{hit.fused_rank}"
                if hit.moved:
                    arrow += f" ({hit.moved:+d})"
                print(f"{hit.rank}. {hit.score:8.4f}  {hit.chunk_id}  "
                      f"[{arrow}]{mark}")
                print(f"    found by: {legs}")
                print(f"    {hit.text[:180].strip()}")
                print()
            tally("reranked", hits)
            print()
            print("--- fused, before reranking ---")
            for rank, hit in enumerate(fused[:args.k], 1):
                mark = ""
                if needle and needle in hit.text.lower():
                    mark = "  <-- contains"
                print(f"{rank}. {hit.score:.5f}  {hit.chunk_id}{mark}")
            tally("fused", fused[:args.k])
            return 0

        if not args.compare:
            hits = hybrid.search(args.search, k=args.k,
                                 include_superseded=args.include_superseded)
            for rank, hit in enumerate(hits, 1):
                show_fused(rank, hit, needle)
            tally("fused", hits)
            return 0

        report = hybrid.explain(args.search, k=args.k,
                                include_superseded=args.include_superseded)
        print("--- fused (RRF) ---")
        for rank, hit in enumerate(report["fused"], 1):
            show_fused(rank, hit, needle)
        tally("fused", report["fused"])
        print()
        for name, hits in report["legs"].items():
            print(f"--- {name} alone ---")
            for rank, hit in enumerate(hits, 1):
                mark = ""
                if needle:
                    mark = "  <-- contains" if needle in hit.text.lower() else ""
                print(f"{rank}. {hit.score:8.4f}  {hit.chunk_id}{mark}")
            tally(name, hits)
            print()
        return 0

    if args.search:
        legs = []
        if args.leg in ("dense", "both"):
            legs.append(("dense", DenseIndex.load(args.index_dir)))
        if args.leg in ("lexical", "both"):
            from advisor.retrieval.lexical import LexicalIndex  # noqa: PLC0415
            legs.append(("lexical", LexicalIndex.load(index_dir=args.index_dir)))

        for name, index in legs:
            print(f"--- {name} ---")
            hits = index.search(args.search, k=args.k,
                                include_superseded=args.include_superseded)
            if not hits:
                print("no hits\n")
                continue
            for rank, hit in enumerate(hits, 1):
                flag = " [SUPERSEDED]" if hit.metadata.get("superseded") else ""
                print(f"{rank}. {hit.score:.4f}  {hit.chunk_id}  "
                      f"[{hit.metadata.get('type_family', '?')}] "
                      f"{hit.section}{flag}")
                print(f"    {hit.text[:200].strip()}\n")
        return 0

    if args.check:
        index = DenseIndex.load(args.index_dir)
        chunks = gather_chunks()
        stale = index.is_stale_for(chunks)
        print(f"index:  {index.manifest.count} vectors, model {index.manifest.model}")
        print(f"built:  {index.manifest.built_at}")
        print(f"corpus: {len(chunks)} chunks now")
        print("STALE — rebuild" if stale else "up to date")
        return 1 if stale else 0

    print(f"chunking{' (limit %d ADs)' % args.limit if args.limit else ''} ...")
    chunks = gather_chunks(args.limit)
    print(f"  {len(chunks)} chunks")

    # Load the model outside the timer. The first run downloads ~440 MB, which
    # would otherwise be reported as encoding time — 651s for 164 chunks, when
    # the encoding itself took 25.
    from advisor.retrieval.dense import load_encoder  # noqa: PLC0415

    print(f"loading {args.model} ...")
    loading = time.time()
    encoder = load_encoder(args.model, device=args.device)
    print(f"  ready in {time.time() - loading:.1f}s")

    # Measured on the full corpus: 5,574 chunks in 1,264s. A --limit run looks
    # faster (6.9/s) because the first ADs chunk shorter than average; the whole
    # corpus is the honest number.
    rate = 4.4          # chunks/s on CPU, batch 32
    print(f"encoding {len(chunks)} chunks "
          f"(~{len(chunks) / rate / 60:.0f} min at ~{rate:.0f}/s on CPU) ...")
    started = time.time()
    index, manifest = build_index(chunks, encoder=encoder, model_name=args.model,
                                  batch_size=args.batch_size)
    elapsed = time.time() - started

    out = save_index(index, chunks, manifest, args.index_dir)
    print(f"  {manifest.count} vectors, dim {manifest.dimension}, "
          f"{elapsed:.1f}s ({manifest.count / max(elapsed, 0.001):.1f} chunks/s)")
    print(f"  written to {out}")

    # BM25 takes seconds and must index the same chunks, so it is built here
    # rather than left as a separate step someone can forget.
    from advisor.retrieval.lexical import LexicalIndex  # noqa: PLC0415

    started = time.time()
    lexical = LexicalIndex.build_from_index(args.index_dir)
    lexical_out = lexical.save()
    print(f"  BM25: {lexical.manifest.count} documents in "
          f"{time.time() - started:.1f}s, written to {lexical_out}")
    if args.limit:
        print("  NOTE: partial index (--limit). Supersedure links are incomplete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
