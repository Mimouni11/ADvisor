#!/usr/bin/env python3
"""Chunk the AD corpus and report what came out. No index is built here.

Usage:
    python scripts/inspect_chunks.py                 # whole corpus
    python scripts/inspect_chunks.py --limit 20      # quick look
    python scripts/inspect_chunks.py --show 2020-0227R1   # dump one AD's chunks
    python scripts/inspect_chunks.py --no-cache      # force re-parsing the PDFs
    python scripts/inspect_chunks.py --policy        # the policy manual instead
    python scripts/inspect_chunks.py --metadata      # field coverage across the corpus
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.ingestion.chunker import DEFAULT_MAX_CHARS, chunk_document  # noqa: E402
from advisor.ingestion.loaders import iter_ad_documents  # noqa: E402
from advisor.ingestion.policy import chunk_policy, iter_policy_documents  # noqa: E402


def show_policy(max_chars: int) -> int:
    """Dump the policy manual's chunks. Short enough to print whole."""
    for doc in iter_policy_documents():
        chunks = chunk_policy(doc, max_chars=max_chars)
        print(f"{doc.doc_id} rev {doc.revision} (effective {doc.effective_date}) "
              f"— {len(chunks)} chunks\n")
        for c in chunks:
            procedure = c.extras.get("procedure", "")
            print(f"--- {c.chunk_id}  ({len(c.text)} chars"
                  f"{', ' + procedure if procedure else ''})")
            print(c.text.strip()[:400], "\n")
    return 0


def show_metadata(limit: int) -> int:
    """Report per-field extraction coverage. Coverage measured, not assumed."""
    from advisor.ingestion.metadata import (  # noqa: PLC0415
        build_supersedure_map, extract_ad_metadata)

    docs = list(iter_ad_documents(limit=limit))
    supersedure = build_supersedure_map(docs)
    metas = [extract_ad_metadata(d, supersedure) for d in docs]
    total = len(metas) or 1

    print(f"{total} ADs, supersedure map {len(supersedure)} entries\n")
    for name in ("ata_chapter", "effective_date", "revision", "superseded_by"):
        filled = sum(1 for m in metas if getattr(m, name))
        print(f"  {name:<16} {filled:>4}  ({filled / total:.0%})")
    print(f"  {'emergency':<16} {sum(1 for m in metas if m.emergency):>4}")

    print("\n  target")
    for value, count in Counter(m.target for m in metas).most_common():
        print(f"    {value:<14} {count:>4}  ({count / total:.0%})")

    superseded = [m for m in metas if m.superseded]
    named = [m for m in superseded if m.superseded_by]
    if superseded:
        print(f"\n  superseded ADs {len(superseded)}, replacement named for "
              f"{len(named)} ({len(named) / len(superseded):.0%}); the rest point "
              f"outside the corpus")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--show", metavar="AD_NUMBER",
                    help="print every chunk of one AD and stop")
    ap.add_argument("--policy", action="store_true",
                    help="chunk the policy manual instead of the AD corpus")
    ap.add_argument("--metadata", action="store_true",
                    help="report metadata field coverage and stop")
    args = ap.parse_args()

    if args.policy:
        return show_policy(args.max_chars)
    if args.metadata:
        return show_metadata(args.limit)

    docs = iter_ad_documents(use_cache=not args.no_cache, limit=args.limit)

    if args.show:
        for doc in docs:
            if doc.ad_number != args.show:
                continue
            chunks = chunk_document(doc, max_chars=args.max_chars)
            print(f"AD {doc.ad_number} [{doc.type_family}] "
                  f"{'cached' if doc.from_cache else 'parsed'} — "
                  f"{len(chunks)} chunks\n")
            for c in chunks:
                head = f"--- {c.chunk_id}  ({len(c.text)} chars"
                head += f", part {c.part}/{c.part_count})" if c.is_split else ")"
                print(head)
                print(c.text[:700])
                print()
            return 0
        print(f"AD {args.show} not found", file=sys.stderr)
        return 1

    sections: Counter[str] = Counter()
    sizes: list[int] = []
    per_doc: list[int] = []
    families: Counter[str] = Counter()
    cached = parsed = 0
    missing_applicability = 0
    docs_seen = 0

    for doc in docs:
        docs_seen += 1
        cached, parsed = (cached + 1, parsed) if doc.from_cache else (cached, parsed + 1)
        chunks = chunk_document(doc, max_chars=args.max_chars)
        per_doc.append(len(chunks))
        families[doc.type_family] += 1
        names = {c.section for c in chunks}
        if "Applicability" not in names:
            missing_applicability += 1
        for c in chunks:
            sections[c.section] += 1
            sizes.append(len(c.text))
        if docs_seen % 150 == 0:
            print(f"  {docs_seen} ADs ...")

    if not sizes:
        print("no chunks produced", file=sys.stderr)
        return 1

    oversize = sum(1 for s in sizes if s > args.max_chars)
    print(f"\nADs chunked .............. {docs_seen}  "
          f"({cached} from cache, {parsed} parsed from PDF)")
    print(f"by family ................ "
          f"{', '.join(f'{k}: {v}' for k, v in families.most_common())}")
    print(f"chunks ................... {len(sizes)}")
    print(f"chunks per AD ............ "
          f"mean {statistics.mean(per_doc):.1f}, median {statistics.median(per_doc):.0f}, "
          f"max {max(per_doc)}")
    print(f"chunk size (chars) ....... "
          f"mean {statistics.mean(sizes):.0f}, median {statistics.median(sizes):.0f}, "
          f"max {max(sizes)}")
    print(f"over --max-chars ......... {oversize} "
          f"({100 * oversize / len(sizes):.1f}%)")
    print(f"ADs with no Applicability chunk: {missing_applicability}")
    print("\nsections found:")
    for name, n in sections.most_common():
        print(f"  {n:>6}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
