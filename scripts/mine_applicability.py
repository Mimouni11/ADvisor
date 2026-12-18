#!/usr/bin/env python3
"""Find AD applicability clauses concrete enough to anchor the synthetic fleet.

The fleet (T-15) is only useful if its MSNs sit inside some real applicability
clauses and outside others. This reads the Applicability paragraph of every
EASA-format AD and keeps the ones that name specific serial numbers, serial
ranges, modifications or Service Bulletin exclusions — the clauses a test query
can be built on.

Reads the text cache written by extract_sb_references.py; falls back to parsing
the PDF when a file is not cached yet.

Output, under --out (default data/fleet/):
  applicability_candidates.csv  one row per usable AD: models named, MSNs or
                                ranges, any mod/SB exclusion, and the clause text
  applicability_report.md       a short readable summary to pick from

Usage:
    python scripts/mine_applicability.py
    python scripts/mine_applicability.py --limit 50     # quick trial
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# The Applicability paragraph runs until the next titled section.
RE_APPLICABILITY = re.compile(
    r"Applicability:?\s*(.{20,2500}?)"
    r"(?=\s(?:Definitions|Reason|Required Action|Ref\. Publications|Remarks|"
    r"Compliance|Effective Date|Note:)\s*:?)",
    re.I | re.S,
)

# "MSN 886, 897, 901" / "manufacturer serial numbers (MSN) 1234 and 1250"
RE_MSN_LIST = re.compile(
    r"(?:MSN|manufacturer serial numbers?|serial numbers?)\s*(?:\(MSN\))?\s*"
    r"((?:\d{1,5}\s*(?:,|and|&|through|to|up to)?\s*){1,40})",
    re.I,
)
RE_RANGE = re.compile(
    r"\b(\d{1,5})\s*(?:through|to|up to|-|–)\s*(\d{1,5})\b"
)
RE_ALL_MSN = re.compile(r"all\s+(?:manufacturer\s+)?(?:serial numbers?|MSN)", re.I)

RE_MODEL = re.compile(
    r"\b(ATR\s?42-\d{3}|ATR\s?72-\d{3}[A-Z]?|A3(?:18|19|20|21)-\d{3}[A-Z]?"
    r"|A3(?:18|19|20|21))\b"
)
RE_MOD = re.compile(r"\bmod(?:ification)?\s*\(?mod\)?\s*(\d{4,6})\b|\bmod\s+(\d{4,6})\b", re.I)
RE_SB_IN_CLAUSE = re.compile(
    r"\b((?:ATR\s?42|ATR\s?72|A3\d{2})-\d{2}[A-Z]?-?\d{3,4})\b"
)
RE_EXCLUSION = re.compile(
    r"(has been embodied|have been embodied|except those|other than those"
    r"|excluding|not embodied|unless)", re.I
)


@dataclass
class Candidate:
    ad_number: str
    type_dir: str
    models: list[str] = field(default_factory=list)
    msns: list[str] = field(default_factory=list)
    ranges: list[str] = field(default_factory=list)
    all_msn: bool = False
    mods: list[str] = field(default_factory=list)
    sbs: list[str] = field(default_factory=list)
    has_exclusion: bool = False
    clause: str = ""

    @property
    def usefulness(self) -> int:
        """Higher = better anchor for the fleet and the test set."""
        score = 0
        if self.msns:
            score += 4                      # explicit list: exact in/out pairs
        if self.ranges:
            score += 3                      # a range gives in/out by arithmetic
        if self.mods or self.sbs:
            score += 3                      # embodiment exclusion -> sequential query
        if self.has_exclusion:
            score += 1
        if self.all_msn and not (self.msns or self.ranges):
            score -= 2                      # applies to everything: weak anchor
        return score


def load_text(pdf: Path, cache: Path) -> str:
    cached = cache / (pdf.stem + ".txt")
    if cached.exists():
        return cached.read_text(encoding="utf-8", errors="replace")
    try:
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    except Exception:
        return ""


def parse_msn_list(blob: str) -> list[str]:
    nums = re.findall(r"\b\d{1,5}\b", blob)
    # Drop values that are obviously not serials (years, ATA chapters).
    return [n for n in nums if 1 <= int(n) <= 20000 and not (1900 <= int(n) <= 2100)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ad-dirs", nargs="+", type=Path,
                    default=[Path("data/raw/ad/atr72"), Path("data/raw/ad/a320")])
    ap.add_argument("--cache", type=Path, default=Path("data/processed/text"))
    ap.add_argument("--out", type=Path, default=Path("data/fleet"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pdfs: list[tuple[Path, str]] = []
    for d in args.ad_dirs:
        if not d.exists():
            print(f"missing: {d}", file=sys.stderr)
            continue
        pdfs += [(f, d.name) for f in sorted(d.glob("*.pdf"))
                 if re.match(r"^\d{4}-\d{4}", f.name)]
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print("no EASA-format ADs found", file=sys.stderr)
        return 1

    print(f"reading {len(pdfs)} ADs")
    seen: dict[str, Candidate] = {}
    no_clause = 0

    for n, (pdf, type_dir) in enumerate(pdfs, 1):
        ad_number = pdf.name.split("__")[0]
        if ad_number in seen:
            continue
        text = load_text(pdf, args.cache)
        if not text:
            continue
        flat = re.sub(r"\s+", " ", text)
        m = RE_APPLICABILITY.search(flat)
        if not m:
            no_clause += 1
            continue
        clause = m.group(1).strip()

        c = Candidate(ad_number=ad_number, type_dir=type_dir, clause=clause)
        c.models = sorted({re.sub(r"\s+", " ", x) for x in RE_MODEL.findall(clause)})
        c.all_msn = bool(RE_ALL_MSN.search(clause))
        for lm in RE_MSN_LIST.finditer(clause):
            c.msns += parse_msn_list(lm.group(1))
        c.msns = sorted(set(c.msns), key=int)[:40]
        c.ranges = [f"{a}-{b}" for a, b in RE_RANGE.findall(clause)
                    if int(a) < int(b) <= 20000]
        c.mods = sorted({g1 or g2 for g1, g2 in RE_MOD.findall(clause)})
        c.sbs = sorted({re.sub(r"\s+", "", s) for s in RE_SB_IN_CLAUSE.findall(clause)})
        c.has_exclusion = bool(RE_EXCLUSION.search(clause))
        seen[ad_number] = c

        if n % 150 == 0:
            print(f"  {n}/{len(pdfs)}")

    ranked = sorted(seen.values(), key=lambda c: (-c.usefulness, c.ad_number))
    useful = [c for c in ranked if c.usefulness >= 3]

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "applicability_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ad_number", "type", "score", "models", "msns", "ranges",
                    "all_msn", "mods", "sbs_in_clause", "has_exclusion", "clause"])
        for c in useful:
            w.writerow([c.ad_number, c.type_dir, c.usefulness, ";".join(c.models),
                        ";".join(c.msns), ";".join(c.ranges), c.all_msn,
                        ";".join(c.mods), ";".join(c.sbs), c.has_exclusion,
                        c.clause[:900]])

    md = args.out / "applicability_report.md"
    with md.open("w", encoding="utf-8") as fh:
        fh.write("# Applicability clauses usable as fleet anchors\n\n")
        fh.write(f"Scanned {len(seen)} ADs; {len(useful)} carry a concrete clause.\n\n")
        for label, want in (("ATR 72 / ATR 42", "atr72"), ("A320 family", "a320")):
            group = [c for c in useful if c.type_dir == want][:12]
            fh.write(f"\n## {label}\n\n")
            for c in group:
                fh.write(f"### AD {c.ad_number}  (score {c.usefulness})\n\n")
                if c.models:
                    fh.write(f"- **Models:** {', '.join(c.models)}\n")
                if c.msns:
                    fh.write(f"- **MSNs named:** {', '.join(c.msns)}\n")
                if c.ranges:
                    fh.write(f"- **Ranges:** {', '.join(c.ranges)}\n")
                if c.mods:
                    fh.write(f"- **Mods:** {', '.join(c.mods)}\n")
                if c.sbs:
                    fh.write(f"- **SBs in clause:** {', '.join(c.sbs)}\n")
                fh.write(f"\n> {c.clause[:600]}\n\n")

    with_msn = [c for c in useful if c.msns]
    with_mod_sb = [c for c in useful if c.mods or c.sbs]
    print(f"\nADs with a parsed Applicability clause .: {len(seen)}")
    print(f"  no clause found ....................: {no_clause}")
    print(f"usable anchors (score >= 3) ..........: {len(useful)}")
    print(f"  naming explicit MSNs ...............: {len(with_msn)}")
    print(f"  with a mod or SB exclusion .........: {len(with_mod_sb)}")
    print(f"\n  {csv_path}\n  {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
