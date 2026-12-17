#!/usr/bin/env python3
"""Inventory the Service Bulletins referenced by the AD corpus.

ATR and Airbus Service Bulletins are proprietary and cannot be downloaded. The AD
text quotes them, though: what the SB instructs, and — crucially — whether having
embodied it exempts an aircraft from the AD. This script mines that.

Outputs, under --out (default data/raw/sb/):
  sb_inventory.csv   one row per distinct SB reference: how many ADs cite it, which
                     aircraft family, ATA chapter, whether any citing AD ties an
                     exemption to it, and how much quoted text exists
  sb_contexts.jsonl  every citation with its surrounding text, for later chunking
  sb_gaps.csv        SBs that need a synthetic stand-in (input to T-12)

Extracted PDF text is cached under data/processed/text/ so re-runs are fast and
T-20 can reuse it.

Usage:
    python scripts/extract_sb_references.py
    python scripts/extract_sb_references.py --limit 50          # quick trial
    python scripts/extract_sb_references.py --limit 50          # quick trial
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# --- SB reference shapes seen in the corpus ---------------------------------
# Airframe SBs: ATR72-26-1027, ATR42-26-0031, A320-27-1114, A300-57-0249
# Alert SBs:    A300-57A0248, A310-57A2088   (letter replaces the second dash)
RE_AIRFRAME = re.compile(
    r"\b(ATR\s?42|ATR\s?72|A3\d{2})-(\d{2})[A-Z]?-?(\d{3,4})\b"
)
# Component / vendor SBs, only when introduced by an SB keyword:
# 536-25-003, 631-32-295, 940-0351-34-0005, CFM56-5B 73-0222, XXCXX-35-001
RE_AFTER_KEYWORD = re.compile(
    r"(?:Service\s+Bulletin|\bSB|\bASB)\s*(?:\((?:SB|ASB)\))?\s*"
    r"(?:No\.?\s*)?([A-Z0-9][A-Z0-9\-]{2,}(?:\s?\d{2}-\d{3,4})?)",
    re.I,
)

# Wording that shows the AD says what the SB actually instructs, rather than listing
# its number in a reference table. This is what makes an SB usable as a stand-in.
RE_INSTRUCTION = re.compile(
    r"(to provide (?:inspection|replacement|modification|repair)[^.]{0,60}instructions"
    r"|provides? instructions"
    r"|in accordance with the instructions of"
    r"|accomplish(?:ment)? (?:of )?(?:the )?(?:actions|instructions|inspection)"
    r"|inspect[^.]{0,60}in accordance with"
    r"|replace[^.]{0,60}in accordance with"
    r"|modif(?:y|ication)[^.]{0,60}in accordance with)",
    re.I,
)

# Wording that ties an exemption or an applicability carve-out to an SB.
RE_EXCLUSION = re.compile(
    r"(has been embodied|have been embodied|embodied in service|embodied in production"
    r"|unless[^.]{0,80}embodied|not required for[^.]{0,80}SB|is not applicable to[^.]{0,120}SB"
    r"|aeroplanes? (?:on )?which[^.]{0,120}(?:SB|Service Bulletin)[^.]{0,80}(?:has|have) been)",
    re.I,
)

ATA_NAMES = {
    "21": "air conditioning", "22": "auto flight", "23": "communications",
    "24": "electrical power", "25": "equipment/furnishings", "26": "fire protection",
    "27": "flight controls", "28": "fuel", "29": "hydraulic power",
    "30": "ice and rain protection", "31": "indicating/recording", "32": "landing gear",
    "33": "lights", "34": "navigation", "35": "oxygen", "36": "pneumatic",
    "38": "water/waste", "45": "central maintenance", "49": "APU",
    "52": "doors", "53": "fuselage", "54": "nacelles/pylons", "55": "stabilisers",
    "56": "windows", "57": "wings", "71": "power plant", "72": "engine",
    "73": "engine fuel and control", "77": "engine indicating", "78": "exhaust",
    "79": "oil", "80": "starting",
}


@dataclass
class SBRecord:
    reference: str
    kind: str                       # airframe | component
    type_family: str                # "ATR 72" | "A320" | "both" | "unknown"
    ata: str = ""
    ata_name: str = ""
    citing_ads: set[str] = field(default_factory=set)
    has_exclusion: bool = False
    has_instruction: bool = False
    best_context: str = ""
    best_context_ad: str = ""


def pdf_text(pdf: Path, cache_dir: Path) -> str:
    """Extract text, caching it so re-runs and T-20 do not re-parse."""
    cached = cache_dir / (pdf.stem + ".txt")
    if cached.exists():
        return cached.read_text(encoding="utf-8", errors="replace")
    try:
        from pypdf import PdfReader
        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    except Exception as exc:                      # a corrupt PDF must not stop the run
        print(f"  !! {pdf.name}: {type(exc).__name__}", file=sys.stderr)
        return ""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text


def normalise(ref: str) -> str:
    return re.sub(r"\s+", "", ref.upper()).strip(".,;:)")


def family_of(ref: str) -> str:
    r = normalise(ref)
    if r.startswith(("ATR42", "ATR72")):
        return "ATR 72" if r.startswith("ATR72") else "ATR 42"
    if r.startswith("A32") or r.startswith("A31") or r.startswith("A30"):
        return "A320" if r.startswith("A32") else "A320 family (other)"
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ad-dirs", nargs="+", type=Path,
                    default=[Path("data/raw/ad/atr72"), Path("data/raw/ad/a320")])
    ap.add_argument("--out", type=Path, default=Path("data/raw/sb"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/text"))
    ap.add_argument("--context", type=int, default=600,
                    help="characters of surrounding text kept per citation")
    ap.add_argument("--limit", type=int, default=0, help="stop after N ADs (trial)")
    args = ap.parse_args()

    pdfs: list[Path] = []
    for d in args.ad_dirs:
        if not d.exists():
            print(f"missing directory: {d}", file=sys.stderr)
            continue
        # EASA-format ADs only — the decision recorded under T-01 in the backlog.
        pdfs += [f for f in sorted(d.glob("*.pdf"))
                 if re.match(r"^\d{4}-\d{4}", f.name)]
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print("no EASA-format ADs found", file=sys.stderr)
        return 1

    print(f"scanning {len(pdfs)} EASA-format ADs")

    sbs: dict[str, SBRecord] = {}
    contexts: list[dict] = []
    seen_ads: set[str] = set()

    for n, pdf in enumerate(pdfs, 1):
        ad_number = pdf.name.split("__")[0]
        seen_ads.add(ad_number)
        text = pdf_text(pdf, args.cache)
        if not text:
            continue
        flat = re.sub(r"\s+", " ", text)

        found: set[tuple[str, str]] = set()        # (normalised ref, kind)
        for m in RE_AIRFRAME.finditer(flat):
            found.add((normalise(m.group(0)), "airframe"))
        for m in RE_AFTER_KEYWORD.finditer(flat):
            ref = normalise(m.group(1))
            # keep only things that look like a complete bulletin number, not prose
            # and not a truncated capture such as "ATR42-27-".
            if len(ref) < 6 or not ref[-1].isdigit():
                continue
            if len(re.findall(r"\d{2,}", ref)) < 2:
                continue
            if RE_AIRFRAME.match(ref):
                continue                            # already captured above
            if ref in {"SERVICEBULLETIN", "BULLETIN"}:
                continue
            found.add((ref, "component"))

        for ref, kind in found:
            rec = sbs.setdefault(ref, SBRecord(reference=ref, kind=kind,
                                               type_family=family_of(ref)))
            rec.citing_ads.add(ad_number)

            idx = flat.upper().find(ref[:12])
            if idx == -1:
                idx = 0
            start = max(0, idx - args.context // 3)
            snippet = flat[start: start + args.context]

            if RE_EXCLUSION.search(snippet):
                rec.has_exclusion = True
            if RE_INSTRUCTION.search(snippet):
                rec.has_instruction = True
            if len(snippet) > len(rec.best_context):
                rec.best_context, rec.best_context_ad = snippet, ad_number

            if kind == "airframe":
                parts = re.match(r"(ATR\d{2}|A3\d{2})-?(\d{2})", ref)
                if parts:
                    rec.ata = parts.group(2)
                    rec.ata_name = ATA_NAMES.get(parts.group(2), "")

            contexts.append({
                "sb_reference": ref, "kind": kind, "ad_number": ad_number,
                "aircraft_family": rec.type_family, "ata": rec.ata,
                "has_exclusion_wording": bool(RE_EXCLUSION.search(snippet)),
                "context": snippet,
            })

        if n % 100 == 0:
            print(f"  {n}/{len(pdfs)} ADs — {len(sbs)} distinct SB references so far")

    args.out.mkdir(parents=True, exist_ok=True)

    ranked = sorted(sbs.values(), key=lambda r: (-len(r.citing_ads), r.reference))
    inv = args.out / "sb_inventory.csv"
    with inv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sb_reference", "kind", "aircraft_family", "ata", "ata_name",
                    "citing_ad_count", "citing_ads", "has_exclusion_wording",
                    "has_instruction_wording"])
        for r in ranked:
            w.writerow([r.reference, r.kind, r.type_family, r.ata, r.ata_name,
                        len(r.citing_ads), ";".join(sorted(r.citing_ads)[:10]),
                        r.has_exclusion, r.has_instruction])

    ctx = args.out / "sb_contexts.jsonl"
    with ctx.open("w", encoding="utf-8") as fh:
        for c in contexts:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    # A "gap" is an SB the ADs only name, without saying what it instructs. Those are
    # the ones that would need a synthetic stand-in IF a test query asks what the SB
    # requires. Applicability questions never need one: the AD carries that logic.
    gaps = [r for r in ranked if r.kind == "airframe" and not r.has_instruction]
    gap_file = args.out / "sb_gaps.csv"
    with gap_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sb_reference", "aircraft_family", "ata", "ata_name",
                    "citing_ad_count", "has_exclusion_wording", "why"])
        for r in gaps:
            w.writerow([r.reference, r.type_family, r.ata, r.ata_name,
                        len(r.citing_ads), r.has_exclusion,
                        "named but not described — stand-in needed only if a query "
                        "asks what this SB requires"])

    # Shortlist for the exact-reference queries (T-54). Two things make a good
    # candidate: an ATR 72 SB tied to an exemption (the under-represented side), and
    # a near-identical neighbour that dense retrieval will confuse it with.
    def neighbours(rec: SBRecord) -> list[str]:
        out = []
        for other in ranked:
            if other is rec or other.kind != "airframe":
                continue
            a, b = rec.reference, other.reference
            if abs(len(a) - len(b)) > 1 or a[:6] != b[:6]:
                continue
            diff = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
            if diff <= 1:
                out.append(b)
        return out

    shortlist = []
    for r in ranked:
        if r.kind != "airframe":
            continue
        near = neighbours(r)
        score = (
            3 * (r.type_family == "ATR 72")          # balance the corpus
            + 2 * r.has_exclusion                     # drives sequential queries
            + 2 * bool(near)                          # natural retrieval trap
            + r.has_instruction                       # describable without inventing
            + min(len(r.citing_ads), 3) / 3.0
        )
        if score >= 3:
            shortlist.append((score, r, near))
    shortlist.sort(key=lambda t: -t[0])

    short_file = args.out / "sb_shortlist.csv"
    with short_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "sb_reference", "aircraft_family", "ata", "ata_name",
                    "citing_ad_count", "has_exclusion_wording",
                    "has_instruction_wording", "near_identical_neighbours",
                    "example_ad", "quoted_text"])
        for i, (score, r, near) in enumerate(shortlist[:25], 1):
            w.writerow([i, r.reference, r.type_family, r.ata, r.ata_name,
                        len(r.citing_ads), r.has_exclusion, r.has_instruction,
                        ";".join(near), r.best_context_ad,
                        r.best_context[:400].strip()])

    airframe = [r for r in ranked if r.kind == "airframe"]
    with_excl = [r for r in airframe if r.has_exclusion]
    print(f"\nADs scanned ............... {len(seen_ads)}")
    print(f"distinct SB references .... {len(sbs)}")
    print(f"  airframe SBs ............ {len(airframe)}")
    print(f"  component/vendor SBs .... {len(sbs) - len(airframe)}")
    described = [r for r in airframe if r.has_instruction]
    print(f"airframe SBs tied to an exemption clause: {len(with_excl)}")
    print(f"airframe SBs the ADs actually describe .: {len(described)}")
    print(f"airframe SBs only named, never described: {len(gaps)}")
    print(f"shortlist for exact-reference queries ..: {min(len(shortlist), 25)}")
    print(f"\n  {inv}\n  {ctx}\n  {gap_file}\n  {short_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
