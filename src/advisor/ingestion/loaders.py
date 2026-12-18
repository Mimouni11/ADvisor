"""Load Airworthiness Directives from the PDF corpus.

The PDFs under ``data/raw/ad/`` are the source of truth. Extracted text is cached
under ``data/processed/text/`` because re-parsing 375 MB of PDFs on every change to
the chunker is slow, but the cache is never trusted blindly: each entry carries a
sidecar recording the source PDF's size and modification time, and a cache whose
sidecar is missing or stale is re-extracted from the PDF.

That matters because the first version of this cache was written by a one-off
script. Without verification the pipeline would silently depend on someone having
run it, and on the PDF not having changed since.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

DEFAULT_AD_DIRS = (Path("data/raw/ad/atr72"), Path("data/raw/ad/a320"))
DEFAULT_CACHE = Path("data/processed/text")

# EASA-format AD numbers: 2024-0123, 2021-0120-E, 2015-0036R4.
# Legacy DGAC (F-...), adopted foreign ADs (US-, CF-, G-) are out of scope — see
# the T-01 decision in docs/BACKLOG.md.
RE_EASA_AD = re.compile(r"^\d{4}-\d{4}")

# Aircraft family is implied by the directory the PDF sits in.
FAMILY_BY_DIR = {"atr72": "ATR 72", "a320": "A320"}


def detect_template(text: str) -> str:
    """Which EASA template this AD was written on.

    The corpus spans 2006-2026 and the template changed more than once. This is
    not used to branch the pipeline — one tolerant stripper handles every era —
    but it makes failures diagnosable per era ("this survived only in pre-2010
    ADs") and it is metadata T-21 can carry.
    """
    head = text[:4000]
    if re.search(r"Regulation \(EU\) (?:1321/2014|2018/1139)", head, re.I):
        return "2014"                      # EU 1321/2014 era
    if re.search(r"EC\s*2042/2003", head, re.I):
        return "2003"                      # EC 2042/2003 era
    if re.search(r"EMERGENCY AIRWORTHINESS DIRECTIVE", head, re.I):
        return "2006-emergency"
    # The earliest template (2005-2008) cites no regulation anywhere in the
    # document — just a bare operating prohibition under the AD number. That is
    # its signature, not a detection failure.
    if re.search(r"No person may operate an aircraft,?\s+to which an\s+Airworthiness"
                 r"\s+Directive\s+applies", head, re.I):
        return "2005"
    return "unknown"


@dataclass(frozen=True)
class ADDocument:
    """One Airworthiness Directive, as text plus where it came from."""

    ad_number: str
    text: str
    source_pdf: Path
    type_family: str
    language: str = "en"
    from_cache: bool = False
    template: str = "unknown"

    @property
    def is_superseded(self) -> bool:
        """Whether EASA has replaced this AD with a newer one.

        Taken from the filename, which EASA marks on 337 of 979 downloaded AD
        numbers. **Necessary but not sufficient:** AD 2008-0227-E is unmarked,
        yet AD 2008-0228-E says "This AD supersedes EASA AD 2008-0227-E". The
        filename is one of two sources; ``metadata.extract_ad_metadata`` ORs
        this with the corpus-wide supersedure map, and that result is what
        retrieval filters on. Prefer ``DocumentMetadata.superseded`` over this.
        """
        return "superseded" in self.source_pdf.name.lower()

    # Former name, kept so existing callers do not break.
    is_superseded_by_filename = is_superseded


# The AD's own PDF is named by EASA as "easa_ad_YYYY_NNNN[...]". Anything else
# attached to the same record is supporting material: an AFM Temporary Revision,
# a type-certificate annex. Those are not the directive.
_RE_AD_FILENAME = re.compile(r"^(?:easa[_-])?ad[_-]?\d{4}[_-]\d{4}", re.I)


def _pick_ad_pdf(pdfs: list[Path]) -> Path:
    """Choose the directive itself from the files attached to one AD record.

    Only a handful of records carry more than one file, but picking wrong is
    silent: the chunker happily chunks an AFM page, and the AD's actual
    requirements never enter the index.
    """
    for pdf in pdfs:
        if _RE_AD_FILENAME.match(pdf.name.split("__", 1)[-1]):
            return pdf
    return pdfs[0]


def _sidecar(cache_dir: Path, pdf: Path) -> Path:
    return cache_dir / (pdf.stem + ".cache.json")


def _cache_is_valid(cache_dir: Path, pdf: Path) -> bool:
    """True when the cached text was produced from this exact PDF."""
    text_file = cache_dir / (pdf.stem + ".txt")
    meta_file = _sidecar(cache_dir, pdf)
    if not text_file.exists() or not meta_file.exists():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        stat = pdf.stat()
        return (meta.get("source_bytes") == stat.st_size
                and meta.get("source_mtime_ns") == stat.st_mtime_ns)
    except (OSError, ValueError):
        return False


def _extract_text(pdf: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _write_cache(cache_dir: Path, pdf: Path, text: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / (pdf.stem + ".txt")).write_text(text, encoding="utf-8")
    stat = pdf.stat()
    _sidecar(cache_dir, pdf).write_text(
        json.dumps({"source_pdf": pdf.name,
                    "source_bytes": stat.st_size,
                    "source_mtime_ns": stat.st_mtime_ns}),
        encoding="utf-8",
    )


def _language_of(pdf: Path) -> str:
    name = pdf.name.lower()
    if re.search(r"_fr\b|_fr\.|\(fr\)|_28fr_29|_f\.pdf$", name):
        return "fr"
    return "en"


def load_ad_document(pdf: Path, cache_dir: Path = DEFAULT_CACHE,
                     use_cache: bool = True) -> ADDocument | None:
    """Load one AD. Returns None when the PDF yields no text."""
    ad_number = pdf.name.split("__")[0]
    family = FAMILY_BY_DIR.get(pdf.parent.name, "unknown")

    from_cache = False
    if use_cache and _cache_is_valid(cache_dir, pdf):
        text = (cache_dir / (pdf.stem + ".txt")).read_text(
            encoding="utf-8", errors="replace")
        from_cache = True
    else:
        try:
            text = _extract_text(pdf)
        except Exception:                     # a corrupt PDF must not stop a build
            return None
        if use_cache and text:
            _write_cache(cache_dir, pdf, text)

    if not text.strip():
        return None

    return ADDocument(ad_number=ad_number, text=text, source_pdf=pdf,
                      type_family=family, language=_language_of(pdf),
                      from_cache=from_cache, template=detect_template(text))


def iter_ad_documents(ad_dirs: tuple[Path, ...] | list[Path] = DEFAULT_AD_DIRS,
                      cache_dir: Path = DEFAULT_CACHE,
                      use_cache: bool = True,
                      easa_only: bool = True,
                      english_only: bool = True,
                      limit: int = 0) -> Iterator[ADDocument]:
    """Yield one ADDocument per AD.

    Where an AD ships an English and a French PDF, ``english_only`` keeps the
    English one — the corpus is indexed in one language (see the language-mix risk
    in docs/BACKLOG.md). Each AD number is yielded once.
    """
    seen: set[str] = set()
    count = 0
    for directory in ad_dirs:
        if not directory.exists():
            continue

        # Group first, then choose. Taking the alphabetically first file made
        # AD 2013-0022 resolve to "2013-0022__AFM_TR286.pdf" — an Airplane Flight
        # Manual Temporary Revision attached to the AD, not the AD. The corpus
        # then held an AFM page under an AD number.
        candidates: dict[str, list[Path]] = {}
        for pdf in sorted(directory.glob("*.pdf")):
            if easa_only and not RE_EASA_AD.match(pdf.name):
                continue
            if english_only and _language_of(pdf) == "fr":
                continue
            candidates.setdefault(pdf.name.split("__")[0], []).append(pdf)

        for ad_number in sorted(candidates):
            if ad_number in seen:
                continue
            doc = load_ad_document(
                _pick_ad_pdf(candidates[ad_number]), cache_dir, use_cache)
            if doc is None:
                continue
            seen.add(ad_number)
            yield doc
            count += 1
            if limit and count >= limit:
                return
