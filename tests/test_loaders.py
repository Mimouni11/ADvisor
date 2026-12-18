"""Loader tests: cache validation, EASA filtering, language selection."""

from __future__ import annotations

import json

from pathlib import Path

from advisor.ingestion.loaders import (
    RE_EASA_AD,
    _cache_is_valid,
    _language_of,
    _pick_ad_pdf,
    load_ad_document,
)


def test_the_directive_is_picked_over_its_attachments():
    """An AD record can carry more than one file. Only one is the directive.

    Taking the alphabetically first file made AD 2013-0022 resolve to
    "2013-0022__AFM_TR286.pdf" — an Airplane Flight Manual Temporary Revision
    attached to the record — so the corpus held an AFM page under an AD number,
    with none of the AD's requirements and no "superseded" in its name. Nothing
    failed: the chunker chunks whatever text it is given.
    """
    attachment = Path("data/raw/ad/a320/2013-0022__AFM_TR286.pdf")
    directive = Path("data/raw/ad/a320/2013-0022__easa_ad_2013_0022_superseded.pdf")

    # In either order, and whichever sorts first.
    assert _pick_ad_pdf([attachment, directive]) == directive
    assert _pick_ad_pdf([directive, attachment]) == directive


def test_other_attachment_shapes_are_recognised_too():
    directive = Path("data/raw/ad/a320/2020-0133__EASA_AD_2020_0133_superseded.pdf")
    annex = Path("data/raw/ad/a320/2020-0133__TA_80774334_003_2020_is_3.pdf")
    assert _pick_ad_pdf([annex, directive]) == directive


def test_a_single_file_is_used_whatever_it_is_called():
    """Most records have one file, and some are named unusually. A record must
    never be dropped just because its only file fails the preference test."""
    odd = Path("data/raw/ad/a320/2024-0001__something_unexpected.pdf")
    assert _pick_ad_pdf([odd]) == odd


def write_pdf_like(path, content=b"%PDF-1.4 fake"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_easa_filter_accepts_easa_numbers_only():
    assert RE_EASA_AD.match("2024-0123__EASA_AD.pdf")
    assert RE_EASA_AD.match("2021-0120-E__x.pdf")
    assert not RE_EASA_AD.match("F-2005-059__x.pdf")
    assert not RE_EASA_AD.match("US-2024-19-15__x.pdf")
    assert not RE_EASA_AD.match("CF-2026-53__x.pdf")


def test_language_detection():
    from pathlib import Path
    assert _language_of(Path("F-2005-121__ad_fr.pdf")) == "fr"
    assert _language_of(Path("CF-2013-25__CF201325_French.pdf")) == "en"  # not tagged
    assert _language_of(Path("2024-0123__EASA_AD_2024_0123.pdf")) == "en"


def test_cache_is_invalid_without_a_sidecar(tmp_path):
    pdf = write_pdf_like(tmp_path / "raw" / "2024-0123__x.pdf")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "2024-0123__x.txt").write_text("stale text", encoding="utf-8")
    # Text present but unverifiable: must not be trusted.
    assert _cache_is_valid(cache, pdf) is False


def test_cache_is_invalid_when_the_pdf_changed(tmp_path):
    pdf = write_pdf_like(tmp_path / "raw" / "2024-0123__x.pdf")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "2024-0123__x.txt").write_text("text", encoding="utf-8")
    stat = pdf.stat()
    (cache / "2024-0123__x.cache.json").write_text(json.dumps({
        "source_bytes": stat.st_size + 1,          # size no longer matches
        "source_mtime_ns": stat.st_mtime_ns,
    }), encoding="utf-8")
    assert _cache_is_valid(cache, pdf) is False


def test_cache_is_valid_when_the_sidecar_matches(tmp_path):
    pdf = write_pdf_like(tmp_path / "raw" / "2024-0123__x.pdf")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "2024-0123__x.txt").write_text("text", encoding="utf-8")
    stat = pdf.stat()
    (cache / "2024-0123__x.cache.json").write_text(json.dumps({
        "source_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
    }), encoding="utf-8")
    assert _cache_is_valid(cache, pdf) is True


def test_valid_cache_is_used_without_touching_the_pdf(tmp_path):
    # The "PDF" is not a real PDF: if the loader tried to parse it, this would fail.
    pdf = write_pdf_like(tmp_path / "atr72" / "2024-0123__x.pdf", b"not a pdf")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "2024-0123__x.txt").write_text("Applicability: ATR 72-212A.",
                                            encoding="utf-8")
    stat = pdf.stat()
    (cache / "2024-0123__x.cache.json").write_text(json.dumps({
        "source_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
    }), encoding="utf-8")

    doc = load_ad_document(pdf, cache_dir=cache)
    assert doc is not None
    assert doc.from_cache is True
    assert doc.ad_number == "2024-0123"
    assert doc.type_family == "ATR 72"


def test_unparseable_pdf_without_cache_returns_none(tmp_path):
    pdf = write_pdf_like(tmp_path / "a320" / "2024-0124__x.pdf", b"not a pdf at all")
    doc = load_ad_document(pdf, cache_dir=tmp_path / "cache")
    assert doc is None


def test_superseded_flag_from_filename(tmp_path):
    pdf = write_pdf_like(tmp_path / "atr72" / "2006-0219R2__ad_superseded.pdf")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / pdf.stem).with_suffix(".txt").write_text("text", encoding="utf-8")
    stat = pdf.stat()
    (cache / (pdf.stem + ".cache.json")).write_text(json.dumps({
        "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
    }), encoding="utf-8")
    doc = load_ad_document(pdf, cache_dir=cache)
    assert doc is not None
    assert doc.is_superseded_by_filename is True
