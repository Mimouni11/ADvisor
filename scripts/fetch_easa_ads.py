#!/usr/bin/env python3
"""Download EASA Airworthiness Directives for a given aircraft type.

Source: the EASA Safety Publications Tool, https://ad.easa.europa.eu/
Public, no login. Individual ADs are PDFs; there is no API and no bulk export,
so this drives the tool's own search form and follows the result links.

Usage
-----
    # see what would be downloaded, without downloading anything
    python scripts/fetch_easa_ads.py --keyword "ATR 72" --out data/raw/ad/atr72 --dry-run

    # actually download
    python scripts/fetch_easa_ads.py --keyword "ATR 72" --out data/raw/ad/atr72
    python scripts/fetch_easa_ads.py --keyword "A320"   --out data/raw/ad/a320

    # include superseded / all states, and proposed ADs
    python scripts/fetch_easa_ads.py --keyword "A320" --out data/raw/ad/a320 \
        --adclass AD --adclass EAD --include-superseded

Each run writes `manifest.csv` next to the PDFs: AD number, record URL, PDF URL,
local filename, sha256, HTTP status and the UTC timestamp of retrieval. Re-running
skips files already present (use --force to re-fetch), so an interrupted run resumes.

Stdlib only — no pip install needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://ad.easa.europa.eu"
SEARCH_URL = f"{BASE}/search/"
# Generic client string on purpose: no personal or project identifying details.
USER_AGENT = "ad-corpus-fetcher/0.1 (research; stdlib urllib)"

# --- patterns observed on the live site -------------------------------------
# Record pages look like /ad/2026-0237, /ad/CF-2026-63, /ad/US-2026-25-02
RE_RECORD = re.compile(r'href="(?:https?://ad\.easa\.europa\.eu)?(/ad/[A-Za-z0-9\-_.]+)"')
# Attachments look like /blob/EASA_AD_2026_0237.pdf/AD_2026-0237_1
RE_BLOB = re.compile(r'href="((?:https?://ad\.easa\.europa\.eu)?/blob/[^"]+?\.(?:pdf|zip)/[^"]*)"')
RE_TOTAL = re.compile(r"out of a total of\s*([0-9,]+)\s*publication", re.I)
RE_TITLE = re.compile(r"<title>(.*?)</title>", re.I | re.S)


class FetchError(RuntimeError):
    """A request that exhausted its retries. Callers decide if it is fatal."""


@dataclass
class Row:
    ad_number: str
    record_url: str
    pdf_url: str = ""
    filename: str = ""
    sha256: str = ""
    http_status: str = ""
    retrieved_at: str = ""
    note: str = ""


@dataclass
class Fetcher:
    delay: float = 1.0
    timeout: int = 90  # the EASA search POST is slow; 30s is not enough
    retries: int = 2
    _last_call: float = field(default=0.0, repr=False)

    def _throttle(self) -> None:
        gap = time.monotonic() - self._last_call
        if gap < self.delay:
            time.sleep(self.delay - gap)
        self._last_call = time.monotonic()

    def open(self, url: str, data: bytes | None = None) -> tuple[int, bytes]:
        """Return (status, body). Retries on 5xx and transient network errors."""
        last_err: Exception | None = None
        for attempt in range(1, self.retries + 1):
            self._throttle()
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/pdf,*/*",
                },
                method="POST" if data else "GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code < 500 or attempt == self.retries:
                    return exc.code, b""
                last_err = exc
            except (urllib.error.URLError, TimeoutError, OSError,
                    http.client.HTTPException) as exc:
                # http.client.IncompleteRead is an HTTPException, not an OSError:
                # the server closed the connection mid-body. Retrying is the fix.
                if attempt == self.retries:
                    raise FetchError(
                        f"{type(exc).__name__} after {self.timeout}s on {url}"
                    ) from exc
                print(f"    timeout, retry {attempt + 1}/{self.retries} ...",
                      file=sys.stderr)
                last_err = exc
            time.sleep(2 ** attempt)
        raise RuntimeError(f"unreachable: {url} ({last_err})")


def search_pages(fetcher: Fetcher, keyword: str, adclasses: list[str],
                 max_pages: int, verbose: bool, cache_dir: Path | None = None) -> list[str]:
    """POST the advanced-search form and return the HTML of every result page.

    The form posts to /search/ with fi_action=advanced, fi_keyword, fi_adclass[].
    Results are paged 20 at a time. The paging parameter name is not documented;
    the candidates below are tried in order and the first that changes the page
    is kept. If none works, the first page is returned alone and the caller is
    warned — collect the remaining pages by hand in that case.
    """
    base_fields = [
        ("fi_action", "advanced"),
        ("fi_keyword", keyword),
        ("fi_tree", ""),
        ("fi_date_start", ""),
        ("fi_date_end", ""),
        ("fi_notification", "N"),
        ("is_default", "N"),
    ] + [("fi_adclass[]", c) for c in adclasses]

    def post(extra: list[tuple[str, str]]) -> tuple[int, str]:
        body = urllib.parse.urlencode(base_fields + extra).encode()
        cached: Path | None = None
        if cache_dir is not None:
            key = hashlib.sha256(body).hexdigest()[:16]
            cached = cache_dir / f"search_{key}.html"
            if cached.exists():
                if verbose:
                    print("(cached) ", end="", flush=True)
                return 200, cached.read_text(encoding="utf-8", errors="replace")
        status, raw = fetcher.open(SEARCH_URL, data=body)
        text = raw.decode("utf-8", errors="replace")
        if cached is not None and status == 200 and text:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(text, encoding="utf-8")
        return status, text

    try:
        status, first = post([])
    except FetchError as exc:
        sys.exit(f"the first search request failed: {exc}\n"
                 f"The EASA tool is slow or down. Retry, or raise --timeout.")
    if status != 200:
        sys.exit(f"search failed for {keyword!r}: HTTP {status}")

    total_match = RE_TOTAL.search(first)
    total = int(total_match.group(1).replace(",", "")) if total_match else None
    if verbose:
        print(f"  search {keyword!r}: HTTP {status}, "
              f"total reported = {total if total is not None else 'not found in page'}")

    pages = [first]
    if not total or total <= 20:
        return pages

    first_ids = set(RE_RECORD.findall(first))
    if verbose:
        print(f"  page 1: {len(first_ids)} records; probing for the paging parameter")

    paging_param = None
    # "page" is the one that works on the live site (verified 2026-12-15); the
    # others are kept as fallbacks in case the tool changes.
    candidates = ("page", "ps_offset", "offset", "start", "fi_offset", "ps_page")
    for n, candidate in enumerate(candidates, 1):
        value = "20" if candidate.endswith("offset") or candidate == "start" else "2"
        if verbose:
            print(f"    probe {n}/{len(candidates)}: {candidate}={value} ... ",
                  end="", flush=True)
        try:
            status, body = post([(candidate, value)])
        except FetchError as exc:
            print(f"failed ({exc})")
            continue
        fresh = set(RE_RECORD.findall(body)) - first_ids
        if verbose:
            print(f"HTTP {status}, {len(fresh)} new records")
        if status == 200 and fresh:
            paging_param = (candidate, value.isdigit() and value != "2")
            pages.append(body)
            break

    if paging_param is None:
        print(f"  !! paging parameter not found; only the first 20 of {total} "
              f"results were read. Page the rest manually, or inspect the form's "
              f"doQuery() javascript at {BASE}/search/advanced", file=sys.stderr)
        return pages

    name, is_offset = paging_param
    page_no = 3
    expected = -(-total // 20)  # ceil
    while len(pages) < max_pages and (page_no - 1) * 20 < total:
        value = str((page_no - 1) * 20) if is_offset else str(page_no)
        try:
            status, body = post([(name, value)])
        except FetchError as exc:
            print(f"  !! page {page_no} of ~{expected} failed: {exc}\n"
                  f"     Keeping the {len(pages)} pages already read. Re-run to "
                  f"resume — the pages fetched so far are cached.", file=sys.stderr)
            break
        ids = set(RE_RECORD.findall(body))
        if status != 200 or not ids:
            break
        pages.append(body)
        if verbose:
            print(f"  page {page_no}/~{expected}: {len(ids)} records")
        page_no += 1

    return pages


def record_urls(pages: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for page in pages:
        for path in RE_RECORD.findall(page):
            seen.setdefault(urllib.parse.urljoin(BASE, html.unescape(path)), None)
    return list(seen)


def pdf_links(record_html: str, want_zip: bool) -> list[str]:
    out: list[str] = []
    for href in RE_BLOB.findall(record_html):
        url = urllib.parse.urljoin(BASE, html.unescape(href))
        if url.lower().endswith(tuple()) or ".pdf/" in url.lower():
            out.append(url)
        elif want_zip and ".zip/" in url.lower():
            out.append(url)
    # de-duplicate, keep order
    return list(dict.fromkeys(out))


def safe_name(ad_number: str, url: str) -> str:
    tail = urllib.parse.urlparse(url).path.split("/")
    stem = tail[2] if len(tail) > 2 else f"{ad_number}.pdf"
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    return f"{re.sub(r'[^A-Za-z0-9._-]', '_', ad_number)}__{stem}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keyword", required=True,
                    help='free-text search, e.g. "ATR 72" or "A320"')
    ap.add_argument("--out", required=True, type=Path,
                    help="output directory, e.g. data/raw/ad/atr72")
    ap.add_argument("--adclass", action="append", default=None,
                    choices=["AD", "EAD", "PAD", "SIB", "SD", "PSD"],
                    help="publication classes; repeatable. Default: AD and EAD")
    ap.add_argument("--include-superseded", action="store_true",
                    help="keep superseded ADs too (the corpus needs them; "
                         "status is read from the record page, not filtered here)")
    ap.add_argument("--zip", action="store_true",
                    help="also download .zip attachments")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the matching AD record pages and stop; writes nothing")
    ap.add_argument("--deep", action="store_true",
                    help="with --dry-run, also open every record page to resolve its "
                         "PDF link (one request per AD, slow)")
    ap.add_argument("--force", action="store_true",
                    help="re-download files that already exist")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N records (for a quick trial)")
    ap.add_argument("--max-pages", type=int, default=100)
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between requests; be polite, default 1.0")
    ap.add_argument("--timeout", type=int, default=90,
                    help="seconds per request; the EASA search is slow, default 90")
    ap.add_argument("--no-cache", action="store_true",
                    help="do not reuse cached search pages from .cache/ under --out")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    verbose = not args.quiet
    adclasses = args.adclass or ["AD", "EAD"]
    fetcher = Fetcher(delay=args.delay, timeout=args.timeout)
    cache_dir = None if args.no_cache else args.out / ".cache"

    if verbose:
        print(f"keyword={args.keyword!r} classes={adclasses} out={args.out} "
              f"timeout={args.timeout}s")

    pages = search_pages(fetcher, args.keyword, adclasses, args.max_pages, verbose,
                         cache_dir=cache_dir)
    records = record_urls(pages)
    if args.limit:
        records = records[: args.limit]
    if verbose:
        print(f"  {len(records)} record pages found")
    if not records:
        print("no records — check the keyword, or the result-page markup may have "
              "changed (see RE_RECORD in this file)", file=sys.stderr)
        return 1

    if args.dry_run and not args.deep:
        # Cheap preview: the search is done, the record list is known. Stop here
        # rather than fetching every record page just to resolve its PDF link.
        print(f"\n{len(records)} AD record pages matched {args.keyword!r}:\n")
        for i, url in enumerate(records, 1):
            print(f"  {i:4d}. {url.rstrip('/').split('/')[-1]:<20} {url}")
        print(f"\ndry run: nothing downloaded. Drop --dry-run to fetch the PDFs "
              f"into {args.out}, or add --deep to also resolve each PDF link first.")
        return 0

    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)

    # The manifest is appended row by row and flushed, so an interrupt or a crash
    # keeps the provenance of everything downloaded so far.
    manifest = args.out / "manifest.csv"
    manifest_fh = manifest.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        manifest_fh, fieldnames=[f.name for f in Row.__dataclass_fields__.values()])
    if manifest.stat().st_size == 0:
        writer.writeheader()

    def record(row: Row) -> None:
        rows.append(row)
        writer.writerow(row.__dict__)
        manifest_fh.flush()

    rows: list[Row] = []
    for i, record_url in enumerate(records, 1):
        ad_number = record_url.rstrip("/").split("/")[-1]
        row_base = Row(ad_number=ad_number, record_url=record_url)

        try:
            status, raw = fetcher.open(record_url)
        except FetchError as exc:
            row_base.note = f"record page unreachable: {exc}"
            record(row_base)
            print(f"  [{i}/{len(records)}] {ad_number}: {exc}", file=sys.stderr)
            continue
        if status != 200:
            row_base.http_status = str(status)
            row_base.note = "record page failed"
            record(row_base)
            print(f"  [{i}/{len(records)}] {ad_number}: record HTTP {status}", file=sys.stderr)
            continue

        page = raw.decode("utf-8", errors="replace")
        links = pdf_links(page, want_zip=args.zip)
        if not links:
            row_base.http_status = "200"
            row_base.note = "no attachment link on record page"
            record(row_base)
            if verbose:
                print(f"  [{i}/{len(records)}] {ad_number}: no attachment")
            continue

        for url in links:
            name = safe_name(ad_number, url)
            dest = args.out / name
            row = Row(ad_number=ad_number, record_url=record_url,
                      pdf_url=url, filename=name)

            if args.dry_run:
                row.note = "dry-run"
                record(row)
                print(f"  [{i}/{len(records)}] would GET {url} -> {dest}")
                continue

            if dest.exists() and not args.force:
                blob = dest.read_bytes()
                row.sha256 = hashlib.sha256(blob).hexdigest()
                row.http_status = "cached"
                row.retrieved_at = datetime.fromtimestamp(
                    dest.stat().st_mtime, tz=timezone.utc).isoformat()
                row.note = "already present"
                record(row)
                if verbose:
                    print(f"  [{i}/{len(records)}] {name}: cached")
                continue

            try:
                status, blob = fetcher.open(url)
            except FetchError as exc:
                row.note = f"download unreachable: {exc}"
                record(row)
                print(f"  [{i}/{len(records)}] {name}: {exc}", file=sys.stderr)
                continue
            row.http_status = str(status)
            row.retrieved_at = datetime.now(timezone.utc).isoformat()
            if status == 200 and blob:
                if url.lower().find(".pdf/") != -1 and not blob.startswith(b"%PDF"):
                    row.note = "not a PDF — server returned something else"
                dest.write_bytes(blob)
                row.sha256 = hashlib.sha256(blob).hexdigest()
                if verbose:
                    print(f"  [{i}/{len(records)}] {name}: {len(blob):,} bytes")
            else:
                row.note = "download failed"
                print(f"  [{i}/{len(records)}] {name}: HTTP {status}", file=sys.stderr)
            record(row)

    if args.dry_run:
        print(f"\ndry run: {len(rows)} attachments across {len(records)} records, "
              f"nothing written")
        return 0

    manifest_fh.close()

    run_log = args.out / "fetch_runs.jsonl"
    with run_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "at": datetime.now(timezone.utc).isoformat(),
            "keyword": args.keyword,
            "adclass": adclasses,
            "records": len(records),
            "attachments": len(rows),
            "source": BASE,
        }) + "\n")

    ok = sum(1 for r in rows if r.http_status in {"200", "cached"})
    print(f"\n{ok}/{len(rows)} attachments in {args.out}")
    print(f"manifest: {manifest}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
