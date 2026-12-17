# ADvisor — backlog

AD compliance agent for the ATR 72 and A320 family. Source of truth for scope:
`AD compliance agent — project design.pdf` (Dec 15, 2026).

Ordering follows the design doc's risk section: **corpus collection first**, because
everything downstream (test set, evaluation, model gates) is blocked on real documents.
One early spike (T-01) answers the doc's remaining open question, so it runs before
anything is built. Solo project: every "the group" in the design doc means the one
person building this.

The retrieval chain is built here from scratch — there is no earlier deliverable to
reuse. The workshop notebook (`Agentic_RAG_Demo_local_v5.ipynb`) is the reference for
the stack, not a codebase to port: LangChain + FAISS, `intfloat/e5-base-v2` bi-encoder,
`cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, LangGraph with a memory checkpointer,
models served by Ollama. It has no lexical leg and no metadata filtering, so both are
new work here (T-23, T-25).

Status: `todo` · `wip` · `done` · `blocked`
Size: S (half day) · M (1–2 days) · L (3+ days)

---

## Phase 0 — Spikes (answer the open questions)

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-01 | Count active EASA ADs for ATR 72 and A320 family; record how they're published (PDF/HTML, bulk export?) and sample 3 to confirm the structure is parseable | S | — | **done** |
| ~~T-02~~ | ~~Audit the deliverable-1 retrieval code~~ — **dropped**: there is no first deliverable. Retrieval is built from scratch; see the note above | — | — | dropped |

**T-01 done when:** a number per type is written into this file, plus a decision on how the corpus is fetched (scripted vs manual download).

### T-01 findings (2026-12-17)

**Source.** EASA Safety Publications Tool, `ad.easa.europa.eu`. Public, no login, no API
and no bulk export. Search is a POST form (`fi_keyword`, `fi_adclass[]`, paging param
`page`); records live at `/ad/{number}`, PDFs at `/blob/{file}.pdf/{label}`. Scripted in
`scripts/fetch_easa_ads.py` — the search POST is slow (~60s), so search pages are cached.

**Counts** (AD + EAD classes, active and superseded, keyword search). Some ADs ship an EN
and an FR PDF, so attachments exceed unique ADs:

| | ATR 72 | A320 |
|---|---|---|
| Unique ADs matched | 132 | 849 |
| PDFs downloaded | 147 | 1,109 |
| Size | 53 MB | 322 MB |
| Download failures | 0 | 0 |

**Document families.** The keyword search returns more than EASA-format ADs:

| Family | ATR 72 (files) | A320 (files) |
|--------|----------------|--------------|
| EASA `YYYY-NNNN` | 110 | 556 (**552 unique ADs**) |
| Legacy French DGAC `F-` / `UF-` | 28 | 501 (EN+FR pairs, ~250 documents) |
| US FAA, adopted | 5 | 42 |
| Canada TCCA `CF-` | 2 | 6 |
| UK CAA / other `G-` | 2 | 4 |

**Parseability (pypdf).** Every file yields real text — no scans, no OCR needed.
`Applicability` is present in 110/110 ATR EASA files and in 249/250 sampled A320 EASA
files. In the legacy `F-` set it appears in only 6/28 (ATR): different era, different
structure, often French.

**Decision:** ingest the EASA-format ADs only — **662 ADs (110 ATR + 552 A320)**. The
ingestion filter skips the pre-EASA `F-` documents: they would need a second parser, and
the design doc scopes the corpus to *EASA* ADs. All files stay on disk.

**Consequence for later phases.** The corpus is split ~5:1 in favour of the A320. An
unweighted index will surface A320 passages far more often — exactly the retrieval trap
the design doc describes — so the type filter from `get_aircraft` (T-25) is what prevents
it, and T-26 measures whether it works. The test set should stay roughly even across the
two types rather than following the corpus ratio, or ATR failures hide in a small sample.

Supersession status is often visible in the EASA filename
(`easa_ad_2006_0219_R2_superseded.pdf`) — a cheap first signal for T-21, to be confirmed
against the document text.

---

## Phase 1 — Corpus and data

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-10 | AD fetch script → `data/raw/ad/{atr72,a320}`, active and superseded, with source URL and retrieval date per file | M | T-01 | todo |
| T-11 | Collect SBs where public; for the rest, extract SB text quoted inside ADs | M | T-10 | todo |
| T-12 | Write short synthetic SBs for gaps, each labelled synthetic in its metadata | S | T-11 | todo |
| T-13 | Write the internal maintenance policy: planning buffer, deferral rules, escalation, procedure codes → `data/policy/` | M | — | todo |
| T-14 | Design the fleet schema (tail, type, serial, FH, cycles, installed engines/propellers with serials, SBs embodied, last inspections) | S | — | todo |
| T-15 | Generate the ~10-aircraft synthetic fleet into SQLite — serials chosen so some aircraft fall inside AD applicability ranges and some outside | M | T-14, T-10 | todo |

**Note on T-15:** the fleet must be built *after* the ADs exist. The no-answer test queries
depend on a tail number whose serial sits outside a real AD's range — that can't be invented
before the AD is in hand.

---

## Phase 2 — Indexing and retrieval

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-20 | Loader + paragraph chunker for AD/SB text (text chunks only, never parsed into a table) | M | T-10 | todo |
| T-21 | Metadata extraction per chunk: type, AD/SB number, revision, ATA, issue date, status, target, family | M | T-20 | todo |
| T-22 | Dense leg: encode chunks with `intfloat/e5-base-v2` (mind its `query:` / `passage:` prefixes), build the FAISS index, persist it with the chunk metadata alongside | M | T-21 | todo |
| T-22b | Index build is reproducible and incremental: re-running on new ADs does not rebuild everything; index version + corpus hash recorded | S | T-22 | todo |
| T-23 | Lexical leg, built from scratch: BM25 over the same chunks, persisted beside FAISS | M | T-22 | todo |
| T-23b | Exact-ID matching: regex for AD/SB/revision patterns (`2024-0123`, `ATR72-32-1089`, `R1`/`R2`) in the query, with a score boost when the pattern appears verbatim in a chunk | M | T-23 | todo |
| T-24 | Merge the two candidate lists (decide and document the strategy: RRF or weighted score) | M | T-23b | todo |
| T-24b | Cross-encoder rerank with `cross-encoder/ms-marco-MiniLM-L-6-v2` over the merged candidates; k in / n out configurable | M | T-24 | todo |
| T-25 | Filters: aircraft type, target, status — superseded excluded by default and labelled when returned | S | T-21 | todo |
| T-25b | One retrieval interface both search tools call, so the agent never touches FAISS or BM25 directly (keeps the roadmap's index split a data change, not a code change) | S | T-24b | todo |
| T-26 | Retrieval benchmark: dense-only vs hybrid vs hybrid+rerank on the exact-reference queries | M | T-24b, T-54 | todo |

**T-26 is the one measurement the design doc promises explicitly** ("measured, not assumed").
It needs the exact-reference test queries, so it waits on T-54.

The notebook's chain is dense-only: FAISS retriever → rerank → answer. Everything lexical
(T-23, T-23b), all metadata filtering (T-21, T-25) and the merge step (T-24) are written
here, not inherited.

---

## Phase 3 — Tools

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-30 | `search_directives` (query, aircraft_type, target, include_superseded) | M | T-24, T-25 | todo |
| T-31 | `search_policy` (query) over the policy tag of the same index | S | T-24, T-13 | todo |
| T-32 | `get_aircraft` (tail_number) over the SQLite registry | S | T-15 | todo |
| T-33 | `compute_compliance`: whichever-first across FH / cycles / months, reference point, buffer %, overdue flag | M | — | todo |
| T-34 | Structured errors for every tool: unknown tail, missing limit, invalid date — returned, never raised | S | T-30..T-33 | todo |
| T-35 | Tool descriptions carrying their exclusion condition ("do not use when…") | S | T-30..T-33 | todo |

**T-33 has no dependencies** — it's pure calculation and fully unit-testable. Good task to
run in parallel with corpus collection while Phase 1 is blocked.

---

## Phase 4 — Agent and rails

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-40 | LangGraph agent: tool loop, state within and across requests, fixed step cap | L | T-30..T-35 | todo |
| T-41 | System prompt + tool-choice guidance; aircraft type passed from `get_aircraft` into `search_directives` | M | T-40 | todo |
| T-42 | Input rail (NeMo Guardrails): refuse out-of-scope before the agent runs | M | T-40 | todo |
| T-43 | Output rail: answer cites sources; no deadline stated without a calculator result | M | T-40 | todo |
| T-44 | Run trace: tool calls, documents cited, model calls, latency — the input to the metrics | S | T-40 | todo |

---

## Phase 5 — Test set

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-50 | Annotation format: type, expected answer, expected sources, expected tool sequence, numeric tolerance | S | — | todo |
| T-51 | 16 one-tool queries | M | T-15, T-10 | todo |
| T-52 | 10 sequential composite queries | M | T-15, T-10 | todo |
| T-53 | 6 no-answer queries (non-applicable AD, unknown code, aircraft not in fleet) | S | T-15 | todo |
| T-54 | 6 exact-reference queries (near-identical numbers, R1 vs R2) | S | T-10 | todo |
| T-55 | 6 parallel composite queries | S | T-13, T-15 | todo |
| T-56 | 4 no-tool + 4 out-of-scope queries | S | — | todo |

Every expected answer is hand-checked against the source document or registry field.
If time allows, the small types (4–6 queries) get paraphrase duplicates rather than new
scenarios — see the known-limit note in the design doc.

---

## Phase 6 — Model selection

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-60 | Check the candidate list against the current Ollama library; drop models without native tool support | S | — | todo |
| T-61 | Gate 1: 20 fixed prompts with the four tool schemas, pass mark 18/20 incl. a two-step chain | M | T-35, T-60 | todo |
| T-62 | Gate 2: English AD text with FR/EN questions; context window holds prompt + 4 schemas + ~5 passages | M | T-61 | todo |
| T-63 | Gate 3: speed on this machine, seconds per answer on sequential queries | S | T-62 | todo |
| T-64 | Compare survivors on a test-set slice, then public rankings; record the choice and why | M | T-63, T-52 | todo |

---

## Phase 7 — Evaluation

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-70 | Eval runner over the annotated set, writing to `eval/results/` | M | T-44, T-50 | todo |
| T-71 | Automatic metrics from the trace: source relevance, cost, latency | M | T-70 | todo |
| T-72 | Rule check for numeric answers within tolerance | S | T-70 | todo |
| T-73 | Judge for text answers, invention rate, faithfulness vs completeness (scored separately) | M | T-70 | todo |
| T-74 | Judge validation: hand-score ~20 answers, report the agreement rate, keep or drop the judge | M | T-73 | todo |
| T-75 | Wilson intervals for rates, mean ± 1.96·SE for means; differences under 2× margin reported as no conclusion | S | T-71 | todo |
| T-76 | Per-query-type report with margins | M | T-75 | todo |
| T-77 | Failure diagnosis from traces: wrong tool, repeated call, no conclusion, wrong type retrieved | M | T-76 | todo |

**T-74 gates T-73's output.** No judge score goes into the report before the agreement
rate is known.

---

## Phase 8 — Defence of the design

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-80 | Fixed-pipeline baseline (retrieve → answer, no agent) run on the same test set, if time allows | L | T-70 | todo |
| T-81 | Map each "why an agent" claim to the test-set IDs a fixed chain fails | S | T-76 | todo |
| T-82 | Roadmap write-up: what changes for all types (ingestion filter, index split + router, automatic supersession, real fleet import) | S | — | todo |
| T-83 | Final report and presentation | L | T-76, T-81 | todo |

T-80 is explicitly optional in the design doc. T-81 is not — it's the cheap version of the
same argument and should be done either way.

---

## Risks carried from the design doc

| Risk | Mitigation | Owned by task |
|------|------------|---------------|
| SBs are proprietary | Use SB text quoted in ADs; write labelled synthetic SBs | T-11, T-12 |
| Language mix (EN docs, FR questions) | Tested at gate 2; else questions stay in English | T-62 |
| Small samples per type → wide margins | Reported honestly; paraphrases if time allows | T-75, Phase 5 note |
| ~~Deliverable-1 engine fit~~ | No longer applies: no first deliverable exists, so nothing is inherited or re-indexed | — |
| Retrieval built from scratch costs more than the doc assumed | Phase 2 split into smaller tasks (T-22…T-25b); notebook used as reference for the stack | Phase 2 |

---

## Suggested first sprint

T-01 (A320 half), T-13, T-14, T-33, T-50 — the remaining spike work, plus the tasks that
depend on nothing and can start while the corpus is still downloading.
