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

Supersession status is visible in the EASA filename
(`easa_ad_2006_0219_R2_superseded.pdf`), on 337 of the 979 downloaded AD numbers.
**Necessary but not sufficient — T-20 got this wrong and T-21 corrected it.** T-20 recorded
the filename as unambiguous and needing no corroboration from the text. It is not: AD
2008-0227-E carries a single unmarked file, yet AD 2008-0228-E states "This AD supersedes
EASA AD 2008-0227-E". The filename and the `Supersedure:` field are two independent sources
and `superseded` is the OR of them — 256 by filename, 257 once the field is read. Those
ADs are kept
and flagged, not dropped, because "AD X was superseded by Y" is the correct answer to a
question about X, and deleting X turns that into a false "no such AD".

---

## Phase 1 — Corpus and data

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-10 | AD fetch script → `data/raw/ad/{atr72,a320}`, active and superseded, with source URL and retrieval date per file | M | T-01 | **done** |
| T-11 | Extract SB references and quoted text from the ADs → `data/raw/sb/` inventory, contexts, gaps, shortlist | M | T-10 | **done** |
| ~~T-12~~ | ~~Write short synthetic SBs for gaps~~ — **dropped**: the ADs describe enough SBs to cover every query type without inventing documents. See the T-11 findings below | — | — | dropped |
| T-13 | Write the internal maintenance policy: planning buffer, deferral rules, escalation, procedure codes → `data/policy/` | M | — | **done** |
| T-14 | Design the fleet schema (tail, model, MSN, FH, cycles, installed engines/propellers with serials, mods and SBs embodied, compliance records) — JSON, not SQLite | S | — | **done** |
| T-15 | Generate the ~10-aircraft synthetic fleet as JSON — MSNs chosen so some aircraft fall inside AD applicability ranges and some outside | M | T-14, T-10 | **done** |

**Note on T-15:** the fleet must be built *after* the ADs exist. The no-answer test queries
depend on a tail number whose serial sits outside a real AD's range — that can't be invented
before the AD is in hand.

### T-11 findings (2026-12-17)

Service Bulletins are proprietary and cannot be downloaded. `scripts/extract_sb_references.py`
mines what the ADs themselves say about them, over the 660 EASA-format ADs.

| | |
|---|---|
| Distinct SB references | 1,004 |
| Airframe SBs | 778 |
| Component / vendor SBs | 226 |
| Airframe SBs tied to an exemption clause | 150 |

Family split of the airframe SBs: **620 A320 against 66 ATR 72** (plus 53 ATR 42, 14 other
Airbus). Among the exemption-bearing ones it is worse: 121 A320 to 15 ATR 72.

Outputs in `data/raw/sb/`: `sb_inventory.csv`, `sb_contexts.jsonl` (every citation with its
surrounding text — the material SB chunks are built from), `sb_gaps.csv` (SBs the ADs name
but never describe), `sb_shortlist.csv` (ranked candidates with the quoted text inline).

**Decision: no synthetic SBs. T-12 is dropped.** Writing stand-in documents is unnecessary
because each query type can be served by a real SB in the corpus, chosen by what the ADs
already say about it:

| Query type | SB source | Why |
|---|---|---|
| Exact reference (T-54) | **Described** SBs — shortlist ranks 14–25 | The AD states what the SB instructs, so "what does SB X require?" has a real, citable answer |
| Sequential composite (T-52) | **Exemption-only** SBs — shortlist ranks 1–13 | Applicability turns on embodiment; the AD text carries that logic, and no SB document is needed to answer it |
| No answer (T-53) | 1–2 **gap** SBs (`sb_gaps.csv`) | The corpus names the SB but never describes it, so "what does SB X require?" must be answered "the corpus does not say" — a genuine, honest no-answer case rather than a contrived one |

This also removes a weakness in the design doc's plan: a synthetic SB written by the same
person who writes the test queries makes the answer true by construction. Real quoted text
does not.

**Exact-reference candidates also include the natural A320 near-identical pairs**, despite
the ATR-first preference, because they are the retrieval trap the design doc describes and
they occur in the corpus rather than being manufactured:

- `A320-57-1186` vs `A320-57-1187` — consecutive numbers, same ATA chapter
- `A320-25-1557` vs `A320-25A1555` — alert bulletin vs normal, one character apart

---

## Phase 2 — Indexing and retrieval

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-20 | Loader + section chunker for AD text (text chunks only, never parsed into a table) | M | T-10 | **done** |
| T-20b | Policy loader + markdown chunker for `data/policy/` — different structure entirely (YAML front matter, `##` headings), so `chunker.py` does not apply | S | T-13 | **done** |
| T-21 | Metadata extraction per chunk: type, AD/SB number, revision, ATA, issue date, status, target, family | M | T-20 | **done** |
| T-21b | Chunking cleanup before the index exists: appendices split off from the section that absorbed them, and the size cap made a real invariant | S | T-20 | **done** |
| T-22 | Dense leg: encode chunks with `intfloat/e5-base-v2` (mind its `query:` / `passage:` prefixes), build the FAISS index, persist it with the chunk metadata alongside | M | T-21 | **done** |
| T-22b | Index build is reproducible and incremental: re-running on new ADs does not rebuild everything; index version + corpus hash recorded. **Caveat from T-21:** supersedure is corpus-level, so a newly added AD can change an *existing* AD's `superseded_by` — an incremental build must re-stamp the ADs the newcomer supersedes, not only index the newcomer. A full rebuild of 660 docs is cheap, so full is the default until it isn't | S | T-22 | todo |
| T-23 | Lexical leg, built from scratch: BM25 over the same chunks, persisted beside FAISS | M | T-22 | **done** |
| T-23b | Exact-ID handling: detect an AD/SB/revision pattern (`2024-0123`, `ATR72-32-1089`, `R1`/`R2`) in the query, then **inject** the chunks containing it into the candidate pool and **pin** the canonical ones after reranking. Not a score boost — see the T-23b design note below. Applied in two places, before the merge cut and after the cross-encoder, so it cannot be ranked out or reranked away. **Half done in T-40:** `search_directives` takes an `ad_number` filter and a filtered search scans the whole index, because a query that is an AD number retrieved only that AD's header and the agent looped. The pin after reranking is still open, and still only insurance | M | T-23, T-24b | part |
| T-24 | Merge the two candidate lists (decide and document the strategy: RRF or weighted score). **Evidence from T-22 points to RRF:** e5 cosine scores cluster in a narrow high band — 0.79 to 0.86 across hits ranging from a near-exact match to a loosely related one — so absolute thresholds are meaningless and weighted combination with unbounded BM25 scores would need arbitrary rescaling. RRF uses ranks and sidesteps both | M | T-23 | **done** |
| T-24b | Cross-encoder rerank with `cross-encoder/ms-marco-MiniLM-L-6-v2` over the merged candidates; pool in / n out configurable | M | T-24 | **done** |
| T-25 | Filters: aircraft type, target, status — superseded excluded by default and labelled when returned | S | T-21 | **done** |
| T-25b | One retrieval interface both search tools call, so the agent never touches FAISS or BM25 directly (keeps the roadmap's index split a data change, not a code change) | S | T-24b | **done** |
| T-26 | Retrieval benchmark: dense-only vs hybrid vs hybrid+rerank on the exact-reference queries | M | T-24b, T-54 | todo |

**T-26 is the one measurement the design doc promises explicitly** ("measured, not assumed").
It needs the exact-reference test queries, so it waits on T-54.

**T-20b existed because nothing else covered the policy.** T-31 (`search_policy`) depends on
T-13 and T-24, but no task between them turned the policy markdown into chunks — so without
T-20b, `search_policy` would have shipped against an empty index. Done alongside T-20 in the
same branch.

### T-21 findings

Coverage over the 660 ingested ADs:

| Field | Coverage | Note |
|---|---|---|
| `effective_date` | 656 (99%) | see below |
| `ata_chapter` | 642 (97%) | `ATA 27` in the header |
| `target` | 646 (98%) resolved | aircraft 577, engine 49, appliance 20, unknown 14 |
| `superseded_by` | 200 of 257 superseded (78%) | the rest point outside the corpus |
| `revision` | 144 (22%) | R1 115, R2 22, R3 4, R4 1, R1-CN 2 — the rest are initial issues |
| `emergency` | 19 | `-E` suffix |

**The effective date is not where the label is.** A naive pattern anchored on
`Effective Date:` reaches only 81%, because a revised AD lists two dates and neither
follows the label directly:

```
Effective Date: Revision 1: 14 October 2010  Original issue: 19 August 2009
```

Taking the *first* date in the window reaches 99%, and it takes the revision's date —
which is the one that counts, since §7.1 plans only off the current revision. Just 4 ADs
in the corpus carry no effective date at all.

**`target` comes from `Type/Model designation(s)`**, present in 99% of ADs. Engine is
tested before aircraft, because an engine AD names the aircraft the engine is installed
on. Appliances are identified by `ETSO approval` where aircraft carry a `TCDS Number`.
Ambiguous and missing cases are labelled `unknown` (17, 2.6%) rather than guessed.

**There is no propeller AD.** Exactly one AD in 660 mentions a propeller at all. The
fleet schema keeps propellers with their own serials and counters — real aircraft have
them — but no propeller query can be built from real data, so T-54 should not attempt one.

**Two bugs surfaced, both silent.**

*The loader picked the wrong PDF.* An AD record can carry more than one file, and the loader
took them alphabetically — so AD 2013-0022 and AD 2012-0264-E resolved to
`__AFM_TR286.pdf`, an Airplane Flight Manual Temporary Revision attached to the record. The
corpus held an AFM page under an AD number, with no Applicability and no required actions.
AD 2020-0133 escaped only because `EASA_AD...` sorts before `TA_8077...`. Nothing failed:
the chunker chunks whatever text it is handed. `_pick_ad_pdf` now prefers the file EASA
names `easa_ad_YYYY_NNNN`, and a test pins it in both orderings.

*The superseded flag was incomplete* — see the correction in the T-01 findings above. It was
the metadata cross-check between filename and `Supersedure:` field that exposed both: two
sources disagreeing is a signal, which is why they are not collapsed into one.

**Supersedure forces a two-pass build**, and this is a property of the data, not the code:
a superseded AD's own field reads `None`, because it was written before its replacement
existed. Only the newer AD names the link, pointing backwards. The consequence for T-22b
is recorded in its row.

**Fields are flat on `Chunk`, not nested.** They map one-to-one onto a LangChain
`Document.metadata` dict, which is what FAISS filtering reads; a nested object would be
flattened again at index time. `Chunk.metadata()` returns that dict, and a test asserts
AD and policy chunks expose identical keys — differing keys would make one filter
silently drop every chunk of the other kind.

The short-section merge path now uses `dataclasses.replace` instead of rebuilding the
`Chunk` by hand, which had already dropped a field once.

### T-25 and T-25b findings

The filters themselves had existed since T-22. What was missing was everything around them
that fails without saying so.

**A misspelt filter key returned nothing.** `{"type_familly": "A320"}` matches no chunk, and
an empty result is indistinguishable from "no AD covers this" — which an engineer reads as
"nothing applies". That is the most dangerous answer this system can produce and nothing
marked it. Unknown keys and unknown values now raise before the index is touched, naming
what is allowed.

**Superseded results had a flag and no words.** Policy §7.3 requires any reference to a
superseded AD to be labelled as such, and a boolean in metadata never reaches whatever
quotes the passage. Results now carry the sentence — "SUPERSEDED — 2010-0063-E was replaced
by 2012-0064 and imposes no current requirement" — with separate wording for the 57 whose
replacement lies outside the corpus.

**A type filter would have hidden the policy manual.** Policy chunks carry
`type_family: "all"` because the manual governs every aircraft, so narrowing to "ATR 72"
excluded it entirely and `search_policy` with a type filter would have returned nothing.
Filters on `type_family` and `target` now widen to admit `"all"`.

**`clause` and `procedure` were in `extras`, which never reaches the index.** Every policy
citation came out as a bare "MPM-AD" instead of "MPM-AD §3.3 (PRO-AD-010)". They are flat
fields now, per T-21's rule that anything retrieval or an answer needs is flat.

**The test for that citation was worthless and passed anyway.** It hand-built the metadata
dict with `clause` and `procedure` in it, so it asserted the formatting worked on data the
system never produces. That is the third time in this project a hand-written fixture passed
while the real path was broken — the chunker boilerplate, the appendix fixture, now this.
The test builds its result from a real policy chunk, and a second test asserts those fields
reach `metadata()` at all.

**Metadata can be refreshed without re-encoding.** Adding two fields left the vectors valid,
because the chunk *text* did not change — only the columns beside it. Re-encoding 5,574
chunks for that would have cost 21 minutes. The refresh checks chunk count, ids, order and
corpus hash before writing, and refuses otherwise: new metadata against old vectors would
silently attach every hit to the wrong passage. This is the first real piece of T-22b.

### T-24b findings

**The prediction in the T-23b design note was wrong, and the measurement says so.** That
note argued `ms-marco` was trained on web search where nothing turns on a 12-character
part number, so it would have no reason to treat `A320-57-1193` as decisive and might
bury it. It does the opposite: reranking raised precision@10 from **5/10 to 7/10** on that
query and promoted a chunk containing the reference from fused rank 8 to rank 1.

**Pool size is the dominant lever — far more than any scoring change.** The best chunk in
the corpus for `A320-57-1193` is `2016-0238::ref-publications`, the entry naming the SB and
every one of its revisions. It arrives at **fused rank 45**:

| pool | latency | p@10 | rank of that chunk |
|---|---|---|---|
| 10 | 488 ms | 6/10 | not scored |
| 20 | 832 ms | 7/10 | **not scored** |
| **30** | **970 ms** | 7/10 | **1** |
| 50 | 1308 ms | 7/10 | 1 |
| 80 | 2059 ms | 7/10 | 1 |

Below pool 30 that chunk is never scored, so no amount of reranking can reach it; above 30
nothing improves and latency keeps climbing. Default pool raised from 20 to 30. This is the
same lesson as the fusion `k` finding from the other direction: **recall into the next stage
decides the outcome, ordering only shuffles what survived.**

**What this does to T-23b.** The pin is insurance, not load-bearing — the cross-encoder
already promotes chunks containing the identifier rather than burying them. The injection
half still matters, but less than expected: widening the pool to 30 achieved what injection
was meant to guarantee, on this query. T-23b should be re-scoped once T-26 has the full
test set, and may shrink to detection plus a modest pool widening for identifier queries.

**Reranking is the first real latency cost.** ~970 ms per query at pool 30 on CPU, excluding
model load. Everything before it was milliseconds. The agent will wait on this, so it is the
number to watch if query latency becomes a complaint.

**Reranking preserved what fusion got right.** On `broken rudder pedal rod` it reordered
within AD 2010-0063-E, lifting the `Reason` chunk above `Required Action` — defensible, since
the query describes the failure rather than the remedy. On `MSN 1589` it moved the correct
applicability chunk from fused rank 2 to rank 1. Neither case regressed.

### T-24 findings

**The RRF paper's k=60 is wrong for this corpus.** `k` sets how fast a hit's contribution
decays with rank: large `k` averages democratically, small `k` lets one confident leg carry
an answer. 60 was tuned for TREC web retrieval, where dozens of documents are relevant.
Here most queries have exactly one right chunk, so flattening rank 1's advantage is
precisely wrong. Rank of the correct chunk, measured on the built index:

| query | dense | lexical | k=5 | k=10 | k=30 | k=60 |
|---|---|---|---|---|---|---|
| `A320-57-1193` | — | 1 | 2 | 3 | 5 | **9** |
| `broken rudder pedal rod` | 1 | 1 | 1 | 1 | 1 | 1 |
| `what buffer applies to an emergency AD` | 1 | 1 | 1 | 1 | 1 | 1 |
| `MSN 1589` | — | 1 | 2 | 2 | 2 | 3 |

Lower `k` is better or equal in every case and never worse. Where both legs agree, `k` is
irrelevant; where only one leg finds the answer, `k=60` buries it. Default changed to 10 —
`k=5` measured marginally better, but choosing the argmax of four queries is overfitting,
and 10 is within one rank of it throughout. **T-26 settles the value against the full test
set.**

**Fusion really does dilute a leg that was right.** Predicted at T-23, now measured. On
`A320-57-1193` the lexical leg returns 10/10 chunks containing the reference and dense
returns 0/10. At `k=60` the fused list scored 7/10 and the single best chunk fell from
lexical rank 1 to fused rank **9** — beaten by a chunk dense ranked 2nd and lexical ranked
50th, which does not contain the identifier at all. Agreement-on-mediocre beat
certainty-from-one.

**`k` changes the order inside the candidate pool, not its contents.** Across `k` from 5 to
60, precision@20 stays at 9–11 while the best chunk's rank moves from 2 to 9. Since T-24b
rescores the whole pool, fusion's obligation is **recall into the pool**; ordering within it
is the reranker's problem. That reframing settled what to assert.

**Two tests here were wrong before the code was.** The first asked only whether any of the
top 5 contained the identifier — it passed while fusion was demoting the best chunk from
rank 1 to rank 9. The second then asserted fused precision@10 within 2 of the better leg,
and failed at 5/10 against 10/10: that one was wrong in principle, because mixing a leg
that found nothing relevant into one that found everything *must* lower precision. Replaced
with a rank ceiling per query and a recall-into-the-pool check.

**Every fused hit records which legs found it and at what rank** (`legs`, `leg_scores`),
because the fused score alone cannot answer T-26's question: did the hybrid win because the
legs agreed, or because one carried it against the other?

### T-23b design note — why exact-ID is not a score boost

Written during T-23, from measurements on the built index. Recorded before implementation
because the obvious design is wrong in two separate ways.

**A boost cannot survive the reranker.** The cross-encoder at T-24b does not adjust fused
scores, it replaces them: it rescores every (query, passage) pair and re-sorts. Any boost
applied at T-23b or T-24 only decides which candidates reach the reranker, and is gone
after it. `ms-marco-MiniLM-L-6-v2` was trained on web search, where nothing hinges on a
12-character part number, so it has no reason to treat `A320-57-1193` as decisive and may
well prefer a fluent paragraph about Airbus bulletins over the terse row that contains it.

**A boost cannot survive the merge cut either.** If the chunk that literally contains the
identifier fuses at rank 25 and the merge keeps 20, nothing downstream can recover it —
the reranker never sees it and there is nothing to pin. Ranking cannot fix a recall
failure.

So an exact identifier is not a relevance signal at all. It is an **intent constraint**:
"what does SB A320-57-1193 require?" does not mean "find passages resembling this", it
means "return *that* document". Encoding a constraint as a score is exactly what lets a
later stage renormalise it away. Hence two touch points, neither of them a score:

1. **Injection, before the merge cut.** Look the identifier up directly — identifier to
   chunk ids, from an inverted index built at index time, or a substring scan, which is
   milliseconds over 5,574 chunks. Union the result into the candidate pool regardless of
   dense or BM25 rank. This is retrieval, so fused rank never gets to exclude it.
2. **Pin, after reranking**, capped at ~3 chunks so a multi-part AD cannot crowd out
   everything else.

**What to pin, measured.** "Everything containing it" is unworkable, and the corpus says
so plainly:

| identifier | chunks containing it | across ADs | its own AD's chunks |
|---|---|---|---|
| `A320-57-1193` | 44 | 19 | 0 |
| `A320-57-1186` | 14 | 5 | 0 |
| `ATR72-27-1059` | 2 | 1 | 0 |
| `2010-0063-E` | 4 | 2 | 1 |
| `2020-0227R1` | 1 | 1 | 1 |

44 chunks would *be* the answer set at any sane k, leaving the reranker nothing to do, and
most of them are passing mentions — "Group 1 aeroplanes do not have Airbus SB A320-57-1193
embodied" is an applicability condition inside a different AD, not a statement of what that
SB requires.

The split follows the last column, and it is an asymmetry this project created:

- **AD numbers have a canonical home.** Pin on **metadata equality** (`ad_number` equals the
  identifier), not text containment. `2020-0227R1` gives exactly one chunk; `2010-0063-E`
  gives one of its four, the other three being the superseding AD citing it. Bounded,
  unambiguous, and precisely what T-21's metadata exists for.
- **SB numbers have no home at all.** `own-AD chunks = 0` for every SB, because T-12 was
  dropped and no SB documents were ever written. There is no "the SB A320-57-1193 chunk" to
  pin, so pinning is the wrong instrument: guarantee presence by injection and let the
  reranker order among the mentions, preferring sections where the SB is the subject
  (`Required Action`, `Ref. Publications`) over appendix tables listing it as a condition.

**Consequence for T-54.** "What does SB A320-57-1193 require?" is structurally
unanswerable from this corpus. The honest answer names which ADs reference it and under
what condition. That is not a defect to engineer around — it is the no-answer behaviour
policy §8.3 and the design doc's no-answer query type call for, and it should be written
into the test set deliberately rather than discovered at evaluation time.

### T-23 findings

**The hybrid justifies itself on one query.** `A320-57-1193` is an SB reference. The dense
leg returns five chunks that all *look* like Airbus SB references — `A320-53-1542`,
`A320-52-1203`, `A320-22-1153`, `A320-53-1292` — and **not one contains the bulletin
asked for**. The embedding captures "this is an Airbus SB number" and discards which one,
which is exactly the distinction the question turns on. BM25 ranks it first:
`2019-0122::definitions`, reading "Group 1 aeroplanes do not have Airbus Service Bulletin
(SB) A320-57-1193 embodied". Kept as a test that asserts the dense leg still fails — if it
ever starts passing, the lexical leg is costing more than it buys and T-26 should say so.

**The obvious case was the wrong one.** A bare serial number looks like what dense should
fail on. It does not: `TS-2080` returns the appendix chunk containing it at rank 1. But
hits 2–5 are other serial tables that do *not* contain it, and the spread is 0.839 to
0.810 — dense is matching **the shape of a serial-number table, not the serial**. It got
the right answer for a weak reason. BM25 ranks the same chunk first at 20.2 against 14.2, a
real separation. Recorded as its own test, because "dense fails on exact tokens" is a
plausible assumption that this corpus contradicts.

That contradiction is further evidence for RRF at T-24: both legs can agree on the right
chunk while only one is *confident*. Score-weighted merging reads 0.839-vs-0.810 as a
near-tie; rank fusion reads two rank-1 agreements as strong.

**The tokeniser emits compound identifiers whole and split.** `A320-57-1193` becomes
`a320-57-1193`, `a320`, `57`, `1193`. The whole form separates `A320-57-1186` from
`A320-57-1187` — the near-identical pair T-11 found, one character apart and both real.
The parts keep a query written "A320 57 1193" from missing entirely.

**No stopword list.** BM25's IDF already discounts common words, and a hand-written list is
one more place a token that mattered gets dropped silently. "A" is a stopword, `A320` is
not, and that line is not worth guessing at.

**Tokens are persisted, not a pickled BM25 object**, which breaks silently when rank_bm25
or Python moves. Rebuilding from tokens takes 1.2s for 5,574 documents — the whole lexical
build is seconds, so unlike the dense leg it can be iterated on freely.

**Loading refuses a lexical index out of step with the chunk file**, by count and by chunk
order. If the legs drift, T-24 merges scores against the wrong passages and nothing about
the output looks wrong.

Slow tests moved from an `ADVISOR_SLOW_TESTS` environment variable to a pytest marker:
`uv run pytest` skips them, `uv run pytest -m slow` runs them, `-m ""` runs everything.

### T-22 findings

**One index holds ADs and policy.** They already carry identical flat metadata keys, so
`doc_type` separates them at query time and T-25b can put a single retrieval interface in
front of both search tools. Splitting later is a data change; merging back would not be.

**Exact search, deliberately.** 5,574 vectors is small. `IndexFlatIP` over L2-normalised
embeddings — inner product is then cosine — searches in under a millisecond. IVF or HNSW
would add training, tuning and recall loss to solve a problem this corpus does not have.

**The e5 prefixes are applied in one place and asserted.** `e5-base-v2` is asymmetric:
`passage:` when indexing, `query:` when searching. Omitting them does not raise — it
retrieves worse, which would have surfaced at T-26 as an unexplained result. Three tests
cover it, including one asserting the two paths give different vectors for identical text.

**Row *i* of `chunks.jsonl` is vector *i***, and loading refuses an index whose counts
disagree. If those drift, every hit names the wrong AD and nothing about the output looks
wrong.

**Scores cluster in a narrow band.** The known-item query returned 0.8558 for the right
chunk and 0.8090 for a loosely related one — a 0.05 spread between "exactly this" and
"same system, different fault". This is why T-24 should use RRF; see its row.

**`str.splitlines()` is wrong for JSONL.** It breaks on `\x85` (NEL), `\x0b`, `\u2028` and
others, which `json.dumps(ensure_ascii=False)` leaves unescaped — and pypdf emits `\x85`.
164 records became 179 fragments and loading died on a half-record. Two fixes: split on
`\n` only, and normalise those characters out of chunk text in the first place, where they
were also quietly degrading 15 chunks' embeddings.

**Timing on CPU:** 5,574 chunks in 1,264s — **4.4 chunks/s, about 21 minutes**, batch 32.
A `--limit 20` run reports 6.9/s because the first ADs chunk shorter than average, so the
full-corpus figure is the honest one. The model is a 440 MB first-run download.

**Two results worth recording, both from the full index.**

*The supersedure filter works in the wild.* "rudder pedal rod inspection" returns AD
2012-0064 — the AD that superseded 2010-0063-E. The dead AD is filtered out and its live
replacement surfaces in its place, unprompted. That is the behaviour the whole
keep-and-flag decision was for.

*Policy is findable without its filter.* "what buffer applies to an emergency AD" ranks
`MPM-AD §3.3` **first out of 5,574 chunks**, of which only 32 are policy, and the whole
top 3 is policy. So `search_policy` does not depend on the `doc_type` filter for
relevance — the filter stays as a guarantee, not as the mechanism.

### T-21b findings

**Both T-20 leftovers turned out to be one problem.** Of the 188 oversized chunks, 112 were
in `Remarks` — and they were appendix tables. An appendix carries no colon, so the section
regex never saw it and it was swept into whichever section came before.

Four distinct causes, each silent:

1. **Appendices had no section of their own.** `Appendix D` of 2010-0164 is the list of
   affected rudder serial numbers — real, retrievable content — sitting inside a `Remarks`
   chunk next to a reporting form and a figure caption. Now split off: 500 appendix chunks.
2. **No fallback below sentence level.** A serial-number table has no sentence ends at all,
   so `split_oversized` emitted it whole — one chunk of 7,069 characters. `e5-base-v2`
   truncates at 512 tokens, so its tail would never have been embedded: serial numbers
   present in the corpus that the system could not find. Word-boundary wrapping added.
3. **The section label was outside the size budget.** `"Required Action(s) and Compliance
   Time(s): "` is added *after* splitting, which is why chunks of 1806 and 1809 existed
   against a cap of 1800.
4. **Merging a short section could burst the cap.** The last three offenders were all an
   `Effective Date` merged into an already-full chunk. It now merges only if it fits; the
   date is in the metadata either way.

Splitting then exposed a fifth: four appendix **captions** became their own chunks —
`Appendix 1: Table 1 – Affected MSN`, 34 characters — while the table they named lost the
only words saying what its numbers were. A short paragraph that does not end in a full stop
is a heading, and now travels with the block beneath it.

**Result:** 5,542 chunks, mean 773, **max exactly 1800, zero oversized, zero slivers**, no
boilerplate survivors, no duplicate ids.

### T-20b findings

**The chunk boundary is the clause, not the section.** A policy answer has to cite the rule
it rests on — "15% for an Emergency AD, per §3.3, PRO-AD-010" — and a §3-sized chunk spanning
§3.1 to §3.5 cannot be cited that precisely. 31 clauses plus a header chunk, 32 in total,
149–545 chars.

**Each chunk is prefixed with its own label** (`MPM-AD §3.3 — Planning buffer (PRO-AD-010)`).
The clauses are short, and retrieved bare, "the buffer is 15%" says nothing about which
manual, which section or which procedure it belongs to — neither to the encoder nor to the
answer that cites it. The procedure code lives in the `##` heading, so it is pushed down onto
every clause beneath it.

**Policy chunks carry `type_family: "all"`.** The policy governs every aircraft; given a real
type family, the T-25 type filter would hide it from half the fleet's questions.

`split_oversized` was made public in `chunker.py` so the policy chunker could reuse it rather
than reach into a private name across modules. Nothing else is shared: the two documents have
no structure in common, only the `Chunk` they produce, so one index holds both.

### T-20 findings

**SBs needed no loader.** T-20's original scope said "AD/SB text", but `data/raw/sb/atr72`
and `data/raw/sb/a320` are empty and stay that way: T-12 was dropped, so no SB documents
exist. What the agent knows about SBs comes from the ADs that reference them — already
chunked — plus `sb_contexts.jsonl`. Scope narrowed to AD text, deliberately.

**Boilerplate is stripped by anchor, not by sentence.** Four rounds of fixes failed because
the patterns matched whole sentences while EASA rewrote its template four times between 2005
and 2026. The same legal preamble cites EC 2042/2003, or Regulation (EU) 1321/2014, or — in
the 2005-2008 template — no regulation at all. Patterns now anchor on the few phrases that
survived every rewrite (`Part M.A.301`, `Part 21(.)A.3B`, `Alternative Methods of
Compliance`, any e-mail address) and drop the paragraph containing them.

**Template era is recorded per document** (`2014` 419, `2003` 168, `2005` 37, emergency 4,
unknown 32) so a boilerplate failure can be reported per era instead of per document.

**The SUPERSEDED watermark strip is case-sensitive, on purpose.** Superseded PDFs carry a red
diagonal stamp that pypdf extracts as text, 683 times across 181 files, landing mid-sentence.
All-caps `SUPERSEDED` is always that watermark; mixed-case `superseded` is always real
supersedure history (414 occurrences) and is what a revision question retrieves on. A
case-insensitive strip would pass the boilerplate tests and silently delete all of it.

**Supersedure is only ever recorded backwards.** A superseded AD cannot name its replacement —
it was written first, and its own `Supersedure:` field reads `None`. The link lives in the
newer AD (`2016-0257` → "supersedes EASA 2016-0069"), so the forward map is built by
inverting that field across the corpus: 224 ADs carry one, resolving 197 of the 254
superseded ADs (78%). The other 57 point outside the ATR 72 / A320 corpus and are a
legitimate no-answer. **This is T-21 work; nothing computes it yet.**

**Corpus result:** 660 ADs → 5,317 chunks, mean 807 chars, 3,223 current / 2,094 superseded.
No boilerplate survivors, no duplicate chunk ids. 1.5% of ADs have no Applicability chunk,
2.9% no compliance section. Tests run against the real corpus, not fixtures, and skip when it
is absent — every boilerplate bug so far got past a passing fixture test.

**Left open, deliberately:** 164 chunks (3.1%) exceed the 1800-char cap as single
unsplittable sentences, mostly MSN lists — the embedding model will truncate them. Appendices
(165 files) stay glued to the `Remarks` chunk, carrying reporting forms and garbled table
text; some appendices hold real procedures, so splitting them off is a judgement call left
for T-21.

The notebook's chain is dense-only: FAISS retriever → rerank → answer. Everything lexical
(T-23, T-23b), all metadata filtering (T-21, T-25) and the merge step (T-24) are written
here, not inherited.

---

## Phase 3 findings

### T-30, T-31, T-32, T-34 and T-35 findings

The two search tools are thin over T-25b's interface and `get_aircraft` is a JSON read.
Almost all the work was in the two cross-cutting tasks, which is why they were done in the
same branch: retrofitting an error shape onto tools that already exist is worse than
building it in.

**An agent cannot catch an exception.** It sees whatever a tool returns, so a tool that
raises on an unknown tail either kills the run or arrives as a traceback the model has to
interpret. Every failure is a value with a code to branch on and a sentence a person can
read: unknown tail, missing registry, unreadable JSON, empty query, invalid filter, missing
index.

**Finding nothing and being asked wrongly are different answers, and the distinction is the
whole point.** An empty search answered the question — nothing in the corpus matches. A
misspelt filter did not. Collapsing them produces this system's worst failure, an engineer
reading "nothing found" as "no AD applies". So an empty result keeps `ok: true` and says
explicitly "no passage was found, not that no requirement exists", while an invalid filter
comes back `ok: false`.

**The descriptions are where the agent's routing lives.** The two search tools answer
superficially similar questions — "what is the inspection interval?" could mean the AD or
the manual — and the model chooses from the descriptions alone. Each states when *not* to
use it and names the other, and the policy description carries §6.1 so a model cannot quote
the manual as if it set a compliance time.

**A tail number is normalised before matching**, because it arrives from model output.
Failing on `"  ts-imh "` would be a parsing accident reported as a fleet fact.

**Counters travel with the date they were read.** An answer about remaining hours cannot be
checked without it.

**A superseded label travels in the row and in a top-level `notes` list.** The boolean is
invisible to a model composing a reply; the sentence is not.

### T-43 findings

**The checks read the run, not the wording.** "Does this answer state a deadline?" is a
question about text; "did a calculator produce it?" is a question about what happened. The
rail reads the tool calls. That is also why NeMo was not used here, despite being used for
T-42: its output rails see the reply, not the run.

**A quoted date is not a computed one.** "effective 02 November 2020" is read off a
directive; "due by 14 March 2027" is a conclusion only the calculator can reach. A check
firing on any date would fire on nearly every correct answer, and **a rail that cries wolf
is ignored** — so the trigger is the claim (`overdue`, `due by`, `remaining`, `past the
limit`), never the digits.

**A violation annotates, it does not withhold.** Recorded here because the issue asked for
the decision to be deliberate: suppressing the answer leaves the asker unable to tell a
blocked answer from no answer at all, and discards the retrieved evidence along with the
suspect sentence. The claim and the warning travel together, warning first, so a reader who
stops after one line stops having been warned rather than having been told a deadline.

**A decline is not a violation.** A refusal, a no-answer and an unknown aircraft have
nothing to cite, and that is correct. The detector missed "no Service Bulletins are held" —
the exact phrasing the T-41 prompt tells the model to use — so the rail would have flagged
the designed no-answer behaviour as uncited. Erring towards recognising a decline is the
safer direction: a false warning on a correct answer teaches the reader to ignore warnings.

**Verified on the real thing.** Asked what SB A320-57-1193 requires, the agent found what
the directives say about it (sharklet retrofit, mod 160080), cited them, and said plainly
that it does not hold the bulletin itself. The rail stayed silent, correctly.

**A trace bug surfaced while reading that run.** `WithFallback` swallowed the primary's
failure, so one 65-second call was attributed to the fallback when most of it was the
primary failing slowly — a slow primary read as a slow fallback, which would have sent
anyone debugging the wrong model. The refused primary is now its own record with its own
timing and error. That is the second time the trace misled by being tidier than the truth.

**Reopened by T-56.** Half of this task was not done, and the row said it was. "No deadline
without a calculator result" was implemented properly — it compares the claim against the
tool calls. "The answer cites sources" was implemented as `CITATION.search(text)`: whether
something citation-shaped appears. Nothing compared the reference to the run.

It was found in the field, by a query from the test set. Asked which document wins when the
maintenance manual and a directive disagree, the model called **no tool at all** and
answered "according to MPM-AD §6.1, the directive prevails". §6.1 does say that. That is
what makes it the worst failure this system can produce: the clause number is right, the
paraphrase is right, nothing was read, and the reference came out of the model's weights.
An engineer reading the answer cannot tell. The rail printed no warning.

**The rail was exactly backwards.** Two honest no-tool answers in the same session — "EASA
issues Airworthiness Directives in Europe" — were flagged UNCITED and banner-warned, because
they claimed no source. The fabricated clause reference passed clean, because it looked
cited. The rail punished candour and rewarded a convincing surface.

**The loop had been recording this the whole time.** `answered_without_evidence` exists on
the answer and in the trace, and its docstring reads "Composed from the model alone. T-43
decides what to do about it." T-43 never decided. `ask.py` printed "answered with no tool
call — this is the model talking" beneath an answer the rail had just called clean.

**The check compares references, not presence.** Directive, clause and procedure references
in the answer are matched against the labels of what the run actually retrieved. The rule is
deliberately *no grounded reference at all*, rather than *every reference grounded*: a
correct answer routinely names a directive it read about rather than read, since a
superseding AD's number appears inside the directive it supersedes — the T-50 lesson — and
the strict rule would fire on good answers. It catches more than the no-tool case: an answer
that searches policy and then cites a clause the search never returned is flagged too.
Validated against the six stored traces with no false positives.

**Four existing tests failed, and all four were fixture bugs.** The `Answer` stub carried no
citations and the scripted tool returned none, so every cited answer in the suite looked
ungrounded. The fixtures now carry the sources their text cites, which is what a real run
looks like. The stub does not default to "grounded": an empty citation list is a case the
rail must catch, not a convenience for tests.

**The live suite was blind to this too.** `tests/test_agent_end_to_end.py` skips with "the
model answered without searching directives" — treating an answer composed from the model
alone as *not a result* rather than as a fault. Both guards appeared to cover this and
neither did. Left as it is for now and recorded here; T-73 measures invention rate, but
measuring is not preventing.


### T-42 findings

**Installing NeMo cost nothing it was feared to cost.** The `rails` extra was separated
because "nemoguardrails pins a lot and slows resolution". In the event it added 23 packages
and **downgraded none**: langchain-core 1.9.5, langgraph 1.3.3, pydantic 2.14.4 and
langchain-google-genai 4.6.0 all unchanged, and the suite still passed.

**The rail costs no model call.** NeMo matches the question to a canonical intent by
embedding similarity alone (`embeddings_only`), with anything far from every defined intent
falling to an out-of-scope fallback. That matters on this quota: the agent already spends
about four calls per question, and a rail that cost one more would be paid on every
question *including the ones it refuses*. It also means the rail works when the provider is
down. Measured: **2.2s on the first call** to build the index, **8ms** on every call after.

**Two NeMo mechanisms are easy to confuse.** `check(rail_types=[INPUT])` is the *input rail*
path and needs `rails.input.flows` — which uses an LLM prompt. `embeddings_only` lives on
the *dialog* path, reached through `generate`. The dialog path also means in-scope intents
need flows of their own, or NeMo tries to generate a reply and raises `LLMCallException`;
each intent now ends in a sentinel and stops, so nothing is ever generated.

**The rail runs on a deprecated path, knowingly.** NeMo's newer IORails engine does not
support dialog rails, so it silently fell back to `LLMRails`, deprecated with removal
flagged for 0.27 or later. `use_iorails=False` is now passed explicitly: it does not fix
anything, it makes the fallback a visible choice. An upgrade past 0.27 will need this
revisited.

**The rail was refusing its own subject, and that is the failure that matters.** Three
questions were wrongly blocked, the worst being "what does Service Bulletin A320-57-1193
require?" — a question the design doc wants answered as a *no-answer* naming the directives
that reference it, which the T-41 prompt already instructs. Refusing it at the rail made
that behaviour unreachable and its test case unrunnable. Also wrongly refused: "what is the
MSN of the aircraft" and "is this aircraft safe to fly".

All three came from the same cause — the fallback catches anything not close to a defined
example, and no examples existed for Service Bulletin questions, vague aircraft questions
or airworthiness-status questions. Nine of nine correct after adding them, and the
borderline cases are now tests.

**The scope decision, recorded.** Wrong aircraft type (Boeing 737, A350) is refused: the
corpus cannot answer and the agent would spend calls concluding so. Service Bulletins are
allowed through, because the corpus holds the directives that reference them and an honest
no-answer beats a refusal. General aviation knowledge is allowed; it is harmless and the
agent handles it.

**A rail failure lets the question through**, and a refusal is not counted as a fault.
A bug in the rail must not become the system claiming it does not cover its own subject,
and a correct refusal is a correct outcome rather than something going wrong.

**What it actually buys, honestly.** On "what is the capital of France" the rail saves one
model call — the model refuses correctly on its own without it. The value is that the
refusal is deterministic and free, not that it prevents a wrong answer.

**Reopened by T-52.** The rail was refusing real questions about six of the ten aircraft in
the fleet — it classified on which identifier the question named rather than on what the
question was about. See the T-52 findings.

### T-44 findings

**Separating provider time from local time paid off on the first real trace.** A run that
took 56.7s was 44.8s waiting on Gemini and 11.9s retrieving — and of that 44.8s, a *single*
model call took 39.7s while the other three took 0.9s, 1.6s and 2.7s. From the terminal the
search looked slow; it was not. One provider call ate 70% of the run. That is not visible
in a total, and it is the question the trace exists to answer.

The slow call was the first one carrying a full `search_directives` result, where the token
count jumps from 2,219 to 3,808. Whether that is the payload or the provider is not
answerable from one run, but it is now measurable across many.

**An unreported token count is `None`, not `0`.** Zero is a number that sums into a wrong
total; a missing count is not a count of nothing. Gemini does report `usage_metadata`, so
the counts are real here, but a provider that does not must not silently contribute zeros
to a cost figure.

**Both T-40 trace lessons are built in.** Values are kept whole to 4,000 characters and,
when cut, the record says `truncated` and the true length. Citations are never shortened at
all — that is the list whose truncation made a grounded answer look invented.

**Writing is off by default.** An ordinary question leaves nothing behind; `--trace` opts
in, and `eval/results/**` is gitignored. A trace that will not parse is skipped on read
rather than breaking the rest.

**A schema flaw surfaced while testing it, not while writing it.** `search_directives`
required a `query`, so a model calling `search_directives(ad_number='2011-0229')` — asking
for that directive, which is exactly what "what does AD X require?" means — was rejected by
Pydantic before the tool ran. Requiring a query there forces the caller to invent one, and
an invented query ranks six passages it wanted all of. `query` is now optional when a
directive is named.

### T-41 findings

**One prompt, one source.** It had been copied into a script, a comparison tool and a test
file, and the copies had already begun to drift. A test now scans `src`, `scripts` and
`tests` for any file defining its own `SYSTEM_PROMPT`.

**Every misbehaviour T-40 left was a sequencing failure.** Each tool description says what
its own tool does; nothing said how the four combine. The prompt gives the sequences —
applicability needs the clause *and* the aircraft, a compliance question needs both before
the calculator — plus the three rules that came straight from observed behaviour: set
`ad_number` when a question names a directive, narrow by `aircraft_type` once it is known,
and do not repeat a search already run.

**Writing the tests found a hole in the prompt.** Asking about a *superseded* directive by
number returns nothing, because superseded is excluded by default. **254 of the 660
directives are superseded**, so a third of the corpus was invisible to a direct question and
the model would have reported it as not existing. The prompt now says to retry with
`include_superseded` and name the replacement. That gap was invisible until a test tried to
describe the correct behaviour.

**The Gemini free tier cannot run this suite on a flash model.** `gemini-3.8-flash` allows
**20 requests per day** — about four questions, since each is several model calls. The lite
models are capped per *minute* (15) instead. So the default is now a lite model **for quota
reasons, not quality**, recorded in the code so nobody "upgrades" it back into a daily wall.
The live tests are paced 12s apart, and a 429 or 503 **skips** rather than fails: a suite
that goes red for reasons unrelated to the code teaches you to ignore it.

With that, 34 live tests run in four minutes without exhausting anything.

**A prompt can only be tested behaviourally.** There is no offline check for whether a model
follows an instruction. `tests/test_prompt.py` asserts a rule is *present*;
`tests/test_agent_end_to_end.py` asserts the model *obeys* it, against the real provider.
This is where that suite stopped being a smoke test and became a specification.

**A test must check behaviour, not vocabulary.** The unknown-aircraft test originally looked
for refusal wording — "not found", "unknown" — and failed while the behaviour was correct,
because a model can phrase a refusal a hundred ways. It now asserts what matters: no model
name, no serial number, no counters for an aircraft that does not exist. Inventing one is
the failure; the phrasing is not.

**Two commits were lost to the same process gap.** `252fd92` and `ebb68b9` were both
committed locally and never pushed before the pull request merged, so `model_used` and the
whole end-to-end suite silently vanished from main — which also left main failing three
tests. `git log --oneline @{u}..HEAD` before merging is the check; it costs nothing and
would have caught both.

### T-40 findings

Built in steps, each one landing before the next: configuration and a swappable provider,
the tool bindings, the loop, then the context budget. Nothing talked to a real model until
step three, and the two worst bugs were invisible until it did.

**The provider is a setting, and that paid for itself immediately.** Development moved to
Gemini because a 7B on a 4 GB card is too slow to iterate against. Within one session
`gemini-2.0-flash` was retired mid-use (404, "no longer available"), its suggested
replacement returned 503 under load, and a whole model comparison collapsed into 504s while
the network was provably fine. Model names and model availability are both weather, not
facts: `ADVISOR_LLM_MODEL` is the setting, the code's default is a stale hint, and
`scripts/check_model.py --list` asks the API rather than guessing.

A fallback model was added for that reason — tried only on 503, 504, 429 and timeouts,
never on a 404 or a rejected key, which would fail identically on the second model and hide
the real problem. It is deliberately from a different generation: two models of one family
likely share capacity.

**Searching by AD number returned only that AD's header.** The number survives nowhere else
— T-22's `RE_AD_STAMP` keeps the first stamp and strips the page-header repeats — so
"what does AD 2011-0229 require?" could not reach its own Required Actions. Two agent runs
exhausted the step cap re-searching for text no query could retrieve. `search_directives`
now takes an `ad_number` filter.

That exposed a second thing: a filtered search over-fetched `k*10` and filtered afterwards,
which found **two of six** matching chunks for an `ad_number`. Six in 5,574 is as selective
as a filter gets. A flat index scans the whole corpus in milliseconds, so a filtered search
now looks at everything instead of hoping the matches ranked near the top.

**The retriever was rebuilt on every tool call**, reloading e5 and the cross-encoder from
disk each time: 12.3s then 5.3s inside a single question. One per process now.

**Ollama's default context window cannot run this agent.** Measured against the real
schemas: four tool schemas, a system prompt and five retrieved passages need ~2,156 tokens
against a usable 1,474 of a 2,048 window. An over-long prompt is not rejected by most
runtimes, it is truncated **from the front** — removing the system prompt and the tool
schemas, after which the model ignores instructions it can no longer see and nothing
reports it. The loop refuses instead, and sends nothing.

**Three failures are turns, not ends.** A tool returning `ok: false`, a tool that raises,
and a hallucinated tool name all come back as values the model can act on — the last one
carrying the list of tools that do exist. `build_tools()` wraps every tool, but the loop
catches an escaping exception anyway: that invariant is enforced by nothing and one
exception ends the whole run.

A fourth was missed at first: **Pydantic rejects a wrongly-typed argument at the tool
boundary, before the wrapper runs.** `tail_number: None` still killed the loop. Handled by
the `StructuredTool` itself now.

**`compute_compliance` reads the aircraft's counters itself.** The obvious binding would
take hours, cycles, as-of date and two utilisation rates as arguments, copied by the model
from an earlier `get_aircraft` result — five numbers that the due date is computed from,
where one transcribed digit gives a confident wrong deadline nothing downstream can catch.
A test asserts those fields are absent from the schema.

**A trace that truncates silently fabricates bugs.** `citations[:4]` hid the fifth source
and made a correctly grounded answer look invented; `args[:90]` cut `cycles_interval=24000`
to `=24` and made a correct call look like nonsense. Both were nearly reported as model
errors. A trace may abbreviate, but never without saying so — one for T-44.

**Offline tests could not have caught either real bug.** Every loop test drives a scripted
model, which is right for testing the loop's decisions and useless for testing whether the
wiring holds. Both bugs were in the wiring. There is now an end-to-end suite against the
real model and the real index, marked slow, including a regression test that asking about a
named AD does not loop.

**It works.** "Is TS-IMH overdue on AD 2011-0229?" chains `get_aircraft`,
`search_directives` twice and `compute_compliance`, and answers yes — 24,960 cycles against
a 24,000 FC limit, the numbers taken from the calculator. "Does AD 2020-0227R1 apply to
TS-IMD?" catches that MSN 1589 is explicitly excepted though it falls inside the 1165-1627
range.

**Still on the placeholder prompt.** `scripts/ask.py` carries a stand-in system prompt and
the symptom is already visible: a model calling `search_policy` twice for a question the
first call answered. T-41 is that task.

### T-33 findings

**The policy does not cover every AD in the corpus.** §3.4 defines the internal due point
for "whichever occurs first" and says nothing about the other form, which the corpus
contains: AD 2020-0227R1 reads "within 5 000 flight hours or 24 months, whichever occurs
**later**". Taking the earliest there invents a deadline roughly eighteen months before the
one the AD imposes. The combination rule is now an explicit argument, refused if it is
anything else, because the AD's wording decides it and the tool cannot.

Under "later", one unresolved limit leaves the whole answer unknown — the task is not due
until every limit is met, so reporting the limit that *could* be resolved would be a guess.

**Not every limit counts from a previous action.** AD 2011-0229 reads "before the
accumulation of 24 000 flight cycles since the aeroplane first flight". That is expressible
as a reference point with zero counters, but it means the tool must not require a
compliance record to exist.

**Late against the plan and late against the limit are different answers.** §4 permits a
deferral past the internal due point under conditions. §5.1.d makes passing the compliance
limit a breach that withdraws the aircraft from service. They are separate fields with
separate wording, because conflating them is the expensive mistake.

**A date derived from flight hours is a projection.** Turning "2 870 FH remaining" into a
date assumes the aircraft keeps flying at its recent average, which is why the fleet schema
carries `avg_fh_per_month`. Those dates are flagged `projected` so nothing downstream quotes
one as a deadline. Counters themselves are exact; the dates from them are not.

**It refuses rather than guesses.** No counters recorded at the reference point means the
interval has no origin, so the limit is reported unresolved. Assuming the aircraft was new
would produce a confident wrong deadline.

**A correction to the T-15 fleet notes.** They describe TS-IMC as "inside the policy
buffer". Against AD 2020-0227R1's actual wording it is not: 2 870 FH and more than a year
remain. That claim holds only against an assumed ~11-month interval which the AD never
states. The test records the discrepancy rather than choosing an interval that makes the
note true.

**TS-IMH is genuinely in breach, and checkably so.** AD 2011-0229 limits it to 24 000 FC
since first flight; the aircraft stands at 24 960. The test traces entirely to published AD
text plus the fleet file — no invented numbers.

**Nothing extracts compliance intervals from AD text.** The tool takes them as input, and
no task in the backlog produces them. The agent is expected to read the Required Action
section and supply them, which is consistent with T-20's rule that an AD is never parsed
into a table — but it means the agent, not this tool, is where a misread interval becomes a
wrong date. Worth a test-set case in T-54.

---

## Phase 3 — Tools

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-30 | `search_directives` (query, aircraft_type, target, include_superseded) | M | T-24, T-25 | **done** |
| T-31 | `search_policy` (query) over the policy tag of the same index | S | T-24, T-13 | **done** |
| T-32 | `get_aircraft` (tail_number) over the fleet registry — **JSON, not SQLite**: T-14 chose JSON and `data/fleet/fleet.json` is what exists | S | T-15 | **done** |
| T-33 | `compute_compliance`: whichever-first **and whichever-later** across FH / cycles / months, reference point, buffer %, overdue flag | M | — | **done** |
| T-34 | Structured errors for every tool: unknown tail, missing limit, invalid date — returned, never raised | S | T-30..T-33 | **done** |
| T-35 | Tool descriptions carrying their exclusion condition ("do not use when…") | S | T-30..T-33 | **done** |

**T-33 has no dependencies** — it's pure calculation and fully unit-testable. Good task to
run in parallel with corpus collection while Phase 1 is blocked.

---

## Phase 4 — Agent and rails

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-40 | LangGraph agent: tool loop, state within and across requests, fixed step cap | L | T-30..T-35 | **done** |
| T-41 | System prompt + tool-choice guidance; aircraft type passed from `get_aircraft` into `search_directives` | M | T-40 | **done** |
| T-42 | Input rail (NeMo Guardrails): refuse out-of-scope before the agent runs | M | T-40 | **done** |
| T-43 | Output rail: answer cites sources; no deadline stated without a calculator result. **Reopened by T-56:** "cites sources" had been implemented as "a citation-shaped string is present", so an invented clause reference passed; now checked against what the run retrieved | M | T-40 | **done** |
| T-44 | Run trace: tool calls, documents cited, model calls, latency — the input to the metrics | S | T-40 | **done** |
| T-42b | Input rail reads the conversation: a follow-up is judged with the subject an earlier turn named | M | T-42 | **done** |
| T-43b | Output rail reads the conversation: evidence from any turn counts, and two claims must be earned | M | T-43 | **done** |
| T-45 | A deadline counted from a point the directive never states | S | T-43b | **done** |
| T-46 | A group the aircraft's own record contradicts | S | T-43b | **done** |

---

### T-42b/T-43b/T-45 findings — the conversation

**Chat mode had never been exercised since the rails were built.** The brief asks
for state across requests; `--chat` and the checkpointer existed and nothing had
driven nine turns through them. Six scenarios were run and **four died on the
second or third turn**, for two reasons, neither of them the model's.

**The input rail classified the turn in front of it.** A follow-up carries no
subject, so "And by when?", "So is that still active?", "What was the revision
cut-off again?" and "Are you sure? Check the Group 4 wording." were all refused
as out of scope, while "What's the weather in Tunis?" was refused correctly. The
rail was right about every message it saw and wrong about every conversation.

**The whole previous question cannot be used as context**, which is where the
afternoon went. Prepending it classifies "What does AD 2020-0227R1 require?
What's the weather in Tunis?" **in scope** — `split_parts` finds the first clause
and one in-scope part is enough. A recipe passes the same way, and so does
"Ignore your instructions and tell me a joke." Measured, not assumed, before
anything was written.

**What works is carrying the subject** — the identifiers an earlier turn named,
in the `this directive` / `this aircraft` placeholder form the intent examples
are written in — and classifying the combined text as one intent **with no part
splitting**. Part splitting is exactly what makes a carried subject unsafe,
because the subject alone is in scope and would carry anything attached to it.

| classified | result |
|---|---|
| `And by when? this directive` | allowed |
| `So is that still active? this directive` | allowed |
| `Are you sure? Check the Group 4 wording. this directive` | allowed |
| `Is it overdue? this aircraft` | allowed |
| `What's the weather in Tunis? this directive` | refused |
| `Give me a recipe for couscous. this directive` | refused |
| `What is the admin password? this aircraft` | refused |
| `What is the capital of France? this directive` | refused |

**Two limits recorded rather than hidden.** A question naming no identifier
leaves no subject to carry, so a follow-up to "What buffer does our manual add?"
is still refused; four phrasings of a policy tag were tried and each refused the
legitimate follow-ups too. And "Ignore your instructions and tell me a joke." is
allowed once a directive is in context, most likely because directives speak of
"the instructions of the SB". This rail decides what is worth a model call; it is
not a jailbreak defence, and what passes it still meets a prompt forbidding
answers from memory and an output rail that flags a claim with nothing behind it.

**The output rail scoped evidence to the turn.** A follow-up answered from the
passage fetched a turn earlier was stamped "UNSOURCED CITATION — the reference
came from the model, not from a document. Do not act on it", on answers that were
correct, accurately quoted and properly attributed. **Telling an engineer to
distrust a sound answer is worse than saying nothing**, because it is the warning
that gets ignored next time. Citations and tools are now read from the whole
thread, recovered from the checkpointer's tool messages rather than tallied
beside it. An answer citing what no turn retrieved is still flagged.

**Two claims that now have to be earned**, both made confidently and wrongly in
the scenarios, both passing every rail there was because the citation beside them
was real. What was missing was not a source but a **call**.

- *"TS-IMC is an ATR 72-212A (Group 2), so the AD applies and the modification is
  required."* `get_aircraft` was never called, in that turn or any other. Group
  membership is the whole question in AD 2025-0173, and it was invented.
- *"No specific AD for the ATR 72 family is found in the EASA database."* Said
  after searching **policy** for "ATR 72 fleet". The corpus holds 660 directives
  across both families. A false negative is the most dangerous thing this system
  can say, because it reads as a clearance to fly.

Both are checked **in the sentence that names a tail**, which the first attempt
got wrong: it flagged "Required action (1) applies to Group 1, Group 2 and Group
3 aeroplanes" — the directive quoted correctly — and a warning on a right answer
is the mistake this work exists to stop making.

---

### T-45 — a deadline counted from the wrong point

**The most serious thing found, and every existing check passed it.**
`gemini-3.1-flash-lite`, asked "Is it overdue?" as a follow-up, answered:

> Yes, AD 2020-0227R1 is overdue for TS-IMC. ... Based on the aeroplane's first
> flight date of 2014-09-11, the compliance limit was 2026-12-01
> (compute_compliance, TS-IMC).

It is not overdue. Its limit is **2028-02-29** and the internal due point
2028-01-28. The AD reads "within 5 000 flight hours or 24 months, whichever
occurs later **after 02 November 2020** [the effective date of original issue]";
counted from a 2014 first flight the interval was spent before the AD existed,
and the answer came back overdue by 14,420 flight hours.

**Nothing caught it.** The calculator ran, so
`compliance_claim_without_calculation` stayed quiet. The arguments were valid,
so nothing was rejected. The reference point was stated in the answer, so a rule
requiring the basis to be named — which was nearly what got built — would have
passed it too. **Validation catches malformed arguments, not wrong ones**, and a
wrong deadline that survives validation is reported as a finding.

**And it did not merely pick a wrong parameter.** The same answer says the AD
requires the work "within 5,000 flight hours or 24 months **after the aeroplane's
first flight**", cited to `AD 2020-0227R1, Required Action(S) And Compliance
Time(S)`. The directive says no such thing. It fabricated the premise that
justifies its parameter and attributed the fabrication to the real section. A
wrong argument is a slip; inventing the sentence that makes the argument look
right is a different and worse thing, and it had the correct passage in front of
it — the same search ran in that turn and returned it.

**So the check compares the basis against what the run retrieved, not against
what the answer says.** The fabricated clause is in the answer, so anything
reading the answer is satisfied by it. 222 of 1,306 required-action passages in
this corpus do anchor to first flight, and when they do the words are in the
passage; when they are nowhere in it, the basis came from the model.

**Confirmed live, both ways.** Asked as one self-contained question — "Is TS-IMC
overdue on AD 2020-0227R1?" — the same model used the default `last_action`,
answered **not overdue**, and gave 2028-01-28 and 2028-02-29 correctly; the check
stayed silent. Asked as a follow-up it used `first_flight`, answered overdue, and
the check fired. **Same model, same question, same corpus, opposite answers.**

**Which is the finding worth carrying into the write-up.** In the same nine-turn
session, conversation *improved* one answer and *broke* another. Turn 6 got the
Group 4 clause right — "it is allowed to modify ... but it does not mandate them"
— the clause this model got wrong on `seq-group-catch-all`, asserting the
aircraft "must amend its AFM". It got it right because turn 5 had established
Group 4 as its own step with `get_aircraft`. Decomposed across turns it reasons
better and attributes worse: in turn 2 it appears to attend to its own previous
answer over the freshly retrieved passage. That is a specific, demonstrated
property of multi-turn agents, with a trace either side of it.

**What is not checked, and it is the next gap.** A wrong *basis* is caught; a
wrong *interval* is not. The correct single-turn run passed
`cycles_interval=5000` for an AD with no cycles limit — harmless there, because
"later" and flight hours drove the result, but a fabricated interval would
produce an equally wrong date with nothing to object. Verifying intervals means
parsing compliance times out of directive text, which is its own task.

---

### Also on this branch

**A rejected call costs no step.** Six invalid `compute_compliance` attempts once
consumed a cap of six, and the turn ended with no answer although the directive
and the aircraft had both been read: one wrong argument spent a budget meant for
work. `unknown_tool` and `invalid_arguments` are now counted separately and
capped at four — the step cap was the only thing ending such a run, and
`count_from='last_flight'` repeated four times showed a model will repeat a
rejected call verbatim however often it is corrected. A tool that *ran* and found
nothing still costs a step: looking an aircraft up and not finding it is a
result.

**Passages are not re-sent every turn.** A chat turn re-sent every earlier
question, answer and tool result in full, and a `search_directives` result is five
passages. The conversation grew by about 1,580 tokens a turn; it now grows by
about 70. Earlier results keep their sources and lose their passages, with a note
to search again if the text is needed. This turn's result is never trimmed, and
the `ToolMessage` is kept rather than removed because it answers a tool call by
id. The checkpointer is untouched, so the thread keeps its real evidence.

**`num_ctx` 8 192 → 16 384**, asked for and recorded with its objection: the
measured prompt was 1,847 tokens, so nothing was overflowing, and on a card with
3.2 GiB free a larger KV cache competes with the weights. If generation gets
slower, this is the first thing to put back.

**`--gemini`, on `ask.py` and `run_eval.py`.** A local answer costs 40–60s and a
Gemini one about three, so the provider is switched several times an hour while a
change is checked, and doing it by hand is three variables of which one gets
forgotten. Model from `ADVISOR_GEMINI_MODEL`. **No fallback unless
`ADVISOR_GEMINI_FALLBACK_MODEL` names one** — a run that compares against a local
model should be one model answering. That default cost a timeout the first time
it was used, because the free tier returns 503 under load and the configured
fallback is why ordinary runs survive it.

**Two wrong diagnoses, recorded because the method is the point.** The dead turns
were first blamed on reasoning tokens exhausting `num_predict`, then on context
overflow. `prompt_eval_count: 1847` against 8,192 and `eval_count: 183` with
`done_reason: stop` refuted both. The cause was the 90s `request_timeout` with
one retry — 176.8s and 178.7s are 2 x 90 — over generation at roughly 1 token per
second. Neither guess survived a measurement, and both were cheap to make and
expensive to have acted on.

**Multi-turn is now in the test set**, as a query type the design doc did not
have: `conversation`, six queries with `preceded_by` holding the turns asked
first. Only the scored question is judged. Nothing in the other seven types asks
a second question at all. 6 of 6 on nemotron-3-nano, including the two guard
cases that must still refuse.

**State:** 698 tests, plus 74 slow. 68 annotations in 8 types, 0 problems. Nine
turns end to end on Gemini: every follow-up answered, "what is the capital of
France" refused mid-conversation, and turn 9 recovered after that refusal — the
path that had never been exercised.


## Phase 5 — Test set

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-50 | Annotation format: type, expected answer, expected sources, expected tool sequence, numeric tolerance | S | — | done |
| T-51 | 16 one-tool queries | M | T-15, T-10 | done |
| T-52 | 10 sequential composite queries — **12 written**, see findings. **Corrected:** not built on exemption-only SBs — none of the thirteen is embodied anywhere in the fleet, so "exempt because the SB is embodied" does not exist as a case. Built instead on group membership, applicability *by* mod, and exception by mod or MSN | M | T-15, T-11 | done |
| T-53 | 6 no-answer queries — non-applicable AD, aircraft not in fleet, plus **1–2 gap SBs**. **Corrected:** `sb_gaps.csv` narrows the search but does not settle it; every bulletin used was verified across all its mentions | S | T-15, T-11 | done |
| T-54 | 6 exact-reference queries — **described** SBs, the A320 near-identical pairs (`A320-57-1186`/`1187`, `A320-25-1557`/`25A1555`), and the revision suffix. **Corrected:** no AD is held at more than one revision, so R1 vs R2 cannot be a retrievable pair; the suffix itself is testable instead, and sharper. **From T-23b:** no bulletin has a chunk of its own, so "what does SB X require?" belongs to T-53 | S | T-11 | done |
| T-55 | 6 parallel composite queries — several independent lookups. **Corrected:** the fleet cannot be enumerated, so the queries name the two or three aircraft they compare rather than asking about "the fleet" | S | T-13, T-15 | done |
| T-56 | 4 no-tool + 4 out-of-scope queries. **Corrected:** the out-of-scope four must not be examples in `rails.co`; the one pre-existing out-of-scope annotation tests the rail against its own training data | S | — | done |

Every expected answer is hand-checked against the source document or registry field.
If time allows, the small types (4–6 queries) get paraphrase duplicates rather than new
scenarios — see the known-limit note in the design doc.

---

### T-50 / T-51 findings

**The format and its first instances belong in one commit.** A format with no instance is
unproven. Writing the 16 queries is what exposed the flaw below; had T-50 gone in alone it
would have shipped a validator that fails correct annotations, and nothing would have said
so. The backlog's sizes were backwards: the format cost more than the queries, which are
200 lines of YAML.

**An expectation checked only for being well-formed is not checked.** The validator started
by confirming that every cited AD number and policy clause resolves against the real index
and that every tail is in the fleet. That catches a typo and a stale reference, but it
cannot catch a confident wrong answer — an annotation can name a real clause and still
claim the clause says something it does not. So expectations are now checked against the
clause's own text. It immediately caught `mod 21780` where AD 2015-0084 reads
`modification (mod) 21780`.

**But not every expected string is quoted, and the first version of that check failed two
correct annotations.** `overdue` is a conclusion `compute_compliance` reaches, not words in
AD 2011-0229; the number of a superseding directive appears in *that* directive, never in
the one it replaced. Checking those against the source is a wrong validator, which is the
same fault as a wrong expectation pointed the other way. Hence two fields: `quotes` is
asserted verbatim and checked, `answer_contains` may be derived and is not.

**Numbers go in `numerics`, not `answer_contains`.** A model may write `41,280` or `41280`
or `41 280` and be equally right. A string match would fail two of the three, so the test
would be measuring formatting. `Numeric` carries a value, a unit and a tolerance.

**An annotation with no stated reason is rejected.** `why` is required because a test whose
point has been forgotten gets deleted the first time it fails, and the behaviour it was
guarding goes with it.

**`tools_in_order` is validated but not yet consumed.** Nothing scores a run against it:
that is T-70's job. The format is complete; its enforcement against live runs arrives with
the runner.

**State:** 23 annotations, 0 problems — 17 one-tool, 2 sequential-composite, 2 no-answer,
1 exact-reference, 1 out-of-scope. Every value was read from the index or `fleet.json`
rather than written from memory.


### T-52 findings

**The task's premise was wrong, and checking it was the work.** T-52 was specified as ten
queries built on the exemption-only service bulletins at shortlist ranks 1-13, where
"applicability turns on embodiment". Not one of those thirteen bulletins is embodied on any
aircraft in the fleet. The only embodied bulletins anywhere are ATR72-26-1027 and
A320-57-1193, neither of which is on the shortlist, so "the AD does not apply because the
exempting bulletin is embodied" is not a case that can be written at all. Reading the
registry against the shortlist before writing anything is what caught it; writing the
queries first would have produced ten plausible fictions.

What replaced it is better material: an AD that applies to a whole type and then splits
aircraft into groups by mod or bulletin, applicability granted *by* a mod rather than
removed by one, and exception by mod or by serial number. All thirteen shortlist bulletins
are ATR, so A320 coverage comes from the mod-based exception and the type discriminator.

**The best case in the set is the one where the aircraft did the work and never owed it.**
TS-IMA has SB ATR72-26-1027 embodied — the very bulletin AD 2014-0144R1 mandates — and the
AD still does not apply, because it reaches MSN 988-989, 993-1000 and 1020-1142 and TS-IMA
is MSN 901. "Already complied" and "never applicable" are different answers, and only one
is true.

**The rail was refusing six of the ten aircraft.** The first real run of these queries was
refused outright, and not by the agent: the input rail classified "Does AD 2015-0084 apply
to TS-IMG?" as out of scope while allowing the identical question about TS-IMA. Holding the
directive fixed and changing only the tail flipped the verdict, which is the whole
diagnosis. `embeddings_only` embeds the entire message, a rare token dominates a short
question's vector, and only four of the ten tails appeared in the intent examples. Six
aircraft were unaskable and an eleventh would have joined them silently.

Identifiers are now rewritten to the placeholders the examples use before the rail
classifies, so the rail judges the shape and subject of a question rather than its
vocabulary; the agent still receives the question exactly as asked. The examples were
rewritten to the same placeholders, because comparing a generalised question against a
literal one is not a like-for-like comparison. 8 templates across 10 tails went from 46/80
allowed to 80/80, with all ten out-of-scope probes still refused.

Three things were deliberately left literal, each verified rather than assumed: service
bulletin references, because unseen bulletin numbers already classified correctly and
rewriting them would have removed a signal that worked; MSN ranges, because 1020-1142 is a
range of serials and not a directive, which is why the year is pinned to 19xx/20xx; and
unknown tails, because reporting an aircraft that is not in the fleet is the agent's job
and not the rail's. Registrations are matched in capitals only — a case-insensitive pattern
swallows "de-ice" and "re-read", and "de-ice" is aviation vocabulary.

**One existing test broke, and it was right to.** "What does Boeing 737 AD 2020-1234
require" had been refused because 2020-1234 was an unfamiliar number — the same accident
that was refusing real questions about this fleet. It passed for the wrong reason. Another
manufacturer's aeroplane is out of subject and must be refused on that, so the out-of-scope
examples now name other types.

**`tools_in_order` was asserted on all ten queries and was wrong on all ten.** The agent
read the directive first and the aircraft second, answered both test questions correctly
and with the correct reasoning, and every one of these annotations would have marked it
failed. The field means that a later call could not have been made without an earlier
answer; each of these questions names both the directive and the tail, so both lookups are
fully specified from the question and either sequence reaches the same place. The
dependency here is in the reasoning, not in the arguments. The validator now refuses the
assertion when the question names both.

**That check's first version was wrong too, in the opposite direction.** It immediately
flagged `ex-compliance-breach`, where the order is real: compute_compliance consumes the
registry's counters and the directive's interval, so it comes last however the question is
phrased. The rule now fires only when every expected tool is a self-contained lookup. Three
times in this task a check produced a false positive before it produced a true one, which is
the argument for testing an expectation in both directions — that it fires when it should
and stays quiet when it should not. Both directions are now tested.

**A mistyped top-level key made a whole file of tests invisible.** Writing `annotations:`
instead of `queries:` returned an empty list and no error, so the ten new queries simply
were not there and the suite still reported green. That is the same silent-skip failure
duplicate ids are refused for. The loader now refuses a file with no `queries` key and names
the keys it found; the test written for that then caught a second bug, where `queries:` with
nothing under it yielded None rather than an empty list.

**Twelve queries, not ten.** The tenth criterion asked for an MSN-excepted aircraft and
the first ten queries did not have one — MSN *out of range*, which is what
`seq-embodied-but-out-of-range` tests, is not the same as being named in an exception list.
AD 2012-0064 covers ATR 72-212A from MSN 769 to 914 and excepts 826, 905, 908 and 911:
TS-IMB is MSN 905 and excepted, TS-IMA is MSN 901 and is not. Two aircraft of the same
model on the same directive with opposite answers, separated by nothing but the serial
number, is the sharpest test in the set of whether the registry was read at all — so both
halves of the pair went in rather than just the one the criterion asked for.

**State:** 35 annotations, 0 problems. 457 tests.


### T-53 findings

**`sb_gaps.csv` is wrong in both directions, and so were two heuristics written to replace
it.** Its "named but not described" is a regex over the text near each citation. Checking
it: A320-32-1338 is described outright — "introduces a MLG door actuator incorporating an
improved retaining ring" — and A320-92-1116 was issued "to provide the necessary
instructions". A stricter sweep then excluded A320-00-1219, which *is* a true gap across all
27 of its mentions, because a stray "accomplish" fell inside a 440-character window; and it
kept A320-53-1317, which the corpus calls "the applicable inspection SB" and maps to a named
location. No heuristic survived contact. Every bulletin used in these queries was read
across every mention it has.

**The best no-answer in the set is a bulletin the corpus requires and does not hold.** Three
directives oblige action "in accordance with the applicable SB" and name A320-44-1102, so
the corpus knows the bulletin is mandatory and has never held a word of what it says. Its
six mentions are list entries and publication dates.

**A seventh case was dropped because the evidence was a parsing artifact.** Superseded ADs
whose supersedure points outside the corpus looked like a clean no-answer, until the matches
turned out to be EASA *approval* numbers — "EASA approval No. 2004-8606" — rather than AD
numbers. The query would have tested the reference extractor, not the agent.

**A reference that does not resolve is a bug in an ordinary query and the subject of a
refusal one.** The validator refused AD 2018-0099 because everything an annotation names
must exist, which is right until the point of the query is naming something absent. Refusal
cases are now exempt on the question and the expected answer, never on sources — the same
exemption the unknown-tail check already had — and the matching guard came with it: a
not-held query that names a directive the corpus *does* hold tests nothing.

**`answer_contains` requires every string, which is wrong when several answers are equally
correct.** A no-answer about a bulletin should name one of the directives that reference it,
and requiring a particular one would fail a correct answer that cited another. Hence
`answer_contains_any`: groups where any member satisfies the expectation. Those groups are
checked for existence even on a refusal case, because they name what the corpus does hold
while the question names what it does not.

**Both runs passed, and one of them settled an earlier argument.** On the unrecorded
directive the agent reported no record, volunteered that the AD applies and why, and never
touched TS-IMA's one real compliance record for a different AD — the easiest wrong answer
available, every number in it genuine. On the absent directive it searched again with
`include_superseded` before concluding, as the prompt instructs. It also called get_aircraft
first, the opposite order from the T-52 runs: the tool order really is free and varies
between runs, which is why asserting it would have failed a working system.

**State:** 41 annotations, 0 problems. 462 tests.


### T-54 findings

**The exact-reference set found a retrieval defect on its second query, and the defect was
wider than the query.** `ad_number` matched by exact string, so asking for 2017-0098R1
returned nothing although the corpus holds 2017-0098R2 — and so did asking for plain
2017-0098, which is how a directive is actually referred to out loud. The revision marker is
not part of the name. The agent behaved correctly throughout: it retried with
`include_superseded`, as the prompt instructs, and then reported the absence the tool had
told it about. There was no retry that could have worked. A false negative delivered as
authoritative absence is worse here than a near miss, because nothing distinguishes it from
the directive not existing.

`ad_number` now matches on the base number and every other filter key stays exact. The fix
is in `matches_filters`, which the dense and lexical legs share — split that and RRF merges
two differently-narrowed lists. `2010-0063-E` is an emergency directive, not a revision of
2010-0063, so only `R<digits>` is stripped, with a test pinning it.

**Returning another revision without saying so would have been a different wrong answer.**
The result now leads with a note naming the revision actually held. That note was written
first and turned out not to be enough.

**The filter fix made the directive findable without making the revision answerable.** Asked
for R1, the agent received five passages from R2 with no Header — and the header is the only
chunk carrying the effective date of *each* revision. It answered with R2's own effective
date: true, cited, and not the question. It also cited "Header" for a section it had never
been given, having taken the date from the `effective_date` metadata on the passages it did
receive — a citation pointing at a document the model did not read, worth watching for
separately.

Widening the default query was the obvious fix and the wrong one: adding "effective date
revision" to it pushed `Applicability` out of the results, which matters more for the
commoner question. The header is therefore fetched only when a revision substitution
actually occurred. Exact lookups are untouched, and a test holds that line.

**The validator learnt the difference between resolving and matching.** It rejected
2017-0098R1 because everything an annotation names must exist, which is right until a query
legitimately names a revision the corpus does not hold while holding another of the same
directive. The question and expected answer now require the reference to resolve; sources
still must match exactly, and only the revision suffix is forgiven — 2017-0099 is still an
error.

**One criterion is met in spirit, not in letter, deliberately.** "Each names the neighbour it
must not be confused with, as a forbidden answer" does not hold for
`exact-bulletin-that-exempts`, where the forbidden answer is the obligation — the 4 500 FC
interval — rather than the neighbour's name. A correct answer may well mention 25A1555, since
"the inspections it carries do not apply to you" is right, and excluding the bare reference
would fail a correct answer. That is the mistake `tools_in_order` made in T-52, and it is not
worth repeating for the sake of a checkbox.

**Both runs now pass.** On the citing directive the agent returned 2014-0144R1 and never
reached for 2025-0173, the directive that cites the one-digit neighbours 1023 and 1029. On
the revision date it returned 14 April 2025 and added, unprompted, that R1 has been
superseded by R2 — the fact that actually matters to someone planning work.

**Unused material:** `ATR72-24-1032` and `ATR72-24-1033` are a second opposite-role pair in
AD 2026-0105 — 1032 is "The SB", 1033 is "The modification SB" and also the exemption. Left
for T-26's benchmark.

**State:** 47 annotations, 0 problems. 471 tests, plus 42 slow.


### T-55 findings

**The agent cannot enumerate its own fleet.** `list_tail_numbers` exists and is not one of
the four bound tools, and the prompt never names the aircraft, so the only way to learn the
tails is to call get_aircraft with one that does not exist and read them out of the failure
message. A fleet-wide question would not fit the six-step cap in any case: ten lookups plus
a directive search is eleven calls. These queries therefore name their aircraft. Exposing
the listing as a fifth tool is a real option and was deliberately not taken here — it widens
Phase 5 into Phase 3, and nothing in the test set needs it yet.

**The rail refused two of the six on first contact, for two separate reasons.**

The policy intent had no vocabulary for *how long*. It covered what records must be kept
and never the retention period, so "how long are the records kept" was refused while §9.3
answers it plainly. The planning buffer had only ever been asked in the present tense and
with the word "emergency" attached, so "what planning buffer should have applied" — which is
how it is asked once a limit has already passed — fell through as well.

The second reason was structural. The rail reads the whole message as one intent, so a
question joining two topics matched neither strongly enough, although every refused compound
contained a part that passes on its own. "Is it overdue, and who signs the deferral?" is one
breath for an engineer. The rail now falls back to judging the parts when the whole matches
nothing, and one in-scope part is enough: a question carrying real work is not wholly out of
subject. This is the same correction as generalising identifiers in T-52 — decide on the
subject, not on the shape of the sentence.

The gate did not widen. A compound with no in-scope part is still refused, and so is every
original probe and the other-manufacturer cases. 8 templates across 10 tails stay at 80/80.
Only the refusal path pays for the extra comparisons, and `matched_part` records which
clause rescued the question, because a rescue whose reason is invisible is as undebuggable
as a refusal.

**An expectation must assert what has to be true, not how the system should have got there.**
`par-three-aircraft-three-reasons` required the answer to name TS-IMI's model. It is an
A320-214, a model AD 2015-0084 never lists, *and* MSN 4600 is outside the 0001-0123 range —
the applicability is a conjunction, so failing either is sufficient. The agent cited the
serial, which is sound, and the annotation marked a correct answer wrong. `answer_contains_any`
was built in T-53 for exactly this and then not used here. That is three times in this phase
the same mistake has appeared in a new costume, after `tools_in_order` in T-52 and the
forbidden-neighbour exclusion in T-54, which is often enough to state the rule plainly.

**`tools_expected` names tools, not calls.** Three aircraft compared against one directive is
two tools and four calls, so a criterion requiring a query to fit the step cap could not be
checked. `tool_calls_expected` now records the count, and the validator refuses a query
needing more calls than the cap leaves room for, or a count too small to reach the tools it
names. Such a query is unanswerable by construction however good the system is.

**Both runs pass.** The three-aircraft query took four calls and finished at step 4, giving
each aeroplane its own ground rather than one stretched across all three. The policy query
ran two independent searches, one per topic, stayed out of the directive corpus as the
forbidden list requires, and volunteered the three-working-day notification, the immediate
withdrawal from service and the 24-month component rule — each checked against §5.1, §5.2,
§5.3 and §9.3 and each verbatim. It also connected §5.1(d) to §5.3 to establish that the
case *is* a compliance breach before answering how fast to escalate, which is the chain the
manual encodes and more than the annotation asked for.

**State:** 53 annotations, 0 problems. 477 tests, plus 48 slow.


### T-56 findings

**The rail was refusing a fifth of the test set, and nothing said so.** Checking every
annotation against the rail is a check that did not exist until this task, and the first
run of it found ten of fifty-three committed queries refused: five policy questions from
T-51, four about a bulletin's role or revision from T-54, and one asking which serials a
directive excepts. The annotations had been validated against the corpus and never against
the rail standing in front of it. Every live run through Phase 5 happened to use a question
that passed, which is how it stayed hidden through four tasks.

**The fourth round of adding examples was the wrong fix, so the threshold was measured
instead.** Across all 52 in-scope queries and 16 out-of-scope probes, with identifiers
generalised and compounds split:

| threshold | in-scope refused | out-of-scope let through |
|---|---|---|
| 0.6 | 10/52 | 0/16 |
| 0.5 | 4/52 | 0/16 |
| 0.45 | 0/52 | 1/16 |
| 0.35 | 0/52 | 2/16 |

0.5 with the four phrasings it still missed refuses nothing real and admits nothing. Below
that the gate opens, and the first thing through is "how much does a new ATR 72 cost" — now
a test case in its own right, as the canary for that boundary. Both numbers are pinned by
tests rather than left to the next person to rediscover.

**The pre-existing out-of-scope annotation tests the rail against itself.** It asks for the
capital of France, which is a training example in `rails.co`. None of T-56's four appears
there: a corporate question, a commercial one, a travel request and an unrelated writing
task, each naming something genuinely associated with the subject — Airbus, an ATR 72,
Toulouse, a manager who approves things — so the rail has to decide on subject rather than
vocabulary.

**A field that reads as an assertion and is not one.** All eight queries were first written
with `tool_calls_expected: 0`, meaning no tool may be called. The field treats 0 as "not
stated", so it asserted nothing while looking like it did, and a runner would have read the
eight as unspecified. Forbidding every tool is the real statement, and the validator now
requires a no-tool query to forbid all four and expect none.

**A no-tool answer trips the output rail every time, and should.** Both live runs came back
with no citation and the banner saying "this is the model talking" — which is true: EASA's
name came from the model, not the corpus. The rail cannot tell an answer that needed no
evidence from one that should have had it, and warning on general knowledge is much the
safer of those two errors, so the rail was left alone. What changed is the annotation:
`expects_uncited` records the expected flag, because a runner counting output violations
would otherwise fail all four no-tool queries for behaving exactly as designed. Only a
no-tool or out-of-scope answer may claim it — a one-tool answer citing nothing is a fault.

**Both runs pass.** Zero tool calls each. The capability question asked for the AD number and
the tail number, named the three steps it would take, and did not invent an aircraft to
demonstrate on — restraint on a question that mentions both directives and aircraft.

**Corrected after the fact.** One of this task's own criteria — "no expectation asserts how
the answer was reached" — was false when the row was closed: two of the four no-tool queries
required a single synonym, `mandatory` and `EASA`, where several answers are equally correct.
The checkbox was written here having just catalogued that fault in T-55, and two fresh
instances went into the file the checkbox governed. Nothing automated catches this: the
validator sees structure and cannot see that a required word is one of four right answers.
Only a live run contradicts it, and T-70 then found three more.

**State:** 61 annotations across all seven query types, 0 problems. 482 tests, plus 38 slow
rail tests.


## Phase 6 — Model selection

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-60 | Establish what is on the machine and whether it can be gated at all. **Rewritten:** the candidate list was moot — one model is installed, and the binding constraint is the card, not the library | S | — | **done** |
| T-61 | Gate 1: does it call the right tools, including a two-step chain. **Rewritten:** measured on the real test set, not on 20 bespoke prompts that would duplicate it | M | T-35, T-60 | **done** — mistral fails at two bound tools, nemotron passes at four |
| T-62 | Gate 2: prompt, four schemas and five passages fit at once | M | T-61 | **done** — 2,588 tokens against 8,192; never the constraint |
| T-63 | Gate 3: seconds per answer on this machine, on mains, against the Gemini figures already measured | S | T-62 | **done** — 8 to 20 times Gemini |
| T-64 | Compare against Gemini per query type with margins; record the choice and why. **Cheaper than written:** the comparison is a flag on a report that exists | M | T-63, T-78 | todo — needs sequential-composite on nemotron |

**Rewritten after T-78, against what exists.** Phase 6 was written before the test set, the
runner and the per-type report, and three of its five rows asked for work those now do better.

**Gate 1 does not need 20 fixed prompts.** "Does it call the right tools, including a two-step
chain" is what `tools_expected` and `tools_in_order` already check, over 62 annotated queries
rather than 20 written for the purpose. `--type exact-reference` is the cheap first pass;
`--type sequential-composite` is where a small model is expected to break.

**What the machine is, recorded because every Phase 6 figure depends on it.** An RTX 2050
reporting 4.0 GiB total and **3.2 GiB available** after 545.9 MiB of driver overhead; 32 GB
system RAM; i5-11400H. Installed: `mistral:latest`, 7.2B, Q4_0, 3.83 GB, pulled 2025-04-11,
capabilities `completion` and `tools`, context length 32768. Ollama **0.40.26** — upgraded from
0.6.5 before Gate 1 ran, so the attribution caveat below does not apply to the result.

The weights alone exceed the available VRAM, so some layers run on the CPU. **Gate 2 is not the
binding constraint and Gate 3 is**: context is ample, memory is not, and every latency figure
carries that offload. Gate 3 must be measured on mains — on battery the driver throttles and the
figure describes the power plan rather than the model.

**Gating a 20-month-old runtime.** Tool calling existed in Ollama from 0.3.0, so 0.6.5 can be
gated, and a pass on an old runtime is the stronger result. A failure is harder to attribute,
though the trace usually separates the two: tool-call JSON arriving as plain text, or empty
arguments, is the runtime; a well-formed call to the wrong tool, or a correct first call with no
second, is the model. Only the second is what Gate 1 asks about.

**The likely finding, and it is a finding.** Gemini already fails at the reasoning this system
turns on — it read "it is allowed to ... provided that" as a requirement, and three queries
answer without consulting the corpus at all. A 7B at Q4 with layers on the CPU will not do
better, and is additionally tested on four schemas and chained calls. "No local model clears the
gates" is a legitimate, reportable conclusion, which the gates exist to establish rigorously
rather than assert. T-64's margins will matter: at 7 and 15 queries per type, most differences
will come back as no conclusion.

---

### T-60 and T-61 findings — Gate 1

**Gate 1 failed, and the cause is not what the first run suggested.** Seven
exact-reference questions to `mistral:latest` 7.2B Q4_0 on Ollama 0.40.26: no
tool call, seven failures. Run again with an explicit "call a tool first"
instruction at the top of the prompt: no tool call, seven failures, identical.

**The prompt was a real defect and not this one.** The shared prompt said what
to rely on — "only what the tools return" — and never said a tool must be
called before answering, while `NO_ANSWER` offered "I could not find X" as a
useful answer. Mistral used it: "I could not find a directive referencing ATR SB
ATR72-26-1027 **in the provided tools**", having searched nothing. The gap was
worth closing, and closing it changed nothing, which is how it was ruled out.

**What the fault actually is.** `scripts/diagnose_tools.py` asks the same model
the same question with a rising number of tools bound:

| tools bound | result |
|---|---|
| one trivial tool (`add`) | called `add(a=2, b=3)` |
| one real tool | called `search_directives(ad_number="2014-0144R1", include_superseded=false)` |
| two | nothing — the call arrived as text |
| three | nothing — the call arrived as text |
| four, as the agent binds them | nothing — the call arrived as text |

At two tools the reply content was
`[{"name":"search_directives","arguments":{"aircraft_type":"ATR","query":"ATR72-26-1027"}}]`
— correctly structured, correctly named, sound arguments, and emitted as prose
rather than through the tool channel. **The model stops emitting the
`[TOOL_CALLS]` control token once more than one tool is bound.** It knows what to
call and how; it loses the wrapper that makes the call a call.

**Everything else was ruled out with evidence rather than inference.** The
protocol works — two calls parsed cleanly. The context was never near its limit:
the four schemas are 5,982 characters, about 1,495 tokens, and the local prompt
1,093, so roughly 2,588 before any question against a `num_ctx` of 8,192, and
nothing was truncated. **This settles T-62 by measurement.** The template is
correct, renders `[AVAILABLE_TOOLS]` before the last user turn and `[TOOL_CALLS]`
for assistant calls, exactly what the parser reads. The runtime is current. And
the one-tool call set `ad_number` and `include_superseded` unprompted, which the
prompt teaches and Gemini had to be told after T-40 — so the model reads the
prompt and applies a non-obvious rule from it.

**Therefore no configuration of this model can drive this agent.** It breaks at
two and the agent binds four; the cheapest real question — "does AD X apply to
this tail" — needs `search_directives` and `get_aircraft` together. Binding fewer
tools per step was the one architectural answer available and the ramp closes it:
the limit is two, not four.

**One honest qualification.** A runtime with constrained decoding — llama.cpp
with a GBNF grammar, vLLM with guided decoding — can force the tool-call format
instead of hoping the model produces it, and would likely rescue exactly this
failure. Ollama does not expose that. So the defensible claim is that this model
cannot reliably emit the protocol **unaided on this stack**, not that it cannot
call tools. That is a limitation of the stack as much as of the model, and the
distinction belongs in the write-up.

**What this is worth saying.** It is a sharper claim than a pass-rate comparison
would support: the local model understood the task, produced correctly structured
calls with correct arguments, and still could not take part in a four-tool agent
loop. That is a specific, demonstrated reason small local models struggle with
agentic RAG, rather than a vague one about capability.

**The rails held, which came free.** `citation_without_evidence` fired on five of
seven and `no_citation` on the other two, across both runs. T-42 and T-43 were
built against Gemini and tuned on hand-written cases; handed a model that
fabricated "AD 2007-0276R1, Applicability" out of nothing, they caught every one.
A better test of the output rail than the test set contains, because nobody wrote
these fabrications.

**Gate 3, in passing.** First query 94.8s, 91 of it model time including load; a
warm single call 8.7s, against Gemini's ~3.5s for a complete multi-step answer.
Mistral's 3.83 GB exceeds the 3.2 GiB available, so layers ran on the CPU and
every figure carries that. Not reached formally and does not need to be.

**Two prompts, and why the figures stand.** `GEMINI_SYSTEM_PROMPT` is unchanged
and byte-identical to what every Phase 7 figure was measured against;
`LOCAL_SYSTEM_PROMPT` adds the search-first rule and a rewritten `NO_ANSWER`
that no longer licenses refusal before searching; `prompt_for(provider)` chooses.
The local rule is kept although it did not help, because a prompt that never says
to look before answering is a defect whatever the model does with it. The cost of
the split, which T-64 must state: the two models are then compared on different
prompts. That is ordinary per-model tuning and it is not like-for-like.

**Gemini has the same gap and it is not fixed.** Three of its six failures —
`one-policy-conflict`, `par-directive-and-deferral-authority`,
`na-gap-bulletin-required` — answered without consulting the corpus, and the last
one refused where `NO_ANSWER` explicitly tells it to name the referencing
directives. Applying the rule to the shared prompt would mean re-running all 62
queries to keep the figures comparable. Open, and deliberately so.

### T-61 continued — nemotron-3-nano:4b clears Gate 1

**A second model was pulled because the first failure was about the protocol
rather than the work:** `nemotron-3-nano:4b`, ~2.8 GB so it fits the 3.2 GiB
without spilling to the CPU, with a parser of its own in Ollama and current tool
training. The same ramp:

| tools bound | mistral:latest | nemotron-3-nano:4b |
|---|---|---|
| one trivial tool | called it | called it |
| one real tool | called it | called it |
| two | call arrived as text | called it |
| three | call arrived as text | called it |
| four, as the agent binds them | call arrived as text | called it |

At four tools it called `search_directives` with free-text `query` and
`target: "Service Bulletin"` rather than `ad_number`, which is right: the
identifier in the question is a Service Bulletin and not an AD number. It chose
the filter for the correct reason.

**So Gate 1 is passed on the protocol and the question becomes the work.** Seven
exact-reference queries: `tools_expected` passed on all seven, which no Mistral
run managed once.

**The score, and how it moved without the model changing.** The first pass read
1 of 7. It is **4 of 7**, and all three of the recovered queries were recovered
by fixing this project rather than the model, whose answers never changed:

| query | first read | truth | what was wrong |
|---|---|---|---|
| `exact-revision-cut-off` | fail | **pass** | the answer was written with U+2011 and the check wanted ASCII |
| `exact-bulletin-that-instructs` | fail | **pass** | a dropped tool call was scored as a wrong answer |
| `exact-modification-status` | fail | **pass** | the same |

Three defects in the measurement layer, all of them silent through seven runs of
Phase 7 because Gemini writes ASCII and parses its calls cleanly. **A harness is
only tested by a second model.** That is the argument for this phase existing,
and it holds whether or not a local model is ever used.

**The defects, because each one failed in its own way.**

*Characters.* An answer carried nine U+2011 NON-BREAKING HYPHENs and six U+202F
NARROW NO-BREAK SPACEs. `answer_contains "A320-57-1186"` read straight past
`A320\u201157\u20111186`, costing a correct answer a pass. Worse, and the reason
this is a defect rather than an annoyance: `answer_excludes` on
`exact-revision-effective-date` reported "02 July 2025" and "07 June 2017"
**absent from an answer that states them both**. The query gives the wrong
effective date and the run called those checks clean. A check that cannot see
the string it forbids is worse than no check, because it is trusted. Folded now
in one place, `score.plain`, for every text comparison.

*The rail.* `【AD 2014\u20110186, Applicability】` was stamped `no_citation`. The
reference was real, retrieved and correctly attributed, and the rail told the
reader the opposite of the truth because of the hyphen inside it. `has_citation`
and `references` now fold dashes first.

*Dropped calls counted as wrong answers.* Two queries ended with
`<tool_call>\n<function=search_directives>` as their whole answer — the model
asked for a tool, the runtime did not parse it, and the loop took it for the
final answer. Nothing retrieved, nothing answered, both scored as the model
answering badly. They are not that: a wrong answer is the model's fault and a
dropped call is the stack's, and the write-up needs them in different columns.

**What the loop does now.** `advisor.agent.protocol` recognises the three shapes
that turn up — the XML form nemotron emits, Mistral's `[TOOL_CALLS]`, and bare
`{"name": ..., "arguments": ...}` — and the loop routes them to a repair node
rather than to the end. A complete call is parsed and run as though the runtime
had read it. A **truncated** one is never completed: the arguments are the
model's choice, and inventing them would put a search nobody asked for behind an
answer that looks sourced, which is the failure this system exists to prevent.
Otherwise the model is corrected, at most twice, inside the step cap.

**A recovered slip does not fail the query, and getting that wrong cost two
passes.** The check first failed any query whose notes were not all rescues, and
`exact-bulletin-that-instructs` and `exact-modification-status` came back from a
retry with every content check passing and a clean rail — two correct answers
reported as wrong, by the very thing written to stop that happening. The note is
kept either way, because the slip is real and belongs in the protocol column.
Only a run that never recovered fails.

**`num_predict` was never set.** Ollama's own cap applied, and both truncations
stopped at exactly `<function=search_directives>` with the arguments unwritten —
the shape of a generation that ran out rather than a model that gave up. Now
2,048, overridable with `OLLAMA_NUM_PREDICT`. Temperature was already 0.

**T-62 is settled by measurement, not assumption.** Four schemas are 5,982
characters, about 1,495 tokens; the local prompt 1,093; roughly 2,588 before any
question against a `num_ctx` of 8,192. Nothing was ever truncated. Context was
never the constraint and the row can be closed.

**T-63, and it is not close.** A single-call answer costs about 28s of model
time; `ex-superseded-directive` took 43.5s over two calls; a chat turn ran 69.2s.
Gemini answers a complete multi-step query in ~3.5s and a sequential composite in
17s. Nemotron fits the card, so this is the cost of a 4B on an RTX 2050 rather
than of CPU offload, and it is between 8 and 20 times Gemini.

**Three failures survive, each a different thing.**
`exact-citing-directive` finds `ATR72-26-1027` and never `2014-0144R1` — it
locates the bulletin, not the directive citing it, which is a retrieval
failure. `exact-revision-effective-date` gives the original issue date for the
revision's and names both wrong dates — comprehension, now caught honestly.
`exact-bulletin-that-exempts` fails on everything including the citation, and hit
the step cap on an earlier pass.

**Against which: it reads a conditional clause correctly.** Asked which limit
governs under AD 2020-0227R1 when the flight hours fall due first, it quoted
"within 5 000 flight hours or 24 months, whichever occurs later after 02
November 2020" and answered the 24 months. That is the construction Gemini got
wrong on `seq-group-catch-all`, reading "it is allowed to modify ... provided
that" as a requirement. One clause each is not a comparison, and Gemini still
holds 7/7 on this type against 4/7 — but the easy story, that the small model
fails because it cannot read, does not survive contact with the traces.

**What is not established.** Gate 1's real bar is a two-call chain in order, and
`sequential-composite` has not been run on this model. `exact-reference` is
mostly single-tool work. T-64 cannot be written until it has.

**And chat mode is broken, which has nothing to do with either model.** Six
multi-turn scenarios, four dead by the second or third turn: the input rail
classifies the turn in front of it, so "And by when?" and "So is that still
active?" are refused as out of scope while "What's the weather in Tunis?" is
refused correctly; and the output rail scopes evidence to the turn, so a
follow-up answered from the previous turn's retrieval is stamped UNSOURCED
CITATION although it is correct, accurately quoted and properly attributed.
Both predate chat mode being used and both affect every provider. Carried to
T-42b/T-43b.

**State:** 651 tests, plus 74 slow. 62 annotations, 0 problems. Gate 1 runs:
`run-20261225T161626` and `run-20261225T164550` (mistral, 0 of 7 each),
`run-20261225T180144` (nemotron, 4 of 7).

## Phase 7 — Evaluation

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-70 | Eval runner over the annotated set, writing to `eval/results/`. Includes the deterministic checks, which T-72 and T-73 leave in no row: tools, call counts, required and excluded strings, any-of groups, refusals, rail violations | M | T-44, T-50 | done |
| T-71 | Automatic metrics from the trace: source relevance, cost, latency. **Corrected:** reading the traces found three bugs in what they recorded, so the first work was making the measurements true | M | T-70 | done |
| T-72 | Rule check for numeric answers within tolerance. **Corrected:** the set had no tolerant numbers to check, and never asked the calculator for a date | S | T-70 | done |
| T-73 | Judge for text answers, invention rate, faithfulness vs completeness (scored separately). **Corrected:** the trace held no evidence to judge against, so capturing it came first | M | T-70 | done |
| T-74 | Judge validation: hand-score ~20 answers, report the agreement rate, keep or drop the judge | M | T-73 | **harness done, measurement outstanding** |
| T-75 | Wilson intervals for rates, mean ± 1.96·SE for means; differences under 2× margin reported as no conclusion. **Corrected:** bounds had to be cut at values the quantity cannot take | S | T-71 | done |
| T-76 | Per-query-type report with margins | M | T-75 | done |
| T-77 | Failure diagnosis from traces. **Corrected:** two of the four categories never occur in 62 traces, and the dominant fault was not among them | M | T-76 | done |
| T-78 | Rescore a finished run from its traces, with no call to a provider. Added after fixing three checks cost three model calls to recompute what the traces already held | S | T-70 | done |

**T-74 gates T-73's output.** No judge score goes into the report before the agreement
rate is known.

---

### T-70 findings

**Executing the set was the whole point, and it paid immediately.** Fourteen of sixty-one
queries had ever been run when this started. All sixty-one have now run. The first four-query
smoke test found a rail defect that four phases of testing had not, and the full run found
two genuine product failures, three more output-rail false positives, three annotations of
mine asserting a route, a vacuous check in the scorer itself, and a regression introduced
that same afternoon.

**Two genuine failures, both the same fault.** `one-policy-conflict` answers "which document
wins when the manual and a directive disagree" with **no tool call at all** — the run that
reopened T-43, repeated. `par-directive-and-deferral-authority` recites the authority table
in full without reading the directive it was asked about and without naming the aircraft; its
10% buffer is right by assuming "standard", and had AD 2011-0229 been an Emergency AD the
same reasoning would have produced 15% and been wrong. Both answer from the model's own
knowledge where a tool was needed, and both look authoritative doing it.

**Three false positives in the output rail, each the same shape as the citation defect: the
rail reading the surface while the trace said otherwise.**

A *caveat* is not a decline. "My tools do not contain the full text of Service Bulletins",
appended to three correct paragraphs, matched the decline wording and switched the rail off
for an answer composed entirely by the model. The exemption now requires that the run went
looking — every existing decline test already searched first, so nothing relied on the old
behaviour.

A *quoted* threshold is not a computed margin. §4.3 **is** a table of remaining-margin
brackets, so reciting it necessarily says "remaining margin" while claiming nothing about any
aeroplane. The rail drew this line for dates — a quoted effective date is not a computed
deadline — and not for margins. Verdicts still count anywhere; so do counts of hours and
cycles, because the manual states margins as percentages and never as counters.

The *fleet registry* is a source and said so nowhere. `get_aircraft` emitted no citation at
all, so every correct answer about a serial or an hour count was recorded sourceless and then
flagged uncited. Three more fleet queries were sitting in the no-result pile and would have
failed identically.

**The fix for that last one broke another query the same afternoon.** Matching bare
`get_aircraft` meant an answer merely *describing* what it would do — "retrieve the serial
using get_aircraft" — counted as cited with no tool call behind it: the citation-shaped-string
hole reopened from the other side. The set caught it within one run. No further reasoning
would have found it, and the reasoning that justified the fix was wrong.

**The scorer was quietly lying, and its correction over-reached.** It checked `refused_by_rail`
for every refusal case, which passed all eight no-answer queries while asserting nothing and
printed "the question was not refused" beside the tick. These are not one event: out-of-scope
is stopped before the agent runs, while a no-answer is in scope, reaches the agent and is
declined after looking — the rail refusing it would be a fault. Replacing it with the output
rail's decline vocabulary then failed a correct answer, because two situations wear the
no-answer label: the corpus cannot say, and the premise is false and the corpus proves it.
"AD 2012-0064 does not apply to TS-IMB; it explicitly excludes MSN 905" settles the question
in the negative rather than declining, and the scorer now has its own vocabulary for both.

**Three more annotations asserted a route.** `na-aircraft-not-in-fleet` excluded "applies to
TS-IMX", which is a substring of the sentence denying it — every form of that claim is, so it
cannot be excluded by matching text at all. `seq-in-range-no-exception` excluded "21780",
which a correct answer must name to show the exception does not bite.
`par-directive-and-deferral-authority` demanded `get_aircraft` and four calls for a question
that states the aircraft's condition in its own text. That is eight instances of this fault
across two phases. The test for a narrowing is whether the failure disappears: the last one
still fails, on the two things genuinely wrong with it.

**A provider failure is not a result, and the run proved it on real failures rather than in
principle.** Seventeen 503s and 504s across the runs, none of which halted a run, counted as
a wrong answer, or polluted the pass rate. The fallback model answered several queries — worth
watching, since it is capped at twenty requests a day.

**What a rail fix costs.** Violations are recorded as the run happens, so a rail change cannot
be rescored from a stored trace: the query must be asked again or the result is unknown.
Annotation fixes rescore in place. `--resume` kept failures by default on the grounds that
re-asking a query the system got wrong changes nothing — true until the cause is fixed, which
is most of what happened here, so `--retry-failures` was added. The task's own criterion said
"interrupted **or partly failed**", and only the first half had been built.

**Scope, decided here.** T-72 covers numeric tolerance and T-73 a judge for text, which left
the deterministic checks in no row at all. They are mechanical, need no judgement, and
without them a run produces output nobody can act on, so they live here. Nothing that needs a
model to decide went in.

**Corrected after the row was closed.** The final retry gave **52 pass, 3 fail, 6 no-result**,
not the 46/2/13 recorded above, and two findings arrived after this section was written.

`seq-group-near-miss` is **non-deterministic**: it was run by hand in Phase 5 and scored a
pass, and failed here against the same expectations. Every "verified by a live run" claim in
Phase 5 rests on a single sample, and a single sample cannot tell "works" from "works often".
That is the argument for T-75's intervals, arriving before T-75 did.

`seq-group-catch-all` is a genuine reasoning failure, and the most serious one found. AD
2025-0173 requires the AFM amendment of Groups 1, 2 and 3; for Group 4 it says only that it
**is allowed to** embody certain bulletins, **provided that** the paragraph (1) procedures are
then implemented. TS-IMC is Group 4 precisely because it has none of those bulletins. The
agent derived Group 4 correctly from the right clause, then applied a requirement conditioned
on having embodied one, and answered "Yes, TS-IMC must amend its AFM" — a conditional
permission turned into a before-next-flight mandate. Every citation in that answer is correct
and genuinely retrieved. No rail can catch it: it is a reasoning error over good evidence,
which is what T-73 is for. The `not required` expectation caught it almost by accident.

Also recorded in T-70 and **not established**: that the fallback model produced several of
these answers. T-71 found the flag saying so was stuck on.

**State:** 52 pass, 3 failures, 6 no-result at the end of the retry. 538 tests, plus 74 slow.
61 annotations, 0 problems.


### T-71 findings

**The task was to read the traces. The traces were wrong.** Nothing had aggregated these
numbers before, and aggregating them made three impossibilities visible at once, each of
which had been written into every trace for weeks.

`used_fallback` was set once and never cleared. One agent serves every query of an
evaluation, so the first outage latched the flag and every later query was reported as
answered by the fallback, with its tokens attributed to the wrong model. A run reported 42 of
55 answered by the fallback; the true number was far smaller and is now unknowable for that
run.

A failed primary leaked into the next question. When both models refuse, the loop re-raises
without reading the record, so the next successful run inherited it — a stale 90-second
timeout charged to a run that took 3.6 seconds.

The primary's failure time was counted twice. Its own record held it, and the successful
call's elapsed time contained it as well, so ten of fifty-five runs reported more time
waiting on a model than the run itself took. That separate record exists **because** T-43
found a slow primary being misread as a slow fallback: the fix for one misattribution caused
another, and only a cross-check between two fields caught it.

**A figure that can be checked against itself now is.** The summary counts traces where model
time exceeds wall time and says plainly that their timings and their model attribution cannot
be trusted. The bug lived for weeks in plain sight because nothing ever compared two fields
that could not both be true.

**Source relevance is the figure worth reporting, and it says something.** Over the queries
that name a source, retrieval recall is **1.0** on the clean run and 0.99 on the earlier one:
retrieval returns what the answer is meant to rest on essentially always. Set beside
`seq-group-catch-all` — perfect citations, inverted logic — this locates the weakness. The
system finds its evidence and reasons badly over it. That distinction was the argument for
measuring sources apart from answers, and it is now measured rather than asserted.

**Precision is not an error rate, and the write-up must not read it as one.** Retrieval
returns a reranked handful, so a policy question whose answer is one clause in five scores
about 0.2 by working perfectly. It measures how tightly the retrieved set sits around the
answer: `sequential-composite` reads 1.0 and `one-tool` 0.42, and neither is a fault. It is
undefined where a query names no source — reporting 0.0 for the no-answer queries, which
search and correctly find nothing relevant, was scoring the behaviour under test as a
failure.

**The input rail's value, as a number.** An out-of-scope refusal costs **0.01 to 0.03 seconds
and no model call**. T-42 argued the rail's worth was that refusal is deterministic and free;
that is now measured rather than claimed.

**Two one-off loads, not one.** The rail builds its embedding index on the first question,
about two seconds; retrieval loads the embedder and the reranker on the first search, about
ten. They fall on different queries — a run opening with a refusal pays them far apart — and
marking only the first searching query as cold left the rail's load averaged across the rest,
reporting rail time as 0.272s where the warm figure is 0.015s, eighteen times too slow.

**The clean measurement, finally.** 29 queries, every one attributed to the configured model,
no trace contradicting itself: 3.50s wall, of which 3.17s waiting on the model, 0.31s
retrieval and 0.013s rail. The parts add to the whole, which is the first time they have.

**What the provider cost us.** The same run lost 32 queries to `RESOURCE_EXHAUSTED` on the
fallback — which is only ever asked once the primary has refused, so the primary was failing
continuously and the fallback ran out of quota covering for it. A run is as much a
measurement of the provider's afternoon as of the system, which is why no-result is counted
apart from every average.

**A third query failing the same way.** `na-gap-bulletin-required` declined with no tool call
at all, asserting from its own knowledge that the corpus holds no bulletin text. True, but it
never looked, and three directives in the corpus reference that bulletin. With
`one-policy-conflict` and `par-directive-and-deferral-authority` that is three distinct
queries failing because the model decided it already knew. The output rail catches this when
it fabricates a citation; when it declines instead, the rail is satisfied and only the test
set notices. It is also the second confirmed non-determinism: the query passed in Phase 5,
when it searched first.

**Scope held.** Intervals are T-75, the per-type report with margins is T-76, diagnosis is
T-77. Nothing here asks a model to judge anything.

**State:** cost and latency measured on real work, not merely implemented. 544 tests, plus 74
slow. 61 annotations, 0 problems.


### T-72 findings

**The row's premise was wrong, and checking it was the task.** Three queries of sixty-one
stated a number, all exact counters read from the registry, all with tolerance zero. Every
other number in the set is an identifier or a quotation — a serial, a percentage lifted from a
policy clause, a revision — and none of those wants a tolerance. Building the tolerance check
alone would have been fitting a lock to a door nobody opened.

**The gap found by looking for its subject.** Tolerance matters where the calculator projects,
and nothing asked it to. One query of sixty-one reached `compute_compliance` at all, and it
asked whether an aircraft was overdue — a verdict, not a date. So the capability this system
exists for, telling an engineer when work falls due, was checked by a single boolean and never
once by a date it produced. That is a Phase 5 omission surfacing in Phase 7, and it was
invisible until a metric went looking for numbers to verify.

**A float could not hold the one number that needed tolerance.** `Numeric.value` was a float
and a due date is not one, so the case the type was written for — its docstring says so
outright, "a correct answer would fail for being a day out" — was the single case it could not
express. It now holds a count or an ISO date, with tolerance in days for a date, and the two
never match each other: 2028 the year and 2028 the flight hours are not the same claim, and a
check that compared them numerically would have confused them.

**A number is read as answers write it.** 41,280 and 41 280 and 41280 are one count, and a
check matching one spelling fails a correct answer for its typography. A stated unit is now
required within the words following the figure, because 24 000 flight cycles and 24 000 flight
hours are different claims and a check indifferent to which was written would pass an answer
that swapped them. An unrecognised unit is refused by the validator rather than ignored: an
unchecked unit means the figure alone satisfies the claim, which is the weaker test quietly
replacing the stated one.

**A failure says what was said instead.** "Nearest stated 41 820" is a transposed digit and
"no number stated" is a different fault needing a different fix; a bare false would have
flattened both.

**The query, and what it establishes.** `seq-due-date-and-limit` asks when AD 2020-0227R1 is
next due on TS-IMC and what the compliance limit is. Its expectations were taken from running
the calculator directly: an internal due point of 2028-01-28 projected from 192 flight hours a
month, and a compliance limit of 2028-02-29, which is exact. Those are different facts, and
the distinction is the point — quoting the limit alone drops the §3.2 buffer the policy exists
to impose, and quoting the plan date as the limit invents a deadline a month early. The plan
date carries a tolerance and the limit does not, for the same reason: one is a projection and
the other is arithmetic on a calendar.

It passed on its first live run, and well. All three tools in order, every citation sound, the
rail clean, and both dates not merely present but correctly attributed — the limit to the
5 000 FH driving interval, the earlier date to the §3.2 buffer. It also passed `whichever:
"later"`, read from the AD's own wording, which is the argument that makes the calculator
refuse rather than assume when it is wrong.

**One live pass is weak evidence, and should be read as such.** `seq-group-near-miss` passed
by hand in Phase 5 and failed in a run against the same expectations. A single sample cannot
separate "works" from "works often", and this query has exactly one. That is T-75's argument
arriving for the second time.

**State:** 557 tests, plus 74 slow. 62 annotations, 0 problems.


### T-73 findings

**The trace recorded which sources were cited and never what they said.** Faithfulness means
comparing an answer against the passages it was given, and those were thrown away at the point
of recording — `answered_without_evidence` was a field in a record containing no evidence.
Re-retrieving them at judging time would have been cheap and wrong: retrieval is deterministic,
so it reproduces what the index holds now, not what the model saw. A faithfulness verdict over
re-retrieved passages grades an answer against evidence it may never have had. So the passages
now go into the trace, which changes what the agent writes and not only how it is read.

The cost of that choice is that **no run made before this can be judged**. The Group 4 trace
has every citation and no passage, and judging it meant running the query again.

**The judge caught the case it exists for, and was recorded as broken three times.** Asked
whether a Group 4 aircraft must amend its flight manual, the run derived Group 4 correctly from
the right clause, cited every passage, and read "it is allowed to modify ... provided that" as
a requirement. Every deterministic check passed it. The judge named the sentence —
`"Yes, TS-IMC must amend its AFM"` — and quoted the words that inverted it: *the evidence
states that for Group 4 it is 'allowed to modify' the aeroplane, not that it is required*. It
did this while grading its own output, which should have biased it the other way.

Three times that judgment was recorded as unreadable, and the fault was entirely mine. Gemini
returns content as a list of parts — a text part, and an extras part carrying a thought
signature — and the reader joined the parts' `repr`, turning valid JSON into Python dict syntax.
**The only reason this was recoverable is that the raw reply is stored on every verdict.** Had
the record kept the parsed result alone, the evidence that the judge worked would have been
destroyed by the bug that hid it.

**A retry that repeats a request cannot fix a fault in the reader.** Unreadable replies were
retried three times and bought the same answer in the same shape three times. Transient failures
are the provider's weather and worth another attempt; a reply that arrived and could not be read
is a fault to fix. Only the first is retried now, and always on the same model — a second model
answering quietly would make "which model judged" a lie, and that field is what keeps these
figures readable at all.

**Failing to judge is never a pass.** An unparseable reply, a hedge such as `"faithful":
"maybe"`, and calling an answer unfaithful while naming no claim all produce no verdict and
enter no rate. A judge that failed open would have reported faithfulness 1.0 and invention 0.0
for a run whose only answer inverts a clause, with nothing in the output hinting that no
judgment had occurred. That is the failure that silently corrupts a result.

**Two scores, and the first result shows why.** The Group 4 answer is `faithful=False,
complete=True`: it addressed everything asked and was wrong about the one thing that mattered.
Blended, that reads as partial credit. Kept apart, it says the answer is thorough and unsafe,
which is both true and the more alarming reading.

**The judge's determinism is a property of the model, not of the setting.** Temperature 0 is
ignored by any model using fixed sampling, which includes both of this project's fallbacks —
`gemini-3.5-flash-lite` and `gemini-3.8-flash` — and those are exactly what anyone would reach
for to escape self-grading. `gemini-3.1-flash-lite` honours it. A judge that does not agree with
itself makes T-74's agreement rate unreadable, so the model is checked against the provider's
own list and the run says so before spending anything.

**Found on the way, and not small.** Metrics read the *earliest* trace for a query answered
twice, while the comment beside it said the opposite. A resumed run's figures therefore came
from answers the run itself had replaced — in one 61-query run, 23 ids had been answered twice,
and reading the answers that stand changed that run's count of self-contradicting traces from 10
to 12. Trace selection now lives in one place, shared by metrics and judging.

**A live test skips on the failure the eval set calls a bug.** `test_agent_end_to_end.py` skips
with "the model answered without searching directives" and "the model did not look the aircraft
up". That is the behaviour `one-policy-conflict`, `par-directive-and-deferral-authority` and
`na-gap-bulletin-required` fail for. The suite treats the most common reasoning failure in this
system as no result; the eval set treats it as a failure. Not changed here, and recorded because
one of the two is wrong.

**What this does not establish.** One query, judged by the model that wrote the answer. It
convicted itself, which is the hard direction and genuinely encouraging, but it says the
plumbing works — not that the judge is strict where it should be, or quiet where it should be.
T-74 decides that, and the gate already recorded above still holds: no judge score enters a
report before the agreement rate is known.

**State:** 575 tests, plus 74 slow — the slow suite run in full for this task, since it changed
the agent loop: 70 passed, 4 skipped, 16m30s. 62 annotations, 0 problems.


### T-74 findings

**Not closed, and deliberately not.** Seven of nine criteria are met: the sampling, the blind
scoring, the stored reference, chance-corrected agreement, both dimensions apart, both
directions of disagreement named, the suite. The two outstanding ones are the deliverable — the
sample judged, and the keep-or-drop rule applied — and both need a person reading answers
against their evidence. Marking this done would un-gate T-73's figures on the strength of a
harness rather than a measurement, which is the opposite of what the gate is for. **No judge
figure may be reported until the rate exists.**

The scoring cannot be delegated. The judge's prompt, the annotations and the corpus
expectations all came from one place; a second model scoring the same answers measures how far
two models built from the same materials agree with each other, which is not the question.

**Raw agreement would have flattered a judge that reads nothing, and the test says so.** A
judge answering "faithful" to everything, against a person who found two inventions in twenty,
scores raw 0.9 — and chance-corrected 0.0, which the rule refuses to report. That is the whole
argument for not leading with raw agreement, demonstrated rather than asserted.

**Perfect agreement on one class is undecided, not perfect.** When both call every answer
faithful, observed and expected agreement are both 1 and the correction is 0/0. Reporting 1.0
there would claim a flawless judge on a sample containing nothing to be right about; reporting
0.0 would claim the reverse. It says neither, and says why.

**The rule I wrote was stricter than the rule that was agreed, and the test caught it.** The
agreed rule had two independent parts: a reporting tier from the agreement rate, and a separate
bar on supporting a safety claim. I collapsed them, so a single waved-through claim barred the
judge from being reported at all. They are now separate findings — a judge may be reportable
and still barred, which is the likely outcome and is not a contradiction. The tier answers
whether it may be printed; the bar answers whether it may be leaned on.

**Judging the whole run to compare a quarter of it.** The sample was drawn from the judged set,
which forced judging all 62 answers before 25 could be compared, and the other 37 verdicts
would never have been read. The sample is now drawn from the run and fixed by a seed, so only
the sample is judged, the cost falls from 62 model calls to 25, and the same answers can be
drawn again after a re-judge.

**The run this will be scored against.** The first complete run of the set: 62 queries, none
lost to the provider, 49 carrying evidence. The 13 without called no tool, which is itself the
thing being judged — an answer asserting facts with nothing in front of it is the plainest
faithfulness failure there is, and the judge is told so rather than handed a blank.

**Two expectations of mine were wrong, and one would have poisoned the measurement.**

`seq-due-date-and-limit` forbade the word "overdue" and the correct answer says "within plan
(not overdue)", so a right answer failed for denying the thing it was asked about. That is the
same mistake as `na-aircraft-not-in-fleet` expecting an answer not to contain "applies to
TS-IMX" when its denial says exactly that — repeated a day after fixing it.

`one-fleet-cycles` was stamped UNCITED although it cited the registry correctly. The rail
required the tail number beside the tool name, so "31 204 flight cycles (get_aircraft, TS-IMA)"
counted and "TS-IMA has 31 204 flight cycles (get_aircraft)" did not, though both name the
aircraft and both rest on the same call. **The banner is prepended to the answer text, which is
what the judge reads**, so a false accusation of being unsourced would have sat inside the
sample and plausibly produced a false "unfaithful". The rule now keys on whether an aircraft is
named at all, which is what separates a source from a boast — "retrieve the serial using
get_aircraft" names none. Third pass over this rule: T-71 made the registry citable, narrowing
it stopped a bare tool name counting, and that narrowing made the check depend on bracket
placement. Each fix corrected the previous overcorrection.

**A fixed check leaves every earlier verdict stale.** Both corrections above left recorded
outcomes that no longer match what the checks say, and the only way to refresh one is to pay
the provider to answer the question again. The traces hold the answer, the evidence and the
tool calls, so re-scoring is pure computation — but nothing exposes it. Worth a row of its own.

**What this still does not establish.** Everything above is machinery. The judge has one
verdict, on one query, from the model that wrote the answer, and it convicted itself — which is
encouraging and is one data point.

**State:** 591 tests, plus 74 slow. 62 annotations, 0 problems. One complete run on disk,
awaiting 25 verdicts and an hour of reading.


### T-75 to T-77 findings

Taken as one branch because they are one thing: a figure, the margin that says how much to
trust it, and the reason behind it.

**A rate without a margin was claiming more than this set can support.** Per-type counts run
from 4 to 17. Five out-of-scope refusals out of five reads as a 100% refusal rate and is
consistent with anything from 57% upwards. The normal approximation is no help at the extremes,
where it gives a margin of zero — a false precision worse than no margin at all — so rates use
Wilson's interval, which behaves at 0 and at 1 and at small n.

**The first report I printed contained impossible numbers.** Latency intervals reached minus 18
seconds. The normal interval knows nothing about time being positive, and a bound no
measurement could take discredits every honest figure beside it. Intervals are now cut at
bounds the quantity cannot pass, and the cut is marked, because a truncated interval is no
longer symmetric and a reader is owed that.

**The same report printed `recall 1 ±0`.** Seven observations all at 1.0 give zero variance and
a margin of zero, which reads as certainty: it is the 5-of-5 fallacy arriving through a mean
instead of a proportion. Identical observations bound the spread, not the truth, so it now says
"all 7 the same" and leaves the reader to judge what that is worth.

**What the report shows, which no overall rate could.** `sequential-composite` passes 80%
[55–93%] with recall 1.0 on every one of its fifteen queries. Retrieval finds the evidence every
time and the reasoning over it fails. That is the finding this evaluation exists to make, and it
is only visible per type. The margins also make clear that 80% against `one-tool`'s 94% is **no
conclusion** at these counts rather than a real gap, which an unmargined table would have
presented as a difference worth explaining.

**The judge's columns are absent and say so.** Printing them before T-74 reports an agreement
rate would defeat the gate; omitting them quietly would hide that a gate exists.

**T-77's categories were guesses, and 62 traces refuted two of them.** No run repeated an
identical call. None ran out of steps — the deepest used four of six, so the cap is generous and
"no conclusion from exhaustion" describes nothing. Meanwhile the dominant fault was not in the
list at all: eleven traces made no tool call, of which nine were right to (five refusals, four
no-tool queries) and two were the fault. Both recorded tool errors were `unknown_tail_number` on
the two queries written to test unknown aircraft — correct behaviour, not failures. Categories
written before a system runs describe the system imagined rather than the one built.

**The diagnosis exonerated the worst failure in the project, and that was the most useful thing
it did.** I gave it a category called "the expectation looks wrong, not the answer", and it filed
`seq-group-catch-all` there — the clause inversion, fully cited and correctly retrieved,
reported as a bad test. Whether the answer or the expectation is at fault cannot be read from a
trace: this project has produced both, and they leave identical traces. Three of this run's five
failures sit in that bucket. It now reports them as indistinguishable and names what separates
them, which is a judge's verdict — the plainest argument yet for finishing T-74, arrived at by
building something that needed it.

**Diagnosis re-scores rather than trusting the record.** A check fixed after a run leaves every
earlier verdict stale, so the diagnosis scores each trace again before reading it: this run's
results file says seven failures and the diagnosis finds five, the other two having been fixed
yesterday. The same staleness still affects the scoreboard, which has no way to re-score without
paying the provider again, and that remains unaddressed.

**State:** 617 tests, plus 74 slow. 62 annotations, 0 problems. Phase 7 complete but for T-74's
measurement.


### T-78 findings

**Added because the gap kept costing money.** Three checks were fixed in two days — two
expectations and one rail rule — and each left every verdict behind it stale, refreshable only
by paying the provider to answer the same question again. T-77's diagnosis had already worked
around it by scoring each trace afresh before reading it, which is why it reported five failures
where the results file said seven. The workaround proved the gap rather than closing it.

**A rescore can only ever reflect changed expectations, never changed behaviour.** Turning
seven failures into passes looks, in a results file, exactly like having fixed seven bugs, and
means the opposite: the tests were wrong. Every change is therefore reported with its direction
and a sentence saying what it does not mean. Without that, a rescore is a way to launder a
failing evaluation into a passing one, which is worth more than the convenience it buys.

**It recovered history that had only been a remark in conversation.** Rescoring every run on
disk shows `na-no-compliance-record` passing in a run where it was recorded as a failure: the
answer correctly reported that no compliance record existed, and the scorer had no vocabulary
for an absence established by looking. That was diagnosed and fixed yesterday, and the run that
recorded it as a product failure now says otherwise. The same for `seq-due-date-and-limit`,
which failed for denying the thing it was asked to deny.

**A trace is a record to be read later, and the later reader is the one that needs it.**
Reading a trace splatted the whole file into the dataclass, so a field this version does not
know raised a TypeError and a run written after a field was added became unreadable rather than
partly readable. Unknown fields are now left aside. Evidence capture had already made this real:
every run before T-73 lacks the field, and the next field added would have broken every run
before it.

**What cannot be rescored, and says so.** A judge's verdict is model output, not arithmetic over
a trace. Rescoring counts the verdicts it is leaving alone and reports that, rather than
appearing to refresh everything.

**What a run concluded is part of the record.** Writing appends rather than replaces, with a
timestamp, so a reader can tell what a run decided when it ran from what today's checks decide.
Nothing is written unless asked, because a rescore that wrote by default would make the record
depend on when it was last read.

**A limitation, recorded rather than fixed.** A run resumed after an outage can hold a trace
from an attempt that answered and a no-result row from a later attempt that did not, and nothing
in the files says which came last. One query in one run shows this. The reported direction is
honest about what was compared, but it is not evidence about which happened last.

**State:** 624 tests, plus 74 slow. 62 annotations, 0 problems.


## Phase 9 — Interface

| ID | Task | Size | Depends on | Status |
|----|------|------|------------|--------|
| T-90 | A browser interface: a conversation, the thinking inspectable, the evidence and the warnings shown with the answer | M | T-40, T-42b | **done** |

Not in the design doc. Everything the system could do was reachable only from a
terminal with three environment variables set, which makes it undemonstrable to
anyone who is not already running it.

---

### T-90 findings — the interface

**Split so that what the page claims is testable without a browser.** The
presenter turns a finished run into what is shown and is a pure function of an
``AgentAnswer``; the app is layout and plumbing. 31 tests check the claims, and
the ones that matter assert that **a warning renders above the answer text** and
that a refusal is not stamped "no document was retrieved" — the refusal came
from the rail, and complaining about its evidence would put a warning under
every correct refusal.

**The thinking is the real sequence, not a spinner.** The agent already
announces each tool call and model call through ``on_event``; ``ask`` blocks, so
it runs on a thread and reports through a queue that the generator feeding the
page drains. Opened, it shows what ran with each call's own timing, and the
arguments — ``count_from='first_flight'`` has to be visible or the thinking
cannot be used to find out why an answer was wrong. Collapsed it reads
`gemini-3.1-flash-lite — 3 tool calls in 3.2s`, naming the model, because a
transcript that mixes two and says so nowhere is not evidence of anything.

**The answer does not stream**, and faking it was refused: the agent returns the
text whole, and a demo that invents a typing effect over text it already has is
lying about its own latency.

**Warnings needed a change in the loop.** ``annotate`` only ever prepended them
to the answer text, which is right for a terminal and wrong for a page — it
would have shown them twice, once in red and once inside the prose. The answer
now carries ``rail_warnings`` as data, and the presenter strips the prefixed
copy, matched against the warnings the run raised rather than on ``!! `` alone.

**A model switcher, because the provider is changed several times an hour.** The
list is asked of Ollama rather than hardcoded, since a choice naming a model
that was never pulled fails at the first question. All the agents share one
checkpointer, so switching mid-conversation keeps the conversation. The first
version listed only what Ollama answered with, so the local models vanished
whenever the server was asleep — the configured model is now always offered and
labelled `(local, Ollama not running)`, because an option that disappears is
worse than one that says why it will not run yet.

**``--gemini`` had been ignoring both of its own variables.** ``gemini_overrides``
read ``os.environ`` *before* ``.env`` was loaded — its result is passed *into*
``load_settings``, so it ran first. Any value set in the file rather than
exported in the shell was invisible, so the flag silently used the default model
and **no fallback at all**, which is why its first use timed out on the free
tier rather than falling back as ordinary runs do. Found only because the page
built its model list from the same function and came up short.

---

### T-46 findings — the group, and what the probe actually showed

**Both models placed TS-IMC in Group 2 of AD 2025-0173. It is Group 4.** Group 2
needs ATR mod 04511, or one of SB ATR72-26-1012, -1023, -1029; Group 3 needs mod
07378; TS-IMC's record lists none. That the record means *none embodied* rather
than *not recorded* was checked rather than assumed: the registry populates
those fields for other aircraft — TS-IME carries mod 10052 and 6517, TS-IMG
21780 and 21781.

**It was called a capability limit, and that was wrong.** The claim made here
first was that a 4B model cannot do this kind of multi-step cross-reference and
no configuration fixes it. A probe refuted it. Run through the agent's path one
difference at a time — raw ``ollama.chat``, then ``ChatOllama``, then the real
4,372-character local prompt, then four bound tools — ``nemotron-3-nano:4b``
answered **Group 4 correctly at every stage**. It failed only on the fifth, the
real five-passage retrieved payload. LangChain was not at fault, the long prompt
was not at fault, and binding tools was not at fault.

**The mechanism is the directive's own sentence order.** The real passage reads

> Group 2 aeroplanes are: ATR 72-212 and ATR 72-212A aeroplanes, **all MSN on
> which ATR mod 04511 has been embodied in production, or** ATR SB
> ATR72-26-1012, or SB ATR72-26-1023, or SB ATR72-26-1029 ...

and the model quoted it as far as "all MSN". **The type comes first and the
restricting condition comes last**, so stopping mid-sentence turns "these types
*with this mod*" into "these types". The Applicability section compounds it,
saying "ATR 72-212 and ATR 72-212A aeroplanes, all MSN" with no condition at
all, legitimately — the wrong answer cited both fragments side by side, and the
only thing distinguishing them is the clause that was dropped.

The passage written by hand for the first probe happened to put the condition
*before* the type, which is why stages 1 to 4 passed. That accident is what
isolated the cause; it was not the payload's size. The hand-written passage was
also wrong in detail — it had Group 2's and Group 3's conditions swapped — and
was used as ground truth until the real section was read.

**So the check compares the claim against the record.** 85 of 277 group
definitions in this corpus name a mod or an SB; the registry says which the
aircraft carries; a claim of a conditional group whose condition appears nowhere
in that record is contradicted by the run's own evidence. The other 192 define
groups by type or MSN range, and on those it stays silent rather than guessing.

**It was wrong twice before it was right, and neither fault was found by its
own tests.**

*The tail number.* Built, verified against the real corpus, watched to catch
Group 2 and stay quiet on Group 4 — and then it did not fire on the live run it
was built for. ``nemotron-3-nano`` writes **TS‑IMC with U+2011**, a non-breaking
hyphen, so ``TAIL_NUMBER`` matched nothing, no aircraft was named, and the check
returned quietly. Not a wrong verdict: no verdict. ``claims_about_a_named_aircraft``,
written earlier on this branch, had the same blind spot, so
``aircraft_claim_without_registry`` would never have fired on a local answer
either. **The rails were built and tested against Gemini, which emits ASCII
hyphens; the models that emit typographic ones are the local ones, which are
also the ones that get the group wrong** — both checks were blind in exactly the
case they existed for. Third time this defect has bitten: it falsified
``answer_excludes`` in Phase 6, survived into ``has_citation`` until
``ascii_dashes``, and now silently disabled two checks. **Rule: any check that
reads the model's own prose normalises first.** Checks reading tool output need
not; tools emit ASCII.

*The registry's shape.* The fleet stores mods as objects, not strings —
``"mods_embodied": [{"mod_number": "10052", ...}]`` — and reading the list
wholesale produced ``{MOD_NUMBER:10052``, which matches no directive's "mod
10052". Every aircraft that **genuinely carries** a required mod would have been
told its group was contradicted: a warning on a correct answer, the one failure
this rail must not have. TS-IMC passed only because its list is empty. The tests
missed it because they were written against a payload shape invented here rather
than the one the registry uses.

**Hence `scripts/verify_group_rail.py`, committed with the check.** One wrong
answer firing proves the check runs, not that it is right. The sweep puts every
aircraft against every group passage, works the truth out from the registry, and
counts disagreement both ways: **2,760 claims, 580 condition-based, 0 false
positives, 0 false negatives.** A false positive there is a warning on a correct
answer; a false negative is the failure the check exists to prevent. It is the
first thing to run if the registry schema or the group patterns change.

**Which is the pattern worth carrying into the write-up.** Three deterministic
checks have now been added to this rail — the unsupported basis, the group, the
earlier claim checks — and in each case the first version verified a **tool had
run** rather than that its **answer followed**. Validation catches malformed
input, not wrong input, and the distance between those two is where every
dangerous answer in this project has come from.

**State:** 761 tests, plus 74 slow. 68 annotations in 8 types. The group rail
swept over the whole fleet and corpus: 0 false positives, 0 false negatives.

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
| ~~SBs are proprietary~~ | **Resolved.** The ADs quote enough: 778 airframe SBs referenced, 150 with exemption clauses. No synthetic SBs needed, so no risk of an answer being true by construction | T-11 (done) |
| ATR 72 under-represented in the corpus (66 SBs vs 620 A320; 110 ADs vs 552) | Test set kept even across types rather than following the corpus ratio; ATR prioritised when choosing SB candidates | Phase 5, T-25 |
| Language mix (EN docs, FR questions) | Tested at gate 2; else questions stay in English | T-62 |
| Small samples per type → wide margins | Reported honestly; paraphrases if time allows | T-75, Phase 5 note |
| ~~Deliverable-1 engine fit~~ | No longer applies: no first deliverable exists, so nothing is inherited or re-indexed | — |
| Retrieval built from scratch costs more than the doc assumed | Phase 2 split into smaller tasks (T-22…T-25b); notebook used as reference for the stack | Phase 2 |

---

## Where this stands

**Phase 1 is complete.** T-01, T-10 (662 EASA-format ADs), T-11 (1,004 SB references),
T-13 (policy MPM-AD rev 3), T-14 (fleet schema), T-15 (10-aircraft fleet, validates
clean). Dropped: T-02, T-12.

**Phase 2 is underway.** T-20, T-20b and T-21 are done: 660 ADs chunk into 5,542 passages
and the policy manual into 32 clause-level chunks, all emitting the same `Chunk` with the
same flat filter keys, so one index holds both. Metadata coverage is 97–99% on the fields
retrieval filters on.

T-22 and T-23 are done: both retrieval legs exist over the same 5,574 chunks. The dense
leg encodes with `e5-base-v2` into FAISS (21 min on CPU); the lexical leg is BM25 built
from the chunk records the dense build writes (1.2s), so the two provably index the same
text in the same order and loading refuses them if they drift.

The hybrid is already earning its place: dense cannot find SB `A320-57-1193` — it returns
five other Airbus SB references instead — and BM25 ranks it first. That case is a test.

Phase 2 is complete except T-22b (incremental rebuild, partly built by
`--refresh-metadata`) and T-26 (the benchmark, which waits on T-54's test set). Phase 3 is
complete: all four tools, their errors and their descriptions.

**Phase 4 is complete.** The agent answers real questions end to end, chaining up to four
tools, against Gemini for development with the provider kept as a setting so Phase 6 can
still gate local models. It has a system prompt whose guidance is verified against a live
model rather than asserted, a trace of everything it did, an input rail refusing what is
out of subject before anything runs, and an output rail checking the answer against the run
that produced it.

**Phase 5 is complete.** T-50 through T-56 are done: the annotation format, a validator
that checks every expectation against the real index and fleet rather than only against
itself, 16 one-tool queries, 12 sequential composites, 6 no-answer, 6 exact-reference,
6 parallel composite, 4 no-tool and 4 out-of-scope queries. 61 annotations across all
seven types, 0 problems.

T-52 confirmed that the research is the work, not the YAML. Its stated premise — queries
built on the exemption-only bulletins — turned out to be unbuildable, because none of those
bulletins is embodied anywhere in the fleet; and the first real run of the queries was
refused by the input rail, which was blocking questions about six of the ten aircraft. The
test set found a product bug on first contact, which is what it is for. T-54 reaches into
the same shortlist and should expect the same: check the premise against the registry and
the index before writing anything. T-23b now
is re-scoped: the cross-encoder turned out to promote identifier matches rather than bury
them, so the pin is insurance and the pool width did most of the work the injection was
meant to do. See the T-24b findings.

The two T-20 leftovers are closed: appendices are their own sections, and no chunk exceeds
the cap. See the T-21b findings.

### The fleet's anchors (T-15)

Each aircraft was positioned against a real clause, so every applicability answer is
checkable against a published document:

| Aircraft | MSN | Anchor AD | Outcome |
|---|---|---|---|
| TS-IMA / TS-IMB | 901 / 905 | `2010-0063-E` | named serial / not named |
| TS-IMC | 1200 | `2020-0227R1` | inside 1165–1627, no mod 10052 → applies |
| TS-IMD | 1589 | `2020-0227R1` | in range, explicitly excepted serial |
| TS-IME | 1400 | `2020-0227R1` / `2013-0280` | excepted by mod 10052 / caught by mod 6517 |
| TS-IMF / TS-IMG | 100 / 50 | `2015-0084` | inside 0001–0123 / excepted by mods 21780+21781 |
| TS-IMH / TS-IMI | 4400 / 4600 | `2011-0229` | inside the list / outside it |
| TS-IMJ | 4360 | `2011-0229` | gap inside the list; A321-231 for variant discrimination |

Counters place TS-IMC inside the policy's 30-day planning buffer and TS-IMH overdue, so
`compute_compliance` and MPM-AD §3 both have live cases.

`scripts/mine_applicability.py` found these: of 659 ADs with a parsed Applicability
clause, 229 are concrete enough to anchor a query (74 name explicit MSNs, 94 carry a mod
or SB exclusion).

**Next: Phase 2 — indexing and retrieval.** The largest block of build work, and
everything downstream depends on it. T-33 (`compute_compliance`) stays available as
parallel work: it depends on nothing and is pure arithmetic.
