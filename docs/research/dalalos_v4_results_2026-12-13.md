# DalalOS V4 dataset validation: results (13 Dec 2026)

**What this is:** the gates registered in `dalalos_integration_plan_2026-12-13.md` §3, governed by amendment A1.
They were run in P1 with no threshold changed.

**Where the data lives:** raw responses, the request ledger and per-gate result files are private, in
`QuantTermResearch/dalalos-v4-20261213/`. This page carries aggregate counts only (public repository).

**Spend:**
- the client caps V4 at 1,500 credits, and all DalalOS ledgers at 17,000 a month;
- requests are limited to 60 a minute, GET only.

| Gate | Dataset | Verdict | Evidence | Credits |
| --- | --- | --- | --- | --- |
| G3 | Corporate actions (2017+) | **FAIL** (97.5% < 98%) | 200 seeded official NSE share-count events (ex-date 2021-08-31 to 2025-10-31): 195 matched on ex-date and reciprocal price factor | 180 |
| G4 | Daily security history, any series (2016+) | **PASS** | 100 seeded symbol-months (2019-03 to 2025-10): OHLCV 2,010 / 2,010 sessions exact. BE/BZ 446 / 446 present. 40 later-delisted names 1,084 / 1,084 sessions covered | 0 |
| G5 | Price-band hits (Nov 2023+) | **FAIL** | Definition fixed before the test (`G5_OPERATIONAL_DEFINITION.md`, SHA-256 `3ec92127…`). 60 seeded dates (2023-11 to 2025-10): pooled precision 42.5%, recall 45.3% against held EQ closes at a 2/5/10/20% band. One harness bug (page limit) was fixed and re-run with the definition unchanged | 0 |
| G6 | Index membership events | **BLOCKED**: reference needed | A1.3 requires NSE Indices' own announcements as the reference. `nse_indices` is UNRESOLVED in the source registry and automated NSE collection is barred. Needs owner-downloaded press releases for a sample of reconstitutions. Events stay QUARANTINED | 0 |
| G7 | Shareholding and pledge | pending | Reference is Upstox shareholding (permitted). No held recent share-holding snapshots, so a fresh Upstox fetch (daily token) is needed on a trading day | — |
| G8 | F&O ban list | **BLOCKED**: reference needed | A1.3: NSE's published ban lists for ≥ 20 sessions, owner-supplied. Prospective capture may start but stays QUARANTINED | — |
| G9 | Bulk/block deals | Descriptive only | No second source (by design) | — |
| G12 | Identity history (ISIN, names) | **FAIL** (71% < 98%) | Definition fixed before the test (`G12_OPERATIONAL_DEFINITION.md`, SHA-256 `a9060...`). 100 cases from the bridged 2019–2025 panel (month-end CM identity): 32 bridged renames plus 68 seeded symbol-ISIN segments (30 from symbols with two or more ISINs). 71 matched | 0 |
| G10 | Insider trades | **BLOCKED**: reference needed | Only 2015–2019 PIT history is held. The successor feed (`corporates-pit-gg`, May 2026 onward) would need automated NSE collection, which is barred, so an owner-supplied sample is needed | — |
| G11 | Results announcement clocks | **FAIL** (9% < 95%) | Definition fixed before the test (`G11_OPERATIONAL_DEFINITION.md`). 100 seeded company-quarters (2019-09 to 2025-10) against the held NSE broadcast times. 90 have no dated vendor results document in the window, and 24 ISINs are unknown (404). Run 1 scored 6/100 through a harness filter outside the definition; the re-score from the stored raw responses is 9/100 | 10 |
| G13 | Daily market cap | pending | Needs a held share-count reference (an Upstox fetch on a trading day, with G7) | — |

## G3 finding (why it failed)

All five misses have one cause: **the vendor's corporate-action history for a security starts at its current
ISIN.**
- Four companies changed ISIN at a later face-value change, and their earlier splits and bonuses are absent. Their
  "earliest available" dates are 2023-07, 2024-05, 2024-11 and 2026-06.
- The fifth symbol is unknown to the vendor.

The gap is systematic and falls on names with repeated share-count events, exactly where a gap-fill source matters
most. DalalOS is **not admitted** as a corporate-action cross-check or gap-fill source.

## G4 note

DalalOS security history is built from NSE archives, the same official source as the held bhavcopy. A perfect
match therefore shows faithful transcription and coverage, not independent truth. That is what G4 is for: filling
the live store's missing BE/BZ sessions faithfully. It still waits on the owner's store-repair decision.

## G5 finding (exploratory, not a verdict)

- **Coverage.** The vendor returns no hits on 28 of the 60 dates, all before 2024-08-27. Its price-band history
  effectively starts in late August 2024, not November 2023 as the plan assumed.
- **Definition.** On the 32 covered dates it contains 97.6% of held closes-at-band, but reports 2.3 times as many
  hits. It counts something broader than a close at the band (likely intraday touches).
- **Later-delisted names.** One of the 34 held hits on later-delisted names appears in the vendor data.

**Consequence:** not admitted as the circuit-event source for the discovery window. A touch-based dataset from
2024-08 might serve a separately registered forward use. That would be a new gate, not a re-reading of this one.

## G12 finding

Of 29 misses:
- 23 are a symbol's **earlier ISIN** that the vendor's identity history does not list. These include large
  names that changed ISIN at a face-value split.
- 6 are bridged renames where the old or the new symbol does not resolve to the shared ISIN.

This is the same root cause as G3: the vendor's identity, and its corporate-action history, largely starts at a
security's current ISIN. DalalOS is **not admitted** as a symbol/ISIN mapping aid. The held month-end CM identity
stays the reference.

## G11 finding

The vendor's documents feed covers few historical results filings: 90 of 100 sampled company-quarters have none.
Its clocks cannot serve as event-availability times for the 2019–2025 discovery window. Under A1.2 the held NSE
dissemination time stays the only historical clock.

## Overall reading so far

DalalOS is a faithful mirror of NSE's daily archives (G4). It is weak exactly where history crosses an identity
change (G3, G12), and its circuit dataset is short and broader than closes-at-band (G5). Phase B acquisition
proceeds only for datasets that pass. So far that is daily security history, whose use still waits on the owner's
store-repair decision.
