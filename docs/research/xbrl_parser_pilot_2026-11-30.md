# XBRL parser pilot on held official filings (30 Nov 2026)

**Scope and permissions:**
- No network request was made.
- **Filings:** 878 official NSE XBRL instances that the product already held
  (`logs/research_evidence/*/autonomy/nse_xbrl_*.xml`, read only).
- **Clocks:** the product PIT warehouse, opened read-only with `immutable=1`.
- **Listings:** the official listings held on Expansion
  (`takeover-20261129-inputs/results_raw`: 69,356 legacy rows and 9,211
  Integrated Filing rows).
- Nothing was downloaded. The NSE Terms of Use prohibit automated collection,
  and owner decision **F1** is pending
  ([source_permissions_2026-11-30.md](source_permissions_2026-11-30.md)).

**Parser and layer:**
- Parser under test: the shared `product.pit_xbrl.parse_xbrl`, now **v3**.
- New code: `research/fundamentals/pit_facts.py`, a thin point-in-time layer
  over that parser. It is not a second parser.
- Tests: `tests/test_pit_xbrl_v3.py` (6) and `tests/test_research_pit_facts.py`
  (15).

## Strata covered

| Stratum | Filings |
| --- | ---: |
| Integrated Filing (in-capmkt, 2025+) | 848 |
| Legacy quarterly (in-bse-fin, 2024) | 30 |
| Consolidated / standalone | 359 / 519 |
| Banking taxonomy (AUBANK, KARURVYSYA, RBLBANK, UNIONBANK) | 32 |
| Quarter Q1 / Q2 / Q3 / Q4 / half-year | 229 / 169 / 224 / 249 / 7 |
| Period year 2024 / 2025 / 2026 | 30 / 408 / 440 |
| Original / revision | 805 / 73 |
| Presentation rounding Lakhs / Crores / Millions / none | 521 / 172 / 155 / 30 |

**Not covered, stated:**
- **Legacy-format filings for 2018–2023.** None are held. These are most of the
  H-SUE-01 history, so the parser's accuracy on the 2018–2023 taxonomy versions
  is **unmeasured** until such files are acquired.
- **Banks:** only 4 issuers.
- **No PDF comparison.** No result PDF is held for any held period, and no PDF
  tooling is installed. The independent checks are instead accounting
  identities, cross-filing continuity, and the filers' own revision remarks.

## Accuracy

| Check | Result |
| --- | --- |
| Parse success | 878/878 |
| Revenue, PAT, PBT, EPS, finance cost coverage | 100% |
| Pre-exceptional PBT | 96%; banks have no such line |
| Balance sheet | 48%; only half-year and annual filings require one |
| Year-to-date cash flow | 48% |
| Every testable identity holds in the filing | **875/878** |
| Banking taxonomy, income = interest earned + other income | 32/32 |
| Cross-filing continuity, by filing (previous YTD + this quarter = this YTD) | **339/371**, across 20 failing issuers |
| Continuity, by field | IF→IF 2,235/2,364 · legacy→IF 105/113 · legacy→legacy 69/71 |
| EPS × (paid-up ÷ face value) vs profit, ratio outside 0.5–2 | 23/872 |

**What the failures are:**
- **Three identity failures.**
  - CONFIPET, two copies: a 0.7% inconsistency inside the filing.
  - SKIPPER: PAT from continuing operations of ₹126.0 cr against PBT of
    ₹98.9 cr and tax of ₹23.3 cr. That is a filer error.
- **32 continuity failures.**
  - In 3, the year-to-date block holds the quarter: AJAXENGG Dec-2025 reports
    ₹433.55 cr in both.
  - In 29, the quarter and year-to-date disagree, mostly at the audited Q4. For
    example, COALINDIA consolidated Mar-2026 reports 9-month revenue of
    ₹100,953 cr plus Q4 of ₹46,490 cr against a full-year figure of ₹168,400 cr,
    while its standalone figures are continuous.
  - Either number may be the wrong one, and no parser can decide which.
- **EPS outliers.** These are auxiliary-field errors in the filings:
  - face value entered as ₹1,945, ₹6,926 or ₹1,249;
  - paid-up capital off by 10× (COCHINSHIP, NSLNISP);
  - EPS on a year-to-date basis.

  **Share counts are never computed from XBRL face value.**

## Parser defects found and fixed (v3)

| Defect (v2) | Extent in held data | Fix |
| --- | --- | --- |
| `period_start` was overwritten by the FourD (year-to-date) declaration | 646/878; stored metadata only, since product derivations use `TypeOfReportingPeriod` | Dates come from the OneD declaration or context |
| Several tags map to one field and document order decided the winner | 4 consolidated bank filings; PAT differed by up to 5% (UNIONBANK ₹5,641.5 vs ₹5,368.2 cr) | `TAG_MAP` order decides, never document order |
| Year-to-date values silently used as the quarter when OneD had no facts | 0 held cases, but a latent hazard. Legacy FourD **contexts carry the quarter's dates while the values are year-to-date** (Castrol Dec-2024: ₹5,365 vs ₹1,354 cr) | FourD is used only when its **declared** span equals the declared period |
| Integrated Filing cash-flow tags unmapped | 423 filings carry year-to-date CFO, CFI and CFF | `ytd_facts`, separate from the period's facts |

The v2 → v3 differential over all 878 filings changed exactly those fields and
nothing else:
- `period_start` in 646 filings;
- `pat` in 4;
- cash flows added for 2 half-yearly filers.

The product ships v3 only with an approved deploy (A6). On deploy,
`pit_reparse` re-parses older rows. Two corrections came out of review
QT-C5-07:
- A filing that v3 **rejects** gets a superseding `WITHHELD` record, so its v2
  numbers stop being read.
- A successful reparse carries the corrected `period_start`.

Availability is unchanged in both cases.

**Review QT-C5-01.** The FourD fallback now requires a **complete** declared
span. A partial declaration leaves the period unresolved. Re-running the
878-filing differential gives the same 6 fact changes.

## Traps a naive reader would fall into

- **Attributable profit written as zero.** `ProfitOrLossAttributableToOwnersOfParent`
  is 0 in 88 consolidated filings. The parser does not map it, which is correct.
- **Missing EPS written as zero.** EIMCOELECO's original had EPS 0. Its
  revision remark says the EPS "was inadvertently not mentioned". The layer
  treats EPS 0 alongside a non-zero profit as missing.
- **Revisions without a broadcast date.** 771 of the 9,211 Integrated Filing
  rows (8.4%) are revisions with no `broadcast_Date`; their clock is
  `revised_Date`. Of the held revisions, 53 pair with a held original:
  - 31 are byte-identical re-files;
  - 16 leave the core figures unchanged;
  - **6 change the core figures.** RITCO's EPS went from 17.45 to 3.84, and
    BOSCH-HCIL's revenue from ₹1,257.8 to ₹405.1 cr.
- **Legacy rows have no revision flag.** 554 legacy keys have 2–4 rows, so
  dissemination order decides which row is the original.
- **The product's clock fallback is not a public time.** The product warehouse
  keeps only the publication *date*, and `pit_backfill` falls back to the board
  meeting date when it has none. Research never uses that fallback.
- **Units are consistent.** Every monetary fact is `unitRef="INR"` whatever the
  presentation rounding. Continuity across formats (legacy → IF 105/113)
  confirms the units.

## Point-in-time rules (research/fundamentals/pit_facts.py)

1. **Clock.** The clock is exchange dissemination:
   - legacy `exchdisstime`, present on 98.8% of rows;
   - Integrated Filing `broadcast_Date`;
   - `revised_Date` for revisions.

   A legacy row without a dissemination time is excluded, never backdated.
   Entry is at the first open strictly after the clock.
2. **Original.** The original is the earliest-disseminated row that is not a
   revision, per (symbol, period end, basis). Byte-identical re-files are
   duplicates.
   - If the original fails a check, the key is excluded and **a later revision
     never stands in**.
   - Two different originals at the same clock make the key AMBIGUOUS.
   - A revision without its original gives no value.
3. **Gates.** A filing passes only if all of these hold:
   - it parses;
   - the current period is OneD;
   - the listing and the instance agree on period end and basis;
   - the period is a recognised length;
   - every testable identity holds.

   The cross-filing year-to-date check (`ytd_continuity`) is available for event
   quarters. Both filings must be public before the clock.
4. **Missing stays missing.**
   - Gaps appear as None in `seasonal_history`.
   - No Q4 is derived as the full year minus nine months.
   - Nothing is filled from a later filing.
5. **One basis per series.** Consolidated where the whole required history is
   consolidated, otherwise standalone. Bases are never mixed.

## What acquisition would need (A1, subject to F1)

**Usable original keys in the held listings: 75,725.** Each has a real XBRL link
and a dissemination clock.
- **Volume:** at the measured mean sizes (legacy 38.6 KB, Integrated Filing
  105 KB), the instances total about **3.5 GB raw, or 0.3 GB gzip**. The held
  files compress 12.0×.
- **Fit under the free research route:** the raw set is above the 2 GB research
  data limit, but compressed it is well within.
- **Pacing:** at 1 request per second the set is about 21 hours of requests.
  The pacing and resumability design is in the research programme (§3, A1).
- **No request has been made.**

## Next

- The 2018–2023 legacy taxonomy must be measured on real files before any
  H-SUE-01 freeze. The acceptance test: identities and continuity at no worse
  than this pilot's rates, on a stratified sample.
- That sample needs the route decision in F1.
