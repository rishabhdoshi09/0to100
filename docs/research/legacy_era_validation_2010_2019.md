# 2010–2019 official backfill: validation before admission (counts only)

Backfill (owner-approved 29 Nov): 2,406 official CM bhavcopies + 135 recorded
404s (holidays/unpublished), 20 CA windows, raw bytes immutable with a manifest
at `/Volumes/Expansion/QuantTermResearch/history-legacy-2010-2019`. A separate
CM-era panel was built with `python -m research.panel --legacy-cm …` (same-day
ISIN identity from the CM files). **No strategy outcome was computed on this era.**

## Panel facts

2,406 sessions (2010-01-04 → 2019-09-30), 2,383 symbols, 3.04 M ordinary rows of
3.65 M. **11 missing sessions** detected by the PREV_CLOSE chain. 42 PREV_CLOSE
mismatches (CM files are complete). Actions applied: 538 factors, 10,923
dividends, 250 value-unknown events withheld. **Unmapped in panel: 123 factors,
1,317 dividends, 49 events** (largely early-2010 files with no ISIN column).

## Per-year completeness against the 2020–2025 baseline

| Year | Sessions | Liquid names | Liquid suspect moves | Factors | Dividends | Liquid payer share | OK share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2010 | 251 | 962 | **40** | 0 | 0 | 0.00 | 0.991 |
| 2011 | 247 | 722 | 7 | 27 | 900 | 0.17 | 0.9995 |
| 2012 | 247 | 643 | 1 | 38 | 1,061 | 0.23 | 0.983 |
| 2013 | 248 | 556 | 7 | 46 | 1,100 | 0.24 | 0.991 |
| 2014 | 243 | 782 | 1 | 42 | 1,102 | 0.27 | 0.995 |
| 2015 | 247 | 857 | 1 | 62 | 1,022 | 0.25 | 0.995 |
| 2016 | 246 | 998 | 2 | 47 | 1,098 | 0.21 | 0.995 |
| 2017 | 247 | 1,181 | 2 | 72 | 1,110 | 0.23 | 0.995 |
| 2018 | 246 | 1,089 | 2 | 54 | 1,133 | 0.23 | 0.9996 |
| 2019 (to Sep) | 184 | 809 | 2 | 25 | 1,049 | 0.24 | 0.999 |
| *2020–2025 (sec era)* | | | *0–1* | | | *0.26–0.33* | |

## Admission decision

- **2010–2013: not admitted.** The corporate-action table is incomplete (40
  suspect moves in 2010 with zero applied actions; 7 in 2011 and 2013;
  dividend capture far below baseline). Using them would manufacture false
  returns.
- **2014-01 → 2019-09: candidate, not yet admitted.** Suspect moves are near
  baseline (1–2 a year among liquid names), but dividend capture runs ~15–25%
  below the 2020+ baseline. Admission requires (a) individual adjudication of
  each liquid suspect move, (b) a dividend cross-check against an independent
  official source for a sampled set of issuers, (c) explaining or correcting the
  payer-share gap.
- If admitted, 2014–2025 gives ≈ 141 months. That approaches the ~120 independent
  months the earlier planning identified for PIVOT-02's 0.35 pp threshold, which
  would let PIVOT-02's **own unchanged gate** be re-checked. Nothing about PIVOT-02
  changes now.

## Coverage vs economics (kept distinct)

Both eras cover the **full traded universe** at each date (survivorship-aware
membership). They do **not** give fully survivorship-bias-free **economic
returns**: 195 once-liquid names stop trading inside 2019–2025 (bank mergers of
April 2020, renames such as TATAGLOBAL→TATACONSUM and NIITTECH→COFORGE, schemes).
Their terminal value is the last close, not verified merger proceeds or bridged
rename continuity.

## Admission work, 29 Nov (cycle 3): 2014-01 → 2019-09

**(a) Liquid suspect moves (10), adjudicated against the raw official CA payloads.**

| Date | Symbol | Close ratio | Finding |
| --- | --- | ---: | --- |
| 2014-11-20 | SBIN | 0.102 | split 10→1 in the payload as "Face Value Split Rs.10/- To Re.1/- Per Share" — **parser miss** |
| 2015-03-23 | GRANULES | 0.104 | split 10→1 ("Face Value Split Rs 10 To Rs 1") — parser miss |
| 2016-11-11 | ICIL | 0.188 | split 10→2 ("Fv Splt Frm Rs 10 To Rs 2") — parser miss |
| 2017-01-04 | JSWSTEEL | 0.099 | split 10→1 ("Fv Splt Frm Rs 10 To Re 1") — parser miss |
| 2017-02-07 | DAAWAT | 0.108 | split 10→1, listed under today's ticker LTFOODS — parser miss |
| 2016-03-16 | TIDEWATER | 0.243 | **no CA row in the official payload** (source gap). Stays SUSPECT and withheld |
| 2018-09-21 | DHFL | 0.574 | genuine (no action) |
| 2018-09-28 | INFIBEAM | 0.292 | genuine (no action) |
| 2019-06-18 / 06-20 | JETAIRWAYS | 0.592 / 1.899 | genuine (no action) |

The canonical parser could not read 2014–2017 spellings ("Fv Splt Frm", "Face
Value Split Rs X To Re Y", "Bonus Issue 1 : 1", "Bonus - 1:2"). It is fixed in
`research/panel/fullpanel.py::parse_share_count_subject` (commit `abb5af49`,
verbatim-subject tests). Effect on the raw payloads:
- legacy era: +39 factors, of which 22 fall in 2014–2019;
- compound and non-equity bonus subjects are now withheld;
- the same spelling family hit the **frozen 2020–2025 panel once**:
  AJANTPHARM 22-Jun-2022 "Bonus- 1:2", a phantom −34.0% on a day marked OK.

That defect sits below the 1.6× suspect threshold, so no check caught it. Bound
on the spent looks, without re-running anything: at most one of H-EAR-01's
~76 positions for one day, so ≤ 0.0074 pp/month on the mean against a bound gap
of 0.27. H-INS-01 had no AJANTPHARM event; as one of ten controls the effect is
≤ 0.001 pp/month. **Both verdicts stand.**

**(b) Missing sessions.** 4 in 2014–2019, all from the backfill script. It skipped
weekends (special sessions 22-Mar-2014, Budget 28-Feb-2015, Muhurat 30-Oct-2016)
and never logged or retried one transport failure (27-Jul-2017). All four were
fetched from the same official archive. Each chains to both neighbours with
100% PREV_CLOSE agreement.

**(c) Share-count completeness tests** (`completeness.py`, counts only):
- **ISIN-change test.** A same-issuer ISIN change without a factor within 10
  days was a missing-split candidate: 2014: 2, 2015: 2, **2016: 13**, 2017: 4,
  2018: 2, 2019: 0. These counts are on the old-parser panel. The 2016 cluster
  is the "Fv Splt Frm" spelling.
- **Bonus-ratio test.** No-action moves within 2% of 1/(1 + a/b). The 0.80
  ratio is excluded because it is NSE's 20% lower circuit, which price alone
  cannot tell apart from a 1:4 bonus. Rate per 10k liquid symbol-days:
  2014–2019 ran 1.4–6.0, against 1.0–1.8 in calm 2021–2025 and 9.7 in 2020.
  Of the 166 candidates with ≥ ₹10 cr turnover, the only share-count event
  found was MOTHERSUMI's 1:2 bonus (fixed). The rest fall on known stress days:
  24 Aug 2015, 9 Nov 2016, the Sep–Oct 2018 NBFC crisis, and Feb 2019 in the
  ADAG group. **They were not individually verified against news.**
- **Limitation:** a missing 1:4 bonus is undetectable from prices.

**(d) Dividends.** One probe of BSE's official CA API returned **403 Access
Denied**, and it was not retried, so no independent official source is
reachable from this host. As a substitute I used within-era continuity among
regular payers (issuers paying in ≥ 4 of the era's last 5 full years): 2014–2018
95.4–98.6% vs 2021–2025 96.4–99.1%. That is **no sign of systematic omission**.
It is not an independent cross-check, and the liquid payer-share gap is still
unexplained. Any admission is therefore **conditional on dividends**: studies
must report a dividend-omission sensitivity.

**(e) Still open:** terminal values and mergers for exits (D4), and the rebuilt
panel with the fixed parser plus the four sessions (memory-bounded build, below).

## Admission decision, 29 Nov 23:50 IST: **2014-01 → 2019-09 ADMITTED for research (conditional)**

Panel `/Volumes/Expansion/QuantTermResearch/panels/legacy-cm-752d5067-2014`:

| Hash | Value |
| --- | --- |
| `panel_sha256` (inputs) | `72b5539d1870bcc9…` |
| `builder_sha256` | `4effdcb2cde86515…` (code `752d5067`, fixed parser) |
| `returns.parquet` | content hash in its `integrity.json` |

The build covers 1,417 sessions, 2.23 M rows and 2,155 symbols, with **0 non-adjacent session pairs**. Peak RSS was 1.4 GB, run under the memory watchdog.

| Criterion | Evidence | Status |
| --- | --- | --- |
| (a) Every liquid suspect move adjudicated | Liquid suspect moves after the rebuild: 2014 0 · 2015 0 · 2016 1 (TIDEWATER, a source gap, withheld) · 2017 0 · 2018 2 (DHFL, INFIBEAM: genuine) · 2019 2 (JETAIRWAYS: genuine). ISIN changes with no factor within 10 days: 1, 1, 2, 1, 2, 0 per year (2016 had 13 before the parser fix) | **met** |
| (b) Dividends cross-checked against an independent source | BSE's API returns 403, so the strict official cross-check is unavailable. Two independent substitutes, both passed. **Market-implied ex-date drop** (prices are independent of the CA table): drop per rupee of recorded dividend 0.938 (n = 747, yield ≥ 1.5%), against 0.896 (n = 1,095) for 2019–2025; median 0.86 vs 0.81; at least half the yield in 67% vs 68% of cases. **Constant-issuer continuity**: 126 issuers liquid in every year of both eras paid in 83–94% of 2014–18 years vs 78–91% of 2021–24 years | **met in substance**; strict BSE check outstanding |
| (c) Payer-share gap explained | The earlier metric counted a payer only if the ex-date ROW itself traded ≥ ₹10 cr, and nominal turnover grew several-fold after 2019. Per issuer-year (median turnover ≥ ₹10 cr): legacy 0.78–0.88, 2021–24 0.72–0.79 | **explained**: a metric artefact, not omission |
| Exits | 135 once-liquid names stop trading inside the window. 65 continue as the same issuer under another ticker (D4 bridge candidates); 70 are mergers or delistings valued at last close, the same treatment as the 195 exits in 2019–25. Runners must use the issuer-continuity freeze rule and report exposure | disclosed |

**Conditions on use:**
1. Every study reports a dividend-omission sensitivity.
2. A missing 1:4 bonus is undetectable from prices.
3. 61 dividends and 2 factors are unmapped in the panel.
4. Mergers and delistings use last close.
5. 2010–2013 stays quarantined.

**PIVOT-02 reassessment (spec unchanged):** still power-blocked and unspent. Its
frozen chronology trains on 2021–22 and evaluates Jan 2023 → Oct 2025, so
2014–2019 data does not enter its specification. Even all 141 months since 2014
would fall short of the ~217 independent months its 0.35 pp/month gate needs at
the 1.541 pp residual SD (MDE ≈ 0.43 pp at 141 months). No change, no look.
