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
