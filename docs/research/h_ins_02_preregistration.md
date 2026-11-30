# H-INS-02 · Is insider-purchase information persistent? (DRAFT, not frozen)

**Status: DRAFT.** Not frozen, no runner hash, no authorization requested.
Freezing needs (1) the 2014–2019 panel admitted under its own gate
(`legacy_era_validation_2010_2019.md`), (2) the 2015–2019 SEBI-PIT disclosures
acquired with a manifest (counts only), and (3) a reviewed runner. No outcome
from 2015–2019 has been computed for any insider definition.

## Why this test, and why on this sample

H-INS-01 (spent, INCONCLUSIVE) found +0.25 pp/month of event-minus-matched-control
excess, almost all in 2020 (+3.53). Later years ran +0.60, +0.57, +0.08, −0.44 and
−0.53. A post-hoc split showed director/KMP-only buyers at +1.24 vs promoters
+0.22. Both observations are **hypotheses from the H-INS-01 sample** and cannot be
tested on it.

The 2015-11 → 2019-09 window is independent. It does not overlap H-INS-01's
2019-10 → 2025-10 window, and no insider outcome has ever been computed on it.
It contains its own stress episodes: the 2015–16 correction and the 2018
mid/small-cap drawdown. NSE `corporates-pit` returns disclosures with
minute-stamped dissemination times from about Nov 2015. Probe weeks: Jun 2016,
1,183 disclosures; Jun 2018, 2,301. Fields complete: category, value, trade
dates, intimation and dissemination.

## Families (fixed before any outcome)

| Family | Definition | Role |
| --- | --- | --- |
| **A. All insider purchases** | H-INS-01's event definition unchanged: Market Purchase + Buy, equity, categories {Promoters, Promoter Group, Director, KMP}, ≥ ₹10 lakh, aggregated per symbol × entry session | **Primary persistence test** |
| **B. Director/KMP-only** | Family A restricted to events whose filers are all Director or KMP | Secondary, gated with Holm |

Multiplicity: Holm across A and B at family-wise 5%. The first family needs a
one-sided 97.5% lower bound > 0, the second 95%.

## Rules (inherited unchanged from H-INS-01 unless stated)

- Entry at the first 09:15 open after dissemination. Hold 120 sessions. Repeat
  rule as H-INS-01. Universe at day −1: EQ, INE ISIN, ₹2 cr median turnover,
  history requirement.
- **Matched control:** 10 nearest 12-1 momentum-percentile neighbours within the
  liquidity tercile. Balance gate: mean |momentum-percentile gap| ≤ 0.05.
- **Panel:** the admitted 2014–2019 CM-era panel, bound by `panel_sha256`
  (inputs), `builder_sha256` (code) **and** `content_sha256` (written bytes).
  Burn-in 252 sessions from 2014-01. Last exit on or before 2019-09-30, so no
  outcome crosses into the H-INS-01 era.
- **Costs (changed, per `practical_executability_2026-11-29.md`):**
  statutory + ₹15.34 DP charge at the slot size, plus slippage of 4 bp/side for
  names with ≥ ₹10 cr turnover and 10 bp/side for ₹2–10 cr. Stress: 15/25 bp.
- **Benchmark (changed):** economics against **Nifty 500 TRI − 0.72%/yr**, the
  measured tracking difference of the cheapest liquid Nifty 500 ETF. That index
  is the closest one the account could buy; no 2015–2019 mid/small ETF existed.
  Nifty MidSmallcap 400 is reported, not gated.

## Decision

- **ADVANCE (discovery only)** for a family if its Holm-adjusted information
  bound > 0 **and** balance ≤ 0.05 **and** mean overlay excess vs the benchmark
  > 0 at base and stress **and** ≥ 36 months with ≥ 10 mean occupied slots.
- **REJECT** a family if its mean information excess ≤ 0.
- Otherwise **INCONCLUSIVE**. Below the slot floor the result is **UNDERPOWERED**
  (family B is at risk; see power).
- Persistence reading: an ADVANCE of A on 2015–2019, together with H-INS-01's
  positive mean, would make the effect *recurrent across two disjoint samples*.
  A REJECT would make H-INS-01's 2020 concentration the likelier explanation
  (episodic).

## Reported, not gated

By year. Stress state at entry: Nifty 500 more than 15% below its 252-session
high vs not. Stake change (`afterAcqSharesPer − befAcqSharesPer`) terciles.
Multi-filer clusters. Within 10 sessions after results. Value terciles. K = 5
implementation at ₹10k slots: stated TE, cost and the probability of a losing
year under the measured mean (never a gate).

## Power (counts only; to be finalised on the admitted panel before freezing)

Acquired: 188,943 unique disclosures, 2015-11-13 → 2019-08-31, from 225 weekly
windows with no gaps after the data begins. Open-market purchases: 16,953. Only
one row has a timing error. Insider purchase events ≥ ₹10 lakh, per symbol ×
dissemination day, before eligibility:

| Year | Promoter / group | Director / KMP only |
| --- | ---: | ---: |
| 2015 (Nov–Dec) | 102 | 11 |
| 2016 | 1,067 | 154 |
| 2017 | 1,006 | 147 |
| 2018 | 1,735 | 269 |
| 2019 (to Aug) | 1,285 | 126 |

That is about 128 events a month, against about 102 a month in H-INS-01's
sample. If the share passing eligibility, the repeat rule and the exit cutoff
(last exit ≤ 2019-09-30, so entries to about Apr 2019) is similar to H-INS-01's
~10%, family A gives about 450–550 scheduled events and about 55–65 concurrent
slots. Its MDE would then be about 0.40–0.45 pp/month, comparable to H-INS-01.
Family B gives about 60–70 events and about 7–9 slots, so its MDE exceeds
1.5 pp/month. **Family B is expected to be UNDERPOWERED historically, and its
decisive test is prospective.**

## Prospective confirmation (part of the same pre-registration)

**Blocked by the source (found 29 Nov).** NSE `corporates-pit` returns no rows
after **2 May 2026**: about 8 disclosures a day in April, then none, even with no
date filter. NSE's insider page now also links "System Driven Disclosures"
(Regulation 7 promoter and non-promoter, `corporate-shareholding-disclosure?type=reg7`),
but with the standard parameters that API returned no rows for Mar or Nov 2026.
Until a successor source with dissemination timestamps is identified and
verified, the prospective leg cannot collect, and the historical leg is the only
test. The C2 log records the outage daily (`EMPTY_LISTING`, never "complete").


Disclosures disseminated after the freeze date are logged prospectively (C2
collector upgrade, separate approval). The same rules are evaluated once, at the
earlier of 150 scheduled family-A events or 36 months. That look is also
pre-registered here and needs its own authorization when due.

## What authorization would mean (when frozen)

One historical look per family set, on the bound hash and panel. The result is
immutable, and it grants no paper, live or promotion authority. H-INS-01,
H-EAR-01, H-EAR-02 and PIVOT-02 are untouched.

## Preflight on the real inputs (30 Nov; counts only, no outcome, no claim)

Inputs:
- the runner `research/events/ins02_study.py` (draft protocol hash `c985a0b1…`;
  it changes with any review fix);
- the admitted panel `legacy-cm-752d5067-2014`;
- 225 PIT windows from 2015–2019;
- NSE index files.

Results:
- 1,417 sessions (2014-01-01 → 2019-09-30).
- **Funding-index coverage 99.1%.** The Nifty 500 leg is assembled across the
  Nov-2015 CNX → Nifty rename and takes its date from the file name.

| Family | Events | Scheduled | Per year (2015/16/17/18/19) | ≈ concurrent slots |
| --- | ---: | ---: | --- | ---: |
| A all insiders | 5,820 | **480** | 23 / 111 / 143 / 175 / 28 | **49** |
| B director/KMP only | 695 | **130** | 4 / 27 / 43 / 50 / 6 | **13** |

Unscheduled events: 2,486 were ineligible at day −1, 1,683 were repeats, 668
fell outside the window and 503 were not in the panel (ticker not resolved).

Power:
- Family A: MDE ≈ 0.5 pp/month, comparable to H-INS-01.
- Family B: clears the 10-slot floor, but its MDE is about 1 pp/month.

## Cycle-4 independent review (QT-04, QT-08), resolved before freezing

- **Inputs are bound before the claim.** The authorization covers
  `returns.parquet`, `bars.parquet`, every disclosure file (a duplicate key is
  refused) and `index_dir_manifest_sha256`, a digest over every index CSV the
  funding leg may read. Any mismatch is refused before `claim.lock` exists.
- **Exit-day returns count.** The daily event-minus-control difference is used
  as is.
- **The claim boundary is deliberate.** Before the claim, the runner loads the
  verified inputs, builds per-session price legs and schedules events, all
  counts and structure. It computes **no** study statistic: no event or control
  book, no monthly series, no bound. This mirrors H-EAR-01, where a data fault
  must not burn the authorized look. Every statistic is computed only after the
  exclusive claim.

## Status after review (30 Nov 01:20 IST)

- **Runner reviewed and fixed** at `11fc6a49`.
- **Candidate protocol hash: `e8556354036b4fb0dfe70b4b5999edff7a6e946f77424757fd673a93697a43b7`.**
- The preflight was re-run on the fixed code with identical counts
  (A 480 scheduled, B 130) and funding coverage of 99.1%.
- **Ready to request one look (A3).** The authorization must bind:
  - this hash;
  - `returns.parquet` and `bars.parquet` of `legacy-cm-752d5067-2014`;
  - the 225 disclosure files;
  - `index_dir_manifest_sha256` of `logs/indices`.

  Any edit to the runner or its modules changes the hash and voids the request.

## Status after the look (30 Nov 08:14 IST)

**SPENT. INCONCLUSIVE for both families; Holm rejected neither.**
- Result: [h_ins_02_result.md](h_ins_02_result.md), `result.json` sha256 `6a43b577…`.
- This document is unchanged above this line. The protocol hash is
  `e8556354…`.
- The prospective leg stays pre-registered and needs its own authorization.
