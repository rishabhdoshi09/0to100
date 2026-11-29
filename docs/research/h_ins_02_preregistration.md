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

## Power (to be finalised from counts before freezing)

H-INS-01 scheduled 714 events in 6 years. Before eligibility, director/KMP-only
events were about 10% of purchases (32–186 a year). If 2015–2019 is similar,
family A gives roughly 35–50 concurrent slots and family B roughly 4–8. Family
B's minimum detectable effect would then exceed 1.5 pp/month, so B is expected
to be UNDERPOWERED historically. Its decisive test is the prospective sample.

## Prospective confirmation (part of the same pre-registration)

Disclosures disseminated after the freeze date are logged prospectively (C2
collector upgrade, separate approval). The same rules are evaluated once, at the
earlier of 150 scheduled family-A events or 36 months. That look is also
pre-registered here and needs its own authorization when due.

## What authorization would mean (when frozen)

One historical look per family set, on the bound hash and panel. The result is
immutable, and it grants no paper, live or promotion authority. H-INS-01,
H-EAR-01, H-EAR-02 and PIVOT-02 are untouched.
