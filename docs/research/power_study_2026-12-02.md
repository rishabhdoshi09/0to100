# Statistical power of research designs: what can be learned from the same prospective data (2 Dec 2026)

**Question (owner, item 3):** the registered 5-stock design may take years to
establish an edge. Which designs extract more information from the same
prospective observations without weakening error control?

**Method:** `research/prospective/power_designs.py`. A simulation calibrated to
the real cross-section: the betas and volatilities of the 739 eligible names on
the 1 Dec freeze (features only, no outcome), a market factor, 10 cluster
factors (volatility 1.7%/day, scores correlated 0.5 with factor exposures) so
that the 60-session rank IC has a standard deviation near 0.10, as in real
markets. A signal with a known IC is planted. Every design runs on the same
paths and reports **power** (detections at its own one-sided 5% test) and its
**false-positive rate** at IC = 0. 300 paths per null cell, 150 per signal cell.
Raw logs: `/Users/apple/QuantTermResearch/power-study/`.

## Results (h = 60 sessions)

| Design | False positives at IC 0 (1 y / 3 y) | Power at IC 0.03 (1 y / 3 y) | Verdict |
| --- | --- | --- | --- |
| Registered 5-name book (block-bootstrap lower bound) | 8–11% / 4–6% | 10–16% / 11–14% | Valid only at its 12-formation minimum; the executable test, not an information test |
| 5-name book vs matched names (beta, volatility) | 10–11% / 5–6% | 12–15% / 12–13% | No gain: matching on beta and volatility does not remove the cluster shocks |
| Top-minus-bottom quintile | 6% / 7–8% | 12–17% / 18–23% | Valid; modest |
| Top quintile minus universe | 4–7% / 6–8% | 9–17% / 19–23% | Valid; modest |
| Rank IC, non-overlapping formations | 4–6% / 7% | 8–17% / 19–22% | Valid; modest |
| Rank IC, every daily formation, Newey–West | **15–18% / 13%** | (32–41%) | **Invalid: over-rejects 3×** |
| Rank IC, every daily formation, stationary block bootstrap (the diagnostics' first method) | **21% / 14%** | (37%) | **Invalid: over-rejects 4×**; now descriptive only |
| Rank IC, adjacent block means | 8% / 11% | 19% / 27% | Slightly loose (adjacent blocks share shocks); the diagnostics use **alternate** blocks, tested at the nominal rate |
| Always-valid sequential bound (normal mixture) | 4–5% / 2–4% | 7–11% / 13–15% | Valid however often it is looked at; conservative |
| Rank IC with outcomes beta-neutralised | 4–7% / 6–7% | 9–17% / 19% | Beta alone removes almost none of the noise |
| **Rank IC with outcomes neutralised against statistical sectors** (top 10 principal components of the trailing 252 sessions of past returns, ending at the formation) | **6% / 4%** | **31% / 57%** (IC 0.02: 21% / 33%) | **Valid, and 2–4× the power of every raw design** |
| Oracle neutralisation (the true factor loadings; unobservable) | 6–7% / 5–7% | 39–45% / 77–81% (IC 0.02: 25% / 51%) | The upper bound |

## What this establishes

1. **The noise in a rank IC is common factor shocks**, not too few
   observations. Overlapping daily formations, shorter horizons and matched
   pairs barely help. For a signal whose return accrues steadily, the
   t-statistic over a fixed calendar period does not depend on the horizon.
2. **Two popular methods are invalid at these sample sizes:** Newey–West and
   the stationary block bootstrap over overlapping daily ICs over-reject 3–4×.
   The diagnostics used the bootstrap; it is now descriptive only, and
   inference uses alternate-block means (independent) and an always-valid
   sequential bound.
3. **Neutralising outcomes against statistical sectors estimated from past
   prices is the decisive improvement:** it keeps the error rate at the nominal
   level and recovers most of the oracle's gain. It needs no new data and no
   outcome-dependent choice.
4. **None of this shortens the confirmatory route.** The registered 5-name
   rules stay as they are; they measure executable profit, which this study
   shows is the slowest thing to establish. The factor-neutral IC measures
   *information*, which is necessary for profit but not sufficient.

## Adopted (before any outcome, before the first scheduled look)

- `research/prospective/diagnostics.py`: `statistical_sectors` (past returns
  only, tested to ignore the future), `rank_ic_factor_neutral` with alternate
  block-means inference, BH over calibrated p-values, bootstrap intervals
  descriptive only.
- The protocol amendment in `intermediate_diagnostics_protocol.md` makes the
  factor-neutral IC the **primary early information measure**.
- Information discovery and executable profitability stay separate: the
  factor-neutral IC can say "this ranking carries information"; only the
  registered book rules and the implementation shadows speak to profit.

## Corrections (2 Dec 2026, independent review H1, M1, M4; before any look)

The text above is kept as written. Three statements in it no longer hold:

1. **The "always-valid sequential bound" was not always valid (H1).** It
   re-estimated its variance at every look; under monthly looks it crossed in
   8–17% of null paths at a nominal 5% across six market processes (review:
   10–15%; `robustness_study_2026-12-02.md`). It is
   withdrawn from the diagnostics and kept in `robustness.py` only as a
   studied defect.
2. **BH q-values and the O'Brien–Fleming display recomputed at every monthly
   look do not control error across looks (M1):** 33% any-look family error in
   the review's simulation. They are now labelled EXPLORATORY (single-look
   validity only).
3. **The adopted power figures did not describe the deployed test (M4).** The
   table's "non-overlapping formations" rows were simulated as a t-test over
   non-overlapping formations, while the diagnostics deployed alternate block
   means over daily formations, which have less power (review: 0.36–0.43
   against 0.51–0.54 at matched settings) and, at h = 60, produce no p-value
   until about 300 admitted formations exist.

**What replaces them (protocol amendment 2, `intermediate_diagnostics_protocol.md`):**
the one confirmatory test per candidate is the factor-neutral rank IC at its
pre-registered horizon over **non-overlapping** formations, judged by the
group-sequential design in `group_sequential.py` (O'Brien–Fleming shape, the
boundary calibrated on t statistics at the planned formation counts,
Bonferroni over a fixed family of 4). That is the design this study's
non-overlapping rows describe; its error and power under planned interim looks
were simulated separately (commits `4cdd9722`, `75e5fa5d`: error 3.7–7.0% for
one stream and 3.0–6.3% family-wise across six market processes, power close to
a single final look). Everything else, including the alternate-block
p-values, is exploratory.

**Minor (L10):** at look time `statistical_sectors` uses the store's current
bars, so the formation day's official close (known only the next session)
enters the window. The effect is negligible and the outcome window starts at
the next open, so they never overlap; recorded, not changed.

**Amendment 3 (2 Dec 2026).** The independent ChatGPT audit showed the group-sequential design that replaced
these tests was itself valid only for independent Gaussian ICs. The confirmatory test now uses the AJ statistic,
a 20-session information horizon and a boundary calibrated over a dependence/skew envelope; its power at IC 0.03
over two years is 27% for one stream and 7% inside the family of 4, not the figures above
(`sequential_validity_2026-12-02.md`).
