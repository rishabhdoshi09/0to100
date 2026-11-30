# H-ML-01 · Does a learned combination beat the best frozen single rule? (DRAFT, not frozen; DEFERRED)

> **One horizon rule, stated once.** The information gate is the **20-session**
> label (h = 20) everywhere in this document. The 60-session label is computed
> and reported only, because at h = 60 the sample holds about 15 independent
> blocks, below the test's 20-block minimum. The model refit cadence (every 60
> sessions) is a training schedule, not a prediction horizon. **Deferred**
> (30 Nov): this look is not prioritised behind new fundamental information.

**Status:**
- Draft. No runner, no hash, no look requested.
- Written before any model is fitted, so the comparison and its decision rule
  are fixed in advance.
- Low prior, stated plainly. It is worth exactly one look because it settles
  "would machine learning rescue the price/volume approach?" with a single
  pre-registered answer.

## Question

On NSE cash equities, does a regularised cross-sectional model of the 17 frozen
collector features predict **20-session** excess-return ranks better than the
best of three frozen single features? The 60-session horizon is reported, not
gated. The three are 12-1 momentum, distance to the
52-week high, and 60-session volatility, the last negatively signed.

## Why this is not a repeat

The single rules already failed as stand-alone strategies. This tests something
different: whether a learned **combination** adds information beyond the best
single rule. That is the core claim behind Qlib's Alpha158 benchmarks and ML4T
chapter 12. Qlib's own CSI300 table puts linear models within 0.005–0.012 IC of
boosted trees, so a large gain is not expected.

## Data and timing

- **Panel:** the admitted 2014-01 → 2019-09 CM-era panel `legacy-cm-752d5067-2014`.
  No H-ML outcome has been computed on it.
- **Features:** the collector's `FEATURE_SPEC`, computed point in time from
  sessions ≤ d. A PIT-invariance check (`research/pit_invariance.py`) must pass
  before freezing. Delivery features are unavailable in the CM era and are
  dropped (stated).
- **Ranks:** cross-sectional ranks per date, centred on [−0.5, 0.5].
- **Label:** the 20-session forward return from the next open
  (`research/factor_eval.forward_returns`), ranked cross-sectionally per date.
  The 60-session label is also computed, for reporting only.
- **Universe:** EQ, INE ISIN, and trailing 20-session median turnover ≥ ₹10 cr
  at the decision.

## Models (a fixed grid of four configurations; no other tuning)

1. Ridge on ranks, λ ∈ {1, 10}.
2. LightGBM, 200 trees, learning rate 0.05, num_leaves ∈ {7, 15},
   min_data_in_leaf 200, feature_fraction 0.8, deterministic seed.

## Validation

- **Walk-forward:** expanding window refitted every 60 sessions. The first test
  date is 2016-01-01 and the last label ends on or before 2019-09-30.
- **Purge and embargo:** 20 sessions each side of every fit boundary (60 for the
  reported 60-session label)
  (`research/harness.purged_kfold_indices` semantics).
- **Selection inside training only:** the configuration used on each test
  block is chosen by inner chronological validation within the training
  window. **PBO by CSCV** is reported across the 4 configurations.

## Decision

- **Primary statistic:** the per-date difference
  ΔIC = rank IC(model) − rank IC(best frozen baseline). The best baseline is
  chosen on the **training** windows only.
- **ADVANCE (discovery only):**
  - the one-sided 95% **overlap-robust** lower bound
    (`research/overlap_inference`, h = 20) of mean ΔIC > 0;
  - **and** model rank IC itself has a lower bound > 0;
  - **and** PBO < 0.5.
- **REJECT:** mean ΔIC ≤ 0.
- **INCONCLUSIVE:** anything else.
- **Reported, not gated:**
  - the top-quintile vs basket spread net of the ₹10k-slot cost;
  - the executable K = 5 book (`research/execution_sim`), with its
    implementation gap to the broad quintile;
  - yearly ΔIC;
  - feature importances, as descriptive only.
- **Multiplicity:** counted in the programme's Holm family with H-INS-02 and
  H-SUE-01.

## Power (to be finalised from counts before freezing)

The overlap-robust test needs at least 20 independent h-session blocks
(`MIN_INDEPENDENT_BLOCKS = 20`). The test window (2016-01 → 2019-09, about 930
sessions) holds:
- at h = 60, about 15 blocks: **INSUFFICIENT by construction**, which is why
  h = 60 is report-only;
- at h = 20, about 45 blocks: feasible, though the information test is still
  weak for ΔIC below about 0.01.

Economics at h = 20 face 4.7–8.5 pp/yr of ₹10k-slot cost drag and are expected
to be negative. They are reported, not gated: the question here is information.
If the counts confirm fewer than 20 blocks at h = 20, H-ML-01 is withdrawn.
