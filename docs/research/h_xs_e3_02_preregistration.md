# H-XS-E3-02 pre-registration: confirm momentum stock selection on the untouched 2022–2025 sample

Registered 7 Dec 2026 after H-XS-E3-01's development results and **before any number from
2022-01 → 2025-10 was computed for any model**. H-XS-E3-01 failed its development gate (Holm p 0.051 for
M1), so its holdout was never opened. That untouched window becomes this study's single confirmatory
sample. It is spent once this runs.

## Why (stated as exploration → confirmation, not as a pass)

In H-XS-E3-01 development (2018–2021, 48 months), frozen 12-1 momentum (M1) top-30 beat the equal-weight
survivor universe by 15.7% a year (raw p 0.013; Holm 0.051 with four models; cost-robust: 16.0% at 0.15%
one-way, 15.0% at 0.50%). Residual momentum (f6, reported only) did 17.6% a year (raw p 0.009). The learned
models (ridge, LightGBM) did worse than frozen momentum, and the shuffled negative control failed as it
should. Momentum is the most replicated equity anomaly (Jegadeesh–Titman 1993; Asness–Moskowitz–Pedersen
2013). Residual momentum (Blitz, Huij & Martens 2011) removes market-beta timing risk.

## Exactly what is tested (frozen)

- Data, universe, eligibility, decisions, next-open entry, 21-session hold, top 30, rank buffer 60,
  0.25% one-way cost and the equal-weight universe benchmark: **identical to H-XS-E3-01**, same code
  (`research/xs_rank.py`) and the same panel files.
- Family of two: **C1 = f1 (12-1 momentum)**, **C2 = f6 (residual 12-1 momentum)**. Nothing else.
- Window: decisions 2022-01-31 → 2025-09-30 (labels end by 2025-10-31).

## Verdict

- x = monthly net(top 30) − net(equal-weight universe); stationary bootstrap (mean block 3, 5,000 draws,
  seed 20261207), one-sided p; Holm across C1 and C2.
- **PASS** for a candidate: Holm p < 0.05 **and** mean x > 0 **and** mean monthly rank IC > 0.
- Also reported, never gated: net CAGR, Sharpe and max drawdown of top 30, equal-weight and Nifty 500; by
  year; cost sensitivity at 0.15% and 0.50%.
- **Survivorship caveat (binding on interpretation):** Upstox does not serve most delisted ISINs (12 of
  1,717 suspended keys served), so both books are survivor-biased. A PASS means "momentum beats the
  equal-weight survivors". It must be re-confirmed on survivorship-free data, or forward, before any
  validated-lane capital.

## What a result changes

PASS → momentum top-30 becomes the first candidate for a **shadow monthly portfolio** (no account capital),
recorded prospectively, and the case for buying survivorship-free data becomes concrete. FAIL → both
candidates are retired for this panel; the result is preserved.
