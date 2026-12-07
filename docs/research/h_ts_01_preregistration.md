# H-TS-01 pre-registration: trend-following exposure to the Indian broad market (7 Dec 2026)

Registered **before any Upstox data was fetched in this environment** (no Analytics Token was configured
when this file was written). This file's SHA-256 is printed by `research/trend_exposure.py` in every
result so any later edit to the protocol is visible.

## Why this family, and why it is new here

- Every price-pattern and cross-sectional stock family tested so far failed or was inconclusive
  (−0.111R net; 12-1 momentum not significant; low-vol failed its held-out year; R2 ≈ plain momentum).
- The largest *measured* loss is structural (D9: the book trails a passive core by 4–9 pp/yr). The question
  "when should capital be in equities at all?" has never been tested: `grep -ri "200-DMA\|time-series
  momentum\|trend filter" docs/research` returned nothing on 7 Dec 2026.
- Economic basis: time-series momentum / trend persistence (Moskowitz, Ooi & Pedersen 2012; Hurst, Ooi &
  Pedersen 2017, a century of evidence across markets; Faber 2007 for the moving-average form). Mechanism:
  under-reaction to information and slow-moving capital, plus crash avoidance in persistent bear markets.
  The expected advantage is **risk-adjusted** (lower volatility and drawdown), not necessarily higher CAGR.

## Data (permitted: `data/source_permissions.py::upstox_api`, private research use)

- Upstox daily candles, `NSE_INDEX|Nifty 500` (primary) and `NSE_INDEX|Nifty 50` (replication), from the
  first served session to **2025-10-31**. Nothing on or after the reserve boundary 2025-11-01 is read.
- Raw responses stored immutably with SHA-256 and fetch time; nothing is filled, interpolated or substituted.
  A missing session is a missing session.
- These are PRICE indices (no dividends). Index data has no survivorship problem at the portfolio level.

## Rule (fixed before data)

- Decision: on the last session of each ISO week, signal = 1 if close > simple moving average of the last
  L closes (inclusive), else 0. L ∈ {100, 150, 200} sessions — three variants, one family.
- Execution: the position changes at the **close of the next session** (one-session lag; no fill at the
  signal close). Held until the next decision's execution.
- In-market return: index close-to-close price return. Out of market: cash.
- Primary economics (conservative to the strategy): cash earns 0%, no dividends on either side,
  0.20% cost per one-way switch (index ETF brokerage, STT, spread, impact and tracking error).
- Sensitivity (reported, never the verdict): cash 6.5%/yr, +1.3%/yr dividend yield while invested,
  switch costs 0.10% and 0.40%.

## Statistic, inference and verdict

- Weekly strategy returns (Friday-close to Friday-close, with the lag applied daily inside the week).
- Primary statistic: Δ = annualised Sharpe(timed) − Sharpe(buy-and-hold Nifty 500), both at 0% cash.
- Inference: paired stationary block bootstrap (Politis–Romano, mean block 13 weeks, 5,000 draws, seed 20261207)
  of Δ; one-sided p = share of draws with Δ* ≤ 0; Holm across the three L at family α = 5%.
- Development window: first valid decision (after L-session warm-up) to 2018-12-31.
- Holdout window: 2019-01-01 to 2025-10-31, **one look**, opened only for variants that PASS in development.
- **PASS** for a variant: Holm-adjusted p < 0.05 in development **and** Δ > 0 with bootstrap p < 0.10 in the
  holdout, **and** max drawdown(timed) < max drawdown(buy-and-hold) in both windows.
- **FAIL** otherwise. **BLOCKED** if fewer than 300 development weeks are served.
- Also reported (descriptive): CAGR, volatility, Sortino, max drawdown, time in market, switches per year,
  Nifty 50 replication.

## What a result changes

- PASS → a market-exposure overlay becomes a pre-registered candidate for the paper book's equity exposure
  (structure decision D9), shadowed forward before any change to the approved account.
- FAIL → preserved as a negative result; the family is not retuned (no new L values on the same data).
