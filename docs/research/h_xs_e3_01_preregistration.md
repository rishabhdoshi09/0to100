# H-XS-E3-01 pre-registration: point-in-time cross-sectional stock ranking on the permitted Upstox panel

Registered 7 Dec 2026 while the panel was still downloading. **No forward return, IC or portfolio figure
had been computed on it.** Related: H-ML-01 (draft, deferred, on the D2-restricted CM panel, not
accessible here). This study is H-ML-01's question asked on the only permitted stock-level data, with
fewer, frozen configurations.

## Question

Can QuantTerm rank eligible NSE stocks so that the executable top-30 portfolio beats the equal-weight
eligible universe after realistic costs, and does a learned combination beat frozen rules?

## Data and its known biases (stated before results)

- Upstox daily OHLCV, 2016-01-01 → 2025-10-31, for every NSE_EQ/EQ key in the instrument master of
  7 Dec 2026, plus the EQ keys of the suspended-instrument file. **Survivorship:** delisted ISINs are
  mostly not served by Upstox, so the universe is survivor-biased. This inflates *absolute* returns of all
  books. The primary statistic is top-30 **minus** the equal-weight universe drawn from the same survivors,
  which removes most of it but not all. The served share of suspended keys is reported.
- **Corporate actions:** adjustment status is not documented. A close-to-close move beyond ±45% that is not
  reversed within 5 sessions is flagged as a suspected unadjusted action. Any feature window or label that
  spans a flag is excluded (counted, never repaired).
- Reserve boundary: nothing on or after 2025-11-01 is used.

## Decisions, universe, label

- Decision date d = last served session of each month. Entry at the **open of d+1**, exit at the open of
  d+22 (21-session hold). If the exit open is missing, use the last available close and flag it.
- Eligible at d: ≥ 260 served sessions, close ≥ ₹20, 60-session median traded value (close × volume)
  ≥ ₹5 crore, a bar on ≥ 90% of the last 60 universe sessions, and no corporate-action flag in the window.
- Label: forward return; the economic test uses raw returns, IC uses cross-sectional ranks.

## Features (point in time, from bars ≤ d, ranked per date to [−0.5, 0.5])

f1 12-1 momentum · f2 6-1 momentum · f3 1-month reversal (negative 21-session return) · f4 close / 252-session
high · f5 negative 60-session volatility · f6 residual 12-1 momentum (12-1 minus 252-session beta × universe
12-1) · f7 negative log 60-session median traded value · f8 60-session sum of overnight returns · f9 share
of up days over 126 sessions · f10 3-month return.

## Models: the confirmatory family is exactly these four

- M1 frozen f1 (simple momentum).
- M2 frozen equal-weight average of f1, f4, f5 and f6 (momentum, 52-week high, low volatility, residual momentum).
- M3 ridge regression on f1–f10 (λ = 10), ranked label.
- M4 LightGBM regression on f1–f10, ranked label: 200 trees, learning rate 0.05, num_leaves 7,
  min_data_in_leaf 200, feature_fraction 0.8, bagging off, seed 20261207.
- M3 and M4 are refit each January on all decisions whose labels end ≥ 21 sessions before the first test
  decision (purge). Training starts at the first eligible decision.
- Reported, never gated: A equal-weight universe, random top-30 (200 draws), Nifty 500, a **negative
  control** (M2 with scores shuffled within each date) that must not pass, and single features f2–f10.

## Portfolio and costs

Top 30 by score, equal weight, rebalanced monthly. Rank buffer: a holding stays while its rank is ≤ 60.
Cost 0.25% per unit of one-way turnover (STT 0.1% per side on delivery, stamp, exchange, GST, plus about
0.1% spread and impact). The equal-weight universe is charged the same model on its own turnover.
Sensitivity: 0.15% and 0.50% one-way.

## Statistics and verdict

- Primary, per model: monthly x = net(top 30) − net(equal-weight universe). Stationary bootstrap of mean(x),
  mean block 3 months, 5,000 draws, seed 20261207, one-sided p. Holm across M1–M4 at α = 5%.
- Also reported: mean monthly rank IC with its bootstrap p, quintile monotonicity, hit rate, turnover,
  CAGR, Sharpe, max drawdown, and splits by year, liquidity tercile and regime (EW universe above or below
  its 200-session average).
- Development test decisions: 2018-01 → 2021-12 (48 months). Holdout: 2022-01 → 2025-09 (45 months), one
  look, opened only for development passes.
- **PASS**: Holm p < 0.05 and mean IC > 0 in development; **and** in the holdout x > 0 with p < 0.05 and
  IC > 0. That is a stricter holdout bar than H-TOM-01's 0.10, by design.
- Power (computed before data): with 48 months and an assumed monthly tracking-error σ ≈ 2.3%, the minimum
  detectable mean excess at 80% power under Holm (α/4) is about 1.1% a month. For IC (σ ≈ 0.10) it is
  about 0.036. Smaller real effects will read as FAIL; a FAIL is "not detectable at this power", not
  "proven absent".
