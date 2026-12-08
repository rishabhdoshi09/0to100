# H-SR-01 pre-registration: sector-index momentum rotation (7 Dec 2026)

Registered **before any sector-index data was fetched** (only `Nifty 500` and `Nifty 50` have been read,
for H-TS-01). Status in the research register before this: "Risk-adjusted cross-sectional and sector
rotation — UNREGISTERED" (`strategic_intelligence_reset_2026-11-27.md`).

## Economic basis

Industry momentum (Moskowitz & Grinblatt 1999; t ≈ 4.7 in the Open Source Asset Pricing replication)
explains a large part of stock momentum. Mechanism: slow diffusion of sector-wide information (policy,
commodity cycles, credit cycles) and institutional flows that rotate gradually. India has strong, persistent
sector cycles (PSU banks, metals, IT, realty). Using NSE **sector indices** removes the two problems that
blocked stock-level work here: no survivorship bias (indices are point-in-time constructed by NSE) and no
need for a delisting-aware stock panel.

## Data (permitted: `upstox_api`, private research)

Upstox daily closes, first served session to 2025-10-31 (reserve boundary respected), for this fixed list
of ten broad sector indices: `Nifty Bank`, `Nifty IT`, `Nifty Auto`, `Nifty FMCG`, `Nifty Pharma`,
`Nifty Metal`, `Nifty Realty`, `Nifty Energy`, `Nifty Media`, `Nifty Infra` (Upstox keys `NSE_INDEX|<name>`).
A sector enters the universe only from the month after it has 13 months of served history; a sector that is
not served at all is dropped and reported (no substitute). Price indices (no dividends).

## Rule (fixed before data)

- Decision on the last session of each month: rank the eligible sectors by trailing F-month price return
  (close-to-close, decision close inclusive). F ∈ {3, 6, 12} — three variants, one family.
- Hold the top 3, equal weight, for one month. Executed at the **close of the next session**; earns returns
  from the session after that. Requires ≥ 6 eligible sectors, else the month is in the equal-weight book.
- Cost: 0.30% per unit of one-way turnover (sector ETF / index fund round trip, spread, tracking).
- Benchmark (primary): equal weight of all eligible sectors, rebalanced monthly at the same timing, same
  cost model. Also reported: Nifty 500 buy-and-hold.

## Statistic, inference and verdict

- Monthly series x = net return(top 3) − net return(equal-weight sectors).
- Inference: stationary block bootstrap of mean(x) (mean block 6 months, 5,000 draws, seed 20261207),
  one-sided p for mean(x) ≤ 0; Holm across F at family α = 5%.
- Development: first eligible month to 2016-12-31. Holdout: 2017-01-01 to 2025-10-31, **one look**,
  opened only for variants passing development.
- **PASS**: Holm p < 0.05 in development **and** mean(x) > 0 with bootstrap p < 0.10 in the holdout.
  **FAIL** otherwise. **BLOCKED** if fewer than 96 development months or fewer than 6 sectors served.
- Reported descriptively: annualised excess, tracking error, information ratio, CAGR, Sharpe, max drawdown
  of the rotation book vs both benchmarks, turnover, hit rate, and per-variant holdout even if not opened (no).

## What a result changes

PASS → sector rotation becomes a validated-lane candidate for the paper book's sector allocation, shadowed
forward first. FAIL → preserved; no new formation lengths on the same data.
