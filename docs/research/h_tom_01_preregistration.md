# H-TOM-01 pre-registration: turn-of-the-month flow effect on the Nifty (7 Dec 2026)

Registered before any calendar-conditioned statistic was computed. The Nifty 50 / Nifty 500 closes were
already read for H-TS-01 (trend rule only); no day-of-month or turn-of-month figure has been looked at.

## Economic basis (India-specific)

Turn-of-the-month returns (Ariel 1987; Lakonishok & Smidt 1988; McConnell & Xu 2008 across 35 countries)
are attributed to month-start cash flows. India has a large, very regular flow: systematic investment plans
(SIPs) into equity mutual funds (≈ ₹25,000 crore a month in 2025), debited mostly in the first days of the
month, plus salary-cycle retail flows. Hypothesis: index returns are higher from the last session of a
month through the third session of the next month (the TOM window) than on other days, enough to beat cash
after costs.

## Data

Upstox daily closes, `NSE_INDEX|Nifty 50` (primary: the most liquid futures/ETF underlying) and
`NSE_INDEX|Nifty 500` (replication, descriptive), to 2025-10-31.

## Rule (fixed before data)

- TOM window = the return of the last session of month m (close m−1 → close of last session) and of the
  first three sessions of month m+1 (close-to-close). The strategy holds the index over exactly those four
  session-returns and cash (0%) otherwise. Entry at the close of the second-to-last session; exit at the
  close of the third session of the new month. Positions are known in advance (calendar only, no look-ahead).
- Cost: 0.10% per round trip per window (Nifty futures/ETF; 12 round trips a year), charged once per window.

## Statistic, inference and verdict (single hypothesis; no family correction needed)

- Per-window net return w = Π(1+r) − 1 − 0.10%. Primary: mean(w) > 0, **and** the mean daily return on TOM
  days exceeds the mean on non-TOM days.
- Inference: stationary block bootstrap of mean(w) (mean block 3 windows, 5,000 draws, seed 20261207),
  one-sided p; and a stationary bootstrap of the TOM-minus-other mean daily difference (block 20 sessions).
- Development: 2000-01 to 2016-12. Holdout: 2017-01 to 2025-10, one look, opened only on a development pass.
- **PASS**: development p < 0.05 for mean(w) > 0 **and** p < 0.05 for the daily difference, **and** in the
  holdout mean(w) > 0 with p < 0.10. **FAIL** otherwise.
- Reported: annualised return of the TOM-only book (in market ≈ 19% of sessions), its Sharpe and drawdown vs
  buy-and-hold, and the Nifty 500 replication.

## What a result changes

PASS → a calendar-timed exposure becomes a validated-lane candidate for the F&O paper book (defined-risk
index futures/ETF), shadowed forward. FAIL → preserved; no window re-definitions on the same data.
