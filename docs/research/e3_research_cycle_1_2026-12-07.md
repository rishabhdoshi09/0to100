# Research cycle E3-1 results (7 Dec 2026): H-TS-01, H-SR-01, H-TOM-01

Data: permitted Upstox daily closes (`upstox_api`, private research), 2000-01-03 → 2025-10-31 (reserve
boundary respected). Raw responses + SHA-256 provenance under `runtime_data/research/<study>/raw/`.
Each protocol was hashed before data: H-TS-01 `0f4f1d32…`, H-SR-01 `a4da78b9…`, H-TOM-01 `d833ed10…`
(the hash is embedded in every result file). Each runner refuses a second run: the holdout look is spent.

## Verdicts

| Study | Question | Verdict | Key numbers (development 2000/01–2016/18; holdout to 2025-10) |
|---|---|---|---|
| H-TS-01 | Does a weekly 100/150/200-session trend filter on the Nifty 500 beat buy-and-hold on Sharpe? | **FAIL** (all 3; holdout not opened) | ΔSharpe +0.01 / −0.02 / +0.07, Holm p = 1.0. Max drawdown **halved** (64% → 30%) but CAGR **−2 to −3.5 pp/yr**. Nifty 50 replication: same picture. |
| H-SR-01 | Does holding the top 3 of 10 NSE sector indices by 3/6/12-month return beat equal-weight sectors after 0.30% costs? | **FAIL** (all 3; holdout not opened) | Excess +1.5% / −0.7% / −0.4% a year, IR 0.13 / −0.06 / −0.04, Holm p 0.87 / 1 / 1. All rotation books trailed the Nifty 500 (−0.5 to −2.7 pp/yr). |
| H-TOM-01 | Is the Nifty return from the last session of a month through the 3rd session of the next month above cash after 0.10% costs, and above other days? | **PASS** by the registered rule (primary Nifty 50 and Nifty 500 replication) | Dev: +0.79% per window net, p < 0.001; TOM days +0.222%/day vs +0.009% on other days (p 0.0002). Holdout (107 windows): +0.34% per window, p 0.054 (rule: < 0.10); TOM-day minus other-day 0.068%/day, p 0.12. Nifty 500 holdout: +0.49%, p 0.014. |

## Honest reading of the one PASS (post-registration diagnostics, descriptive, verdict unchanged)

- **The effect decayed.** Holdout per-window edge is less than half of the development edge, and 2024 and
  2025 windows were negative on average (−0.23%, −0.02%).
- **It is concentrated.** Removing the 5 best holdout windows leaves +0.10% per window (median +0.43%,
  57% of windows positive).
- **It is not a portfolio by itself.** In the market about 19% of sessions, the TOM-only book compounded at
  4.0% a year in the holdout against 14.0% for buy-and-hold (Sharpe 0.52 vs 0.88). The value, if real, is as
  a *timing overlay* (extra index exposure or entry timing around month start), not a replacement for the core.
- **Multiple testing.** 7 tests this cycle; the development p-values (< 0.001) survive Holm across all 7 and
  a Bonferroni over the programme's ~50 historical tests. The holdout p (0.054) would **not** survive a strict
  5% family-wise test, so the claim is "candidate for forward validation", not "proven edge".
- Costs: 0.10% per round trip is conservative for Nifty futures (STT 0.02% sell side, about 1 tick of
  spread); the gross holdout window mean (0.44%) is about 4× the assumed cost.

## What changed in the product

- **Forward shadow ledger** (`research/tom_shadow.py`, `SHADOW_FORWARD` evidence class): each window is
  registered *before* its entry close with its prediction, rule and risk lane, then settled once from Upstox
  official closes. Idempotent by window id (restart-safe, no double credit). First window registered:
  `TOM-2027-01` (enter at the 30 Dec 2026 close, exit at the 5 Jan 2027 close). No claim before 24 settled
  windows. Runs every 6 h in the API process when `QT_TOM_SHADOW=1`.
- **Research workspace** now shows the Research Lab panel: every study, verdict, protocol and the shadow ledger
  (`/api/research-lab`).
- Exploration lane quota raised to **8 a day** (`QT_PAPER_EXPLORATION_MAX_PER_DAY=8`) at 0.5% risk each; the 5%
  aggregate cap and the PaperBook's 5 concurrent positions still bind. No paper capital is attached to H-TOM-01
  until you approve an allocation.

## What we learned (diagnosis of "why no edge")

1. **Timing the whole market (trend) and rotating sectors do not add risk-adjusted value** after costs in
   2000–2016, although trend filtering does halve drawdowns at a CAGR cost. Consistent with the D9 finding:
   the passive core is the hardest benchmark, and most activity subtracts from it.
2. **The one robust-looking inefficiency is flow-driven and calendar-based**, not a chart pattern. That points
   research towards *flows and structure* (SIP cycles, index rebalances, F&O expiry, institutional flows) rather
   than more technical indicators.
3. **Holding period matters.** The successful effect lives at a 4-session horizon tied to a cash-flow event; the
   chart-pattern families were tested at 10 sessions with no event anchor.

## Paper trading this cycle

No paper entries were made in this environment. The scanner's data lane needs official NSE history (paused by
policy pending D2), and the Kite keys have not been added yet. Open positions: 0. Realised and unrealised P&L:
₹0. All evidence this cycle is HISTORICAL_RESEARCH; the forward evidence is the shadow ledger above.

## Next registered experiments (proposed, not yet registered)

1. **H-EXP-01: F&O expiry-week effect** on Nifty futures (flow/structure family; Upstox intraday from 2022 allows
   a 1-hour-bar version).
2. **H-RB-01: index-rebalance front-running.** Additions to and deletions from the Nifty 50/Next 50 between
   announcement and effective date (public NSE press releases; event-level observations, so answers come fast).
3. **H-TOM-02: TOM as an overlay on the passive core.** Pre-register the combined book (core plus futures
   overlay in TOM windows) against the core alone, using forward shadow data only, so the spent holdout is not
   reused.
