# Walk-forward of 7 Dec 2026 vs the 22 Nov baseline; paper books; RPEL

**Run:** the desk's nightly walk-forward, report schema 7, generated 20:02 IST.
- 629 symbols (hash-sampled), 1,772 indexed sessions, 116 s.
- Rulebook `sim:h10:be2:gap`: 10 sessions, breakeven trail at +2%, gap-aware fills; CNC costs included.
- Family-wise Holm correction across 42 members, at α 0.05/52 per weekly report.
- The 22 Nov baseline is report schema 2 on 800 symbols, with the same rulebook and costs. Its inference was
  weaker (no overlap-robust errors), which is why several of its point estimates were far more extreme.

## Signals (net R per trade after costs)

| Signal | 22 Nov n | 22 Nov E[R] | 7 Dec n | 7 Dec E[R] | 7 Dec lower bound | Win % | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CUP_HANDLE | 1,545 | −0.09 | 1,252 | −0.05 | −0.15 | 17.6 | LOSER |
| PRE_BREAKOUT | 1,474 | −0.52 | 1,036 | −0.09 | −0.16 | 17.4 | LOSER |
| POCKET_PIVOT | 1,297 | −0.15 | 1,008 | −0.11 | −0.17 | 17.1 | LOSER |
| MOMENTUM | 1,146 | −0.13 | 961 | −0.11 | −0.18 | 14.6 | LOSER |
| ASC_TRIANGLE | 1,082 | −0.62 | 834 | −0.08 | −0.16 | 19.9 | LOSER |
| PULLBACK_SUPPORT | 889 | −0.11 | 711 | −0.11 | −0.21 | 15.9 | LOSER |
| ACCUMULATION | 541 | −0.18 | 441 | −0.11 | −0.20 | 18.0 | LOSER |
| VOL_SQUEEZE | 530 | −0.10 | 411 | −0.12 | −0.21 | 15.1 | LOSER |
| NR7_COIL | 488 | −0.93 | 311 | −0.13 | −0.24 | 12.7 | LOSER |
| FLAT_BASE | 635 | −1.05 | 307 | −0.17 | −0.31 | 15.4 | LOSER |
| DOUBLE_BOTTOM | 311 | −0.09 | 268 | −0.13 | −0.23 | 14.9 | LOSER |
| DELIVERY_SPIKE | 243 | −0.14 | 176 | −0.18 | −0.32 | 11.8 | LOSER |
| GOLDEN_CROSS | 155 | −0.18 | 132 | −0.07 | −0.19 | 16.7 | LOSER |
| VCP | 88 | −0.81 | 60 | −0.17 | −0.57 | 19.2 | THIN |
| BREAKOUT_RES | 66 | +0.04 | 51 | −0.05 | −1.04 | 25.0 | LOSER |
| BREAKOUT_52W | 33 | −0.18 | 24 | −0.32 | −0.63 | 0.0 | THIN |
| HIGH_TIGHT_FLAG | 20 | −0.07 | 16 | +0.18 | −0.28 | 33.3 | THIN |

**Result: no signal and no combination has a positive lower bound. 0 survive the family correction.**
- The only positive point estimate is HIGH_TIGHT_FLAG, at +0.18R on 16 trades, which is evidence of nothing.
- The 22 Nov baseline's one positive, BREAKOUT_RES at +0.04R, is now −0.05R.
- Of the 25 combinations, the best has a lower bound of −0.21R.

## Portfolio of all setups and why there is no edge

The four pre-declared exits were run on the same 3,705 trades with the same fills and costs. Means are
block-bootstrap, with overlap-robust errors over 147 independent sessions.

| Exit | Win % | Scratch % | Mean net R | 95% CI | Verdict |
| --- | --- | --- | --- | --- | --- |
| V0 production (breakeven trail, 10 sessions) | 6.2 | 35.8 | **−0.111** | [−0.170, −0.051] | NEGATIVE |
| V1 no trail, 10 sessions | 8.9 | 0.1 | −0.105 | [−0.200, −0.011] | NEGATIVE |
| V2 breakeven trail, 20 sessions | 10.3 | 44.8 | −0.109 | [−0.186, −0.032] | NEGATIVE |
| V3 no trail, 20 sessions | 19.2 | 0.1 | −0.088 | [−0.243, +0.067] | not distinguishable from zero |

Target sweep: the price touches +2% / +3% / +4% within the horizon on 79% / 72% / 66% of trades, yet
expectancy is −0.06 to −0.07R at every target.

**Diagnosis.**
- Changing the exit moves expectancy by at most 0.02R, and nothing turns positive. The loss sits in the
  **entries**: the setups do not select stocks that subsequently outperform. This agrees with the earlier
  measurement that setups have no selection alpha (−0.17% vs equal-weight; memory, 3 Dec).
- High touch rates with negative R mean the stop distance is large relative to the typical move. Prices
  oscillate: they touch small targets but rarely travel far enough before the stop or the horizon.
- The feature-confirmation layer agrees. low_atr, near_high and not_extended have per-day information
  coefficients that are not significant (BH q ≥ 0.23).

**Implication.** Tuning thresholds, targets or trails on these signals cannot create an edge that the entries do
not have. Improvement needs a different source of information, pre-registered, out-of-sample and charged to the
52-look budget. Candidates that need no new data:
- the cross-section (relative strength against sector and index) rather than chart patterns;
- event clocks already collected (corporate actions, results calendar);
- F&O positioning (open interest and build-up), already in the F&O lane.

Fundamentals stay blocked until a dataset passes its registered test: V1 BharatStock FAIL, V1b and V2 DalalOS
UNSUITABLE.

Portfolio returns and drawdown are not in this report (per-signal R only). They come from the pre-registered
learning ON vs OFF ledger run. That run is waiting for memory headroom on the 8 GB host (guard: ≥ 1,100 MB free
swap; 419–713 MB this evening). It gives up at 01:30 if none appears.

## Paper books, 7 Dec (₹1 crore virtual account), reconciled separately

| Book | Open | Closed | Realised | Open risk |
| --- | --- | --- | --- | --- |
| Equity (`intel_book.json`) | RPEL, 2 shares, entry 11 Nov ₹1,935.58, stop ₹1,744.50, target ₹2,316.10, 17 of 20 sessions held | 0 | ₹0 (equity ₹1,00,00,384 marked) | about ₹382 |
| F&O (`fo_paper.sqlite3`) | BHARTIARTL 2060 PE (3 Dec); HCLTECH 1460 CE, DRREDDY 1400 CE, TATAELXSI 3900 CE (7 Dec 14:35–14:45) | 3 (7 Dec), 1 winner | **−₹53,750** (2 rows evidence-eligible; UNOMINDA excluded as outage-affected) | ₹1,40,972 (1.4%) |

- **Equity:** 0 new trades on 7 Dec. The 528–554 setups were all WATCH, 0 were entry-ready and none had a positive
  lower bound. No trade was forced.
- **RPEL "holding-period anomaly": not a defect.**
  - The book marks each session at most once (`last_marked_session` guard).
  - There are exactly 17 NSE sessions from 12 Nov to 7 Dec (24 Nov was a holiday; the 20 Nov archive is present).
  - The last mark before the host outage was 23 Nov, not 26 Nov, so the catch-up correctly marked 9 sessions
    (25 Nov – 7 Dec).
  - RPEL exits at its 20-session maximum hold on 10 Dec unless the stop or target is touched first.
- **F&O outage exit defect:** described in `rejection_outcomes_2026-12-07.md` §4. The fix (advancing holding age
  across sessions inside the replay) is an owner decision and needs a deploy. Keeping the host awake removes the
  cause.

## Data-integrity finding: the live store keeps only the EQ series (measured 7 Dec)

`data/bhavcopy_store.py` keeps only `SERIES == "EQ"` rows. Over the last 497 sessions (Dec 2024 – Dec 2026) of the
official archives already held:
- the average session also had 210 BE (trade-for-trade), 31 BZ, 317 SM and 109 ST (SME) rows;
- **957 symbols traded as EQ and also as BE/BZ.** For them the store drops **99,744 symbol-sessions**, so their
  history has holes exactly when exchange surveillance moves them;
- 785 symbols never traded as EQ in the window, 618 of them SME.

**Consequence.** The desk's walk-forward and scans see a series-filtered universe. A trade whose stock moves to
BE inside its 10-session window becomes unmeasurable and drops out: a survivorship-like hole of unknown sign.

**Panels.** The research panels (`research.panel`, used by XS8) already keep EQ, BE and BZ:
- the 2014–2019 panel has 147k BE and 14k BZ rows;
- the 2019–2025 panel has 302k BE and 46k BZ rows.

They do not hold SME.

**Fix.** Keep BE/BZ (and SM/ST, tagged) in the store with a series column. This is a store change that needs the
owner's approval and a deploy; it is proposed, not applied.

## Research direction (owner, 7 Dec ~20:30 IST)

The negative result for the existing entry setups is accepted and preserved. No further tuning of breakout
patterns, thresholds, stops or targets without a new hypothesis.

The next work is the registered cross-sectional family **XS8** (results register):
- frozen `d695f3fd`, amendment A1 `32e228b4`, runner `4d744c81`;
- three chronological stages on survivorship-aware panels: 2014–2019 discovery, 2019–2025 validation, then the
  reserved holdout once.
