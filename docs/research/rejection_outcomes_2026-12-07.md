# Setups, rejections and the F&O paper loss: measured (7 Dec 2026)

Owner directive (7 Dec): measure rejection reasons, historical forward outcomes, missed winners, correct
rejections, net expectancy after costs and threshold sensitivity; do not loosen filters without evidence.
Everything below uses production code read-only on SSD copies. No filter, rule or limit changed.

## 1. Today's 528 discovered setups (scan of 7 Dec 15:18, session 4 Dec)

- **Verdicts:** every setup is WATCH. 217 are flagged chase risk ("wait for pullback"), 52 "watch for
  breakout", 259 "watch". 0 are entry-ready, and 11 are BUYs demoted by the evidence gate.
- **Measured edge:** each setup's measured net expectancy (walk-forward, combination or signals) averages
  **−0.23R**. 28 setups have a positive point estimate (max +0.19R); **0** have a positive lower bound.
- **Signals vs the last walk-forward** (22 Nov, 800 symbols, net of costs): ASC_TRIANGLE (168 setups today)
  −0.62R; CUP_HANDLE (130) −0.09R; PULLBACK_SUPPORT (126) −0.11R; MOMENTUM (118) −0.13R; POCKET_PIVOT (115)
  −0.15R; PRE_BREAKOUT (112) −0.52R. The only non-negative signal is BREAKOUT_RES (6 setups today):
  +0.04R on 66 trades, lower bound −0.12R.

## 2. Historical forward outcomes of rejected decisions, on the current rulebook

Method: every independent rejected or waited decision in the forward ledger, counted once per
(symbol, reason, decision day) so cycle copies collapse. Each is re-judged with
`core.outcome_resolver.counterfactual_outcome` (buy-stop fill, gap-aware stop and target, breakeven trail,
10-session horizon, CNC costs in R) on the 3 Dec store copy. CIs bootstrap decision sessions.

1,671 independent decisions over 17 sessions: 678 would have filled, 284 never filled, 43 had no valid
levels, and 666 are still inside their horizon (including the 103 trial candidates of 3 Dec, which mature
about 17 Dec).

| Group | Filled | Mean net R | 95% CI | Win rate | ≥ +1R | ≤ −1R |
| --- | --- | --- | --- | --- | --- | --- |
| All rejections | 678 | **−0.21** | [−0.31, −0.15] | 17% | 43 | 153 |
| LOW_QUALITY_SETUP | 290 | **−0.30** | [−0.42, −0.21] | 11% | 15 | 65 |
| SIMULATION_APPROVAL_REQUIRED | 154 | −0.16 | [−0.19, −0.13] | 21% | 11 | 36 |
| EMPIRICAL_GATE_FAILED | 129 | −0.12 | [−0.32, +0.03] | 15% | 13 | 33 |
| STALE_SCAN_SNAPSHOT | 63 | −0.13 | 1 session | 27% | 4 | 13 |
| HISTORICAL_EVIDENCE_PENDING | 25 | −0.30 | [−0.32, −0.26] | 16% | 0 | 6 |
| DD_GATE_FAILED | 16 | +0.15 | 2 sessions: not reliable | 50% | 0 | 0 |

**Correct rejections dominate.** Taking the rejected trades would have lost about 0.2R per trade after
costs. Losers of −1R or worse outnumber +1R winners 153 to 43.

**Missed winners were overstated.** Decisions the legacy close-to-close settlement labelled
MISSED_WINNER average **+0.04R** (CI −0.15 to +0.16) under realistic fills, stops and costs. The
legacy CORRECT_REJECTION group averages −0.60R.

## 3. Threshold sensitivity (no filter loosened)

| Cut | Filled | Mean net R | 95% CI |
| --- | --- | --- | --- |
| Tier watch | 453 | −0.26 | [−0.38, −0.19] |
| Tier good_setup | 203 | −0.10 | [−0.24, +0.02] |
| Tier high_conviction | 22 | −0.26 | [−0.45, −0.15] |
| Entry state watch | 199 | −0.31 | [−0.47, −0.24] |
| Entry state near_setup | 223 | −0.21 | [−0.43, −0.05] |
| Entry state ENTER_NOW | 130 | −0.13 | [−0.32, +0.02] |
| Entry state ready | 96 | −0.10 | [−0.21, 0.00] (2 sessions) |

Better tiers and states lose less, but none has a positive lower bound. Admitting the next tier
(good_setup) would have added trades averaging −0.10R. **Evidence does not support loosening any filter.**
Full threshold curves on the walk-forward ledger come with the pre-registered learning test (8 Dec).

## 4. The ₹53,750 F&O paper loss (3 trades opened 3 Dec 11:09, closed on 7 Dec)

| Trade | Exit | Net ₹ | What happened |
| --- | --- | --- | --- |
| ENRIN Dec 3400 CE | STOP (7 Dec 09:20) | −31,236 | Entered after a large intraday premium spike and gave it back. Its 2-session hold would have closed it at the first 7 Dec mark; the option was flat at the open for 3 minutes, then fell through the stop at 09:20. Loss ≈ planned risk (1R) |
| UNOMINDA Dec 1400 CE | MAX_HOLD (7 Dec 14:35) | −23,743 | 1-session hold: with the desk up it closes at the first 4 Dec mark. Between 09:15 and 09:25 that day the option traded 16–32% above its eventual 7 Dec exit price, which is a loss of ₹3.9k–13.6k instead. The host slept, so it exited 3 sessions late |
| ACUTAAS Dec 4200 CE | TRAIL_STOP (7 Dec 09:17) | +1,229 | Trailing stop at the 7 Dec open; the premium then rallied |

- **Sizing:** within rules. Each trade risked 0.3–0.4% of ₹1 crore. Open F&O risk now ₹1.41 lakh
  (1.4%) against the 5% cap.
- **Execution cost:** ₹148–222 per round trip, which is immaterial here.
- **Thesis:** all three were LONG_BUILDUP calls bought minutes after outsized intraday premium spikes,
  and all three reversed. That is one pattern from 3 trades, not evidence; worth measuring once settled
  F&O trades accumulate.
- **Operational defect, outage-driven, ≈ ₹10k–23k of the ₹53,750:** a maximum-hold position closes at the
  first mark of its last session. After an outage, the F&O catch-up replays minute bars without advancing
  holding age (by design: it never fabricates a MAX_HOLD before the supervising instant). So the exit came
  at the first live price after restart: UNOMINDA ≈ ₹10k–20k worse, ENRIN up to ≈ ₹2.6k worse. The trade was
  honestly excluded from evidence (`EXIT_PARTIAL_INTERVAL_UNOBSERVED`). Option: advance holding age at
  session boundaries inside the replay, pricing a historical MAX_HOLD at the first bar of the session
  (bar-priced, no bid). This is an owner decision, because it trades a conservative rule for faithful
  post-outage P&L. It needs a desk deploy. The durable fix for the cause is keeping the host awake.
