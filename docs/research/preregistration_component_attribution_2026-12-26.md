# Pre-registration PR-2026-12-26-COMPONENTS: component-replacement attribution of the equity rulebook

Registered 2026-12-26, before any part of this experiment was run (no smoke, no window, no partial result). Branch
`claude/agent-components-20261226` (from dev 4f2e244f). Code that will run it: `research/component_attribution.py`
(written after this file is committed; its sha is pinned in the queue job
`/Users/apple/QuantTermMaintenance/20261224_research/queue/11_component_attribution.sh`). Any change to the design
below after the first run is an amendment, committed as a separate file, and named in the report.

## Question

Where does the production equity rulebook lose money (selection, entry timing, execution/fills, stop placement,
exit policy, regime selection, sizing, turnover/costs), and does replacing exactly ONE component with a control
measurably and reproducibly improve net economics?

## Data and windows (holdout protected)

| Window | Panel | Bars allowed | Role |
|---|---|---|---|
| EXPLORATORY | `/Volumes/QuantTermStorage/QuantTermResearch/panels/legacy-cm-752d5067-2014-bridged-v2` | 2014-01-01 .. 2019-09-30 | estimates, signs, Holm screen |
| CONFIRMATION | `/Volumes/QuantTermStorage/QuantTermResearch/panels/full-da58279f-2019-bridged-v3` | 2019-10-01 .. 2025-10-31 | must replicate the exploratory sign |

* The protected holdout (2025-11-01 .. 2026-11-30) is never read: the loader refuses any bar dated >= 2025-11-01 and
  a decision is admitted only when every bar its settlement may read is dated before that boundary.
* Disclosure: the 2020-2025 span was already used for aggregate setup studies (7 Dec walk-forward, 8 Dec autopsy,
  22 Dec PRECLOSE loss decomposition) and the 2014-2019 span for the composite economics (queue job 01). Neither
  window is pristine for "do setups make money"; neither has been used for these paired component contrasts under
  `PAPER_PRODUCTION_EOD`. The confirmation window is therefore a replication check, not an untouched holdout.
* Universe (point in time): ordinary equity rows (ISIN `INE*`, `ordinary`, series EQ/BE/BZ), keyed by the panel's
  rename-bridged entity; prices back-adjusted for splits/bonuses with the panel's `actions_factors` (dividends not
  adjusted, as in the production store). A name is eligible on decision session d when its trailing 20-session
  median traded value >= Rs 1 crore (`research.native_discovery.primitives.eligible` rule), its traded close >= Rs 20,
  it has >= 260 bars, and no return in its 260-session lookback has a status other than OK / FIRST_OBSERVATION.
  A settlement window containing a non-OK return status (unresolved action, suspect move, prev-close mismatch) is an
  unknown outcome (excluded and counted), never a zero.
* Decision grid: every 5th panel session (session ordinal % 5 == 0) once 260 sessions of warm-up exist.

## Baseline B0: the production equity rulebook as executed

1. Selection: production `scan.unified_scanner.UnifiedScanner(evidence_gate=False)._analyze(symbol, last 300 bars to
   d)`; a detection is a result with signals and `0 < stop < entry < target`. The book on d is the top K = 5
   detections by `StockSignal.score` (desc, ties by symbol), matching `max_positions = 5`.
2. Entry and exits: `product.trade_contract.PAPER_PRODUCTION_EOD` (buy-stop valid for the next session only; fill at
   max(open, entry) only within 0.1% above the entry; skipped when the open is at/above the target; the fill session is
   not marked; ten marked sessions; stop before target inside a bar; gap-aware exits; breakeven trail at +2%). The
   contract runs with zero cost and zero slippage so that costs are applied exactly once, outside it.
3. Sizing on capital C (primary C = Rs 1,00,00,000, the paper account): qty = floor(min(1% C / (fill - stop),
   10% C / fill)); qty 0 = not placed (counted).
4. Costs (identical function for every arm): `research.auto_research.costs.india_cash_costs(fill, exit, qty)`
   (statutory charges + DP charge, zero brokerage) + slippage of 5 bp per side (the 0.10% round trip of
   `core.costs`), times the arm's cost multiplier (1 for every arm except C0/C2).

Per order: net Rs P&L, net R = net P&L / (qty x (fill - sizing stop)). Per decision session (cohort): net return on
capital = sum of the cohort's net P&L / C. Sessions with no filled order contribute 0 (cash).

## Arms (exactly one component replaced; everything else identical to B0)

| Arm | Component | Replacement |
|---|---|---|
| S1 `SELECT_RANDOM` | selection | each B0 order is replaced by a uniformly random eligible name on d carrying the SAME relative plan (entry/close, stop/close, target/close of the paired B0 order applied to the random name's decision close); 100 seeds |
| S2 `SELECT_EW_UNIVERSE` | selection | each B0 order is replaced by the equal-weight average over ALL eligible names on d of the same relative plan (the exact expectation of S1) |
| T1 `TIMING_NEXT_OPEN` | entry timing | market-on-open at session d+1 instead of the buy-stop; same absolute stop and target; not placed when that open is <= stop or >= target |
| E1 `EXECUTION_IDEAL` | execution/fills | fills at exactly the plan entry whenever the validity session's high reaches it (no gap premium, no 0.1% band skip) and stops/targets fill at their levels (no gap-through); a non-executable upper bound |
| X1/X2/X3 `STOP_ATR_1.0/1.5/2.0` | stop placement | stop = entry - k x ATR14 at d (mean true range of the 14 sessions to d); entry and target unchanged; sizing on the new risk |
| H5/H10/H20 `EXIT_TIME_5/10/20` | exit policy | no stop, no target, no trail: exit at the close of the 5th/10th/20th marked session after the fill; sizing on the plan stop (same risk budget as B0) |
| R1 `REGIME_FILTER_ON` | regime selection | production passes `regime="RISK_ON"` (no filter), so B0 is filter OFF; R1 places no orders on sessions where the PIT equal-weight eligible index has SMA50 < SMA200 (the `core.regime_engine` RISK_OFF rule; its VIX branch has no panel data) |
| Z1 `SIZE_EQUAL_NOTIONAL` | sizing | qty = floor(10% C / fill) for every order |
| C0 `COST_ZERO`, C2 `COST_2X` | costs/turnover | cost multiplier 0 and 2 (accounting identities, not tested); break-even cost multiplier m* = gross / cost |

Reference rows reported, not tested: B0 with every detection (no K cap), and capital C = Rs 1,00,000 (the live
`.env` default, where the fixed DP charge is material).

## Metrics

* Primary: mean net return on capital per decision session (paired, identical sessions), and the
  `product.trade_contract.absolute_viability` verdict of each arm (per-order net R, clustered by decision session;
  VIABLE needs >= 30 filled orders over >= 10 sessions and a 95% one-sided lower bound > 0).
* Secondary: fill rate, hit rate (net P&L > 0), mean net R, max drawdown of the cumulated cohort returns, turnover
  (traded notional / C per session), capital utilisation (sum of notional x sessions held / (C x 5) per session).

## Inference and decision rule

* Family F = 11 paired contrasts, arm minus B0: S2, T1, E1, X1, X2, X3, H5, H10, H20, R1, Z1. S1 is reported as a
  seed distribution (S2 is its expectation and carries the test); C0/C2 are identities.
* Per contrast: D_d = return_arm(d) - return_B0(d) over decision sessions with >= 1 B0 order;
  `research.overlap_inference.overlap_robust_test` with horizon 11 sessions (`PAPER_PRODUCTION_EOD.required_sessions`)
  gives mean, standard error and p.
* EXPLORATORY: two-sided p, Holm at 5% across F (screen only; it decides nothing alone).
* CONFIRMATION: one-sided p in the direction of the exploratory estimate, Holm at 5% across F. A contrast is
  CONFIRMED only if its exploratory and confirmation means have the same sign AND its confirmation Holm-adjusted
  one-sided p < 0.05. Otherwise NOT CONFIRMED (a status INSUFFICIENT in either window is NOT CONFIRMED).
* "The single intervention that measurably improves economics" = the CONFIRMED contrast with a positive effect and
  the largest confirmation mean. Its arm's confirmation `absolute_viability` verdict is reported next to it:
  improvement relative to B0 is not permission to trade. If no contrast is CONFIRMED positive, the answer is "none".
* The location of the loss is reported from the confirmed contrasts plus the B0 decomposition (gross vs costs,
  fills, exit reasons); a component whose contrast is not confirmed is reported as "no measurable effect", never as
  a cause.

## Engineering rules

* Every arm calls the same `settle()` and the same economics function; tests (`tests/test_component_attribution.py`,
  synthetic fixtures) prove that each replacement changes only its component and that costs are applied identically.
* Seeds fixed (20261226 + seed index). Output JSON records git sha, panel integrity hashes, contract ids and this
  file's sha256.
* A smoke run (one month of the EXPLORATORY window, few symbols) is allowed after this commit, only to prove the code
  runs; its numbers are engineering output, not evidence, and are not used to change anything above.
