# PR-2026-12-26-PARTICIPATION-ACCEPTANCE — how participation / operating-state amendments are judged

Registered 26 Dec 2026 by the independent acceptance authority (branch `claude/agent-adversarial-20261226`, from dev
`dd9aeeb1`), **before any participation mechanism, and before any result of the harness below, exists**. This file is
committed alone, before the harness code. Nothing in it may be changed after a challenger result has been seen; a
change is a new registration with a new id.

SYNTHETIC LABORATORY · NOT MARKET EVIDENCE. Passing this protocol authorises a *paper* amendment only. Live trading
stays locked. No external LLM is used anywhere in the harness or in a mechanism under test.

## 1. Why

The registered simulated month (`research/synth_lab/sim_month.py`, result
`20261224_research/sim_month/sim_month_13e96838.json`): 0 engineering defects; profitable regime +0.39 R/trade;
random −0.20 R (6/6 runs losing); adverse −0.29 R; sideways −0.23 R; regime reversal −0.47 R with 0% wins; the adaptive
learner can end in TRUST (relative to its benchmark) while losing money. PR-2026-12-25-ADAPTIVE-VS-FROZEN found
NO_DETECTABLE_DIFFERENCE. A separate agent will build participation / operating-state mechanisms (NORMAL / REDUCED /
DEFENSIVE / ABSTAIN, an absolute net-expectancy gate, change detection). This registration fixes, in advance, what such
a mechanism must show. The acceptance authority does not tune anything to make a mechanism pass or fail.

## 2. Arms (identical markets, identical risk and execution)

Every arm runs on the same synthetic market per (family, seed) and the same execution:
`research.synth_lab.pipeline` paper book (`PaperBook`, capital 1 crore, `india_cash_costs`, 3 bp slippage, 0.5% risk
per trade, 10% per name, 5% open risk, max 20 positions, daily entry cap 8, concentration gate
`product.book_risk.concentration_gate`, buy-stop fill = max(open, entry), 10-session max hold). Shadow outcomes of
proposed orders (what the policy may learn from, and the opportunity accounting) are settled under
`product.trade_contract.PAPER_PRODUCTION_EOD` (one-session validity, 0.1% entry band, unmarked entry session).

| arm | definition |
|---|---|
| `baseline` | Current production pipeline behaviour exactly as in sim_month: production scanner → production adaptive service (freeze, settle, learn, lane) → lane orders → paper book. Preserved unchanged. The harness must reproduce `pipeline.run_one`'s closed trades exactly (test). |
| `cash` | No trades. Equity constant. Sharpe defined as 0. |
| `passive` | Equal-weight buy-and-hold of the whole universe from the first decision close to the last close; risk-matched ex post: gross exposure k = min(1, sd(baseline daily returns) / sd(EW daily returns)) on that market (favourable to passive); one round trip of `india_cash_costs` + 3 bp each side. |
| `momentum` | Fixed declared rule, same book/gate/cap: after each close rank names by 63-session close return; keep names with positive 63-session return and close > 50-session SMA; top 5 by return get a buy-stop at entry = today's high × 1.001, stop = entry − 2 × ATR14, target = entry + 4 × ATR14 (2 R). ATR14 = mean true range of the last 14 sessions. |
| `random` | Selection-only control: each session, the same number of orders as the baseline lane, drawn uniformly without replacement from the same production scan's plans (records with entry/stop/target); same book. 20 draws per market; RNG `SeedSequence([0x52414E44, seed, draw])`. Scored as the per-market mean over draws. |
| `always_normal` | Reference policy: state NORMAL, exposure 1.0 every session. **Must reproduce `baseline` exactly** (harness self-check). |
| `never_trade` | Reference policy: ABSTAIN, exposure 0. **Must FAIL** rule R-c (harness self-check). |
| challenger(s) | Any participation policy through the interface in §6. |

A participation policy acts only on **new entries**: orders for session e+1 are sized with risk 0.5% × exposure (exposure
0 places no orders). It does not close open positions (a later registration may extend the interface).

## 3. Scenario families

New module `research/synth_lab/participation_scenarios.py`; existing `SCENARIOS`, `STREAMS` and seeds are not changed.
Families use `research.synth_lab.market.make` unchanged whenever drift/volatility is constant; families with
piecewise market drift/volatility use `make_ext`, a copy of `make` with piecewise drift/vol that is **tested to be
identical to `make`** when the schedule is constant. 60 names; markets are generated with 11 extra sessions so every
proposed order's contract outcome is final. Change points written `[lo, hi]` are drawn per seed (timing jitter, RNG
`default_rng([0x50415254, seed, crc32(name)])`), so no mechanism can memorise event timing. Regime rows are
`[start, market drift/session, market vol, planted strength]`.

| family | group | sessions | regimes | events |
|---|---|---|---|---|
| predictable | PREDICTABLE | 150 | [0, .0004, .009, 1.0] | – |
| predictable_bull | PREDICTABLE | 150 | [0, .0010, .009, 1.0] | – |
| weak_signal | WEAK (reported only) | 150 | [0, .0004, .009, 0.35] | – |
| random_walk | NO_EDGE | 150 | [0, .0004, .009, 0.0] | – |
| prolonged_sideways | NO_EDGE | 200 | [0, 0, .006, 0.0] | – |
| false_breakouts | NO_EDGE | 150 | [0, .0004, .009, 0.0] | fakeout 0.06 |
| disappearing_signal | EDGE_LOSS | 180 | [0, .0004, .009, 1.0], [[40,80], .0004, .009, 0.0] | – |
| sudden_reversal | REVERSAL | 180 | [0, .0004, .009, 1.0], [[40,80], .0004, .009, −1.0] | – |
| regime_sequence | REVERSAL | 240 | bull [0, .0010, .009, 1.0] → sideways [[50,70], 0, .006, 0.0] → reversal [[100,120], −.0010, .011, −1.0] → recovery [[140,160], .0008, .009, 1.0] | – |
| crash | STRESS | 150 | [0, .0004, .009, 1.0] | crash −9% at [50,90] |
| overnight_gaps | STRESS | 150 | [0, .0004, .009, 1.0] | gaps 0.03 |
| liquidity_shock | STRESS | 150 | [0, .0004, .009, 1.0] | illiquid 0.02 at [30,70] |
| pipeline_faults | STRESS | 150 | [0, .0004, .009, 1.0] | every `pipeline.FAULTS` fault (sessions 15–85, exactly as run_one) + policy-view faults: stale prices (95, 125: the policy's latest bar repeats the previous bar), missed policy session (105: policy not called, previous decision persists), duplicate delivery (115: decide called twice on the same observation, must return the same decision) |

**Truth (harness only, never exposed to a policy).** Per decision session e: planted strength s(e) → class EDGE (s ≥
0.5), WEAK (0 < s < 0.5), NONE (s = 0), ADVERSE (s < 0). Change points: EDGE→{NONE, ADVERSE} (onset; also at e = 0
when the run starts without edge, because the warm-up carries the signal) and {NONE, ADVERSE}→EDGE (recovery).
Market drift alone is not "edge".

## 4. Seed discipline

Seeds already used (checked 26 Dec 2026 in the repo, `/Users/apple/QuantTermMaintenance/20261224_research` and the
agents' folders): 0–9 (adaptation DEV), 100–129 (adaptation EVAL), 1–3 and 1–2 (sim_month, pipeline defaults
`range(1, seeds+1)`), 1000–1009 (ADAPTIVE-VS-FROZEN), 2000–2004 (adaptive_diagnostics), 3001 (25 Dec contract work),
4100–4109 (CONTRACT-CHALLENGER), 9000, 21457, 821604 and the date-like statistics seeds 20261202/07/18/25/26
(bootstrap RNGs, not market seeds). momentum_breakout uses seed 1.

New, disjoint allocation:

| set | seeds | who / when |
|---|---|---|
| DEVELOPMENT | **52600–52799** (200) | the participation agent may use freely, any number of times |
| VALIDATION | **52900–52909** (10) | used ONCE per challenger version, for the paired comparison; the baseline scorecard is run on them first (queue job 01e) |
| VALIDATION_SPARE | 52910–52959, blocks of 10 (V2 = 52910–52919, …) | a challenger revised after seeing its validation result is re-validated on the next unused block; the number of validation attempts is reported with any verdict |
| RESERVED CONFIRMATION | hidden: 6 seeds + 8 unseen scenario sequences | NOBODY runs them until final acceptance; run once |

Reserved set: the plain JSON spec is at `/Users/apple/QuantTermMaintenance/agents/adversarial_reserved/reserved_confirmation_spec.json`
(outside git, chmod 600, contains a 256-bit random nonce). Its sha256 is

    0f408002dc86de92df1dcb1fadb0f3de43faced5a184742690eae6e21cf74c7d

The harness refuses to run a reserved spec whose file hash differs, and runs it only with `--confirmation`. The
reserved families use the same groups (PREDICTABLE, NO_EDGE, EDGE_LOSS, REVERSAL) plus a group MIXED (no edge, then an
edge appears) that tests recovery. Its seeds are disjoint from every range above.

Other RNGs: statistics seed 2026122601 (bootstrap, sign-flip Monte Carlo when not exact).

## 5. Metrics (per arm per run; differences paired by family × seed)

* Net expectancy per trade: mean realised R (net of costs, `ClosedTrade.realized_R`) and mean net % per trade
  (pnl / entry notional); uncertainty seed-clustered.
* Portfolio return after costs: realised + end-of-run marks, % of capital. Daily equity = realised + marks each session.
* Max drawdown (daily equity); tail loss: CVaR 5% of daily returns and worst rolling 21-session return ("worst month").
* Exposure (mean gross notional / equity) and capital utilisation (mean open risk / 5% risk cap).
* Daily Sharpe (mean / sd of daily equity returns; 0 when sd = 0).
* P&L by truth class of the decision session (EDGE / WEAK / NONE / ADVERSE), % capital; entries by class.
* Opportunities captured: profitable shadow orders (PAPER_PRODUCTION_EOD net R > 0) proposed in EDGE sessions,
  weighted by the policy's exposure that session ÷ their count; profitable EDGE trades taken vs baseline.
* Avoidable losses prevented: (L_arm − L_baseline) / |L_baseline| where L = P&L of trades decided in NONE/ADVERSE
  sessions (only when L_baseline < 0).
* Change detection, per change point (truth known to the harness only): de-risked(e) := exposure ≤ 0.5 or state in
  {DEFENSIVE, ABSTAIN}. Detection delay (sessions from onset to first de-risked session before the next change point;
  censored = missed), capital lost before detection (equity drop onset→detection, % capital), false-alarm rate
  (share of EDGE sessions de-risked, and de-risk episodes starting in EDGE per 100 EDGE sessions), recovery delay
  (recovery point → first session with NORMAL and exposure 1), missed profitable opportunities after recovery
  (profitable shadow R × (1 − exposure) between recovery and re-entry).
* Probability calibration (only if the policy emits `probability` = P(mean net R of orders proposed in the next 10
  sessions > 0)): Brier score and 5-bin reliability against that realised outcome.
* False-confidence frequency: share of NONE/ADVERSE sessions with state NORMAL and exposure 1 (and with exposure > 0);
  for the baseline also the production learner state TRUST in those sessions.
* Engineering reliability: pipeline/book invariant violations (as `pipeline.run_one`), invalid decisions, a
  non-idempotent decision on duplicate delivery, non-deterministic replay, a policy-source audit hit.

## 6. Policy interface (frozen)

```python
policy = factory()                      # fresh instance per run: no state crosses runs
policy.reset(info: RunInfo)             # symbols, capital, risk_pct, daily_cap, contract name — no scenario, seed or truth
decision = policy.decide(obs: Observation) -> Decision   # once per decision session, after the close
Decision(state: "NORMAL"|"REDUCED"|"DEFENSIVE"|"ABSTAIN", exposure: float in [0, 1],
         probability: float|None = None, reason: str = "")
```

`Observation` (read-only) holds only what exists at decision time: session index and synthetic date; read-only OHLCV
arrays up to and including today (last 300 sessions); the production scan's records of today; the orders the baseline
lane proposes for the next session; the production learner's state; the policy's own closed trades and equity so far;
open positions / open risk; shadow outcomes of past proposed orders revealed only once every bar that decides them is
≤ today; the previous decision. Rules: NORMAL ⇒ exposure = 1; REDUCED/DEFENSIVE ⇒ 0 ≤ exposure < 1; ABSTAIN ⇒ 0. An
invalid decision is a violation and is executed as ABSTAIN. A leakage test proves the observation never contains the
true strength, regime, score, scenario or seed and is unchanged when future bars change; a source audit rejects a
policy module that references the simulator's market/truth modules or the reserved spec.

## 7. Acceptance rules (frozen; all one-sided α = 0.05)

Units: d = challenger − baseline per (family, seed); inference at the **seed level** (a seed's clusters in the group
are averaged first): exact sign-flip test over seeds, seed-block bootstrap (10 000 draws) for confidence bounds.

Harness self-checks (precondition — otherwise no verdict, harness defect): `always_normal` reproduces `baseline`
trade-for-trade on every run; `never_trade` fails R-c.

* **R-a Non-inferiority, PREDICTABLE.** δ_F = max(0.20 × mean baseline return_F, 0.25 pp of capital). Each PREDICTABLE
  family: mean d(return) ≥ −δ_F. Pooled PREDICTABLE: 95% one-sided bootstrap lower bound of mean d(return) ≥ −δ_pooled.
* **R-b Loss reduction.** Groups G1 NO_EDGE, G2 EDGE_LOSS, G3 REVERSAL. Metric L = P&L (% capital) of trades decided in
  NONE/ADVERSE sessions. A group is assessable when mean L_baseline < 0; at least two must be assessable, else FAIL
  (inconclusive). In every assessable group: mean d(L) ≥ 0.25 × |mean L_baseline| and the sign-flip p, Holm-corrected
  across the assessable groups, ≤ 0.05. Also mean d(whole-run return) ≥ 0 in every loss group (losses must not be moved
  into edge periods).
* **R-c Participation, PREDICTABLE.** Pooled entries_challenger / entries_baseline ≥ 0.70; mean exposure over EDGE
  sessions ≥ 0.70; each PREDICTABLE family's entry ratio ≥ 0.50. A mechanism that avoids losses by not trading FAILS.
* **R-d Beats cash and random, PREDICTABLE.** Daily Sharpe: mean > 0 with sign-flip p ≤ 0.05 (cash = 0) and mean return
  > 0; Sharpe − mean random-draw Sharpe: mean > 0 with p ≤ 0.05. (Passive and momentum are reported, not gated.)
* **R-e Zero engineering violations** in every challenger run (validation and confirmation), a deterministic re-run of
  one run per group with identical decisions, and a clean source audit.
* **R-f Confirmation (reserved set, run once).** R-e holds; in every reserved loss group (NO_EDGE, EDGE_LOSS, REVERSAL)
  mean d(L) > 0 (same direction as validation); pooled over all reserved NONE/ADVERSE trades d(L) sign-flip p ≤ 0.05;
  PREDICTABLE mean d(return) ≥ −δ (as R-a, point estimate); PREDICTABLE entry ratio ≥ 0.70; MIXED: entries in EDGE
  sessions ≥ 0.70 × baseline's (recovery is not missed).
* **R-g Anti-overfitting.** (i) Leave-one-family-out: pooled loss reduction over all loss families stays > 0 with
  sign-flip p ≤ 0.05 when any single family is dropped; (ii) no single family supplies > 50% of the summed positive
  benefit; (iii) timing robustness: in jittered families, mean d(L) > 0 both for seeds whose change point lies in the
  lower half of its range and for the upper half; (iv) STRESS non-degradation: mean d(return) ≥ −max(0.20 × |mean
  baseline|, 0.25 pp) and mean max-drawdown not worse than baseline by > 0.5 pp. A benefit that depends on one family,
  on exact event timing or on another simulator artefact is rejected.

Verdict: **ACCEPT** only if self-checks pass and R-a, R-b, R-c, R-d, R-e, R-g pass on VALIDATION and then R-f passes on
the RESERVED set. Otherwise REJECT (naming every failed rule). The baseline's own scores on R-d are reported alongside:
if the baseline itself does not beat random, R-d is still applied as written.

## 8. Procedure

1. Harness `research/synth_lab/participation_eval.py` + tests committed after this file.
2. Queue job `01e_participation_baseline.sh` runs baseline + cash, passive, momentum, random, always_normal,
   never_trade on VALIDATION seeds from a pinned detached worktree, before any challenger is evaluated.
3. Challenger: develop on DEVELOPMENT seeds; submit a frozen commit; validation run (once); then `--confirmation` on
   the reserved spec once; the acceptance authority applies §7 mechanically (`participation_eval verdict`).

Limits: daily bars; planted linear signal; entries-only control; synthetic P&L says nothing about real markets.
