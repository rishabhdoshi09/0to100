# Pre-registration PR-2026-12-26-CONTRACT-CHALLENGER

Registered 26 Dec 2026, before any seed listed here was run. SYNTHETIC LABORATORY: nothing here is market evidence,
and no result of this experiment can by itself unlock, size or deploy anything. Live trading stays locked.

## Question

The adaptive learner (`product/adaptive/service.py`) labels every exploration candidate with
`RULEBOOK_COUNTERFACTUAL_10D` (`product/trade_contract.py`): a buy-stop resting ten sessions, held to the tenth
session after the SIGNAL. The paper book executes under `PAPER_PRODUCTION_EOD`: the order lives for the next session
only, fills only within 0.1% above the entry, the fill session is not marked, and the hold is ten marked sessions
counted from the FILL (11 sessions after the signal in the worst case). A learner taught on the first answers a
question the paper book never asks.

**Hypothesis H1.** A learner taught on `PAPER_PRODUCTION_EOD` labels (the challenger) produces a higher net
executable result for the exploration lane, measured under `PAPER_PRODUCTION_EOD`, than the unchanged learner taught on
`RULEBOOK_COUNTERFACTUAL_10D` labels (the incumbent). H0: no difference.

## Arms

Both arms are the same production code (`product.adaptive.service.Service`: features, ranker, learners, graded
rollback, strategy monitor, lane construction). They differ in exactly one thing: the trade contract that labels
settled cohorts.

| Arm | Labels | Settlement window | State root |
|---|---|---|---|
| incumbent | `RULEBOOK_COUNTERFACTUAL_10D` (current `settle_plan`, unchanged) | 10 sessions after the signal | own temp root |
| challenger | `PAPER_PRODUCTION_EOD` (`product.trade_contract.settle`) | `required_sessions` = 11 sessions after the signal | own temp root |

* Population separation: each arm's state, cohort files, settle log and forward rows carry their `contract_id`; a
  service refuses any row of another contract (tested in `tests/test_contract_challenger.py`).
* Warm start: **both arms cold-start** (no `seed_state.json`). The seed was learned on rulebook labels, so the
  challenger may not use it (population separation), and it is a gitignored file absent from a pinned git tree.
  Cold-starting both arms keeps the label contract the only difference. Consequence: the incumbent here is the
  production learner without its historical warm start (stated as a limitation).
* No probability model: `fill_model.json` is absent from a pinned git tree, and its target (fill within ten resting
  sessions) is the counterfactual contract; the challenger never emits it.

## Design

* Scenarios: every scenario in `research.synth_lab.market.SCENARIOS` (17, as in `adaptive_vs_frozen.py`), no
  injected faults, 60 names.
* Seeds: **4100–4109** (10 seeds). Checked 26 Dec 2026: 1000–1009 is PR-2026-12-25-ADAPTIVE-VS-FROZEN, 2000–2004 is
  `adaptive_diagnostics.py`, 0–129 is the pipeline/adaptation lab, 3001 was used by the 25 Dec contract work; no file
  in the repo, in `/Users/apple/QuantTermMaintenance/20261224_research` or in the agents' result folders uses
  4100–4109. (The task brief suggested 2000–2009; that range overlaps 2000–2004, so it was not used.)
* Sessions: 100 decision sessions per run; the market is generated with 11 extra sessions so every decision's
  paper-contract result is final. Decisions, learning and settlement only ever see bars up to the current session.
* Pairing: for each scenario x seed, one market, one production scan per session (`research.synth_lab.pipeline._scan`),
  one candidate cohort; the same scan is frozen into both arms. The fixed-benchmark picks are therefore identical in
  both arms (asserted per run).
* Evaluation contract (both arms): every lane pick of every decision session is settled under
  `PAPER_PRODUCTION_EOD` on the 11 sessions after the decision (exactly as the paper book would take it: next-session
  validity, 0.1% band, unmarked entry session, 10-session hold from the fill, stop before target, breakeven trail at
  +2%, CNC round-trip costs + 0.10% slippage, 0.5% risk / 10% name cap). Unit: net result per 0.5% risk budget ("R
  per budget"); one budget = 0.5% of capital.
* Determinism: fixed seeds; each run writes one JSON (`runs/<scenario>_<seed>.json`), resumable; egress guard on; no
  network; temp runtime root.

## Primary metric and decision rule

Per run: **lane R per slot** = mean over the 100 decision sessions of (sum of the lane picks' paper-contract results
/ 5 slots); empty slots and no-fills are real zeros, unknown outcomes leave the slot out (never zero). This is the
lane's realised paper P&L: 0.5% x 5 x lane R per slot x sessions = % of capital over the run.

Paired difference per run: `d = challenger - incumbent`.

Inference: seed-clustered bootstrap of the mean of d over all 170 runs (resample the 10 seeds with replacement,
10,000 draws, RNG seed 20261226). One-sided 95% bounds = 5th and 95th percentiles.

* **CHALLENGER_IMPROVES** if the lower bound > 0;
* **CHALLENGER_HARMS** if the upper bound < 0;
* **NO_DETECTABLE_DIFFERENCE** otherwise.

Robustness (reported, not a second gate): exact one-sided sign test on the 10 seed means of d. If it disagrees with
the bootstrap verdict, the verdict is reported as FRAGILE.

Recommendation rule: the challenger is recommended for a FORWARD SHADOW lane (still no capital) only if the verdict
is CHALLENGER_IMPROVES **and** no secondary metric shows a Holm-significant harm in max drawdown or false confidence.
Per-scenario primary differences are descriptive (Holm-adjusted two-sided t-test p across the 17 scenarios).

## Secondary metrics (one Holm family, alpha 0.05, two-sided)

Each is a paired per-run difference (challenger - incumbent), aggregated to seed means, tested with an exact two-sided
sign-flip permutation test over the 10 seed means (1,024 flips).

1. **Selection IC vs truth**: per session, Spearman correlation between the arm's final ranking score and the planted
   drift (`strength x latent score`) over the cohort; sessions with strength 0 skipped; mean per run. Higher = better.
2. **Fill rate**: share of lane orders filled under the paper contract. Descriptive direction (no "better").
3. **Mean net R per fill** (R on the risk taken, `Outcome.r`) over the lane's filled orders. Higher = better.
4. **Max drawdown** (% of capital) of the lane's cumulative paper result, each trade booked on its exit session.
   Lower = better.
5. **Adaptation speed after `sudden_reversal`** (signal flips sign at decision session 50): lane R per slot over
   decision sessions 50-79, `sudden_reversal` runs only (10 pairs). Higher = better.
6. **False confidence in `random_walk`** (no planted signal): mean adaptive influence used for the lane over all
   decision sessions, `random_walk` runs only (10 pairs). Lower = better.
7. **Calibration** of any probability an arm emits (Brier vs the paper-contract fill): NOT_APPLICABLE in this design
   (neither arm emits one; see Arms). Reported as such and excluded from the Holm family.

Also reported, descriptive only: the fixed-benchmark lane under the paper contract (identical in both arms), the
incumbent's and challenger's own-label forward arms, learner states, and per-scenario tables.

## What would change the plan

Nothing after the first seed runs. A defect found later is reported, fixed in a new commit, and the whole experiment
is re-run under a new registration id with new seeds; results of the defective run are kept and labelled.

## Execution

Code: `research/synth_lab/contract_challenger.py`, run from a pinned detached worktree of the final commit by
`/Users/apple/QuantTermMaintenance/20261224_research/queue/10_contract_challenger.sh` (heavy lock, AC power), output
`/Users/apple/QuantTermMaintenance/20261224_research/contract_challenger/`. Before registration only a smoke run with a
seed outside this set (1 scenario, short) was allowed.
