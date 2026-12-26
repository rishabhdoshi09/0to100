# PR-2026-12-26-PARTICIPATION-GOVERNOR — a decision-time participation governor

Registered 26 Dec 2026 by the participation agent (branch `claude/agent-participation-20261226`, from dev
`dd9aeeb1`), **before any VALIDATION or RESERVED run of the mechanism**. The acceptance rules are NOT defined here:
they are frozen in PR-2026-12-26-PARTICIPATION-ACCEPTANCE (acceptance authority, commit `7f03ba17`, cherry-picked here
as `5da32b57`). Nothing below may change after a validation result is seen; a change is a new registration id and a
new validation block (VALIDATION_SPARE, attempts reported).

SYNTHETIC LABORATORY · NOT MARKET EVIDENCE. Passing would authorise a *paper* amendment only (opt-in flag
`QT_PARTICIPATION_GOVERNOR=1`). Live trading stays locked. No external LLM anywhere in the mechanism.

## 1. Problem

Registered simulated month (`sim_month_13e96838.json`): +0.39R/trade with an exploitable signal; −0.23R sideways,
−0.20R random, −0.29R adverse, −0.47R reversal (0% wins); the adaptive learner can sit in TRUST (relative to its own
benchmark) while losing absolutely; adaptive-vs-frozen NO_DETECTABLE_DIFFERENCE. The loss-attribution study
(PR-2026-12-26-SIM-LOSS-ATTRIBUTION, descriptive, seeds 1–3) attributes most per-trade R to market beta, not
selection, the reversal loss mostly to trades held through a 6% crash, and the random/sideways loss to rule drag
(costs, scratches, noise stops). Design context only; no parameter below was fitted to that study.

## 2. Mechanism under test (fixed)

`product/participation.py` at the commit that adds this file, `GovernorConfig()` defaults,
**config_hash `d958ddf6dba5`**, driven through the frozen harness interface by
`research/synth_lab/participation_governor_policy.py:GovernorPolicy` (shadow evidence = the baseline lane's proposed
orders). Decision-time inputs only: session date, OHLCV bars of the universe (today last), the baseline's proposed
orders. No simulator truth, no scenario, seed, run length, regime label, planted strength or latent score; no I/O in
`decide`; `probability` never given.

| element | definition (parameter values) |
|---|---|
| shadow stream | every proposed order is settled by the governor itself under `PAPER_PRODUCTION_EOD` from realised bars: MATURED (full contract), DETERMINED early (no-fill, stop or target already executed — result cannot change), or OPEN (marked to market net of the round-trip cost) |
| absolute gate | MATURED filled shadow trades of the last 60 prediction sessions; session clusters; decay 0.5^(age/20); mean, n_eff = (Σw)²/Σw², weighted sd, LCB/UCB = mean ∓ 1.645·sd/√n_eff; ES = mean of worst 20% trades; weighted trend t of cluster means. INSUFFICIENT if < 12 trades or n_eff < 5; FAIL if UCB < 0 or ES < −1.25R; WEAK if mean ≤ 0; PASS if LCB > 0 and trend t ≥ −2; else INCONCLUSIVE |
| gate cap | PASS→NORMAL, WEAK→DEFENSIVE, FAIL→ABSTAIN; INSUFFICIENT/INCONCLUSIVE→REDUCED, or NORMAL only when the observed market score ≥ 2 (the permission then rests on market evidence, never on the unknown gate) |
| market votes | breadth: share above 50-day mean ≥0.55 → +1, ≤0.40 → −1. trend: 20-day EW-index return/(ref vol·√20) ≥1 → +1, ≤−1 → −1. volatility: 10-day index vol / ref vol ≥1.6 → −1, ≥2.5 → −2. correlation: common-factor variance share (20 d) ≥0.45 and ≥1.5× its reference → −1. dispersion: 20-day cross-sectional spread / reference ≤0.7 → −1. follow_through: price breakouts (close > prior 20-day high on volume >1.5× average) in the last 25 sessions, ≥8 events, mean 5-session follow-through ≥+0.15 ATR → +1, ≤−0.15 → −1; plus open shadow MTM (≥5 positions) ≥+0.3R → +1, ≤−0.3R → −1; family clipped to [−2, +1]. ref vol = median 60-day rolling sd of the index excluding the last 20 sessions |
| market cap | score ≥1 NORMAL; ≥−1 REDUCED; ≥−3 DEFENSIVE; else ABSTAIN |
| change detectors | outcome CUSUM (per-session mean of newly matured filled shadow R; μ0 0, sd fixed 1R, k 0.25, h 5.0; ARL0 147 clusters) → DEFENSIVE; index mean-down CUSUM (standardised daily EW return, k 0.25, h 6.1; ARL0 265 sessions) → REDUCED; index variance-up LLR CUSUM (sd×2 alternative, h 3.0; ARL0 258 sessions) → DEFENSIVE. Calibration reproduced by `participation.calibrate` (seed 20261226) |
| states | NORMAL 1.0, REDUCED 0.5, DEFENSIVE 0.25, ABSTAIN 0 (exposure scales new-entry risk only) |
| transitions | R0 first observation = target. R1 any lower target → move at once. R2 upgrade one step, dwell ≥3 sessions, 2 consecutive sessions with a higher hysteresis target (market score − 1), gate not FAIL. R3 leaving DEFENSIVE/ABSTAIN also needs shadow evidence since the low state began: ≥5 filled shadow plans over ≥3 sessions with mean current net R > 0. R4 hold |
| hard rule | `authorise(decision, relative_verdict)` ignores the relative verdict (TRUST etc.); a trade needs exposure > 0 and gate ≠ FAIL. Tested invariant |

## 3. Hypotheses (each evaluated by the acceptance authority's rules; the governor's own claim is H-ALL)

* **H-ALL (the claim):** `GovernorPolicy` ACCEPTs under PR-2026-12-26-PARTICIPATION-ACCEPTANCE on VALIDATION
  (self-checks, R-a, R-b, R-c, R-d, R-e, R-g) and then R-f on the reserved set.
* Mechanism hypotheses (secondary, reported, not a basis for acceptance; one-sided seed-level sign-flip tests of the
  full governor minus each ablation, Holm over the 8 families):
  * H-breadth / H-trend: removing the family lowers whole-run return in REVERSAL and EDGE_LOSS groups (exposure is
    not cut when the tape turns).
  * H-volatility / H-correlation: removing the family worsens drawdown in `crash` and REVERSAL families.
  * H-dispersion: removing it changes nothing detectable (expected null; included to measure, not to win).
  * H-follow_through: removing it lowers return in NO_EDGE families (failed breakouts are the evidence there).
  * H-outcomes (absolute gate): removing it lowers return in NO_EDGE and EDGE_LOSS groups (standing aside where the
    system's own executable expectancy is not credibly positive).
  * H-change_detection: removing it worsens drawdown in `crash` and `sudden_reversal`.
  * H-P4 (selection-neutral timing, owner directive P4): `GovernorEligible`'s exposure applied to the equal-weight
    eligible basket (`participation_timing_basket.py`) beats the same basket at full exposure in REVERSAL and
    EDGE_LOSS groups and loses no more than the R-a margin in PREDICTABLE. Reported separately so loss reduction
    cannot conceal weak selection.

## 4. Planned ablations

Each feature family removed one at a time (`Without_<family>` classes in the adapter, `GovernorConfig.disabled`):
breadth, dispersion, trend, volatility, correlation, follow_through, outcomes, change_detection. Plus the evidence
variant `GovernorEligible`. Ablations run on DEVELOPMENT seeds (queue job `01g_participation_dev.sh`) and, if the
acceptance authority chooses, alongside the challenger on VALIDATION; their results never change the parameters above.

## 5. Parameter provenance

All values in §2 were chosen a priori (first principles: 1-per-year false-alarm calibration for market detectors;
breakeven as the outcome in-control mean; 95% one-sided bounds; ≥12 trades/≥5 effective sessions as the minimum the
gate reads; exposure ladder halving per step) and checked on DEVELOPMENT seeds 52600–52799 only (engineering smoke
and a small development run, reported in `agents/participation_governor_report.md` as DEVELOPMENT, not evidence).
One structural change was made during development before this registration: an unknown gate may permit NORMAL only on
market score ≥ 2 (otherwise a fresh governor caps at REDUCED for the whole first ~20 sessions, which conflicts with
the frozen participation rule R-c; the gate itself still never reads unknown as positive). The detectors' outcome
stream was changed from early-determined to matured, session-clustered results after a synthetic unit test showed
the early stream is biased toward stops. No parameter was tuned to a development P&L figure.

## 6. What the acceptance authority should run (not run by this agent)

Harness commit `13e19d3c` (`research/synth_lab/participation_eval.py`), challenger
`governor=research.synth_lab.participation_governor_policy:GovernorPolicy` at this branch's commit; VALIDATION seeds
52900–52909, all 13 families, then `verdict --challenger governor`; then, only on ACCEPT, the reserved confirmation.
