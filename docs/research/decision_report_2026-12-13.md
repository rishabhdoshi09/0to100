# Research decision report: the five jobs of 12–13 December 2026

**Scope:**
- the pre-registered learning ON vs OFF test;
- autopsy v2 (post-breakout continuation);
- XS8 stage A;
- the read-only store-repair stage-2 plan;
- the speed benchmark of the 8 Dec optimisations.

Every job ran its frozen command; no threshold, period or rule was changed. Live trading stayed locked. The store
repair was planned, not applied. No new experiment was started.

> **Errata, 14 Dec 2026 (owner):** momentum is promising, not a confirmed profitable edge (C1). The 2010–2013 panel is neither admissible nor unseen for momentum (C2), so §10's sample and §12 P4's first confirmatory use are withdrawn; momentum's fresh sample is forward-only, after its own freeze. D2 permits held-archive research only (C3). See `corrections_2026-12-14.md`. The text below is unchanged.

**Verdict: we are closer in knowledge, not in profitability.** The setups, the learner and the eight
cross-sectional formulas all failed their pre-registered tests. The only demonstrated return source is still
market exposure. One family, momentum, keeps showing a weak positive sign that no single test has confirmed.

## 1. Predicted versus actual

| Job | Predicted (12 Dec) | Actual | Agreement |
| --- | --- | --- | --- |
| Learning ON vs OFF | FAIL; the inputs carry no information | **FAIL.** ON − OFF = +0.011R per trade, 95% CI [−0.007, +0.029]. The protocol's diagnostic says "information exists → learning mechanism"; the follow-up check (§4) shows that information is almost entirely cost arithmetic | Verdict yes; diagnosis refined |
| Autopsy v2 | No continuation after breakouts; flat or negative from the fill | From the fill: −0.47% (1 session), −0.69% (5), −0.73% (10) against the market, all significant. From the fill-day close: about 0 | Yes |
| XS8 stage A | Most likely nothing nominated; a momentum variant the most plausible survivor | **Nothing nominated.** Best: trend persistence (F5), p 0.020 against a Holm hurdle of 0.00625. Momentum variants IC ≈ 0.024. Amihud and turnover trend nothing | Yes |
| Store-repair stage 2 | A repair plan for the out-of-order frames | **READY**, 11/11 gates. Removes 22 contaminated rows, adds 665 missing official rows, changes 0 values. The production pickle is byte-identical before and after | Yes (details differ) |
| Speed benchmark | Paper cycle 519 s → under ~60 s; scan only ~5% faster | Scan **93 s** (was 695 s). Paper cycle: see §7 | Scan far better than predicted |

## 2. Reconciling the expectancy figures

Three figures circulate: −0.064R (autopsy), −0.111R (7 Dec walk-forward) and −0.114R (learning A0). They measure
the same rulebook (`sim:h10:be2:gap`, buy-stop fill, 10 sessions, CNC costs) on different samples and weightings.

| Source | Sample | Weighting | Net R per trade |
| --- | --- | --- | --- |
| Autopsy (8 Dec; v2 identical) | 12,038 filled trades, 699 symbols, windows ending before 1 Nov 2025 | per trade | −0.064 [−0.112, −0.016] |
| Learning ledger, same period (entries before 1 Nov 2025) | 15,875 trades, 419 symbols, every 5th session, 2020-01 to 2025-10 | per trade | **−0.063** (gross −0.016, costs 0.047) |
| Same ledger | same | per date | −0.085 |
| Learning A0, all test dates | 1,258 dates, 2021-07 to 2026-11 (includes the holdout window) | per date | −0.114 [−0.147, −0.083] |
| 7 Dec walk-forward V0 | 629 symbols, family-wise portfolio | portfolio | −0.111 [−0.170, −0.051] |

- **Like for like** (per trade, pre-holdout), two independent pipelines agree: about −0.063R.
- The more negative figures come from date-weighting (thin days count as much as busy ones) and from the 2025–26
  period.
- **The decomposition** (autopsy, per trade):
  - market +0.206R;
  - selection +0.234R, but conditioned on the fill;
  - buy-stop entry −0.390R;
  - exits −0.067R (not significant);
  - costs −0.048R.

## 3. Stock-selection alpha versus market exposure

- **Selection is nil.** Every detection entered at the decision close has an excess return within ±0.1% of zero at
  1, 5, 10, 20 and 60 sessions, against equal-weight, sector, liquidity-matched and beta-adjusted benchmarks. It
  trails plain 12-1 momentum.
- **The +0.234R "selection" of filled trades is the buy-stop's own conditioning:** only stocks that already rose
  get filled.
- **Market exposure is the only positive component:** +0.206R in a mostly rising 2019–2025 market. A passive
  holding earns it without the entry, exit and cost drags.

## 4. Would a different entry create positive expectancy?

- **Only by keeping market beta, not by adding alpha.**
  - Entering at the decision close removes the −0.39R entry cost.
  - What remains is roughly market + zero selection − costs − exits, which is positive only while the market rises.
- **Autopsy v2 confirms there is nothing extra to capture.**
  - From the fill-day close, excess is about 0 at every horizon.
  - The buy-stop simply pays the day's high and gives back about 0.5% by the close.
- **Changing the entry reduces losses. It does not create an edge.**

## 5. Learning ON versus OFF

| Measure | Value |
| --- | --- |
| Test dates / trades | 1,258 / 18,522 (11 half-year blocks, expanding training) |
| ON − OFF per trade (primary) | **+0.011R**, 95% [−0.007, +0.029] (block bootstrap) → **FAIL** |
| Minimum detectable effect | 0.026R |
| OFF / ON / all trades | −0.123R / −0.111R / −0.114R |
| Out-of-sample AUC for R > 0 | 0.559 [0.545, 0.574] |
| Learner's own per-date IC | **−0.086** [−0.115, −0.060]: the learner ranks backwards |

**What the "information" really is** (follow-up, entries before 1 Nov 2025 only):

| Feature | IC with net R | IC with gross R | IC with cost (in R) |
| --- | --- | --- | --- |
| ATR % | +0.197 | +0.023 | −0.952 |
| ADR % | +0.179 | +0.013 | −0.913 |
| RS percentile | +0.122 | **+0.054** (se 0.011) | −0.400 |
| 50-DMA distance | +0.077 | +0.015 | −0.368 |

- Stop distance tracks ATR (ρ 0.97), and cost in R is exactly its inverse (ρ −1.0). So the volatility features
  "predict" only that wide-stop trades pay less cost per unit of risk.
- **The one genuine signal in the scanner's pool is relative strength,** IC +0.054 on gross returns.
- **Economically, the learner is irrelevant:** 0.011R on a −0.11R base.
- **Limit:** the inputs, not the mechanism. More ML on these features is not justified.

**Holdout disclosure.** The learning test was registered on 3 Dec, before XS8 reserved Nov 2025 – Nov 2026. Its
last three blocks run through 26 Nov 2026 and therefore overlap that year.
- XS8's frozen rules are unaffected.
- The follow-up analysis above uses pre-November-2025 data only.
- No diagnostic from the overlap is used to propose hypotheses.

## 6. XS8 stage A (frozen protocol; outcomes 2015-01 to 2017-11; 1,165 decision dates; 34 independent months)

| Score | Rank IC | t | Registered p | Net top-minus-basket / yr | Cost / yr |
| --- | --- | --- | --- | --- | --- |
| F5 trend persistence | 0.041 | 2.15 | 0.020 | 3.9% | 2.3% |
| F4 vol-adjusted momentum | 0.026 | 1.40 | 0.086 | 6.6% | 1.4% |
| F2 sector-relative momentum | 0.024 | 1.38 | 0.089 | 7.1% | 1.4% |
| F1 6-1 momentum | 0.024 | 1.26 | 0.108 | 7.5% | 1.3% |
| F8 regime-conditioned momentum | 0.022 | 0.86 | 0.201 | 8.3% | 1.4% |
| F3 sector momentum | 0.008 | 0.75 | 0.230 | 5.9% | 0.8% |
| F7 turnover trend | 0.010 | 0.60 | 0.552 | 1.1% | 2.6% |
| F6 Amihud | −0.008 | −0.35 | 0.635 | 2.0% | 1.4% |
| (benchmark, not in the family) 12-1 momentum | 0.040 | 2.10 | 0.022 | 7.6% | 1.0% |

- **The Holm hurdle at family α 5% fails for all eight,** so nothing is nominated.
- **By the registered rule,** stage B does not run, stage C does not run, and **the holdout stays untouched.**
- **The momentum family is consistently positive but individually unproven:**
  - all momentum variants have positive net top-minus-basket returns, surviving the −50% delisting stress;
  - the 2015–2017 sample has only 34 independent months, so power is low.

## 7. Engineering verification (separate from profitability)

| Item | Before | After | Status |
| --- | --- | --- | --- |
| Market scan (offline profile, SSD copy) | 695 s (7 Dec code, 7 Dec data) | **93 s** (8 Dec code, 13 Dec data, 2,432 symbols scanned) | Verified, about 7.5× faster; data dates differ |
| Paper cycle | 519 s | **PENDING** | Queued under the existing guards (waiting for free swap ≥ 700 MB); the first run was stopped by the 500 MB memory guard. Results will be appended here |
| Price-store repair | contaminated rows, missing official rows | Plan READY, production untouched | Applying it needs the owner's word |
| Night-job runner | timed window; launchd lacks macOS permission for the external drive | back-to-back chaining; XS8 runs from the session; low-swap start rule (owner-approved) | Working |

## 8. Root causes, ranked by evidence

1. **No selection information.** The setups pick stocks no better than chance at any horizon (autopsy).
2. **The entry pays for confirmation** (−0.39R), more than the confirmation is worth (+0.23R).
3. **Costs:** 0.047–0.048R per trade, about three times the gross loss.
4. **Exits:** −0.07R, not significant. Tuning them cannot fix (1).
5. **Learning:** the inputs carry almost no gross-return information. The apparent information is cost arithmetic.
6. **Portfolio construction:** the approved structure trails a passive proxy by 4–9 pp a year, largely from idle
   cash (D9).

## 9. Hypotheses

**Rejected.** Each is scoped to the definitions and data tested; this is not a claim about every variant.

- the 17 chart setups as stock selection, with buy-stop or decision-close entries;
- exit-rule tuning of those setups;
- the challenger learner on scanner features;
- XS8's eight formulas on 2015–2017;
- dividend-announcement drift (E2-D);
- the weekly index trend filter (H-TS-01);
- top-3 sector rotation (H-SR-01);
- the preregistered low-volatility portfolio.

**Inconclusive, not reusable on the same data:** H-EAR-01, H-INS-01/02.

**Worth pursuing:**
- **Momentum, long-only, cost-aware.** Positive in every independent sample seen:
  - IIMA 1994–2014;
  - XS8 2015–2017 (IC 0.02–0.04);
  - E3 2018–2021 and 2022–2025 (+7.6%/yr, p 0.155);
  - relative strength inside the setup pool (gross IC +0.054).

  None is individually conclusive.
- **New-information hypotheses from the knowledge catalogue:** overnight versus intraday returns, announcement
  timing, circuit-hit continuation (DalalOS events from Nov 2023).
- **Quality,** which needs point-in-time fundamentals.

## 10. The single highest-value next experiment

**One pre-registered, confirmatory test of a frozen long-only momentum rule on a sample nobody has looked at.**
- **Rule:** 12-1 momentum, top 30 of a liquid universe, rank buffer, monthly, after costs.
- **Comparison:** against the Nifty 500 proxy and equal weight.
- **Sample:** the 2010–2013 panel, once P1's integrity validator admits it, with forward shadow tracking from
  December 2026 as the second confirmation.
- **Why:** momentum is the only family with a consistent sign across independent samples, and the rule exists in
  the code already. A single fresh look either confirms a usable overlay or closes the family.
- **The holdout year is not proposed for it,** because the learning test's diagnostics partly informed
  momentum-like features over that year.

**Separately, the largest proven economic lever is structural, not alpha:** a passive core instead of idle cash
(D9, 4–9 pp a year). That is the owner's allocation decision.

## 11. Classification of the evidence

| Class | Finding | Evidence |
| --- | --- | --- |
| **FAILED** | Chart-setup stock selection (17 setups) | Selection excess ≈ 0 at 1–60 sessions (autopsy); 0 Holm survivors (walk-forward) |
| **FAILED** | Buy-stop "confirmation" entry | −0.39R entry cost; no continuation after the fill (autopsy v2) |
| **FAILED** | Challenger learner on scanner features | ON − OFF +0.011R [−0.007, +0.029]; the learner's IC is −0.086 |
| **FAILED** | XS8 family (8 formulas), stage A | Holm fails for all; nothing nominated |
| **FAILED** | E2-D, H-TS-01, H-SR-01, preregistered LOWVOL | earlier registered verdicts |
| **INCONCLUSIVE** | Momentum family, long-only | Positive in every independent sample (IIMA; XS8 IC 0.02–0.04; E3 +7.6%/yr p 0.155); never individually significant at the required level |
| **INCONCLUSIVE** | Insider purchases (H-INS-01/02); results-response drift (H-EAR-01) | looks spent; not reusable on the same data |
| **INCONCLUSIVE, decayed** | Turn of the month (H-TOM-01) | PASS in development; holdout +0.34%/window, 2024–25 negative; forward shadow only |
| **GENUINE predictive information (small)** | Relative strength inside the setup pool | gross-return IC +0.054 (se 0.011), pre-holdout data |
| **GENUINE predictive information (small)** | Trend persistence / 12-1 momentum, 2015–2017 | IC 0.041 (t 2.15) and 0.040 (t 2.10); not significant after the family correction |
| **NOT information (artifact)** | ATR/ADR "predictiveness" in the learner | explained by cost in R (ρ −0.95); gross IC ≈ 0.02 |
| **Return source, not alpha** | Market exposure | +0.206R per trade (autopsy) |

## 12. What this implies for the approved P0–P6 implementation

- **P0 (correctness) is confirmed as first.**
  - Research, verification and paper trading must run one canonical strategy definition.
  - Paper evidence so far measures only the scanner ensemble (`QT_RECO_ENSEMBLE`).
  - The family-collapsed runtime adapters and the scorer that ignores its candidate must fail closed before any
    new strategy reaches paper.
- **P1 (memory and data truth):** ingest today's verdicts with their scope.
  - Record the learner's "information" as a cost artifact, so QuantTerm never rediscovers it.
  - Record the XS8 family closure.
  - Admit the 2010–2013 panel, the precondition for §10.
  - Execute the DalalOS plan with amendment A1.
  - The store repair is ready but needs the owner's word.
- **P2 (knowledge universe):** move chart setups to context only. Keep momentum and new-information mechanisms as
  the priority families.
- **P3 (native discovery):** evaluate gross and net returns separately, and never score on net R per unit of risk
  alone. Today's artifact shows that cost-in-R mechanics can masquerade as information.
  - Every candidate must beat the 12-1 momentum and market-exposure baselines.
  - The global trial ledger starts with today's counted trials.
- **P4 (verification and decisions):** the first confirmatory use is the §10 momentum test on 2010–2013. The XS8
  holdout stays untouched and is not re-assigned.
- **P5 (portfolio):** D9's structural drag is the largest measured economic loss. The decision layer must compare
  every active sleeve against a passive core, including cash drag.
- **P6 (operations):**
  - Research jobs need macOS removable-volume permission, or must run from a permitted context.
  - Research jobs must never use background QoS.
  - Research jobs must save resumable checkpoints.
  - Memory guards must use the approved low-swap rule.

## 13. Data provider note

DalalOS Pro (V3) is not a historical fundamentals source (accuracy 88.9%, timestamps 78.6%, 0/40 delisted). It is
being integrated as a verified, complementary source of current filings and corporate events under P1
(`dalalos_integration_plan_2026-12-13.md`, amendment A1).
