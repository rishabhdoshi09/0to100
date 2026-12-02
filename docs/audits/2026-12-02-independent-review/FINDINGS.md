# Independent review: dev-alpha-research @ 0af23633 (branch claude/alpha-research-20261201)

Reviewer: independent; read-only on the repo. All data synthetic. Scripts are in
`/private/tmp/claude-501/indep-review/` and were run with
`QT_RUNTIME_ROOT=/private/tmp/claude-501/indep-review/rt PYTHONPATH=/Users/apple/QuantTermResearch/dev-alpha-research /Users/apple/0to100/.venv/bin/python <script>`.

Baseline: the six named test files pass (31 passed).

Severity: HIGH = a stated statistical or accounting guarantee is false, or a production decision path is
systematically wrong; MEDIUM = materially wrong numbers or error rates in a research output; LOW = edge
cases, spec deviations, small biases.

---

## HIGH

### H1. `diagnostics.sequential_bound` is not always-valid: 10–15% false crossings under monthly looks (CONFIRMED)
`research/prospective/diagnostics.py:109-121`

The docstring says the error "stays below alpha however often it is looked at". It does not, because
`sigma = bm.std(ddof=1)` is estimated from the same block means, re-estimated at every look, from as few as
2 blocks (`nb < 2` is the only guard). The Robbins mixture guarantee needs a known (or predictable) variance
scale. Adjacent blocks also share overlapping outcome windows: measured lag-1 correlation of adjacent block
means is 0.244 (h = 20), so V = n·sigma² understates Var(S_n) by about 1.5×.

Reproductions:
- `sim_seq4.py`: overlapping daily IC series with a realistic per-formation sd of about 0.10 (the power
  study's figure), null mean, `sequential_bound` evaluated at each of 24 monthly looks:
  h=5 **10.5%**, h=20 **14.0%**, h=60 **13.0%** cross at some look. Only one look (the final one) gives
  2–4%.
- `sim_seq5.py` (h=20) splits the cause: plug-in sigma with adjacent blocks gives **15.5%**. Known sigma
  with adjacent blocks gives 2.25%. Known sigma with alternate blocks gives 1.0%. Plug-in sigma with
  alternate blocks gives 9.25%. **The plug-in sigma is the main defect.**
- `sim_seq3.py`: independent N(0,1) block means, looked at after every block. Plug-in sigma gives
  **11.75%**, known sigma gives 0.2%. Median first crossing is at 2 blocks.
- `crossed` is not monotone: about 12 points of the 14% any-look rate are paths that show "crossed" at one
  look and "not crossed" later, because the boundary is recomputed with the new sigma.
- Why the repo test passes (`test_block_means_and_sequential_bound_are_calibrated_on_overlapping_noise`):
  its series has sd about 0.022, which is far below `rho = 0.05`, so the ρ² term dominates the boundary.
  It also evaluates only once.

Fix: use a variance scale fixed before any outcome (for example the power study's block-mean sd, or an
upper bound on it), or a self-normalised or t-mixture boundary that is valid with an estimated variance
(de la Peña self-normalised mixture; Lai's sequential t). Build the bound on alternate (independent)
blocks. Make the decision latched: once crossed under the pre-fixed scale, it stays crossed. Add a test
with ic_sd ≈ 0.1 and a look after every block.

### H2. Share-issuance features are not adjusted for splits or bonuses, contrary to the registered definition (CONFIRMED)
`research/learning/fundamental_quality.py:145, 157, 166-177`

`docs/research/fundamental_feature_definitions_2026-12-02.md` defines two things:
- F3 as log(shares_q / shares_{q−4}) "**net of split/bonus factors from the collector's corporate
  actions**";
- F2 with the note "splits/bonuses re-based".

The code reads no corporate actions. The year-ago quarter can only come from an earlier snapshot
(Upstox serves 4 quarters, so q−4 is never in the latest response), and its EPS is on the pre-split basis.
Bonus issues, which are common in India, raise Equity Capital with no economic dilution.

Reproduction (`repro_fq.py`, synthetic `SnapshotStore`):
- 1:5 split, PAT unchanged: `share_issuance_yoy = 1.609` (= log 5), so the name ranks as the worst
  issuer on QF3.
- 1:1 bonus: `equity_capital_growth = 0.693`. The F-score "no equity issuance" test fails (7 instead of 8).

Splits and bonuses tend to follow strong price runs, so this biases QF3 and QF5 against recent winners,
which is a momentum contamination as well as noise.

Fix: divide shares_{q−4} by the cumulative split/bonus factor between the two period ends (from
`store.actions()`, ex-date based), and do the same for Equity Capital in `equity_capital_growth` and the
F-score issuance test. Alternatively, compare EPS against a restated year-ago EPS when one exists.
Implement the F2 validation the doc promises (implied shares vs Equity Capital / face value).

### H3. `attribution.cusum_deterioration` fires on candidates performing exactly at their prior; its alarm is permanent (CONFIRMED)
`research/prospective/attribution.py:95-108`, used by `research/prospective/net_learner.py:61` to EXCLUDE signals.

The settings are k = prior/2 and h = 4·sd(series). For an IC prior of 0.03 against a per-formation sd of
about 0.10, k is only 0.15 sd, so the in-control average run length is short. With prior ≤ 0 the
reference value k ≤ 0, and the CUSUM drifts down even when in control. `alarm = min(path) < -h` uses the
whole history, so once triggered it never clears.

Reproduction (`repro_attr.py`, `repro_gate.py`), series exactly at the prior, prior 0.03, sd 0.10:

| Setting | In-control alarm rate |
| --- | --- |
| 24 independent formations | 37.5% |
| 100 independent formations | 90.9% |
| 504 overlapping daily formations (h = 20) | 100% |
| Prior 0, 100 formations | 99.3% |

Six bad blocks followed by 200 good ones still return `alarm: True`. net_learner's docstring says the
signal is removed "until it recovers"; it never recovers.

Fix: choose k and h for a target in-control ARL (for example ARL0 ≥ 500 at the series' independent-block
sd), with h set from a pre-registered sd, not the realised one. Run it on independent blocks only. Report
the current CUSUM state rather than the historical minimum, or reset after an alarm. Refuse prior ≤ 0, or
use an explicit shift size δ instead of prior/2.

---

## MEDIUM

### M1. Repeated monthly looks: BH q-values and the O'Brien–Fleming boundary do not control error across looks (CONFIRMED)
`diagnostics.py:256-263, 286-289, 305, 311`

- **BH across looks.** BH is recomputed at every look from fixed-sample block-means p-values. Nothing
  adjusts for looks: `boundary_z` is only printed and is never applied to `p_one_sided` or `bh_q`.
  - `sim_seq.py`, one null hypothesis: P(p < 0.05 at some look of 24) is h=1 21%, h=5 19%, h=20 15%,
    h=60 7.7%.
  - `sim_bh_looks.py`, 5 null candidates × 4 horizons: P(some bh_q < 0.05) is **4.7% at the final look
    and 33% at any look**.
- **Boundary constant.** `boundary_z = 1.96·sqrt(24/k)` is not the O'Brien–Fleming boundary for 24 looks.
  The two-sided 5% constant for K=24 equally spaced looks is **2.136**, and the 1.96 version has FWER 7.8%
  (`sim_obf.py`).
- **Boundary applied to a t-statistic.** It is compared (per the protocol) against block-means t-statistics
  with very few degrees of freedom (2–6 blocks). P(t > boundary_z(k) at some look, positive side) is
  **6.3% (h=5) and 9.8% (h=20)**, against a one-sided target of 2.5%.
- **k counts unscheduled looks.** `k = len(past) + 1` includes unscheduled looks, so extra looks shrink
  the boundary for every later look. Past the plan it falls below nominal: `boundary_z(30) = 1.753`,
  `boundary_z(36) = 1.60`.
- **Look timing is discretionary.** The "scheduled" look is whichever look comes first in a calendar
  month, so its timing within the month is chosen by the analyst, and months can be skipped.

Fix: compute an alpha-spending boundary (Lan–DeMets OBF) on the information fraction (blocks so far /
planned blocks), in t-quantiles with the block-means degrees of freedom. Report BH on the boundary-adjusted
p-values, or base inference on a valid sequential test (H1). Do not advance k for unscheduled looks
without spending alpha, and cap k at the plan.

### M2. `attribution.formation`'s "partial_information" is not the partial coefficient (CONFIRMED)
`attribution.py:51-54`

`info = slope(resid_y on own)`, where `resid_y` is y residualised on the exposures but `own` is not. By
Frisch–Waugh the partial slope is cov(resid_y, resid_own) / var(resid_own). The code divides by var(own),
so the estimate is attenuated by var(resid_own)/var(own) = 1 − R²(own on exposures).

Reproduction (`repro_attr.py`): true partial slope 0.02 and corr(own, beta) ≈ 0.8. Result:
`partial_information` mean **0.0067**, against an OLS partial of 0.0196.

Rankings that are correlated with beta or volatility (momentum, low risk) are understated against
exposure-free ones, and any comparison or promotion fed by this series inherits the bias. Also,
`incremental_information` (corr × sd(ry), that is cov/sd(ro)) is on a different scale from `info`
(cov/var(own)), so the two columns are not comparable.

Fix: residualise `own` on [1, E] too and report cov(ry, ro)/var(ro), or report both on the same
standardised scale.

### M3. `attribution.promotion_gate` over-promotes on overlapping per-formation series (CONFIRMED)
`attribution.py:120-147`

The gate uses the stationary block bootstrap that the repository's own power study found
miscalibrated. Null difference series (MA(h) overlap) at exactly `min_effective = 24` effective
formations promote at:
- h=20, n=480: **10.0%** (150 reps);
- h=5, n=120: **7.0%** (300 reps).

The rule asks for a 95% two-sided lower bound > 0, which should give ≤ 2.5%, and a Holm one-sided p,
which should give 5% (`repro_gate.py`). This is "the only route by which a learned combination may replace
a frozen baseline".

Fix: use the alternate-block-means t-test, as diagnostics now does, or non-overlapping formations. Run
the gate on independent blocks with block=1. Add a null-calibration test.

### M4. The power study did not evaluate the deployed procedures, and the adopted power numbers do not apply (CONFIRMED)
`research/prospective/power_designs.py:146-177`, `docs/research/power_study_2026-12-02.md`

- **Block means.** The study's "IC_BLOCKMEANS" uses adjacent blocks. The deployed `block_means_test` uses
  alternate blocks, which the doc says were "tested at the nominal rate", but no alternate-block design
  exists in `power_designs.py`.
- **Factor-neutral IC.** The adopted primary measure (factor-neutral IC, alternate block means over daily
  formations) was simulated only as a t-test over non-overlapping formations ("31% / 57% power").
- **Deployed power is lower** (`sim_power_alt.py`, same overlapping series, mu tuned so the
  non-overlapping t-test has about 50% power):

  | h | Years | Non-overlapping t-test | Deployed alternate blocks |
  | --- | --- | --- | --- |
  | 60 | 1 | 0.53 | **0.00**: no p-value in 100% of paths (2 blocks < 3) |
  | 60 | 3 | 0.51 | 0.36 |
  | 20 | 1 | 0.52 | 0.38 |
  | 20 | 3 | 0.54 | 0.43 |

  At h = 60 the deployed test cannot produce a p-value until at least 300 admitted formations exist, which
  is more than a year of formations plus the outcome lag.
- **Sequential bound.** "IC_SEQUENTIAL" was evaluated once per path, with the final-sample sigma. The
  continuous-look validity it is credited with was never simulated; see H1.

Fix: add the deployed estimators, as implemented, to `power_designs.simulate` (daily factor-neutral ICs,
alternate block means, and the sequential bound re-evaluated at monthly looks), and restate the table.

### M5. F-score counts missing inputs as failed tests (CONFIRMED)
`fundamental_quality.py:153-165`

Comparisons involving NaN evaluate to Python `False`, a bool, so the skip check
`isinstance(t, float) and math.isnan(t)` never fires. The affected tests are `cfo > 0`, `cfo > pat`,
`roa > 0`, `(ncl/ta) < (ncl1/ta1)` and `(ca/cl) > ...` when ca is NaN, and the margin test when op is NaN.
Each counts as a failure, and `parts >= 7` is still met.

Reproduction (`repro_fq.py`): the same firm without a served cash-flow statement scores **6.0 instead of
8.0**, and QF5 percentile 0.25 instead of 0.875.

Fix: build each test as `None` unless every input is finite.

### M6. `implementation_shadow`: ranking-driven sells execute at the close of the day the ranking is formed from (CONFIRMED)
`implementation_shadow.py:87-117, 54-60`

The loop at index t uses the ranking of session t, which is formed from day-t closes and frozen after the
close. `B.sell` books the value marked at the day-t close; buys happen at the t+1 open.
- For BUFFERED and TOPK_DROPOUT the sell decision needs the day-t close, so the execution is not
  achievable.
- The overnight gap (close t → open t+1) of every sold name is never earned or lost, so cash is out of the
  market overnight.
- FIXED_H and TRANCHES exits are time-based, so a market-on-close exit is legitimate for them.

Reproduction (`repro_impl.py` (2)): a +10% overnight gap on the name BUFFERED drops on day t is entirely
missed (net −0.0032, where +0.02 of the sleeve was earned under next-open execution).

Fix: execute signal-driven sells at the next open, with value × (1 + gap), where
gap = (1 + ret)/(1 + entry_ret) − 1, symmetric with buys.

### M7. `structure_shadow`: one missing index bar silently truncates every core structure (CONFIRMED)
`structure_shadow.py:95, 97`

`float(x or 0.0)` does not catch NaN, because NaN is truthy. `inputs_from_roots` produces NaN index
returns on any session whose receipt lacks a `reference_bar` (`reindex(sessions)`), and
`index_entry_ret` is NaN on the core's entry day in the same case. The core value becomes NaN, NAV is NaN
for every later session, and `nav.dropna()` drops them.

Reproduction (`repro_struct.py`): 40 sessions with one NaN index return give:
- P, S2 and their XM twins: **9 NAV sessions**;
- S0: 39 NAV sessions.

`compare()` then reports structures over different windows and computes `signal_value_vs_exposure_matched`
for S2 and S3 at the truncated date, with no warning. The matched twins' held legs treat NaN as flat; only
the core path breaks.

Fix: `r = inp.index_ret.get(s); r = 0.0 if r is None or not np.isfinite(r) else r` and count it in
`flat_name_days`, or refuse to run when reference bars are missing. Note that after a gap, the next
`pct_change` spans two sessions; that is acceptable once NaN is handled.

### M8. Fundamental feature periods are not checked to be consecutive; implied shares are noisy (CONFIRMED / PLAUSIBLE)
`fundamental_quality.py:110-114, 166-177`

- **(CONFIRMED)** Y and Y1 are the last two years present in both IS and BS, not necessarily consecutive
  fiscal years. With FY2025 missing from the union, `asset_growth = 0.364` is a two-year change reported as
  one year (`repro_fq.py`). Accruals' average assets, the F-score deltas and xfin are affected the same way.
  Fix: require `period_key(Y)[0] - period_key(Y1)[0] == 1` with the same month, and likewise for Y2.
- **(CONFIRMED)** Implied shares = PAT/EPS with EPS published to 2 decimal places. A true EPS of 0.054
  reported as 0.05 gives **share_issuance_yoy = 0.077** (spurious 7.7% dilution). Fix: drop names whose
  |EPS| is below roughly 1 rupee, or whose rounding error bound exceeds a threshold.
- **(PLAUSIBLE)** If the PAT served is consolidated and includes minority interest while EPS is
  attributable to owners, implied shares are biased by (1 + MI share) and move with MI. This cannot be
  verified offline; validate it with the promised Equity Capital / face-value check.

---

## LOW

- **L1 (CONFIRMED)** `implementation_shadow` charges phantom round trips. TRANCHES sells a tranche and
  immediately re-buys the same names if they are still top-ranked. FIXED_H sells and re-buys retained
  names; that matches the registered scoring, but it is not an implementation cost. On a constant ranking,
  FIXED_H and TRANCHES make 15 trades (0.68% of the sleeve) while BUFFERED, TOPK and FIXED_2H make 5
  (0.23%). The comparison overstates the benefit of buffering (`repro_impl.py` (1)). Net retained names
  in an "implementation" view.
- **L2 (inspection)** `_Book.open_pnl` values open positions without their exit cost. TRANCHES runs
  under-invested for its first 2h/3 sessions, but its P&L is still divided by the full sleeve.
- **L3 (CONFIRMED)** `attribution.formation` drops book names with no realised outcome from `book_gross`
  and from the luck draw. `diagnostics.compute` charges them `g.min()` instead. If suspended or delisted
  names are the losers, attribution is survivorship-biased (`repro_attr2.py` shows the silent drop).
- **L4 (CONFIRMED)** `redundancy.study` persistence uses `lag // every` steps. With `--every 30`, lag_5
  and lag_20 compare a date with itself: rank_autocorr 1.0 and top5_replaced 0.0 (`repro_redund.py`).
  With `every=3`, "lag_5" is 3 sessions and "lag_20" is 18.
- **L5 (inspection)** `block_means_test` with h=1 drops every other formation, although 1-session outcome
  windows of consecutive formations do not overlap. This halves the data for no validity gain.
- **L6 (PLAUSIBLE)** `candidate_screen` multiplier E[z|top5]/E[z|top quintile] = 2.75/1.40 is correct for
  a quintile anchor (verified: 2.76 and 1.397). Many OSAP original-paper spreads are decile sorts
  (multiplier 1.57, so the screen overstates gross by about 25%). IIMA WML is a 30% sort (multiplier 2.37,
  so it understates). Speed-limit units are consistent: annual cost and tracking vol are both fractions of
  the book.
- **L7 (inspection)** Deviations from the definitions doc:
  - EV/EBITDA is kept for financials (the doc says P/E and P/B only).
  - `equity_capital_growth` is blanked for financials (the doc says only QF3's cash-flow member is).
  - Financial status = "latest BS lacks fs:Current Assets", so a single parse gap reclassifies an
    industrial as financial and blanks 9 features.
  - `op_prof` relies on `total_liability` excluding equity. If Upstox's field is "Total Equity and
    Liabilities", book equity is about 0 and op_prof is NaN for every firm. This is unverified; check it in
    the pilot store.
- **L8 (inspection)** TOPK_DROPOUT applies the `hold_min` filter before sizing buys. Qlib (54355232)
  sizes `buy = today[:len(sell)+topk-len(last)]` from the unfiltered sell list and checks `hold_thresh` at
  order time, so Qlib can briefly hold more than topk. The difference is minor but undocumented.
- **L9 (inspection)** `diagnostics.persistence` pairs consecutive prediction files from every spec and code
  version, not only the admissible ones.
- **L10 (inspection)** `statistical_sectors` at look time uses the store's current bars, so the formation
  day's official close, which is known only the next session, enters the window. This is negligible, and
  the outcome window starts at the next open.

---

## Checked and found sound

- **`statistical_sectors` look-ahead.** `ret.loc[:session].iloc[-window:]` includes the formation day and
  nothing after it. The outcome starts at the next open, so the windows never overlap. The repo test
  perturbing the future passes. Ret index dtype is Timestamp (`upstox_collector._panel`), so the slicing
  works.
- **Neutralising against PCs that include the formation day does not bias the null**
  (`sim_neutral_null.py`). With a 20-day reversal ranking built from the same returns and factor-structured
  null returns, the neutral IC mean is +0.0075 against an overlap-adjusted se of 0.0096. Neutralisation
  halves the IC sd (0.108 → 0.053).
- **`power_designs` PCA window.** `W = past_R[t:t+burn]` is rows j−252..j−1 for formation j = t + burn,
  strictly past. All designs use the same paths.
- **Planted signal in `power_designs`.** The raw IC rises by 0.028 for a stated 0.03 (`sim_plant.py`,
  paired seeds). Oracle or PCA-neutralised designs see about 0.02, because half of the score is factor
  exposure that neutralisation removes. That is conservative for those designs.
- **Alternate-block t-test at a single look** is calibrated: 4–5% for h = 1, 5, 20 and 60.
- `harness.benjamini_hochberg` is correct, and BH within one look is fine under positive dependence.
- `redundancy.scores_at` uses rows ≤ i only.
- Formation/exit alignment in the `structure_shadow` schedule is correct.
- There is one prediction file per session, written once, so admitted formations contain no duplicates.

## Scripts

| Script | Covers |
| --- | --- |
| `sim_seq.py`, `sim_seq2.py`, `sim_seq3.py`, `sim_seq4.py`, `sim_seq5.py` | H1, and M1 (block means across looks) |
| `sim_bh_looks.py`, `sim_obf.py` | M1 |
| `sim_power_alt.py` | M4 |
| `sim_plant.py`, `sim_neutral_null.py` | checks |
| `repro_fq.py` | H2, M5, M8 |
| `repro_attr.py`, `repro_gate.py`, `repro_attr2.py` | H3, M2, M3, L3 |
| `repro_impl.py` | M6, L1 |
| `repro_struct.py` | M7 |
| `repro_redund.py` | L4 |
| `check_screen.py` | L6 |
