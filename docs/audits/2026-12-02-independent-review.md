# Independent review of the research methods, 2 Dec 2026: findings and fixes

**Reviewed:** `claude/alpha-research-20261201` at `0af23633` (diagnostics, power designs, fundamental
features, attribution, implementation and structure shadows, redundancy, candidate screen).
**Reviewer:** a fresh agent with read-only access to the repository (Codex was unavailable until 4 Dec).
**Findings:** 3 HIGH, 8 MEDIUM, 10 LOW, in [`2026-12-02-independent-review/FINDINGS.md`](2026-12-02-independent-review/FINDINGS.md),
with the reviewer's reproduction scripts in [`scripts/`](2026-12-02-independent-review/scripts/) (synthetic
data only).

**Provenance.** The reviewer wrote `FINDINGS.md` to `/private/tmp`, and macOS later removed it. The text
here was recovered verbatim from the Write call in the reviewer's own session transcript. The scripts were
still on disk and are copied unchanged. Both are kept in the repository because `/tmp` is not durable.

**Rule followed:** every fix has a regression test, and each new test was run against the pre-fix module (the
committed version loaded in its place) and confirmed to fail for the substantive reason, not only on a
missing key.

## Status

| ID | Finding | Status | Fix | Regression test | Pre-fix → fixed |
| --- | --- | --- | --- | --- | --- |
| H1 | Plug-in "always-valid" sequential bound not always-valid | FIXED (withdrawn) | `094e09e7` | `test_the_withdrawn_plugin_bound_is_gone_and_was_anti_conservative_under_repeated_looks` | 8–17% false crossings across six processes → not used |
| H2 | Share issuance not split/bonus-adjusted | FIXED (redesigned) | `094e09e7` | `test_dilution_uses_only_the_latest_restated_pair` | The vendor restates only the latest comparative year after a bonus, so dilution is measured within one response; no cross-snapshot EPS |
| H3 | CUSUM alarms at the prior; alarm permanent | FIXED | `094e09e7` | `test_cusum_recovers_and_uses_a_preregistered_scale`, `test_cusum_rarely_alarms_in_control_over_two_years_of_monthly_blocks` | Alarm stuck after recovery → clears; in-control alarms 2.25% over 24 blocks |
| M1 | Monthly BH / O'Brien–Fleming display not controlled across looks | FIXED (protocol amendment 2) | `094e09e7` | `test_confirmatory_uses_non_overlapping_formations_and_never_falls_back` | One group-sequential confirmatory test per candidate; the rest labelled exploratory |
| M2 | "partial_information" attenuated by 1 − R² | FIXED | `094e09e7` | `test_partial_information_is_not_attenuated_by_exposure_correlation` | 0.0059 vs true 0.0158 (×0.37 = 1 − R²) → 0.0158 |
| M3 | Promotion gate over-promotes on overlapping series | FIXED | `094e09e7` | `test_promotion_gate_controls_false_promotions_on_overlapping_null_differences` | 11.7% family-wise (60 reps) → 5.7% ± 0.5% at nominal 5% (2,000 reps) |
| M4 | Power study did not evaluate the deployed procedures | ADDRESSED by design + documented | this commit | (design: the confirmatory test is now the non-overlapping design the power figures describe) | Corrections section in `power_study_2026-12-02.md`; results record `robustness_study_2026-12-02.md` |
| M5 | F-score counts missing inputs as failures | FIXED | `094e09e7` | `test_fscore_skips_missing_inputs_instead_of_failing_them` | |
| M6 | Rank-driven sells executed at the close of the ranking day | FIXED | this commit | `test_a_rank_driven_sale_executes_at_the_next_open_and_carries_the_overnight_gap` | A ±10% overnight gap on the sold name: missed → earned or borne |
| M7 | One missing index bar truncates every core structure | FIXED | this commit | `test_a_missing_index_bar_holds_the_core_flat_instead_of_truncating_it` | P kept 9 of 39 NAV sessions → 39; `compare` refuses mismatched windows |
| M8 | Periods not checked consecutive; implied shares noisy | FIXED | `094e09e7` | `test_non_consecutive_fiscal_years_are_not_called_year_on_year`, `test_quarterly_summary_and_the_annual_full_statement_are_never_mixed` | |
| L1 | Phantom round trips (FIXED_H, TRANCHES) | FIXED | this commit | `test_stable_rankings_cost_the_same_under_every_rule` | 15 trades → 5 on a constant ranking |
| L2 | Open positions without exit cost; TRANCHES under-invested | FIXED | this commit | `test_tranches_are_fully_invested_and_open_books_pay_their_exit` | TRANCHES now equals FIXED_H on a constant ranking |
| L3 | Book names without an outcome dropped | FIXED | `094e09e7` | `test_book_names_without_an_outcome_are_charged_the_worst_outcome` | Book 6.88% (name dropped) → 1.92% (worst outcome charged) |
| L4 | Persistence lags mislabelled when `every` does not divide them | FIXED | this commit | `test_persistence_lags_are_exact_sessions_whatever_the_sampling` | lag_5 at every = 30 compared a date with itself → exact 5 sessions; default every = 5 unchanged |
| L5 | h = 1 block means drop every other formation | FIXED | `094e09e7` (test this commit) | `test_one_session_blocks_use_every_formation` | 20 of 40 formations → 40 |
| L6 | Concentration multiplier assumes quintile anchors | FIXED | this commit | `test_concentration_multiplier_uses_the_anchors_own_sort` | Decile anchors' gross −20%, IIMA (30%) anchors +21%; **no verdict changed**; table restated with erratum in `fundamental_candidates_2026-12-02.md` |
| L7 | Deviations from the definitions doc | FIXED | `094e09e7` | `test_one_missing_current_assets_line_does_not_make_an_industrial_financial`, `test_statement_types_are_never_spliced` | EV/EBITDA blanked for financials; financial only if every served year lacks current assets; `total_liability` verified to exclude equity |
| L8 | TOPK_DROPOUT checks `hold_min` before sizing (differs from Qlib) | DOCUMENTED | this commit | n/a | Module docstring states the difference |
| L9 | Persistence pools spec/code versions | FIXED | `094e09e7` (test this commit) | `test_persistence_never_pairs_predictions_from_another_spec_or_code_version` | A foreign-version file paired (20 pairs) → excluded (19) |
| L10 | Formation-day close enters `statistical_sectors` at look time | RECORDED, not changed | this commit | n/a | Negligible; the outcome window starts at the next open |

## Corrections to my own earlier statements

- The diagnostics docstring and commit `094e09e7` said the plug-in bound gave "10–17%" false crossings. The
  robustness logs give **8–17%** (GARCH 8%); corrected in the code and documents. The commit message is
  pushed and stays as written.
- The six-process robustness results were reported in session but never committed. They are now in
  `docs/research/robustness_study_2026-12-02.md`, with the log hashes. The logged runs' seeds were not
  recorded; a default-seed re-run of one row differed within sampling error (stated there).

## Not changed by this review

No ledger, spec, frozen checkout, collector or supervisor was touched. The supervisor does not run any of
the modules fixed here; they run at the scheduled diagnostics looks (the first in January 2027) or by
hand. The only outputs they have produced are the private structure and implementation shadows of
2 Dec 00:01 and 08:21, and both are empty ("no holding period has started yet", "no session after a
ranking yet"), so no result affected by M6 or M7 exists.
