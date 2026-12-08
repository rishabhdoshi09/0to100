# Methodology amendment A-E3-1: rank IC on paired observations; label cache bound to source content

Registered: 7 Dec 2026, by the E3 takeover, **before any new look** at research or holdout data.
Branch: E3 development branch (from `claude/takeover-20261129` @ `741c40c8`). No research, holdout or
production data was read to make or verify this change.

## Why

Two defects in `research/factor_eval.py` were reported by the owner as draft PRs #334 and #335 against
`741c40c8`. E3 reproduced both independently (the PR branches were not merged or copied) and fixed them
with regression tests.

| Id | Defect at `741c40c8` | Reproduction | Fix |
|---|---|---|---|
| PR #334 | `rank_ic` = Pearson(decision-time percentile over ALL decision rows, outcome rank over MEASURED rows only). When some outcomes are unmeasurable the score ranks have gaps, so the statistic is not Spearman. | Scores ranked `[0,2,3,5]` vs return ranks `[1,4,2,3]`: old formula 0.4961, true Spearman 0.4000 (`python -c` check, and `tests/test_factor_eval.py::test_rank_ic_is_true_spearman_when_some_outcomes_are_missing`). | Re-rank the factor within the measured pairs (`rank_fm`) for the rank-IC statistic only. Quantile membership is still formed from decision-time scores over all decision rows (QT-06 unchanged). |
| PR #335 | A reused `forward=` label cache was checked only against horizon and calendar hash; a panel with the same dates but repaired returns, a changed status or a different universe was accepted. | `test_forward_cache_rejects_same_calendar_different_content`: changed `ret`, changed `status`, missing fingerprint (legacy cache). | `forward_returns()` stamps `source_sha256`, a chunked content fingerprint of the ordered `date, symbol, ret, intraday, status` rows. `evaluate_factor()` refuses a mismatched or missing fingerprint. This is an accidental-mismatch guard, not authentication. |

## Effect on registered experiments

- Results already produced and committed (including any XS8 look on another branch) are **preserved
  unchanged**. They were computed with the old statistic and must be read as such.
- `rank_ic`, `rank_ic_overlap_robust` and `rank_ic_non_overlapping` change **only on dates where some
  decision-time names had unmeasurable outcomes**. Dates with complete outcomes are numerically identical.
- Any future look of a registered factor experiment uses the amended statistic and must cite A-E3-1.
  Re-running an already-spent look to "see the new number" consumes look budget and requires the
  owner's approval under the existing look-budget rules.
- Note: the XS8 registration referenced in the takeover directive is **not present on this branch**
  (`grep -ri xs8` returns nothing); its interaction with A-E3-1 is therefore UNVERIFIED here.

## Verification

`python -m pytest tests/test_factor_eval.py` — 17 passed (15 existing + 2 new).
