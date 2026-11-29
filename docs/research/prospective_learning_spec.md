# Learning on genuine prospective data: pre-specification (29 Nov 2026)

**Status:** fixed before any genuine outcome exists. The first live session is
Mon 30 Nov 2026, and the first h=1 maturation is due Tue 1 Dec. No learning claim
can be made until the minimums below are met. Nothing here grants selection,
paper or live authority.

## Pipeline (existing components only, no new engine)

```
collector freeze (features of every eligible name, bound by SHA-256)
   → matured outcome (h ∈ {1,5,10,20,60}, bar-simulated, bound to the freeze)
   → learning_feed.cohort_from_collector  (PROSPECTIVE_COUNTERFACTUAL)
   → economic_ranking.estimate            (payoff, frequency, uncertainty; no authority)
```

`fit_fixture` and `rank_fixture` refuse `PROSPECTIVE_COUNTERFACTUAL` by design.
A model fitted on genuine data may therefore only produce **shadow
predictions**. Each prediction must be written and hashed **before** the
outcome it predicts matures, so that later evaluation is prospective, not
in-sample.

## Four quantities, kept separate

| Quantity | Measured as | Baseline |
| --- | --- | --- |
| Information | Rank IC between a frozen score and the h-session gross excess over the eligible basket; top-minus-bottom quintile gross | B0: no skill (IC = 0); B1: frozen `mom_12_1` rank; B2: frozen `dist_52wh` rank |
| Execution probability | Share of `OK` vs `NO_ENTRY` / `EXIT_UNAVAILABLE` per score bucket | Unconditional fill rate |
| Payoff | Filled gross − slot-size-aware cost (37.6 bp statutory + DP at ₹10k, plus slippage scenario) | Cash hurdle; eligible-basket equal weight |
| Portfolio | K = 5 at ₹10k slots, ≤ 50% deployed | Not evaluated until information passes |

## Learner (shadow only)

- Inputs: the 17 frozen `FEATURE_SPEC` features, cross-sectionally ranked per
  freeze.
- Model: ridge regression on ranks, refit monthly on **matured** formations
  only. Its predictions are logged per freeze with the model hash.
- The baselines B1 and B2 are fixed rules; they are never refit.

## When a learning claim is allowed

1. At least **36 non-overlapping h=5 formations**. Each needs about 6 sessions,
   so about 216 sessions, or 10 months. The h=20 claim needs at least **24
   non-overlapping h=20 formations**, about 2 years.
2. Claim "learning adds information" only if the one-sided 95%
   block-bootstrap lower bound of mean(IC_learner − IC_B1) > 0 **and** of
   mean(IC_learner − IC_B2) > 0.
3. Claim "learning adds payoff" only on top of (2), with the after-cost
   top-quintile mean above the basket at the same bound.
4. Anything less is reported as `INSUFFICIENT` or `NO_IMPROVEMENT`, never as
   learning.

Earliest possible information claim: about October 2027 (h=5). Until then the
scorecard keeps "Learning: no genuine evidence".
