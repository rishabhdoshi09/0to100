# PR-2026-12-25-LEADS-ERA — out-of-era replication of the four native leads (2014-01 → 2019-09)

Registered 25 Dec 2026 before any statistic of these primitives on this panel was computed. Committed with the
driver `research/replication/leads_era.py`; the commit hash is the registration time stamp.

## Why
The four native-discovery leads were found and screened on 2019-10 → 2025-10 data (discovery outcome windows
ending before 2024-11-01; reversal / delivery / overnight variants also looked at on 2024-08 → 2025-10 by the
27–28 Nov Gauntlet; MAX has a separate frozen validation PR-2026-12-14-MAX5-VALIDATION). Every admissible window on
the 2019+ panel is consumed, and 2025-11 → 2026-11 is the owner's protected holdout (not read here).

The 2014-01 → 2019-09 legacy panel (`legacy-cm-752d5067-2014-bridged-v2`, survivorship-aware: 356 terminal
series, CA-adjusted returns, renames bridged) has never been used for these four primitives. Its only prior use
is the closed XS8 family (8 different scores, stage A, 13 Dec). An independent earlier era asks whether a lead is a
**durable mechanism** or a feature of one period. A replication is evidence for weighting a lead in the ranker and
the exploration lane; it is not a profit claim, and it does not touch the forward lanes (N1–N4 keep running).

## Hypotheses (directions fixed by the discovery, never by this test)
| Id | Primitive (frozen, `research/native_discovery/primitives.py`) | Discovery IC | Direction tested |
|---|---|---|---|
| R1 | `max5_of_21` | −0.046 | rank IC < 0 |
| R2 | `overnight_mean_21` | −0.033 | rank IC < 0 |
| R3 | `delivery_z_60` | +0.035 | rank IC > 0 |
| R4 | `reversal_5` | +0.027 | rank IC > 0 |
| R5 | composite = mean of the four per-date cross-sectional percentile ranks of (−R1, −R2, +R3, +R4), equal weights, a name needs ≥ 3 of 4 | — | rank IC > 0 |

## Method (identical to the native screen; frozen modules unchanged)
- Panel through 2019-09-30 via `PR.load_panel`; universe `PR.eligible` (trailing 20-session median turnover ≥ ₹1 crore, OK return).
- Label: `factor_eval.forward_returns(returns, 10)` = 10-session return from the next open, delisting/terminal rules of the panel.
- Primary statistic: daily cross-sectional rank IC, inference by `factor_eval.overlap_robust` (`research.overlap_inference`).
- One-sided p in the registered direction from the overlap-robust t and df. **Holm** at family α = 0.05 over R1–R5.
- Status other than OK from the overlap-robust test ⇒ INCONCLUSIVE for that hypothesis.

## Decision rule
- **REPLICATED**: Holm-adjusted one-sided p < 0.05 in the registered direction.
- **NOT REPLICATED**: otherwise (including the wrong sign).
- Economics (secondary, descriptive, never a gate): `top_minus_basket_net_non_overlapping` at 45.6 bp round trip
  (`economics.COST`) and `economics.top_five` net, reported for every hypothesis.

## Consequences fixed in advance
- REPLICATED leads become eligible as **priors** for the adaptive ranker's feature weights and as named NEW_STRATEGY
  exploration sources; they still need forward evidence for any VALIDATED lane status.
- NOT REPLICATED leads keep their forward lanes but are flagged ERA_FRAGILE in Scientific Memory.
- No re-run with altered definitions, windows, universes or horizons under this registration.
