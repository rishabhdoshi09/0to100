# H-EAR-01 · Result: **INCONCLUSIVE**

Single owner-authorized look, run 29 Nov 2026 19:44–19:46 IST from the frozen
worktree at `6c88041f`, protocol `800cac257c5b6e1dcbadd08d780b37cd8c8e0d21031cad95335fb5360bc10dcf`,
panel `da58279f…`, inputs verified against the Expansion manifest. Files:
[`result.json`](h_ear_01/result.json) (sha256 `dade5f34…`),
[`authorization.json`](h_ear_01/authorization.json), [`run_receipt.json`](h_ear_01/run_receipt.json).
The look is spent; the result is immutable.

**NO VALIDATED EDGE.**

## Pre-registered criteria

| Criterion | Result | Pass |
| --- | --- | :---: |
| One-sided 95% lower bound of mean monthly net excess (base 16 bp) > 0 | mean **+0.014 pp**, lower bound **−0.27 pp**, Newey–West t 0.08 | ✗ |
| Mean monthly net excess under stress (26 bp) > 0 | **−0.24 pp** | ✗ |
| Selected minus all-measured-events, gross > 0 | **+0.58 pp** | ✓ |
| ≥ 48 months and ≥ 20 mean positions | 61 months, 75.8 positions | ✓ |

Verdict rule: base mean > 0 but bound ≤ 0 → **INCONCLUSIVE** (not REJECTED,
not advanced).

## Reported, not gated

| Quantity | Value |
| --- | --- |
| Events / measured / selected and entered / all events entered | 43,887 / 10,471 / 1,912 / 9,479 |
| Selected not entered | 84 outside window, 15 entry session missing |
| Unmeasured | 31,194 ineligible at day −1, 1,514 issuer mismatch, 397 outside sample, 287 reaction withheld, 24 not in panel |
| Bottom-quintile gross excess vs basket | **−0.84 pp/month** |
| By release time (gross, selected vs all) | after close +0.78 · market hours +0.15 · non-session day +0.55 · pre-open +1.13 pp/month |
| Secondary 20-session hold, net | −0.59 pp/month |
| Unresolved −100% / exit-unavailable −30% sensitivities (net) | −0.16 / −0.09 pp/month |
| Correlation with 12-1 momentum (monthly) | −0.09 |
| Mean monthly cost (base / stress) | 0.40 / 0.65 pp |
| Yearly base net excess | 2020 −0.12 · 2021 +0.81 · 2022 −0.29 · 2023 +0.31 · 2024 −0.28 · 2025 −0.54 pp/month |

## What it means

1. **The market's reaction to results carries cross-sectional information**:
   top-reaction announcers beat all announcers by 0.58 pp/month gross, and the
   bottom quintile lags the basket by 0.84 pp/month. This is new information
   for QuantTerm, nearly uncorrelated with momentum. These spreads are
   descriptive; their uncertainty was not pre-specified.
2. **The tradeable long-only version does not beat the eligible basket after
   realistic costs.** Gross long-only excess is roughly net + cost ≈
   +0.42 pp/month, and costs took ≈0.40 pp/month. The year-by-year sign is unstable.
3. It is not a validated edge and grants no recommendation, paper or live
   authority. The equity-selection score stays at 3.

## Post-hoc diagnosis (not a result, not tested)

From the reported quantities: ≈31 entries a month across ≈76 positions imply
entry-plus-exit turnover of ≈0.8× NAV a month, ≈0.13 pp of cost. The rest
(≈0.27 pp/month) comes from the protocol's daily **re-equalisation** of all
holdings whenever the book changes. A slot-based implementation (fixed capital
per new event, no rebalancing of incumbents) would cut that churn. **Testing that
on this sample would be a second look on the same data, so it will not be
done.** If pursued, it must be frozen first and evaluated only on events
disseminated after the freeze, which the activated collector now records daily
(`raw/fr`).

## Budget ledger

New looks requested 1, spent 1 (H-EAR-01, INCONCLUSIVE). PIVOT-02 remains
unspent and untouched. Earlier budgets are unchanged.
