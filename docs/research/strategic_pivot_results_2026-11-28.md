# Strategic pivot results

**PIVOT-01 failed the exploratory advancement criteria. PIVOT-02 remains unspent. NO VALIDATED EDGE.** One material challenger was measured under the approved two-look ceiling. The four fixed diagnostic comparator families never compete for advancement. No further predictor tuning was performed.

## Data recovered

NSE legacy cash-market ZIPs supplied November 12, 2023 and January 20, March 2 and May 18, 2024. The normalized copies preserve source ISIN and all OHLC and volume fields used here. Delivery data were absent and were left absent. Dates and normalized content were validated without modifying the original archive or assumed prices. The scope rose to 1,033 of 1,035 verified session payloads and 355,066 admitted stock-session bars, an increase of 1,404. The pre-outcome check found 30 paired forecast dates, including 25 disjoint 20-session forecast windows, and 28 monthly paths with at least 98% coverage. The reserved boundary remains November 1, 2025. The data remain discovery evidence within the scoped roster.

## Forecast comparison

| Model | Equal-date MSE |
| --- | ---: |
| Unconditional | 0.00792351 |
| Momentum only | 0.00792492 |
| Downside only | 0.00792806 |
| Liquidity only | 0.00792522 |
| Downside by dispersion only | 0.00792869 |
| Multifactor | 0.00793775 |

Over 30 scored dates, the multifactor MSE was 0.162% higher than momentum-only. The paired change, defined as momentum MSE minus multifactor MSE, was −0.00001282. The dependence-aware descriptive 95% interval was [−0.00003691, +0.00001126]. The adjusted one-sided lower bound was −0.00004498. The inference pools by calendar month with a two-month dependence convention. Mechanical nonoverlap and the inference degrees of freedom are separate quantities. Multifactor forecast error was higher in each chronological year. The unconditional intercept had the lowest descriptive error. The differences are small and uncertainty includes improvements and deterioration. These results provide no case for adding complexity.

## Monthly portfolio overlay

These 32 historical periods use next-open fills subject to point-in-time opening-price and capacity checks. Values are cumulative marked NAV, with monthly rebalance costs at 16 bp per side and 26 bp stress. The passive proxy is the fully invested eligible basket. The static risk-matched comparison has three initially unmeasured months. Its relative comparison below uses the 29 paired dates. Gap continuity can leave holdings at their last verified mark, so these figures do not establish realized, liquidatable wealth.

| Portfolio | Gross | Base cost | Cost stress | Base drawdown | Base impaired writeoff stress |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multifactor | +50.88% | +40.92% | +35.13% | −21.55% | +15.23% |
| Momentum | +90.97% | +78.84% | +71.61% | −19.75% | +27.87% |
| Eligible/passive basket | +81.92% | +80.76% | +80.04% | −19.53% | +48.82% |
| Static risk-matched basket | +78.60% | +77.60% | +76.98% | −19.79% | +47.84% |
| Cash | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

After base costs, monthly multifactor excess averaged −0.750 pp versus momentum, −0.774 pp versus the eligible basket and −0.880 pp versus the static risk-matched comparison. The basket-relative interval was [−2.038, +0.489] pp at descriptive 95% confidence. Relative underperformance against momentum and the basket was present in each calendar year. It was already present before costs, at −0.744 pp versus momentum and −0.576 pp versus the basket. Portfolio concentration and turnover amplified the economic failure. The challenger transacted 42.18 times aggregate period-start NAV versus 3.93 for the basket. The challenger recorded 178 intended name-months blocked by unavailable openings or impairment, excluding partial fills from cash or fee scaling, and 387 unresolved position-months, including repeated impaired names. The separate complete-writeoff replay preserves the negative relative result. With stressed friction the average basket-relative performance fell to −0.896 pp/month.

This distinguishes three problems. Incremental information is weak, since forecast error worsens on each year's paired sample. Ranking and concentration destroy economic value even before friction. Turnover adds a measurable drag relative to passive. The uncertainty excludes confident attribution to any single feature or future regime.

## Unspent allocation look and continuation

PIVOT-02's recovered coverage screen reached 28 monthly paths with adequate trailing basket inputs and forward path coverage. The prospective feasibility calculation still puts its 80%-power minimum detectable effect at 0.97 pp/month even if all 28 months were independent. The fixed 0.35 pp/month effect would need roughly 217 independent months at the 1.541 pp proxy residual variance. The rule changes exposure with expected volatility and differs from the prior absolute trend gate. Its outcomes were never measured. The remaining slot stays reserved for PIVOT-02 and requires stronger evidence before execution.

The next evidence priority is dated identity recovery and economically complete marks for impaired holdings. The next prospective collection priority is to observe every selected and rejected opportunity, the matched passive exposure and executable costs through the existing shadow workflows. No independent validation or prospective activation is warranted for this multifactor candidate. Preserve the simple comparators and the original frozen experiments.

## Reproduction and review

The isolated freeze records the runner, protocol, roster, corporate-action versions and coverage manifest. Archive hash `bbfee314df30a3eda77d849b9f4858d4f0434a080e31f40060ff4c7edbb80a2b`. Results SHA-256 `6b4b05db4165674d0c2687364aabd2a6b2e1ef3517c7649378970982c2969399`. The exact [protocol](pivot01/pivot01-protocol.md), [freeze](pivot01/pivot01-freeze.json), [archive receipt](pivot01/recovered.json), [coverage gate](pivot01/recovered-gates.json), [results](pivot01/pivot01-results.json) and [runner source](pivot01/frozen-runner.py.txt) are retained alongside this report. The official ZIPs and isolated execution copies are in `/private/tmp/qt-pivot` on the development host. Independent implementation review identified and prompted fixes to the chronological gate, unavailable pricing, portfolio quarantine, capacity reporting and writeoff behavior before the hash freeze. Synthetic controls confirmed split-gap quarantine, absorbing total writeoff and fee accounting. Application code remained at the existing verified candidate.
