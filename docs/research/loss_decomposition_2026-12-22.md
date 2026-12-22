# Where the desk's top five loses money (22 Dec 2026)

Evidence class: HISTORICAL SIMULATION · strict point-in-time PRECLOSE candidates 2022-01-03..2025-10-31 (945 sessions,
before the Nov 2025 holdout) · desk buy-stop + production rulebook · 0.32% costs · desk sizing (1% risk, 10% name cap).
Descriptive decomposition (`research/loss_decomposition.py`); exit policies themselves were tested earlier and FAILED.

| Component | Top five | Ranks 6–20 |
|---|---|---|
| Net R per slot (session-clustered) | −0.036 (t −3.97) | −0.024 (t −3.87) |
| Fill rate (idle slots = 1 − fill) | 58.3% | 49.0% |
| Per filled trade: gross / costs / net R | −0.030 / 0.032 / −0.062 | −0.017 / 0.032 / −0.049 |
| Win rate | 41.8% | 41.4% |
| Entry premium paid by the buy-stop | +1.11% | +1.29% |
| Name cap binding / risk used of budget | 92% / 67% | 88% / 70% |
| Stops (share, mean R) | 32.4%, −0.68 | 32.8%, −0.71 |
| Gap stops | 2.5%, −0.79 (−0.003R a fill beyond the stop) | 2.7%, −0.93 |
| Targets | 11.6%, +1.12 | 13.6%, +1.20 |
| Ten-session time exits | 53.5%, +0.09 | 50.9%, +0.09 |
| Profit given back before exit (best close to exit) | 0.36R a fill | 0.38R a fill |

Findings, in order of measured economic weight:
1. **Costs are half the loss.** The 10% name cap binds on 92% of trades, so positions use only two thirds of the risk budget while
   costs scale with notional: 0.032R a trade against a gross result of −0.030R.
2. **The gross signal is slightly negative,** and the desk's ordering makes it worse: the top five trail ranks 6–20 by 0.012R a slot.
   With the PRECLOSE result (top five vs random five from the same pool −0.014R), ranking adds no value.
3. **Exits give back about 0.36R a trade from the best close** (hindsight, not fully capturable). Earlier unconditional exit
   policies failed, so only conditional exit hypotheses (not equivalent to the failed ones) remain open.
4. **The buy-stop pays 1.1% over the signal close;** entering earlier (pre-close) did not help (pre-registered study, NOT SUPPORTED).
5. Gaps through stops are a small part of equity losses (unlike the observed F&O book, where gap exits dominate).

Priorities that follow: candidate generation (the pool itself is negative) and cost-aware sizing/selection (avoid names
where the cap makes costs a large share of the risk), then conditional selection (daily discovery) and conditional exits.
