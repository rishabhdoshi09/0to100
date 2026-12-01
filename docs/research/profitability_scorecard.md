# Profitability scorecard: trading progress, kept separate from engineering

**Rules:**
- A score rises only on market evidence: out-of-sample, cost-inclusive,
  against the stated benchmark.
- CI passing, synthetic tests and new infrastructure never raise a score.
- 0 = no evidence of value, or negative. 5 = weak or indicative.
  10 = validated, independent, net of cost.

**As of 1 Dec 2026:**

| Dimension | Score | Evidence | What would raise it |
| --- | ---: | --- | --- |
| Information advantage | **1** | Price/volume setups: none (G2). Event families: positive, unconfirmed point estimates (G7) | A new family passing its pre-registered prospective rule |
| Stock-selection skill | **1** | −0.17% per 10 sessions vs the equal-weight market, CI [−0.49, +0.15] (descriptive): no evidence of skill; large effects excluded | Exposure-matched selection excess CI > 0, prospectively |
| Predictive accuracy | **1** | STRICT-tier net −0.09R; walk-forward 0 positive signals | Shadow-ledger rank IC above the null band over the minimum formations |
| Probability calibration | **0** | No calibrated probabilities were ever validated | Shadow Brier skill > 0 with calibrated reliability bins |
| Gross expected payoff | **1** | Gross −0.025R per trade (≈ 0) | Positive gross exposure-matched excess, prospectively |
| Net expected payoff | **0** | −0.137R per trade net (CI excludes 0) | Positive net vs cash AND the passive benchmark |
| Historical out-of-sample | **1** | Low-vol failed its held-out year; momentum not significant; the H-EAR/H-INS looks INCONCLUSIVE | No further historical looks planned (budgets preserved) |
| Independent forward performance | **0** | About 1 paper trade; the Upstox collector starts 1 Dec | Shadow candidates passing advancement criteria |
| Execution feasibility | **3** | Costs measured precisely (37.6 bp floor), quote and close semantics being validated | Realised vs predicted cost tracking (F-C) |
| Portfolio performance | **0** | The approved structure trails the Nifty 500 proxy by 4.4 / 9.4 / 8.8 pp/yr (2015–19 / 2020–25 / 2005–26) by construction, with no skill, every slot filled and no stops; 3.7–11.0 on every reported row (Upstox-only re-run, 1 Dec, erratum 1) | D9 decision, then a prospective paper period at the new structure |
| Demonstrated adaptive improvement | **0** | Learning changed 0 decisions; adaptive replay effectiveness UNMEASURED (one trade per branch) | L1 beating B1 and B2 under the pre-registered paired rule |
| **Validated profitability** | **0** | — | All of the above |

**Engineering readiness**, for contrast and NOT a trading score: data
collection, the shadow ledger, evaluation machinery and the economic
diagnostic are built and tested. That makes measurement possible; it is not
evidence that anything works.
