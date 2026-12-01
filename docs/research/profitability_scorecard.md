# Profitability scorecard: trading progress, kept separate from engineering

**Rules:**
- A score rises only on market evidence: out-of-sample, cost-inclusive,
  against the stated benchmark.
- CI passing, synthetic tests and new infrastructure never raise a score.
- 0 = no evidence of value, or negative. 5 = weak or indicative.
  10 = validated, independent, net of cost.

**As of 2 Dec 2026** (no score changed: no outcome has matured since the 1 Dec scores):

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

## Cycle answers

### 2 Dec 2026 (cycle 14)

| Question | Answer | Evidence |
| --- | --- | --- |
| Did stock-selection intelligence improve? | **No.** No outcome has matured. What changed is knowledge of the candidates: the registered price candidate is plain momentum, and a genuinely distinct price mechanism was identified but has not been registered or observed | R2 vs B1: Spearman 1.000, top-5 overlap 5/5 on the 1 Dec freeze (`r1_r5_candidate_review_2026-12-02.md`, F1) |
| Did predictive accuracy improve? | **No.** Nothing to measure yet; the first h = 1 outcome matures around 8 Dec | Collector maturation counts (supervisor dry run: 0 matured) |
| Did expected net economic payoff improve? | **No; the measurement made it look worse.** At ₹10k slots, costs take 51% (60-session) to 76% (20-session) of the registered central gross payoffs; R2's selections carry 60-session downside statistics of −19% to −42% against a +0.9% prior edge | Review F3, F9; the 1 Dec decision sheet (private) |
| Did the system learn something materially useful? | **Yes, three things.** (1) Price-momentum variants are one bet here: R2 ≈ B1 (1.000) and BHM residual momentum ≈ R2 (0.981, so refused before registration). (2) Five-name books over non-overlapping 60-session formations have about 9–20% power at 12 formations; confirming any edge that way takes decades, so cross-sectional diagnostics on daily formations are the only early evidence. (3) At ₹10k slots, horizons under about 60 sessions fail the cost speed limit | Review F1, F8, F9; `methodology_transfer_2026-12-02.md` M1, M8; R2b measurement |
| What evidence supports these conclusions? | Features of the 1 Dec freeze and the collector's past returns only (no outcomes); pinned source files of the reference repositories; the registered spec | Commits on `claude/takeover-20261129` from 1b81497d |

**Theme coverage of the research programme** (JKP themes, M2): Momentum (R2;
R2c proposed), Value + Profitability (R1; F6/F7 sector-relative defined),
Fundamental momentum (R4, R5; R4b, R5b proposed), Issuance (R3, at risk of the
wrong sign; F3/F4 defined). **Not covered:** Earnings quality (F1 defined),
Investment (F10 defined), Low risk, Financial strength, Seasonality.

**Built this cycle (engineering, not counted above):** the research operations
supervisor (prepared, not loaded), sanitized transport diagnostics, the
registered intermediate diagnostics, the shadow decision sheet, the prospective
structure shadow with exposure-matched twins, and the v1 shadow byte guard.

