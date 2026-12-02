# Methodology transfer from eight references (2 Dec 2026)

**Purpose:** improve QuantTerm's trading intelligence, not summarise
repositories. Each entry names a method, where it lives (pinned commit, file),
the QuantTerm gap it addresses, and its status. The 30 Nov audit
(`open_source_audit_2026-11-30.md`: Qlib, RD-Agent, ML4T, LEAN, PyPortfolioOpt,
Alphalens, FinRL and others) is not repeated.

| Reference | Pinned |
| --- | --- |
| OpenSourceAP/CrossSection | `9f053398` (`SignalDoc.csv`, 331 rows: 212 predictors, 114 placebos) |
| bkelly-lab/jkp-data | `8477adf3` (`scripts/themes/README.md`, `src/jkp/data/resources/themes/*.csv`). Code read only; the data licence is owner decision D8 |
| ICT-FinD-Lab/alphagen | `259687e8` (`alphagen/models/linear_alpha_pool.py`) |
| pst-group/pysystemtrade | `bbf5cf82` (`sysdata/config/defaults.yaml`, `systems/buffering.py`) |
| skfolio/skfolio | `a845bd4c` (`model_selection/_multiple_randomized_cv.py`, `_combinatorial.py`) |
| AI4Finance-Foundation/FinGPT | `464916bd` |
| paperswithbacktest/awesome-systematic-trading | `e02f4143` (a catalogue; no method beyond the papers it lists) |
| IIMA Indian Fama-French-Momentum library | release `2025-12` (Oct 1993 → Dec 2025) |

## What QuantTerm lacks (the gaps these methods are judged against)

1. **One bet.** Every price-based candidate is momentum: R2 ≈ B1 (Spearman
   1.000), and BHM residual momentum ≈ R2 (0.981).
2. **No measurement with power.** 5-name books over non-overlapping 60-session
   windows cannot confirm anything for years (review F8).
3. **No fundamentals, sectors, size or factor returns in the prospective data**
   yet: fundamentals wait for the intel gate; there is no sector map and no
   market cap.
4. **Costs at ₹10k slots** (45.6 bp a round trip) eat most of any plausible
   edge (review F9).
5. **No way to tell selection from exposure** in structure results (D9).

## Transferable methods

| # | Method (source) | Gap | What QuantTerm does with it | Status |
| --- | --- | --- | --- | --- |
| M1 | **Redundancy test by mutual IC** (alphagen `LinearAlphaPool.try_new_expr`: an expression whose mutual IC with the pool exceeds 0.99 is refused) | 1 | Before registering a candidate, compute its rank correlation with every registered one on a freeze (features only); refuse above 0.9 (stricter than 0.99, because our evaluation power is lower) | **Done 2 Dec:** R2b refused (0.981); R2c admitted (0.40) |
| M2 | **Economic themes and theme composites** (JKP `themes.csv`: 16 themes; a theme characteristic averages signed cross-sectional ranks of its members) | 1, 2 | Choose candidates from different themes, not more variants of one. Our coverage today: Momentum (R2), Value + Profitability (R1), Fundamental momentum (R4, R5), Issuance (R3, with the wrong sign risk, M3). **Missing themes:** Earnings quality, Investment, Low risk, Financial strength, Seasonality. Build each future candidate as a JKP-style rank average of several signed characteristics within its theme (less noise than one ratio) | Design rule adopted; theme map in the scorecard |
| M3 | **Share issuance predicts low returns** (OSAP `ShareIss1Y`, t 7.08; `ShareIss5Y`, t 4.39) | 1 | R3's largest promoter-% increases include preferential allotments and warrant conversions, i.e. issuance, which predicts **under**-performance. R3b, if registered, must exclude share-count changes (review F4); an **issuance-avoidance screen** (no net issuance over 12 months) is a candidate in its own right once share counts are observable | Recorded; waits for share-count data |
| M4 | **Earnings-quality signals** (OSAP `AbnormalAccruals` t 8.43, `TotalAccruals` t 6.38, `Accruals` t 4.71, `PctAcc` t 3.29; all annual rebalancing) | 1, 4 | The most robust non-price mechanism that annual Upstox statements can feed: accruals = (net income − operating cash flow) / average assets. Annual rebalancing passes the cost speed limit easily (one round trip a year) | Feature defined (`fundamental_feature_definitions_2026-12-02.md`); registration after the fundamentals gate |
| M5 | **Announcement-centred event measures** (OSAP `AnnouncementReturn` t 9.25, `EarningsStreak` t 9.51) | 1 | The reaction must be measured *around the announcement*, which R5 does not (review F7). Without a dated announcement source (NSE is D2), the only honest window is the observation gap (R5b); `EarningsStreak` (consecutive positive surprises) needs a long as-observed history | R5b proposed; streak deferred |
| M6 | **Return seasonality** (OSAP `MomSeasonShort` t 7.60: the same calendar month's return a year ago) | 1 | A price-only mechanism distinct from momentum, computable from the 261-session seed. But it rebalances monthly, so it fails the speed limit at ₹10k slots unless its edge is large | Not proposed now (costs); revisit with larger slots |
| M7 | **Forecast scaling, capping and combination** (pysystemtrade `defaults.yaml`: `average_absolute_forecast: 10.0`, `forecast_cap: 20.0`) | 1, 2 | When candidates are combined (only after each is evidenced), scale each score to an average absolute value of 10, cap at ±20, and weight with a diversification multiplier from their mutual correlations: no single extreme score drives a book | Design rule for any future combination |
| M8 | **Cost speed limit** (pysystemtrade `forecast_post_ceiling_cost_SR`: "set to 0.13 to enforce the speed limit", i.e. annual costs ≤ 0.13 Sharpe units, about one third of a realistic pre-cost Sharpe ratio) | 4 | Every candidate must state its cost per year in Sharpe units. At 45.6 bp a round trip and a 5-name book's tracking volatility of about 20%/yr, a 60-session hold costs about 0.09 SR a year (passes) and a 20-session hold about 0.29 (fails). R4/R5's 20-session horizon is therefore uneconomic at ₹10k slots | Applied in review F9 and the R4b/R5b 60-session horizons |
| M9 | **Position inertia / buffering** (pysystemtrade `systems/buffering.py`, `buffer_size: 0.10`) | 4 | For any rolling version of a candidate (re-ranked daily rather than held to a fixed horizon), keep a name until it leaves the top 2k (rank buffer) instead of trading every rank change. The diagnostics' persistence metric measures how much this would save before anyone proposes it | Persistence measured in diagnostics; buffering is a future registered variant |
| M10 | **Multiple randomized backtests** (skfolio `MultipleRandomizedCV`, after Palomar: random asset subsets × contiguous windows, walk-forward inside each) | 2, 5 | Report any historical structure or strategy result as a distribution over random universes and windows, not one path. Applied to D9: S0 vs S2 should be compared across random sleeves and windows, which separates structure from one lucky window | Method for the next D9 historical refresh (needs no new data; owner-approved inputs only) |
| M11 | **Combinatorial purged CV** (skfolio `CombinatorialPurgedCV`) | 2 | Already covered by `research/learning` (walk-forward with date purge); CPCV adds many backtest paths for PBO. Use when a learner is first evaluated | Noted; `harness` PBO exists |
| M12 | **Bayesian shrinkage of factor premia toward their theme** (JKP's replication paper, `documentation/is_there_a_replication_crisis_in_finance_JF.pdf`) and **publication-bias haircuts** (OSAP placebo/predictor split) | 2 | Priors: a candidate's prior = its theme's posterior premium, shrunk; never an individual paper's in-sample t. Applied in the review's IC priors (about 25% haircut, then halved for long-only top-5) | Applied 2 Dec |
| M13 | **Indian four-factor returns** (IIMA: Market, SMB, HML, WML; daily; survivorship-bias-adjusted; three releases a year; **history recomputed at each release**) | 3, 5 | (a) **Pinned-release ex-post attribution:** once a release covers a period, regress each shadow book's daily returns on the factors to separate alpha from factor exposure (is R2 just WML?). (b) **Priors:** WML 10.65%/yr and HML 6.61%/yr since 1994 (release 2025-12). (c) Never for real-time residualisation: it lags by months and restates | (a) at the first release covering Dec 2026 (about March 2027); (b) applied |
| M14 | **LLM sentiment / event tagging** (FinGPT) | 3 | Two hazards: its models' training data post-date most historical news, so any backtest of LLM sentiment is contaminated by look-ahead; and published results are mostly classification accuracy, not returns. Transfer only **prospectively** on Upstox news (after the news gate), as an **event classifier** (results, orders, rating changes, promoter actions, regulatory events) with as-observed timestamps, scored by the same diagnostics. No historical evaluation | Feature definitions prepared; activation at the news gate |
| M15 | Strategy catalogue (awesome-systematic-trading) | — | Lists strategies with Quantpedia backtest Sharpe ratios. The underlying papers are already covered by OSAP and JKP; the listed Sharpe ratios are pre-cost and pre-publication-bias, so they are not used as priors | No transfer |

## Implemented this cycle from the above

- M1: the mutual-correlation refusal (R2b) and admission (R2c), in the R1–R5
  review.
- M8 and M12: priors as ICs with haircuts; cost per year in Sharpe units.
- M2 and M5: the review's successor design (R4b, R5b) and the decision sheet's
  theses.
- M10 and M13: designed into the structure shadow's exposure-matched twins
  (selection vs exposure) and the attribution plan.

## Not transferable now, and why

- **JKP data:** licence decision D8 is open; only the published taxonomy and
  code were read.
- **alphagen's formula search:** a reinforcement-learning search over formula
  space is a multiple-testing machine. Without years of held-out data and an
  enforced look budget, it would manufacture alphas. Its *pool hygiene* (M1)
  transfers; its *search* does not.
- **Daily-rebalanced reversal and seasonality signals** (OSAP `STreversal`
  t 12.44, `MomSeasonShort`): they are real, but at ₹10k slots their turnover
  costs exceed any plausible edge (M8).

## Addendum, 2 Dec (second cycle): Qlib and RD-Agent, transferred in code

| # | Method (source, pinned) | Gap | Implemented |
| --- | --- | --- | --- |
| M16 | **TopkDropout turnover control** (Qlib `54355232`, `qlib/contrib/strategy/signal_strategy.py::TopkDropoutStrategy(topk, n_drop, method_sell="bottom", method_buy="top", hold_thresh)`): sell a holding only if it ranks among the `n_drop` worst of (holdings + the best non-held candidates), buy the best candidates | 4 (costs) | `research/prospective/implementation_shadow.py` variant `TOPK_DROPOUT`, beside a rank buffer, longer holds and staggered tranches, all on the same daily rankings and the statutory cost model by slot size |
| M17 | **Factor deduplication before admission** (RD-Agent `484776c2`, `rdagent/scenarios/qlib/developer/factor_runner.py::deduplicate_new_factors`: drop a new factor whose max correlation with any existing one is ≥ 0.99) | 1 | Already enforced at 0.9 (stricter, because our evaluation power is lower) in v4's registration and the multi-formation study (`redundancy.py`) |
| M18 | **Theme composites** (JKP `themes.csv`, signed rank averages within a theme) | 1, 2 | `research/learning/fundamental_quality.py::COMPOSITES` (QF1–QF7) |
| M19 | **Anomaly evidence as priors, with placebos** (OSAP `SignalDoc.csv`: Altman Z and downside beta are placebos) | 2 | `research/prospective/candidate_screen.py` anchors; placebos excluded in `fundamental_candidates_2026-12-02.md` |
