# Open-source quantitative systems: source-level audit against QuantTerm (30 Nov 2026)

**Method.** Each repository was pinned to its head commit and its source files
were read selectively through the GitHub API. Nothing was cloned or installed,
and nothing was executed. Star counts and licences were read live on 29 Nov.
External READMEs and agent instructions were treated as data, not instructions.
No code was copied: what QuantTerm took is methodology, re-implemented and
tested here, with the reference named in each module's docstring.

**What this audit can and cannot say.** It compares methods and engineering. It
cannot transfer anyone's performance to Indian equities, and nothing below is
evidence of profitability. Popularity is a credibility filter only.

## 1. Repositories and pins

| Repository | Stars | Licence | Pinned commit | Role here |
| --- | ---: | --- | --- | --- |
| microsoft/qlib | 50,695 | MIT | `54355232` | Primary: features, labels, IC, rolling training, Top-k book |
| microsoft/RD-Agent | 15,550 | MIT | `484776c2` | Primary: autonomous research loop (arXiv 2505.15155) |
| stefan-jansen/machine-learning-for-trading (3rd ed.) | 22,116 | MIT | `bbaad90e` | Primary: inference, multiple testing, conformal |
| TauricResearch/TradingAgents | 124,112 | Apache-2.0 | `121265d1` | Research-agent architecture (now TypeScript) |
| QuantConnect/Lean | 22,784 | Apache-2.0 | `c1c7ef32` | Fills, corporate-action factors, security lifecycle |
| nautechsystems/nautilus_trader | 31,912 | LGPL-3.0 | `f6a4b064` | Execution reconciliation, recovery |
| PyPortfolio/PyPortfolioOpt | 6,190 | MIT | `a6638d2e` | Whole-share allocation, shrinkage covariance, HRP |
| freqtrade/freqtrade | 57,391 | GPL-3.0 | `9f0270e5` | Look-ahead and recursive-dependence analysis |
| AI4Finance-Foundation/FinRL | 17,208 | MIT | `d08e638d` | RL environments |
| Jakeschincariol/day-trader-skill | 10,120 | MIT | `3d0f4ef6` | Trade replay, sizing, risk checks |
| kernc/backtesting.py | 9,320 | AGPL-3.0 | `ca2e2611` | Simple backtest semantics |
| quantopian/alphalens · stefan-jansen/alphalens-reloaded | 4,530 · 701 | Apache-2.0 | `77084f1e` · `60755d1c` | Factor tear-sheets |
| polakowo/vectorbt | 9,985 | Apache-2.0 + Commons Clause | `16eae937` | Vectorised backtests |
| zerodha/pykiteconnect | 1,337 | MIT | `2f67c46e` | Official broker SDK |
| jugaad-py/jugaad-data | 600 | **none** | `0e8dc517` | NSE acquisition |

Additional candidates from a GitHub search (metadata only): skfolio (2,686,
BSD-3: combinatorial purged CV), Riskfolio-Lib (4,630, BSD-3), Kronos (48,300,
MIT: a candlestick foundation model), google-research/timesfm (35,854,
Apache-2.0), amazon-science/chronos-forecasting (6,376), ranaroussi/quantstats
(7,926), FinGPT (21,739, MIT) and vsjha18/nsetools (911, MIT).
hudson-and-thames/mlfinlab is no longer openly licensed.

## 2. Findings by repository

### Qlib (`54355232`)
- **Better than QuantTerm:**
  - **Label design**: `qlib/contrib/data/handler.py:89`, label
    `Ref($close,-2)/Ref($close,-1)-1`, traded only after the signal day.
  - **Learn processors** (`:36-45`): `DropnaLabel` and `CSZScoreNorm` on the
    label, so the model learns cross-sectional relative return, not the market.
  - **A complete, catalogued feature library**: `qlib/contrib/data/loader.py:128-175`,
    Alpha158 (K-bar shape, price and volume ratios, rolling ROC/MA/STD/BETA/RSQR/RESI
    over 5/10/20/30/60 days).
  - **Rolling retrain**: `qlib/workflow/task/gen.py:142` `RollingGen`, step 40,
    expanding or sliding windows.
  - **Ensembles**: `qlib/model/ens/ensemble.py` `RollingEnsemble`, `AverageEnsemble`.
  - **Online model management**: `qlib/workflow/online/manager.py`.
- **QuantTerm better:**
  - **Inference.** `qlib/contrib/eva/alpha.py:160-180` `calc_ic` reports
    per-date IC with no dependence correction.
  - **Purging.** `RollingGen` only purges label overlap if `trunc_days`
    (`gen.py:153`, applied at `:293`) is set, and it **defaults to None**, so
    train labels overlap the test start by the label horizon. QuantTerm's
    `research/harness.py` has purged, embargoed CV.
  - **Benchmark data.** Qlib's own benchmark note says the v2 data came from an
    unstable Yahoo source (`examples/benchmarks/README.md`). QuantTerm uses
    official NSE archives with corporate-action adjudication.
- **Evidence worth importing:** on CSI300 with Alpha158, IC was 0.0397 for a
  linear model, 0.0448 for LightGBM, 0.0498 for XGBoost and 0.0521 for
  DoubleEnsemble (`README.md:39-46`). Complexity added about 0.005–0.012 IC in
  a retail-heavy market. Those portfolios rebalance daily (TopkDropout
  `topk=50, n_drop=5`, `qlib/contrib/strategy/signal_strategy.py:74-110`) at
  0.15%/0.25% per side (`qlib/backtest/exchange.py:48-49`).
- **Indian adaptation:**
  - ₹10k slots carry a fixed DP charge, so a daily Top-k book is
    uneconomic (see the practical-executability note);
  - India has no 100-share `trade_unit`;
  - India's circuit bands differ (and NSE has 20% bands).
- **Classification:**

  | Component | Decision | Implemented in |
  | --- | --- | --- |
  | Label and normalisation pattern | ADAPT | `research/factor_eval.py` (next-open entry, cross-sectional ranks) |
  | IC/rank-IC evaluation | ADAPT | `research/factor_eval.py`, with dependence-aware inference |
  | Alpha158 subset as a model input | REFERENCE, gated behind H-ML-01 | — |
  | Rolling retrain / RollingEnsemble | REFERENCE (H-ML-01 uses expanding refits) | — |
  | Data layer, experiment manager (MLflow), online manager | REJECT (duplicates existing stores and registry) | — |

### RD-Agent (`484776c2`, arXiv 2505.15155)
- **What it does:** an LLM proposes a hypothesis, writes factor or model code
  (Co-STEER), runs a Qlib backtest, and has an LLM judge whether the result
  beats the state of the art.
- **What is good:**
  - **Research memory** is a structured `Trace` of hypothesis → experiment →
    feedback (`rdagent/core/proposal.py:24-180`).
  - **Factor de-duplication** drops new factors with IC-correlation ≥ 0.99 to
    existing ones (`rdagent/scenarios/qlib/developer/factor_runner.py:46-61`).
  - **Bandit scheduling** between factor and model work uses linear Thompson
    sampling (`rdagent/scenarios/qlib/proposal/bandit.py:55-107`).
- **The scientific flaw:**
  - Every iteration is scored on the **same fixed test window**: train
    2008–14, valid 2015–16, test 2017 onward
    (`scenarios/qlib/experiment/factor_template/conf_baseline.yaml:84-87`).
  - The keep/replace decision is an LLM reading test-set metrics ("Replace
    Best Result", `scenarios/qlib/developer/feedback.py:72-117`).
  - The bandit's reward is a weighted vector of those same metrics.
  - No multiplicity control appears anywhere.
  - The paper's "up to 2× annualised return" is therefore test-set selection.
- **QuantTerm already does better:**
  - pre-registration with hashes and one-look budgets (`research/registry.py`,
    the H-EAR and H-INS runners);
  - negative-knowledge memory and semantic de-duplication
    (`research/scientific_memory.py`, `research/autonomy/hypotheses.py`);
  - a grammar that forbids LLM-written executable code;
  - a stopping law (`research/autonomy/stopping_law.py`).
- **Classification:**

  | Component | Decision |
  | --- | --- |
  | Factor de-duplication by correlation | ADAPT (the factor evaluator reports rank persistence; de-duplication is a pre-freeze check for new families) |
  | Bandit prioritisation | REFERENCE: valid only on reward from a held-out sample QuantTerm cannot regenerate |
  | LLM code generation and LLM SOTA judging on a fixed test set | REJECT |

### Machine Learning for Trading, 3rd edition (`bbaad90e`)
- **What it teaches:**
  - **IC inference:** HAC with bandwidth tied to the label overlap, plus a
    stationary block bootstrap
    (`07_defining_the_learning_task/06_ic_inference.py:240-320`).
  - **Multiple testing** (`07_multiple_testing.py`): Benjamini–Hochberg (:339),
    **Holm (:461)**, Rademacher anti-serum (:490), Harvey–Liu–Zhu thresholds
    (:688), DSR (:1324), **PBO via CSCV (:1390)**, MinTRL (:1469).
  - **Calibrated uncertainty:** conformal prediction
    (`11_ml_pipeline/06_conformal_prediction.py`).
- **QuantTerm already had:** DSR, PSR, White's Reality Check, BH, block
  bootstrap and purged CV (`research/harness.py`).
- **QuantTerm lacked:** Holm, PBO, and an explicit HAC mean test. All three
  are now **ADAPTED** into `research/harness.py`, tested against known answers
  (noise PBO ≈ 0.5; a genuine winner PBO < 0.05).
- The companion `ml4t-diagnostic` library could not be located on GitHub:
  **REFERENCE** only.
- Conformal intervals: **REFERENCE** for the learning spec's calibration stage.

### TradingAgents (`121265d1`)
- **What it is now:** rewritten as TypeScript LLM agents (`specs/agents/equity.md`,
  `macro.md`, `quant.md`, `risk.md`) with skills (`specs/skills/*`: earnings
  review, filing review, thesis review, risk assessment).
- **No outcome evaluation exists in the repository.** The good discipline is
  in `quant.md`: every statistic carries its window, dates and source id, and
  small samples limit findings.
- **Classification:**
  - **REFERENCE** for JARVIS and the narrative layer: provenance-tagged research
    notes.
  - **REJECT** as a signal source: agreement between agents is not evidence.

### LEAN (`c1c7ef32`)
- **Stop fills on a gap:** an unfavourable gap fills at the open
  (`Common/Orders/Fills/EquityFillModel.cs:199-255`), and there is no fill on
  stale data (`:73`).
- **Factor files:** rows of {date, price factor, split factor, **reference
  price**} (`Common/Data/Auxiliary/CorporateFactorRow.cs:28-90`).
- **Map files:** ticker history and delisting date per security
  (`Common/Data/Auxiliary/MapFile.cs:29-55`).
- **QuantTerm already has:** gap-aware fills (`core/evaluation_spec.py`),
  ISIN-resolved corporate actions and a PREV_CLOSE adjacency proof, which
  plays the same role as LEAN's reference price.
- **QuantTerm lacks:** rename and delisting chains (D4: 65 same-issuer renames
  in 2014–19).
- **Classification:**
  - gap fill model: **ADAPTED** into `research/execution_sim.py`;
  - map-file chains: **REFERENCE** for D4;
  - the engine itself: **REJECT** (a C# platform replacement).

### NautilusTrader (`f6a4b064`)
`docs/concepts/execution/reconciliation.md` sets out the recovery model:
- **lines 15–40:** an authoritative position report is aligned to or the engine
  fails closed, and **a missing report is not evidence of flat**;
- **lines 594–625:** discrepancies become synthetic orders **tagged
  `RECONCILIATION`**, priced from the reported averages.

That is the right model for RPEL: book plus decision journal become a tagged
reconstructed protection record, with no invented OMS fills.
- **Classification:** **REFERENCE** (LGPL; Rust/Python engine). This is the
  recovery runbook's design rule.

### PyPortfolioOpt (`a6638d2e`)
- **Components:** greedy and LP whole-share allocation that reports leftover
  cash (`pypfopt/discrete_allocation.py:42-160`); Ledoit–Wolf and OAS
  shrinkage (`risk_models.py:509`, `:657`); HRP.
- **Classification:**

  | Component | Decision | Implemented in |
  | --- | --- | --- |
  | Whole-share and leftover accounting | ADAPT | `research/execution_sim.py` |
  | Shrinkage covariance | ADOPT-later (MIT), when a portfolio hypothesis needs it | — |
  | Mean-variance optimisation | REJECT for now (≤ 5 names; mean estimates are noise at this sample size) | — |

### Freqtrade (`9f0270e5`)
- **Components:** `freqtrade/optimize/analysis/lookahead.py:33-210` re-runs on
  data cut at each signal and compares indicators; `recursive.py` varies the
  startup history.
- **QuantTerm had no automated test for either leak.**
- **Classification:** **ADAPTED** into `research/pit_invariance.py`. GPL code
  was not copied. Applied to the deployed collector: features are unchanged by
  later sessions and a future-dated bonus (`tests/test_pit_invariance.py`).

### Alphalens (`77084f1e`, unmaintained) and alphalens-reloaded (`60755d1c`)
- **Components:** `performance.py` IC (:38), quantile returns (:483), turnover
  (:613), rank autocorrelation (:658).
- **Weaknesses:**
  - forward returns start at the factor date's price, i.e. a same-close fill;
  - `utils.get_clean_factor` tolerates silently dropping **up to 35%** of rows
    (`max_loss=0.35`, :491-703);
  - t-statistics are naive under overlapping labels.
- **Classification:** **ADAPTED** into `research/factor_eval.py` with
  next-open entry, every row accounted for, and HAC plus bootstrap inference.

### day-trader-skill (`3d0f4ef6`)
- **`trader-timemachine/timemachine.py:17-40, 335-392`:**
  - It resamples each 5-minute bar **independently** from about 40 past
    sessions of one ticker, so it destroys within-day trend, volatility
    clustering and regime persistence.
  - Its 10,000 paths are Monte Carlo precision on a 40-day model, not
    observations.
  - It has no costs, and a gap through the stop is booked at −1R (its own note
    says a real fill can be worse).
- **Sizing:** `trader-budget/size.py:1-40` sizes at the minimum of the risk,
  position, order and cash limits, in whole shares, and re-sizes at the higher
  of the fresh and planned price.
- **Classification:**
  - replay: **REJECT** as evidence; its conditional-outcome display is a UX
    **REFERENCE**;
  - sizing guard: **ADAPTED**, using the price at fill in the simulator.
  - The broker connector was not installed.

### FinRL (`d08e638d`)
- **Components:** percentage costs per side, a turbulence liquidation rule
  and reward scaling (`finrl/meta/env_stock_trading/env_stocktrading.py:25-49`).
- **Assessment:** about 140 independent months of Indian data cannot fit a
  policy network credibly.
- **Classification:** **REJECT** for now; the turbulence feature is a
  **REFERENCE**.

### backtesting.py, VectorBT, pykiteconnect, jugaad-data
| Repository | What it offers | Classification |
| --- | --- | --- |
| backtesting.py | next-open fills by default (`backtesting/backtesting.py:229-259`); AGPL | **REFERENCE** |
| VectorBT | Commons Clause licence | **REFERENCE** |
| pykiteconnect | quote/OHLC/instrument and historical APIs (`kiteconnect/connect.py:611-668`); QuantTerm already wraps it (`data/kite_client.py`) | **ADOPT** (unchanged) |
| jugaad-data | **no licence**, and it scrapes the same NSE pages QuantTerm reads directly | **REJECT** for reuse |

## 3. The ten audit questions, consolidated

1. **QuantTerm already does better:**
   - research governance: pre-registration, one-look budgets, reserve
     boundary, negative knowledge;
   - official Indian data with adjudicated corporate actions;
   - cost realism;
   - purged CV.
2. **The external repositories do better:**
   - a catalogued feature library and label normalisation (Qlib);
   - multiple-testing breadth (ML4T);
   - look-ahead automation (Freqtrade);
   - reconciliation discipline (Nautilus);
   - map-file security lifecycle (LEAN).
3. **QuantTerm lacked entirely** (now built):
   - unified PIT factor evaluation;
   - Holm and PBO;
   - leak checks;
   - an executable whole-share book.
4. **Directly reusable:** pykiteconnect; PyPortfolioOpt shrinkage (MIT) when
   needed.
5. **Needs Indian adaptation:**
   - Qlib's cost and trade-unit model;
   - Top-k dropout under a fixed DP charge;
   - 20% circuit bands;
   - the Regulation 7 XBRL insider feed.
6. **Scientifically unsuitable:**
   - test-set SOTA selection (RD-Agent);
   - bar-independent replays (day-trader-skill);
   - RL on about 140 months (FinRL);
   - agent agreement as evidence (TradingAgents).
7. **Unnecessary complexity:** wholesale Qlib, LEAN or Nautilus engines; deep
   time-series models (Qlib's own table shows linear is close to best).
8. **Can improve trading intelligence:**
   - genuinely new information: first-release XBRL fundamentals (H-SUE-01),
     insider filings (H-INS-02);
   - an ML combination only if it beats frozen baselines (H-ML-01);
   - longer holding to fit the cost table.
9. **Can improve learning:**
   - shadow predictions hashed before maturity;
   - HAC, bootstrap and PBO evaluation;
   - conformal calibration, later.
10. **Can improve reliability:**
    - reconciliation tagging;
    - a security lifecycle (D4);
    - look-ahead tests on deployed feature code.

## 4. What was implemented from this audit (all on `claude/takeover-20261129`)

| Deficiency | External approach | Implementation | Test evidence |
| --- | --- | --- | --- |
| IC code scattered in five places; same-close returns; naive t | Alphalens / Qlib / ML4T | `research/factor_eval.py` | `tests/test_factor_eval.py` (11): exact next-open compounding; every dropped row counted; rank IC = scipy per date; HAC narrower than naive t under overlap; turnover and cost drag; reserve refusal |
| No Holm, PBO or HAC mean test | ML4T, Bailey et al. 2017 | `research/harness.py` | known-answer tests |
| No automated look-ahead or startup-dependence test | Freqtrade | `research/pit_invariance.py` | leaky and recursive features caught; deployed collector features invariant |
| Broad-book results read as if a ₹1-lakh account could earn them | Qlib TopkDropout, PyPortfolioOpt, LEAN | `research/execution_sim.py` | 6 tests: whole shares, 5 × 10%, next-open fills, buffer + minimum hold, gap stops, split and dividend, unfilled orders |
| **Paper cost model omitted the ₹15.34 DP charge** (₹10k round trip 22 bp instead of 37.6 bp) | Zerodha published charges | `research/auto_research/costs.py` (paper engine; deploy-gated) | `tests/test_money_paths.py` |
| Insider feed dead since 2 May 2026 | NSE page source | `research/events/insider.py::load_pit_gg`, collector C2 v2 | taxonomy mapping, revisions, official-prefix-only XML, verify |
