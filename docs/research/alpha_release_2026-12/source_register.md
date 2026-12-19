# Research source register (103 sources)

No code or data was copied from any source. ADOPTED means the idea was implemented here from scratch. Licences and paper details are recorded from the compiler's knowledge and were not re-read online in this session: check the licence before reusing any code.

Decisions: 22 ADOPTED (idea, own code), 11 DEFERRED (needs data), 33 PARTLY ADOPTED, 37 REJECTED

| # | Source | Kind | Licence / venue | Mechanism | Decision | Reason |
|---|---|---|---|---|---|---|
| 1 | microsoft/qlib | repo | MIT | point-in-time factor panels, rolling retraining, IC-based evaluation | ADOPTED (idea, own code) | panel + rank-IC evaluation in research/alpha_lab; no code reused |
| 2 | freqtrade/freqtrade | repo | GPL-3.0 | dry-run trading loop, protections that pause a failing pair | PARTLY ADOPTED | pause/suspend idea in product/adaptive/monitor.py; GPL code not usable here |
| 3 | freqtrade/freqai | repo | GPL-3.0 | periodic retraining with outlier detection on live features | PARTLY ADOPTED | abnormal-input safety stop; code not reused (GPL) |
| 4 | polakowo/vectorbt | repo | Apache-2.0 + Commons Clause | vectorised parameter sweeps | REJECTED | sweeps without trial accounting inflate false discoveries; licence restricts selling |
| 5 | mementum/backtrader | repo | GPL-3.0 | event-driven backtest with broker simulation | REJECTED | the product already has one production simulator; a second engine would diverge |
| 6 | quantopian/zipline | repo | Apache-2.0 | event-driven backtest, pipeline API | REJECTED | unmaintained; US calendar and bundle model do not fit NSE data |
| 7 | stefan-jansen/zipline-reloaded | repo | Apache-2.0 | maintained zipline fork | REJECTED | same reason as zipline |
| 8 | quantopian/alphalens | repo | Apache-2.0 | factor tear sheet: IC by horizon, quantile spreads, turnover | ADOPTED (idea, own code) | quantile spread, IC and turnover reported per trial in research/alpha_lab/evaluate.py |
| 9 | quantopian/pyfolio | repo | Apache-2.0 | performance and drawdown tear sheets | PARTLY ADOPTED | drawdown and by-year tables in replay reports |
| 10 | quantopian/empyrical | repo | Apache-2.0 | risk and performance statistics | REJECTED | statistics implemented locally with explicit effective sample size |
| 11 | ranaroussi/quantstats | repo | Apache-2.0 | portfolio analytics reports | REJECTED | presentation only; adds no evidence |
| 12 | QuantConnect/Lean | repo | Apache-2.0 | multi-asset engine with realistic fill and fee models | PARTLY ADOPTED | fee/slippage modelling by order type compared with core/costs.py; engine not adopted |
| 13 | nautechsystems/nautilus_trader | repo | LGPL-3.0 | high-fidelity event engine, same code for backtest and live | PARTLY ADOPTED | principle adopted: replay runs the production scanner and simulator (research/replay) |
| 14 | AI4Finance-Foundation/FinRL | repo | MIT | deep reinforcement learning for allocation | REJECTED | sample sizes here cannot support RL; high false-discovery risk |
| 15 | tensortrade-org/tensortrade | repo | Apache-2.0 | RL trading environments | REJECTED | same reason as FinRL |
| 16 | online-ml/river | repo | BSD-3-Clause | online learning and concept-drift detectors (ADWIN, Page-Hinkley) | ADOPTED (idea, own code) | drift detection logic re-implemented in product/adaptive/ranker.py |
| 17 | scikit-multiflow | repo | BSD-3-Clause | stream learning, drift detectors | REJECTED | superseded by river; ideas already covered |
| 18 | deepcharles/ruptures | repo | BSD-2-Clause | offline change-point detection | REJECTED | offline segmentation uses future data; only online detection is admissible |
| 19 | hmmlearn/hmmlearn | repo | BSD-3-Clause | hidden Markov regime models | REJECTED | regimes fitted in-sample are unstable; simple trend/volatility regime used instead |
| 20 | bashtage/arch | repo | NCSA | GARCH volatility, bootstrap, SPA/StepM/MCS multiple-testing tools | PARTLY ADOPTED | stationary-bootstrap and reality-check ideas inform the deflated bar; library not required |
| 21 | statsmodels/statsmodels | repo | BSD-3-Clause | HAC standard errors | ADOPTED (idea, own code) | Newey-West style standard errors implemented in evaluation code |
| 22 | scikit-learn/scikit-learn | repo | BSD-3-Clause | ridge, logistic, gradient boosting, isotonic calibration | ADOPTED (idea, own code) | used as a dependency for the ranking and fill models |
| 23 | microsoft/LightGBM | repo | MIT | gradient boosting, LambdaRank | PARTLY ADOPTED | boosting tested in research/replay/predict.py; no profit skill out of sample, not deployed |
| 24 | dmlc/xgboost | repo | Apache-2.0 | gradient boosting | REJECTED | duplicate of the boosting test above |
| 25 | catboost/catboost | repo | Apache-2.0 | ordered boosting | REJECTED | duplicate of the boosting test above |
| 26 | hudson-and-thames/mlfinlab | repo | proprietary (formerly BSD) | triple-barrier labels, purged CV, fractional differencing | PARTLY ADOPTED | ideas taken from the book, not the library (licence) |
| 27 | sam31415/timeseriescv | repo | MIT | purged and embargoed cross-validation splits | ADOPTED (idea, own code) | embargo of the holding horizon between train and test in predict.py |
| 28 | rsheftel/pandas_market_calendars | repo | MIT | exchange calendars | REJECTED | the calendar comes from the sessions actually present in official data |
| 29 | twopirllc/pandas-ta | repo | MIT | technical indicator library | REJECTED | the scanner's indicators are the reference; a second set would not match production |
| 30 | TA-Lib/ta-lib-python | repo | BSD-2-Clause | technical indicators | REJECTED | same reason as pandas-ta |
| 31 | robertmartin8/PyPortfolioOpt | repo | MIT | mean-variance, HRP, shrinkage covariance | PARTLY ADOPTED | shrinkage idea noted for correlation estimates; optimiser not needed for five equal-risk slots |
| 32 | dcajasn/Riskfolio-Lib | repo | BSD-3-Clause | risk-parity and CVaR optimisation | REJECTED | optimisation over five slots overfits; fixed risk per trade kept |
| 33 | cvxgrp/cvxportfolio | repo | GPL-3.0 (earlier Apache-2.0) | multi-period optimisation with transaction costs | REJECTED | cost-aware idea already enforced by net-of-cost evaluation |
| 34 | pmorissette/bt | repo | MIT | tree-structured backtests | REJECTED | no fit with the scanner pipeline |
| 35 | kernc/backtesting.py | repo | AGPL-3.0 | simple backtests with optimiser | REJECTED | licence and in-sample optimisation |
| 36 | jesse-ai/jesse | repo | MIT | crypto strategy framework | REJECTED | crypto market structure; nothing transferable beyond what Freqtrade shows |
| 37 | hummingbot/hummingbot | repo | Apache-2.0 | market making and execution connectors | REJECTED | live execution is permanently locked here |
| 38 | ccxt/ccxt | repo | MIT | exchange connectivity | REJECTED | live execution locked; not Indian equities |
| 39 | zerodha/pykiteconnect | repo | MIT | Kite Connect client | ADOPTED (idea, own code) | already the read-only broker client |
| 40 | upstox/upstox-python | repo | MIT | Upstox API client | ADOPTED (idea, own code) | historical acquisition source for this release |
| 41 | ranaroussi/yfinance | repo | Apache-2.0 | Yahoo data access | REJECTED | source terms do not permit this use; barred by data/source_permissions.py |
| 42 | jugaad-py/jugaad-data | repo | MIT | NSE website downloads | REJECTED | relies on scraping pages whose terms are unresolved |
| 43 | NSEDownload / nsepy family | repo | various | NSE scraping helpers | REJECTED | same reason as jugaad-data |
| 44 | vollib/py_vollib | repo | MIT | Black-Scholes prices and Greeks | PARTLY ADOPTED | Greeks implemented directly in product/book_risk.py and tested against textbook values |
| 45 | lballabio/QuantLib | repo | BSD-3-Clause (modified) | derivatives pricing | REJECTED | far more than display-only index Greeks need |
| 46 | goldmansachs/gs-quant | repo | Apache-2.0 | risk and pricing toolkit | REJECTED | requires a proprietary backend |
| 47 | man-group/arctic / ArcticDB | repo | BSL-1.1 | time-series store | REJECTED | parquet files with manifests are enough at this scale |
| 48 | duckdb/duckdb | repo | MIT | analytical SQL over parquet | DEFERRED (needs data) | useful if the panel outgrows memory; not needed yet |
| 49 | pola-rs/polars | repo | MIT | fast dataframes | DEFERRED (needs data) | same as duckdb |
| 50 | optuna/optuna | repo | MIT | hyper-parameter search | REJECTED | unbounded search multiplies trials; the lab uses a fixed, counted budget |
| 51 | mlflow/mlflow | repo | Apache-2.0 | experiment tracking | PARTLY ADOPTED | idea adopted as research/allocator.py experiment memory with duplicate blocking |
| 52 | iterative/dvc | repo | Apache-2.0 | data versioning | PARTLY ADOPTED | hash manifests for every dataset and report |
| 53 | great-expectations/great_expectations | repo | Apache-2.0 | data validation gates | PARTLY ADOPTED | validation gate per dataset in data/sufficiency.py |
| 54 | pandera-dev/pandera | repo | MIT | dataframe schema checks | REJECTED | explicit checks are simpler than a new dependency |
| 55 | SeldonIO/alibi-detect | repo | BSL-1.1 | drift and outlier detection | REJECTED | licence; simple detectors suffice |
| 56 | evidentlyai/evidently | repo | Apache-2.0 | model monitoring reports | PARTLY ADOPTED | calibration and drift shown on the desk scorecard |
| 57 | mlcourse / scikit-garden quantile forests | repo | BSD-3-Clause | quantile regression forests for intervals | REJECTED | bootstrap intervals over sessions are more honest with clustered trades |
| 58 | valeman/awesome-conformal-prediction | repo | CC0 | conformal intervals under drift | DEFERRED (needs data) | worth testing once forward sessions exist |
| 59 | stefan-jansen/machine-learning-for-trading | repo | MIT (code) | worked examples of factor research | PARTLY ADOPTED | used as a checklist of pitfalls |
| 60 | firmai/financial-machine-learning | repo | list | curated list of tools | REJECTED | index only |
| 61 | wilsonfreitas/awesome-quant | repo | list | curated list of tools | REJECTED | index only; used to find candidates for this register |
| 62 | Jegadeesh & Titman 1993 | paper | J. Finance | 12-1 month momentum | ADOPTED (idea, own code) | registered lead ALR-L1 ranks scanner candidates by 12-1 momentum; forward test pending |
| 63 | Jegadeesh 1990; Lehmann 1990 | paper | J. Finance; QJE | short-term reversal | PARTLY ADOPTED | tested in alpha lab; did not survive costs on window B |
| 64 | George & Hwang 2004 | paper | J. Finance | nearness to the 52-week high | PARTLY ADOPTED | feature high_252; no standalone edge after costs |
| 65 | Moskowitz, Ooi & Pedersen 2012 | paper | JFE | time-series momentum | PARTLY ADOPTED | tested as trend features; failed window B |
| 66 | Asness, Moskowitz & Pedersen 2013 | paper | J. Finance | value and momentum everywhere | DEFERRED (needs data) | value needs point-in-time fundamentals (missing) |
| 67 | Daniel & Moskowitz 2016 | paper | JFE | momentum crashes after market declines | ADOPTED (idea, own code) | market-state context in the ranker; 2019 and 2025 losses of the lead reported |
| 68 | Barroso & Santa-Clara 2015 | paper | JFE | volatility-scaled momentum | PARTLY ADOPTED | volatility regime reduces influence; scaling of size not adopted (risk is fixed per trade) |
| 69 | Ang, Hodrick, Xing & Zhang 2006 | paper | J. Finance | low idiosyncratic volatility | PARTLY ADOPTED | feature low_vol_60; failed window B |
| 70 | Frazzini & Pedersen 2014 | paper | JFE | betting against beta | REJECTED | needs leverage and shorting; not executable in the cash paper book |
| 71 | Amihud 2002 | paper | J. Financial Markets | illiquidity premium | PARTLY ADOPTED | liquidity used as an eligibility filter, not a signal |
| 72 | Gervais, Kaniel & Mingelgrin 2001 | paper | J. Finance | high-volume return premium | PARTLY ADOPTED | volume-surge features tested; failed after costs |
| 73 | Lee & Swaminathan 2000 | paper | J. Finance | volume and momentum interaction | PARTLY ADOPTED | interaction terms tested; failed window B |
| 74 | Bernard & Thomas 1989 | paper | J. Accounting Research | post-earnings-announcement drift | DEFERRED (needs data) | needs dated results announcements (quarantined dataset) |
| 75 | Chan, Jegadeesh & Lakonishok 1996 | paper | J. Finance | earnings momentum | DEFERRED (needs data) | same data need |
| 76 | Hou, Xue & Zhang 2020 | paper | RFS | most published anomalies fail replication | ADOPTED (idea, own code) | prior for the allocator: low survival chance per family, lowered after each failure |
| 77 | Harvey, Liu & Zhu 2016 | paper | RFS | t-statistic hurdle near 3 under multiple testing | ADOPTED (idea, own code) | window-A bar and trial counting in the alpha lab |
| 78 | McLean & Pontiff 2016 | paper | J. Finance | anomaly decay after publication | ADOPTED (idea, own code) | expected value in the allocator is discounted |
| 79 | Bailey & López de Prado 2014 | paper | J. Portfolio Management | deflated Sharpe ratio | ADOPTED (idea, own code) | best_trial_deflated_sharpe in research/alpha_lab |
| 80 | Bailey, Borwein, López de Prado & Zhu 2017 | paper | J. Computational Finance | probability of backtest overfitting | PARTLY ADOPTED | design/test split with one pre-registered choice instead of CSCV |
| 81 | White 2000 | paper | Econometrica | reality check for data snooping | PARTLY ADOPTED | family-wise bar; full bootstrap not run |
| 82 | Hansen 2005 | paper | JBES | superior predictive ability test | PARTLY ADOPTED | same as White |
| 83 | Romano & Wolf 2005 | paper | Econometrica | stepwise multiple testing | DEFERRED (needs data) | useful when more than a handful of candidates survive window A |
| 84 | Benjamini & Hochberg 1995 | paper | JRSS B | false discovery rate | ADOPTED (idea, own code) | false-discovery accounting in the scorecard |
| 85 | López de Prado 2018, Advances in Financial ML | book | Wiley | purging, embargo, triple barrier, meta-labelling | PARTLY ADOPTED | embargo and barrier outcomes adopted; meta-labelling tested as profit probability and failed |
| 86 | Politis & Romano 1994 | paper | JASA | stationary bootstrap | PARTLY ADOPTED | session-block resampling for intervals |
| 87 | Newey & West 1987 | paper | Econometrica | HAC covariance | ADOPTED (idea, own code) | overlap-robust standard errors |
| 88 | Gama et al. 2014 | paper | ACM Computing Surveys | survey of concept-drift adaptation | ADOPTED (idea, own code) | detect, reduce, roll back design of the adaptive lane |
| 89 | Bifet & Gavaldà 2007 | paper | SDM | ADWIN adaptive windowing | PARTLY ADOPTED | multi-horizon learners with a champion instead of one adaptive window |
| 90 | Page 1954 | paper | Biometrika | CUSUM change detection | ADOPTED (idea, own code) | break detector on rolling ranking skill |
| 91 | Cesa-Bianchi & Lugosi 2006 | book | Cambridge | prediction with expert advice | ADOPTED (idea, own code) | champion selection among learners by recent loss |
| 92 | Herbster & Warmuth 1998 | paper | Machine Learning | tracking the best expert (fixed share) | PARTLY ADOPTED | switching between short, medium and long learners |
| 93 | Platt 1999; Zadrozny & Elkan 2002 | paper | ALSC; KDD | probability calibration | ADOPTED (idea, own code) | fill model calibration gap reported; probabilities hidden when uncalibrated |
| 94 | Gneiting & Raftery 2007 | paper | JASA | proper scoring rules | ADOPTED (idea, own code) | Brier and log-loss skill against the base rate |
| 95 | Kelly 1956; Thorp 2006 | paper | Bell System Tech. J. | growth-optimal sizing | REJECTED | needs a known edge; none is proven, so risk stays fixed and small |
| 96 | Almgren & Chriss 2000 | paper | J. Risk | execution cost and market impact | PARTLY ADOPTED | impact ignored at paper size; noted as a limitation |
| 97 | Kyle 1985 | paper | Econometrica | price impact of order flow | DEFERRED (needs data) | needs order-book data (unavailable) |
| 98 | Easley, López de Prado & O'Hara 2012 | paper | RFS | VPIN flow toxicity | DEFERRED (needs data) | needs tick data (unavailable) |
| 99 | Carr & Wu 2009 | paper | RFS | variance risk premium | DEFERRED (needs data) | needs option-chain history (missing): OPTIONS-VRP in the queue |
| 100 | Bollerslev, Tauchen & Zhou 2009 | paper | RFS | VRP predicts index returns | DEFERRED (needs data) | same data need |
| 101 | Gu, Kelly & Xiu 2020 | paper | RFS | machine learning in asset pricing | PARTLY ADOPTED | tree and linear rankers compared; linear wins at this sample size |
| 102 | SEBI study on F&O traders, 2023-24 | report | SEBI | most individual F&O traders lose money after costs | ADOPTED (idea, own code) | index F&O stays secondary and capped; stock F&O analysis-only |
| 103 | NSE bhavcopy and delivery reports | data | NSE terms | official daily prices and delivery volume | PARTLY ADOPTED | prices held via permitted source; delivery volume missing (queue: DELIVERY-DIVERGENCE) |
