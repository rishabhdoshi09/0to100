"""Research source register for the Alpha Discovery release: what was considered, and why it was adopted or not.

    PYTHONPATH=. python scripts/build_source_register.py

Writes docs/research/alpha_release_2026-12/source_register.{json,md}. No code or data was copied from any source:
ADOPTED means the idea was implemented from scratch here; licences are listed so that any future code reuse is checked first.
Licences and paper details are recorded from the compiler's knowledge and were NOT re-read online in this session.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12"
A, P, R, D = "ADOPTED (idea, own code)", "PARTLY ADOPTED", "REJECTED", "DEFERRED (needs data)"

# (name, kind, licence or venue, mechanism, decision, reason / where it lives)
S = [
    # --- open-source repositories ---
    ("microsoft/qlib", "repo", "MIT", "point-in-time factor panels, rolling retraining, IC-based evaluation", A, "panel + rank-IC evaluation in research/alpha_lab; no code reused"),
    ("freqtrade/freqtrade", "repo", "GPL-3.0", "dry-run trading loop, protections that pause a failing pair", P, "pause/suspend idea in product/adaptive/monitor.py; GPL code not usable here"),
    ("freqtrade/freqai", "repo", "GPL-3.0", "periodic retraining with outlier detection on live features", P, "abnormal-input safety stop; code not reused (GPL)"),
    ("polakowo/vectorbt", "repo", "Apache-2.0 + Commons Clause", "vectorised parameter sweeps", R, "sweeps without trial accounting inflate false discoveries; licence restricts selling"),
    ("mementum/backtrader", "repo", "GPL-3.0", "event-driven backtest with broker simulation", R, "the product already has one production simulator; a second engine would diverge"),
    ("quantopian/zipline", "repo", "Apache-2.0", "event-driven backtest, pipeline API", R, "unmaintained; US calendar and bundle model do not fit NSE data"),
    ("stefan-jansen/zipline-reloaded", "repo", "Apache-2.0", "maintained zipline fork", R, "same reason as zipline"),
    ("quantopian/alphalens", "repo", "Apache-2.0", "factor tear sheet: IC by horizon, quantile spreads, turnover", A, "quantile spread, IC and turnover reported per trial in research/alpha_lab/evaluate.py"),
    ("quantopian/pyfolio", "repo", "Apache-2.0", "performance and drawdown tear sheets", P, "drawdown and by-year tables in replay reports"),
    ("quantopian/empyrical", "repo", "Apache-2.0", "risk and performance statistics", R, "statistics implemented locally with explicit effective sample size"),
    ("ranaroussi/quantstats", "repo", "Apache-2.0", "portfolio analytics reports", R, "presentation only; adds no evidence"),
    ("QuantConnect/Lean", "repo", "Apache-2.0", "multi-asset engine with realistic fill and fee models", P, "fee/slippage modelling by order type compared with core/costs.py; engine not adopted"),
    ("nautechsystems/nautilus_trader", "repo", "LGPL-3.0", "high-fidelity event engine, same code for backtest and live", P, "principle adopted: replay runs the production scanner and simulator (research/replay)"),
    ("AI4Finance-Foundation/FinRL", "repo", "MIT", "deep reinforcement learning for allocation", R, "sample sizes here cannot support RL; high false-discovery risk"),
    ("tensortrade-org/tensortrade", "repo", "Apache-2.0", "RL trading environments", R, "same reason as FinRL"),
    ("online-ml/river", "repo", "BSD-3-Clause", "online learning and concept-drift detectors (ADWIN, Page-Hinkley)", A, "drift detection logic re-implemented in product/adaptive/ranker.py"),
    ("scikit-multiflow", "repo", "BSD-3-Clause", "stream learning, drift detectors", R, "superseded by river; ideas already covered"),
    ("deepcharles/ruptures", "repo", "BSD-2-Clause", "offline change-point detection", R, "offline segmentation uses future data; only online detection is admissible"),
    ("hmmlearn/hmmlearn", "repo", "BSD-3-Clause", "hidden Markov regime models", R, "regimes fitted in-sample are unstable; simple trend/volatility regime used instead"),
    ("bashtage/arch", "repo", "NCSA", "GARCH volatility, bootstrap, SPA/StepM/MCS multiple-testing tools", P, "stationary-bootstrap and reality-check ideas inform the deflated bar; library not required"),
    ("statsmodels/statsmodels", "repo", "BSD-3-Clause", "HAC standard errors", A, "Newey-West style standard errors implemented in evaluation code"),
    ("scikit-learn/scikit-learn", "repo", "BSD-3-Clause", "ridge, logistic, gradient boosting, isotonic calibration", A, "used as a dependency for the ranking and fill models"),
    ("microsoft/LightGBM", "repo", "MIT", "gradient boosting, LambdaRank", P, "boosting tested in research/replay/predict.py; no profit skill out of sample, not deployed"),
    ("dmlc/xgboost", "repo", "Apache-2.0", "gradient boosting", R, "duplicate of the boosting test above"),
    ("catboost/catboost", "repo", "Apache-2.0", "ordered boosting", R, "duplicate of the boosting test above"),
    ("hudson-and-thames/mlfinlab", "repo", "proprietary (formerly BSD)", "triple-barrier labels, purged CV, fractional differencing", P, "ideas taken from the book, not the library (licence)"),
    ("sam31415/timeseriescv", "repo", "MIT", "purged and embargoed cross-validation splits", A, "embargo of the holding horizon between train and test in predict.py"),
    ("rsheftel/pandas_market_calendars", "repo", "MIT", "exchange calendars", R, "the calendar comes from the sessions actually present in official data"),
    ("twopirllc/pandas-ta", "repo", "MIT", "technical indicator library", R, "the scanner's indicators are the reference; a second set would not match production"),
    ("TA-Lib/ta-lib-python", "repo", "BSD-2-Clause", "technical indicators", R, "same reason as pandas-ta"),
    ("robertmartin8/PyPortfolioOpt", "repo", "MIT", "mean-variance, HRP, shrinkage covariance", P, "shrinkage idea noted for correlation estimates; optimiser not needed for five equal-risk slots"),
    ("dcajasn/Riskfolio-Lib", "repo", "BSD-3-Clause", "risk-parity and CVaR optimisation", R, "optimisation over five slots overfits; fixed risk per trade kept"),
    ("cvxgrp/cvxportfolio", "repo", "GPL-3.0 (earlier Apache-2.0)", "multi-period optimisation with transaction costs", R, "cost-aware idea already enforced by net-of-cost evaluation"),
    ("pmorissette/bt", "repo", "MIT", "tree-structured backtests", R, "no fit with the scanner pipeline"),
    ("kernc/backtesting.py", "repo", "AGPL-3.0", "simple backtests with optimiser", R, "licence and in-sample optimisation"),
    ("jesse-ai/jesse", "repo", "MIT", "crypto strategy framework", R, "crypto market structure; nothing transferable beyond what Freqtrade shows"),
    ("hummingbot/hummingbot", "repo", "Apache-2.0", "market making and execution connectors", R, "live execution is permanently locked here"),
    ("ccxt/ccxt", "repo", "MIT", "exchange connectivity", R, "live execution locked; not Indian equities"),
    ("zerodha/pykiteconnect", "repo", "MIT", "Kite Connect client", A, "already the read-only broker client"),
    ("upstox/upstox-python", "repo", "MIT", "Upstox API client", A, "historical acquisition source for this release"),
    ("ranaroussi/yfinance", "repo", "Apache-2.0", "Yahoo data access", R, "source terms do not permit this use; barred by data/source_permissions.py"),
    ("jugaad-py/jugaad-data", "repo", "MIT", "NSE website downloads", R, "relies on scraping pages whose terms are unresolved"),
    ("NSEDownload / nsepy family", "repo", "various", "NSE scraping helpers", R, "same reason as jugaad-data"),
    ("vollib/py_vollib", "repo", "MIT", "Black-Scholes prices and Greeks", P, "Greeks implemented directly in product/book_risk.py and tested against textbook values"),
    ("lballabio/QuantLib", "repo", "BSD-3-Clause (modified)", "derivatives pricing", R, "far more than display-only index Greeks need"),
    ("goldmansachs/gs-quant", "repo", "Apache-2.0", "risk and pricing toolkit", R, "requires a proprietary backend"),
    ("man-group/arctic / ArcticDB", "repo", "BSL-1.1", "time-series store", R, "parquet files with manifests are enough at this scale"),
    ("duckdb/duckdb", "repo", "MIT", "analytical SQL over parquet", D, "useful if the panel outgrows memory; not needed yet"),
    ("pola-rs/polars", "repo", "MIT", "fast dataframes", D, "same as duckdb"),
    ("optuna/optuna", "repo", "MIT", "hyper-parameter search", R, "unbounded search multiplies trials; the lab uses a fixed, counted budget"),
    ("mlflow/mlflow", "repo", "Apache-2.0", "experiment tracking", P, "idea adopted as research/allocator.py experiment memory with duplicate blocking"),
    ("iterative/dvc", "repo", "Apache-2.0", "data versioning", P, "hash manifests for every dataset and report"),
    ("great-expectations/great_expectations", "repo", "Apache-2.0", "data validation gates", P, "validation gate per dataset in data/sufficiency.py"),
    ("pandera-dev/pandera", "repo", "MIT", "dataframe schema checks", R, "explicit checks are simpler than a new dependency"),
    ("SeldonIO/alibi-detect", "repo", "BSL-1.1", "drift and outlier detection", R, "licence; simple detectors suffice"),
    ("evidentlyai/evidently", "repo", "Apache-2.0", "model monitoring reports", P, "calibration and drift shown on the desk scorecard"),
    ("mlcourse / scikit-garden quantile forests", "repo", "BSD-3-Clause", "quantile regression forests for intervals", R, "bootstrap intervals over sessions are more honest with clustered trades"),
    ("valeman/awesome-conformal-prediction", "repo", "CC0", "conformal intervals under drift", D, "worth testing once forward sessions exist"),
    ("stefan-jansen/machine-learning-for-trading", "repo", "MIT (code)", "worked examples of factor research", P, "used as a checklist of pitfalls"),
    ("firmai/financial-machine-learning", "repo", "list", "curated list of tools", R, "index only"),
    ("wilsonfreitas/awesome-quant", "repo", "list", "curated list of tools", R, "index only; used to find candidates for this register"),
    # --- papers and books ---
    ("Jegadeesh & Titman 1993", "paper", "J. Finance", "12-1 month momentum", A, "registered lead ALR-L1 ranks scanner candidates by 12-1 momentum; forward test pending"),
    ("Jegadeesh 1990; Lehmann 1990", "paper", "J. Finance; QJE", "short-term reversal", P, "tested in alpha lab; did not survive costs on window B"),
    ("George & Hwang 2004", "paper", "J. Finance", "nearness to the 52-week high", P, "feature high_252; no standalone edge after costs"),
    ("Moskowitz, Ooi & Pedersen 2012", "paper", "JFE", "time-series momentum", P, "tested as trend features; failed window B"),
    ("Asness, Moskowitz & Pedersen 2013", "paper", "J. Finance", "value and momentum everywhere", D, "value needs point-in-time fundamentals (missing)"),
    ("Daniel & Moskowitz 2016", "paper", "JFE", "momentum crashes after market declines", A, "market-state context in the ranker; 2019 and 2025 losses of the lead reported"),
    ("Barroso & Santa-Clara 2015", "paper", "JFE", "volatility-scaled momentum", P, "volatility regime reduces influence; scaling of size not adopted (risk is fixed per trade)"),
    ("Ang, Hodrick, Xing & Zhang 2006", "paper", "J. Finance", "low idiosyncratic volatility", P, "feature low_vol_60; failed window B"),
    ("Frazzini & Pedersen 2014", "paper", "JFE", "betting against beta", R, "needs leverage and shorting; not executable in the cash paper book"),
    ("Amihud 2002", "paper", "J. Financial Markets", "illiquidity premium", P, "liquidity used as an eligibility filter, not a signal"),
    ("Gervais, Kaniel & Mingelgrin 2001", "paper", "J. Finance", "high-volume return premium", P, "volume-surge features tested; failed after costs"),
    ("Lee & Swaminathan 2000", "paper", "J. Finance", "volume and momentum interaction", P, "interaction terms tested; failed window B"),
    ("Bernard & Thomas 1989", "paper", "J. Accounting Research", "post-earnings-announcement drift", D, "needs dated results announcements (quarantined dataset)"),
    ("Chan, Jegadeesh & Lakonishok 1996", "paper", "J. Finance", "earnings momentum", D, "same data need"),
    ("Hou, Xue & Zhang 2020", "paper", "RFS", "most published anomalies fail replication", A, "prior for the allocator: low survival chance per family, lowered after each failure"),
    ("Harvey, Liu & Zhu 2016", "paper", "RFS", "t-statistic hurdle near 3 under multiple testing", A, "window-A bar and trial counting in the alpha lab"),
    ("McLean & Pontiff 2016", "paper", "J. Finance", "anomaly decay after publication", A, "expected value in the allocator is discounted"),
    ("Bailey & López de Prado 2014", "paper", "J. Portfolio Management", "deflated Sharpe ratio", A, "best_trial_deflated_sharpe in research/alpha_lab"),
    ("Bailey, Borwein, López de Prado & Zhu 2017", "paper", "J. Computational Finance", "probability of backtest overfitting", P, "design/test split with one pre-registered choice instead of CSCV"),
    ("White 2000", "paper", "Econometrica", "reality check for data snooping", P, "family-wise bar; full bootstrap not run"),
    ("Hansen 2005", "paper", "JBES", "superior predictive ability test", P, "same as White"),
    ("Romano & Wolf 2005", "paper", "Econometrica", "stepwise multiple testing", D, "useful when more than a handful of candidates survive window A"),
    ("Benjamini & Hochberg 1995", "paper", "JRSS B", "false discovery rate", A, "false-discovery accounting in the scorecard"),
    ("López de Prado 2018, Advances in Financial ML", "book", "Wiley", "purging, embargo, triple barrier, meta-labelling", P, "embargo and barrier outcomes adopted; meta-labelling tested as profit probability and failed"),
    ("Politis & Romano 1994", "paper", "JASA", "stationary bootstrap", P, "session-block resampling for intervals"),
    ("Newey & West 1987", "paper", "Econometrica", "HAC covariance", A, "overlap-robust standard errors"),
    ("Gama et al. 2014", "paper", "ACM Computing Surveys", "survey of concept-drift adaptation", A, "detect, reduce, roll back design of the adaptive lane"),
    ("Bifet & Gavaldà 2007", "paper", "SDM", "ADWIN adaptive windowing", P, "multi-horizon learners with a champion instead of one adaptive window"),
    ("Page 1954", "paper", "Biometrika", "CUSUM change detection", A, "break detector on rolling ranking skill"),
    ("Cesa-Bianchi & Lugosi 2006", "book", "Cambridge", "prediction with expert advice", A, "champion selection among learners by recent loss"),
    ("Herbster & Warmuth 1998", "paper", "Machine Learning", "tracking the best expert (fixed share)", P, "switching between short, medium and long learners"),
    ("Platt 1999; Zadrozny & Elkan 2002", "paper", "ALSC; KDD", "probability calibration", A, "fill model calibration gap reported; probabilities hidden when uncalibrated"),
    ("Gneiting & Raftery 2007", "paper", "JASA", "proper scoring rules", A, "Brier and log-loss skill against the base rate"),
    ("Kelly 1956; Thorp 2006", "paper", "Bell System Tech. J.", "growth-optimal sizing", R, "needs a known edge; none is proven, so risk stays fixed and small"),
    ("Almgren & Chriss 2000", "paper", "J. Risk", "execution cost and market impact", P, "impact ignored at paper size; noted as a limitation"),
    ("Kyle 1985", "paper", "Econometrica", "price impact of order flow", D, "needs order-book data (unavailable)"),
    ("Easley, López de Prado & O'Hara 2012", "paper", "RFS", "VPIN flow toxicity", D, "needs tick data (unavailable)"),
    ("Carr & Wu 2009", "paper", "RFS", "variance risk premium", D, "needs option-chain history (missing): OPTIONS-VRP in the queue"),
    ("Bollerslev, Tauchen & Zhou 2009", "paper", "RFS", "VRP predicts index returns", D, "same data need"),
    ("Gu, Kelly & Xiu 2020", "paper", "RFS", "machine learning in asset pricing", P, "tree and linear rankers compared; linear wins at this sample size"),
    ("SEBI study on F&O traders, 2023-24", "report", "SEBI", "most individual F&O traders lose money after costs", A, "index F&O stays secondary and capped; stock F&O analysis-only"),
    ("NSE bhavcopy and delivery reports", "data", "NSE terms", "official daily prices and delivery volume", P, "prices held via permitted source; delivery volume missing (queue: DELIVERY-DIVERGENCE)"),
]


def main() -> int:
    rows = [{"n": i + 1, "source": n, "kind": k, "licence_or_venue": lic, "mechanism": m, "decision": d, "reason": r}
            for i, (n, k, lic, m, d, r) in enumerate(S)]
    assert len(rows) >= 100 and len({r["source"] for r in rows}) == len(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    OUT.mkdir(parents=True, exist_ok=True)
    note = ("No code or data was copied from any source. ADOPTED means the idea was implemented here from scratch. Licences and paper details "
            "are recorded from the compiler's knowledge and were not re-read online in this session: check the licence before reusing any code.")
    (OUT / "source_register.json").write_text(json.dumps({"note": note, "count": len(rows), "decisions": counts, "sources": rows}, indent=1))
    md = [f"# Research source register ({len(rows)} sources)", "", note, "",
          "Decisions: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())), "",
          "| # | Source | Kind | Licence / venue | Mechanism | Decision | Reason |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['n']} | {r['source']} | {r['kind']} | {r['licence_or_venue']} | {r['mechanism']} | {r['decision']} | {r['reason']} |" for r in rows]
    (OUT / "source_register.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"sources": len(rows), "decisions": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
