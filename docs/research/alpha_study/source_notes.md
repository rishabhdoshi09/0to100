# Source study notes (1 Dec 2026): what each source actually offers QuantTerm

Pinned commits: see the table at the end. Licences were read through the GitHub
API. GPL and unlicensed code is studied only: nothing is copied into
QuantTerm.

## pysystemtrade (GPL-3.0, bbf5cf82), skfolio (BSD-3, ab46c8ce), QuantConnect Research (Apache-2.0, d89cf67b)

**pysystemtrade:**
- **What it is:** futures-only (IB). The README describes Carver's "Systematic
  Trading" engine.
- **Not read:** the forecast-scaling, capping, buffering and cost-rule details
  were not readable (docs host HTTP 503), so they are not relied on here.
- **The transferable ideas, from the book and public writing, to be verified
  before use:**
  - scale every forecast to a common average absolute value, and cap it;
  - combine forecasts with fixed weights and a diversification multiplier;
  - target volatility;
  - buffer positions to cut turnover.
- **The futures rules themselves do not transfer.**

**skfolio:** sklearn-compatible portfolio optimisation, which fits QuantTerm's
Python stack.
- **Optimisers:** equal-weight and inverse-volatility; Mean-Risk; Risk
  Budgeting; HRP/HERC; Distributionally Robust CVaR; Nested Clusters.
- **Covariance:** Ledoit–Wolf, denoising and others.
- **Validation:** walk-forward and combinatorial purged CV.
- **Constraints:** explicit transaction-cost, turnover, cardinality and weight
  constraints.
- **Relevance:** the account's binding problem is a 5-slot, 10%-cap
  cardinality-constrained long-only book, which skfolio can express directly.
  It is a candidate for the portfolio-structure study (section 7). No
  dependency is added until a study needs it.

**QuantConnect Research:**
- **What it holds:** mostly technical, statistical-arbitrage and ML notebooks
  (mean reversion, pairs, Kalman, HMM, LSTM, random forest), one Morningstar
  fundamental factor analysis, and two topical event notebooks.
- **What it does not offer:** no equity cross-sectional, fundamental or
  sentiment family beyond that one notebook, and costs are not stated.
- **Low incremental value** for QuantTerm.

## FinGPT (MIT, 464916bd) and FinBERT (Apache-2.0 code only, 3b4bfed3)

**What they measure:**
- **FinGPT:** LoRA-fine-tuned 6–13B LLMs for sentiment. Weighted F1 0.88 on
  FPB and 0.64 on NWGI. Fine-tuning takes about 17 GPU-hours on a 3090.
- **The FinGPT Forecaster:** trained on DOW-30 US data (2023-05 → 2024-05). It
  reports **no out-of-sample trading result, costs or returns**, and has no
  India data.
- **FinBERT:** BERT further pretrained on Reuters TRC2 and fine-tuned on
  Financial PhraseBank. It reports no metrics and makes **no return claim**.
  The weights are under a separate licence (model card), not Apache.

**What that means for QuantTerm:**
- Both measure agreement with annotators on labelled sentences, **not
  predictive investment value.**
- A text signal earns a place only through its own out-of-sample,
  cost-inclusive test on Indian news, and QuantTerm has no dated news history
  for that test (Upstox news covers 7 days).
- So text intelligence can be **only prospective**: log news now (F-B), score
  it later with a small CPU model. FinBERT (110M parameters) is CPU-feasible;
  that is an inference from the BERT-base size, not a stated figure.
- **No LLM fine-tuning:** the host has no GPU and 8 GB RAM.

## IIMA Indian Fama–French–Momentum data library (release 2025-12; free CSV; citation requested; no explicit licence found)

**What it is:**
- **Factors:** market, SMB, HML and WML for India, daily, monthly and yearly,
  from Oct 1993 to Dec 2025.
- **Source:** CMIE Prowess DX, covering BSE and NSE, with total returns.
- **Filters:** stocks below 10% of the median market cap and stocks with a
  median price below ₹1 are excluded (26.8% of stocks in 2020-21).
- **Survivorship:** survivorship-adjusted files exist for the mid-1990s
  "vanishing companies" episode.
- **Revisions:** values are recalculated with every CMIE revision.

**Annualised geometric premia since Jan 1994:**

| Factor | Premium |
| --- | --- |
| Market | +4.93% |
| SMB | −3.71% |
| HML | +6.61% |
| WML (momentum) | **+10.65%** |

**Construction details are UNREAD.** The 2x3 sorts, breakpoints, weighting and
the momentum lookback are in the working-paper PDF, which could not be
extracted here.

**Usable as an independent India benchmark for factor *premia*, with three
limits:**
1. These are long-short, factor-mimicking returns, gross of costs, not
   long-only executable returns.
2. They are monthly or daily returns, so a ₹10k-slot account cannot replicate
   them.
3. The data are revised over time, so any download must be pinned and hashed
   (personal research use, with citation).

**What this says about QuantTerm's 12-1 momentum result:** WML +10.65% a year
long-short over 32 years is consistent with QuantTerm finding NO significant
long-only liquid-names momentum alpha over **about 4 years** (2021-08 →
2025), for four reasons:
- **power:** 223 months are needed to detect 0.5% a month;
- **leg and breadth:** a long-only top-quintile versus the full long-short
  (the short leg carries much of the premium in emerging markets);
- **universe:** liquid ₹5-crore names only;
- **a strong market:** beta 1.18 explained the raw excess.

The difference is power, construction and universe. It is not evidence that
momentum is absent in India.

## JKP global factors (data CC BY-NC 4.0, code MIT; jkp-data 8477adf3)

**What it provides:**
- 153 factors in 13 themes, across 93 countries, India (IND) among them.
- Capped value-weighted terciles with non-microcap breakpoints; long-short
  plus the pf1/pf2/pf3 legs; monthly and daily; USD excess returns.

**Access and licence:**
- Factor returns are free to download, but the licence is **NON-COMMERCIAL**.
  Using them for the owner's personal research benchmark is plausibly
  non-commercial, as with D2: the owner's judgement, recorded before any use.
- Stock-level data needs WRDS, which QuantTerm does not have.

**What is unverified:** India's start date and stock count, and the PDF and
DATA_LICENSE details (fetch failed).

**Value to QuantTerm:**
- an independent, replicated benchmark: which factor THEMES have positive
  premia in India;
- whether the high (pf3) leg alone was positive.

A pinned download is needed after the owner's licence decision (a new
decision, D8).

## AlphaGen (KDD 2023; code licence NOT stated) and AlphaForge (AAAI 2025)

**AlphaGen:**
- **Method:** RL (PPO) over RPN formula tokens built from OHLCV and VWAP. The
  reward is the IC of a LINEAR COMBINATION of a pool of up to about 100
  formulas, with the smallest-|w| member pruned.
- **Results:** CSI300 RankIC 0.081 and CSI500 0.073 on the 2020-21 test.
- **Costs:** none; only at most 5 changes per day.
- **Multiple testing:** the search budget is unstated and nothing corrects for
  it.

**AlphaForge:**
- **Method:** a generative-predictive formula miner plus a DAILY dynamic
  combination. Factors are filtered by recent IC and ICIR, and the top N
  regressed on recent data.
- **Results:** CSI300 RankIC 5.9% against 3.7% for the static combination.
- **Costs:** a real-money claim of +21.7% excess over 9 months, without a cost
  model.

**What QuantTerm takes, and what it does not:**

| Take | Do not take |
| --- | --- |
| (a) Choose a combined signal by the IC of the COMBINATION, not each formula's IC alone. AlphaGen's Thm 3.1 is the same algebra as a ridge on z-scored factors | (a) Unrestricted formula search over real outcomes. Thousands of searched formulas with no multiplicity control is exactly the false-discovery risk QuantTerm's naive-IC study measured (40–65% false positives for persistent scores) |
| (b) Prune redundant members by their contribution, not by a pairwise-correlation threshold | (b) Price/volume-only formula spaces. QuantTerm's evidence already says price/volume selection has no alpha here after costs |
| (c) Dynamic recency weighting, as a HYPOTHESIS: testable only prospectively, since recency selection over history is in-sample by construction | |

**QuantTerm already has the equivalent:**
- `research/learning/models.py` ridge on ranks over a registered feature set
  (a fixed linear combination);
- PBO across candidates;
- registered model identity.

The missing piece is **candidate generation under a budget**: a small,
pre-declared grammar over PERMITTED, NON-PRICE families, with Holm or FDR
across what was searched.

## OpenSourceAP CrossSection (GPL-2.0, 9f053398) and awesome-systematic-trading (no licence, e02f4143)

**OpenSourceAP:**
- **Basis:** predictors replicated on US data (CRSP, Compustat, IBES, 13F;
  WRDS needed).
- **Timing:** accounting data lagged 6 months, used for 12; most portfolios
  rebalanced in June or monthly.
- **Verbatim t-stats (US long-short):**

  | Predictor | t-stat |
  | --- | --- |
  | Abnormal accruals | 8.43 |
  | Asset growth | 8.45 |
  | Earnings streak | 9.51 |
  | Announcement return | 9.25 |
  | Accruals (Sloan) | 4.71 |
  | Share issuance | 4.39 |
  | Book/market | 5.71 |
  | Book leverage | 5.34 |
  | Earnings consistency | 2.67 |

- **Summary-only:** residual momentum t 8.22, industry momentum t 4.65, gross
  profitability t 2.49.
- **No India evidence and no cost-adjusted results.** The FAQ warns that
  results vary with implementation details (Novy-Marx & Velikov 2016 on
  costs).

**awesome-systematic-trading:**
- 84 strategy write-ups; code is gated behind an account.
- Its own reliability caveat: **median replicated Sharpe 0.37; only 48% clear
  t ≥ 1.96**; median information ratio 0.21 after beta.
- Its "no measurable post-publication decay" is a vendor claim, unverified.

## Information gap: which replicated families QuantTerm can build from PERMITTED data

| Family | Inputs needed | QuantTerm today | Point-in-time route |
| --- | --- | --- | --- |
| Earnings surprise / SUE | Quarterly EPS history (≥ 8 quarters) + announcement date | NO: first-release history blocked (H-SUE-01) | Prospective only: F-A as-observed quarterly snapshots (4 quarters each) build a history from first observation. A seasonal SUE needs 4+ quarters of observations, so it is usable from about Q4 2027 |
| Announcement return | Announcement date + daily returns | Partial: H-EAR-01 used NSE dissemination clocks (D2) | Prospective: "results-seen" clock from F-A (an upper bound) + Upstox prices |
| Revenue surprise / fundamental acceleration | Quarterly revenue | Prospective from F-A | q/q acceleration from as-observed quarters (`rev_qoq`), usable once observed |
| Gross / operating profitability, accruals, asset growth, leverage, issuance, consistency | Annual statements (balance sheet, cash flow) | NO history; current values only (undated) | As-observed annual snapshots (F-A, monthly). Values first observed after the fiscal year-end are point-in-time from then. Cross-sectional ranks are usable within months (annual data change once a year) |
| Valuation (B/M, E/P, CF/P) | Statements + price | As above + Upstox prices | As observed |
| Residual momentum | Prices + market/industry factor | Prices yes; industry map partial | Computable from Upstox candles (seed + live); a price family, but it removes beta and industry, the documented failure (G5) |
| Industry momentum / industry-relative | Industry classification | Upstox company profile `sector` (as observed) | Map once (as observed); prices give industry returns |
| Ownership changes (promoter, FII, DII) | Quarterly shareholding | F-A share-holdings (as observed) | Prospective |
| Insider transactions | SEBI PIT disclosures | NSE PIT-gg log (NSE web, D2/F1 gated) | Blocked until F1 |
