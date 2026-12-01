# Alpha research roadmap, ranked by expected value of information (1 Dec 2026)

**Inputs:**
- the gap map (`profitability_gap_2026-12-01.md`);
- the source study (`alpha_study/source_notes.md`);
- the permitted data routes: Upstox prices; as-observed fundamentals, news and
  depth (F-A/F-B/F-C after the five-session gate); D2 still unresolved.

**Constraints that change the ranking:**
- **Power.** A single account's prospective data cannot confirm a realistic
  factor IC quickly. The MDE of a mean rank IC at one-sided 95% and 80% power
  is about 2.49·σ_IC/√T. With σ_IC ≈ 0.10 for monthly formations, that is
  0.072 at 12 months, 0.051 at 24 and 0.041 at 36. Published premia in
  emerging markets imply ICs of about 0.02–0.04. **New-alpha confirmation is
  a multi-year programme.** Prospective data are best used to:
  - **reject** quickly (large failures, costs, implementation shortfall);
  - **verify implementability** of premia already documented on long, external
    samples.
- **Costs.** The ₹10k-slot floor is 37.6 bp per round trip. Anything turning
  over faster than monthly in ₹10k slots starts at −5 pp/yr or worse.
- **Structure** (G1) dominates everything at the current limits.

## Three tracks

**Track 1: harvest documented premia, structurally (highest expected value; no
new alpha claim needed)**
- **Evidence:**
  - India long-short factor premia over 32 years (IIMA, survivorship-adjusted):
    momentum WML +10.65%/yr, value HML +6.61%/yr, market +4.93%/yr over T-bills;
    SMB −3.71%/yr.
  - NSE lists cheap long-only factor ETFs: momentum, value, quality, low
    volatility, equal weight, Nifty 500.
  - QuantTerm's own momentum study found no long-only alpha over about 4 years,
    which is consistent with low power. It is not a refutation.
- **The decision** belongs to the owner (portfolio structure package): a
  core-plus-active book, with the core in a broad index, optionally tilted to
  momentum, value or quality ETFs. ETFs are chosen by their **index
  methodology, cost and tracking**, never by their recent returns.
- **What prospective data then verify:** tracking difference, spread and
  depth, and the realised versus expected premium. This is implementation
  evidence, collected cheaply from Upstox prices.

**Track 2: new information alpha (prospective, registered before the data
exist).** The candidates below, ranked.

**Track 3: cost and execution intelligence.** Depth and spread (F-C) predict
the cost of each trade, and turnover buffering cuts it. These are certain
savings, not hypotheses.

## Track 2 candidates (A–J), ranked

| Rank | Candidate | Economic rationale | Published evidence | Information (permitted) | Novel vs past work? | Point-in-time feasibility | Formations/yr; power | Turnover & cost hurdle | Capital | Benchmark | First evidence | Verdict |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **H. Relative valuation + profitability** (E/P, B/M, gross profitability as observed) | Risk/mispricing premia; cash-flow yield | India HML +6.6%/yr (IIMA); US B/M t 5.7, GP t 2.5 (OSAP) | F-A annual statements, as observed, + Upstox prices | Yes: no fundamental family has ever been tested | Usable from the first observation (current statements, observed now) | 12 monthly; IC MDE 0.07 at 1 yr. Track 1 covers the premium; this tests stock-level selection | Annual change, monthly rebalance; hurdle < 1 pp/yr | Fits ₹1L | Value ETF + Nifty 500 | Monthly from activation (~Jan 2027) | **Register** |
| 2 | **F. Industry-relative / residual momentum** | Underreaction to industry news; momentum without beta | India WML +10.7%/yr; OSAP residual momentum t 8.2, industry momentum t 4.7 | Upstox prices (seed + live) + sector from the company profile (as observed) | Partly: momentum failed as BETA (G5); residual and industry-neutral forms remove exactly that | Prices from the seed: yes. Sector map as observed | 12 monthly; same MDE | Monthly; ~1 pp/yr at ₹20k+ slots | Fits | Momentum ETF; exposure-matched | Dec 2026 (price data exist) | **Register** |
| 3 | **D. Ownership changes** (promoter / FII / DII quarterly change) | Informed holders; promoter skin in the game | Weak to moderate in the US; promoter buying is strongly suggested by H-INS (insider) point estimates | F-A share-holdings, as observed | Yes: a related channel to the INSUF insider result, with a different, permitted source | As observed; quarterly | ~4 event clusters/yr × ~800 names; slow | Quarterly; low | Fits | Exposure-matched basket | Feb 2027 (Dec quarter filings) | **Register** |
| 4 | **A. Fundamental acceleration** (revenue q/q, margin change at the new quarter) | Underreaction to fundamental news | OSAP revenue surprise; US fundamental momentum | F-A quarterly, as observed (the first observation is the clock) | Yes | As observed; the clock is an upper bound | 4 seasons/yr × weekly reporter cohorts (~24 formations/yr) | 20–60 sessions; moderate | Fits | Reporters' basket | Jan–Feb 2027 season | **Register** |
| 5 | **C. Corporate events** (results-seen drift; dated buybacks/bonuses from Upstox corporate actions) | Event underreaction | US announcement return t 9.3; H-EAR top-reaction +0.58 gross (INSUF) | F-A clock; Upstox corporate actions dated | A permitted rebuild of H-EAR | As observed | Event-time; season-driven | Hold 20; cost-sensitive | ₹20k+ slots | Event basket | Feb 2027 | **Register**, after A shares its clock |
| 6 | **B. Earnings quality** (accruals, consistency) | Accrual mispricing | OSAP accruals t 4.7, abnormal accruals t 8.4 | F-A annual cash flow + income | Yes | As observed, annual | Ranks change once a year | Annual | Fits | Quality ETF | First full cross-section ~Jun 2027 (FY26 statements) | Register later (needs a complete cross-section) |
| 7 | **G. Microstructure** (spread, depth imbalance as cost predictors; Amihud) | Costs are the binding loss (G3/G4) | Execution literature | F-C depth; `amihud_20` already frozen | Yes, as cost reduction | Snapshot | Daily | — | — | Realised versus predicted cost | 2 weeks after F-C | **Build** (Track 3) |
| 8 | **I. Lower-turnover systematic** (monthly, factor-tilted) | Cost and turnover control | pysystemtrade-style buffering; ETF tilts | All | — | — | — | Lowest | — | — | — | Folded into Track 1 + J |
| 9 | **E. News diffusion** (attention, sentiment) | Investor attention | FinGPT/FinBERT give classification accuracy only, no tested returns | F-B news (7-day window), logged from activation | Yes | Event clock | Unknown volume | Short | — | — | ≥ 6 months of logs | Collect only; no hypothesis yet |
| 10 | **J. Combination** of independently useful signals | Diversification of signals | AlphaGen: optimise the IC of the COMBINATION; prune redundant members | Members only | — | — | Needs members that each survive their own gate | — | — | Best single member, frozen | After members | **Last**; never before members qualify |

**Closed (no further looks):** price/volume setups, ML on the same price
features (H-ML-01), unconditional low volatility, and tight-stop 10-session
trade construction. They stay as frozen shadow baselines only.

## What runs now

1. **Shadow research candidates** for 1, 2, 3, 4 and 5 are registered with
   immutable specs before their data exist (`research/prospective/shadow_research.py`).
2. **The economic diagnostic** (`research/learning/economics.py`) is the
   standard report for every candidate and baseline.
3. **The Track 1 decision package** goes to the owner (portfolio structure).
4. **Track 3:** cost prediction from F-C once it is active.
