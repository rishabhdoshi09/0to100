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
  - QuantTerm's own momentum study found the raw excess was beta and the alpha
    inconclusive (37 months). That is consistent with low power. It is not a
    refutation, and the NSE Momentum-30 index was also negative in 2021–25.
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
| 1 | **H. Relative valuation + profitability** (E/P and ROCE, as observed) | Risk/mispricing premia; cash-flow yield | India HML +6.6%/yr (IIMA); US B/M t 5.7, GP t 2.5 (OSAP) | F-A key ratios, as observed | Yes: no fundamental family has ever been tested | Usable from the first observation | **h = 60, ≤ 4 non-overlapping formations/yr**: evidence takes years | 45.6 bp per 60 sessions ≈ 1.8 pp/yr (a 20-session hold would cost ≈ 5.5 pp/yr, more than the plausible premium) | Fits ₹1L | B2 frozen; exposure-matched | First formation once F-A is active | **Registered (R1)** |
| 2 | **F. Residual (beta-adjusted) momentum** | Momentum without the beta that explained G5 | India WML +10.7%/yr; OSAP residual momentum t 8.2, industry momentum t 4.7 | Freeze features (`mom_12_1`, `beta_60`) | Partly: removes exactly the beta of G5 | Yes, from 1 Dec | h = 60, ≤ 4/yr | ≈ 1.8 pp/yr | Fits | B1 frozen raw momentum; exposure-matched | Dec 2026 | **Registered (R2)** |
| 3 | **D. Ownership changes** (promoter / FII / DII quarterly change) | Informed holders | Weak to moderate in the US. In H-INS-01, promoter/group information was +0.22 vs +1.24 pp/mo for director/KMP-only; H-INS-02 family B excluded promoters. **The prior is weak** | F-A share-holdings, as observed | A different channel from insider trades | As observed; quarterly | h = 60, ≤ 4/yr | Quarterly; low | Fits | B2; exposure-matched | Feb 2027 | **Registered (R3), central prior 0** |
| 4 | **A. Fundamental acceleration** (revenue q/q at a newly seen quarter) | Underreaction to fundamental news | OSAP revenue surprise; US fundamental momentum | F-A quarterly, as observed (a quarter counts as new only if an earlier snapshot lacked it) | Yes | As observed; the clock is an upper bound | h = 20: at most ~2 non-overlapping formations per season (~8/yr) | 20 sessions; ≈ 5.5 pp/yr if traded continuously, but event-only | Fits | B2; exposure-matched | Feb 2027 season | **Registered (R4)** |
| 5 | **C. Corporate events** (results-seen drift; dated buybacks/bonuses from Upstox corporate actions) | Event underreaction | US announcement return t 9.3; H-EAR top-reaction +0.58 gross (INSUF) | F-A clock; Upstox corporate actions dated | A permitted rebuild of H-EAR | As observed | Event-time; season-driven | Hold 20; cost-sensitive | ₹20k+ slots | Event basket | Feb 2027 | **Registered (R5)**, sharing R4's results-seen clock |
| 6 | **B. Earnings quality** (accruals, consistency) | Accrual mispricing | OSAP accruals t 4.7, abnormal accruals t 8.4 | F-A annual cash flow + income | Yes | As observed, annual | Ranks change once a year | Annual | Fits | Quality ETF | First full cross-section ~Jun 2027 (FY26 statements) | Register later (needs a complete cross-section) |
| 7 | **G. Microstructure** (spread, depth imbalance as cost predictors; Amihud) | Costs are the binding loss (G3/G4) | Execution literature | F-C depth; `amihud_20` already frozen | Yes, as cost reduction | Snapshot | Daily | — | — | Realised versus predicted cost | 2 weeks after F-C | **Build** (Track 3) |
| 8 | **I. Lower-turnover systematic** (monthly, factor-tilted) | Cost and turnover control | pysystemtrade-style buffering; ETF tilts | All | — | — | — | Lowest | — | — | — | Folded into Track 1 + J |
| 9 | **E. News diffusion** (attention, sentiment) | Investor attention | FinGPT/FinBERT give classification accuracy only, no tested returns | F-B news (7-day window), logged from activation | Yes | Event clock | Unknown volume | Short | — | — | ≥ 6 months of logs | Collect only; no hypothesis yet |
| 10 | **J. Combination** of independently useful signals | Diversification of signals | AlphaGen: optimise the IC of the COMBINATION; prune redundant members | Members only | — | — | Needs members that each survive their own gate | — | — | Best single member, frozen | After members | **Last**; never before members qualify |

**Closed (no further looks):** price/volume setups, ML on the same price
features (H-ML-01), unconditional low volatility, and tight-stop 10-session
trade construction. They stay as frozen shadow baselines only.

## What runs now

1. **Shadow research candidates** R1–R5 are registered with immutable specs
   (`research/prospective/shadow_research.py`).
   - **Scheduling:** `run` is NOT in the deployed collector tick. It runs from
     the scheduled post-freeze monitoring task, before 09:15 IST. A freeze not
     predicted before its cutoff is permanently unscoreable, and recorded as
     such.
2. **The economic diagnostic** (`research/learning/economics.py`) is the
   standard report for every candidate and baseline.
3. **The Track 1 decision package** goes to the owner (portfolio structure).
4. **Track 3:** cost prediction from F-C once it is active.
