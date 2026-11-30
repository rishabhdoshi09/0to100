# Research programme after the open-source study (30 Nov 2026)

**Standing facts:**
- No validated edge exists.
- H-EAR-01, H-INS-01 and H-INS-02 (historical) are spent and INCONCLUSIVE;
  PIVOT-02 is unspent and power-blocked.
- Live trading is HARD-LOCKED.
- This document proposes. Every predictive look listed here needs its own
  frozen hash and your authorization.

## 1. Which horizons the evidence allows

Measured inputs:
- [cost table](practical_executability_2026-11-29.md);
- the no-skill executable-book calibration in §4, measured on real 2021–25 prices with random scores;
- ETF tracking.

| Horizon | Cost at ₹10k slots | What it would need | Verdict now |
| --- | --- | --- | --- |
| Intraday | Different regime: intraday STT, no DP | Intraday bars and Kite quotes, neither available (Kite unverified, no depth data) | **Not feasible** until Kite is verified |
| Swing, ≤ 20 sessions | 4.7–17 pp/yr gross to break even | Edges far larger than anything measured. The technical scanner and short horizons have no edge (`learning-evidence`, `evidence-gate`) | **Deprioritised** |
| Positional, 60–120 sessions | 0.8–2.8 pp/yr | Information that persists for months: earnings and accounting surprises, insider purchases | **Primary** |
| Long-horizon systematic, ≥ 250 sessions | ≤ 0.7 pp/yr | Many independent years. About 141 months exist, so effects below ~0.4 pp/month cannot be seen | **Secondary**, mostly as allocation |
| Allocation / regime | Low | PIVOT-02's own gate needs ~217 independent months | **Blocked**; unchanged |

**Structural finding the owner should know.** Under the approved 5 × 10% limits,
a no-skill five-stock book averaged **56% cash**. Over 2021-01 to 2025-09 it
returned a median **8.7% a year** (range 0–12% across 10 random seeds) while the
eligible equal-weight basket returned **26.9%**. That is a median shortfall of
17.9 pp a year with 14.6% tracking error, and fees took 0.86% of capital a year.
Most of the shortfall is idle cash in a rising market, not selection. Any future
edge is diluted by half at the account level. Changing this is an owner
decision (for example, a separate ETF allocation). **Nothing here requests it.**

## 2. Hypotheses, ranked by expected value of information

### H-INS-02 · persistence of insider-purchase information (drafted, not frozen)
- **Mechanism:** see [the draft](h_ins_02_preregistration.md).
- **New this cycle:** the prospective leg is unblocked. The successor feed
  `corporates-pit-gg` (from 3 May 2026) is parsed onto the frozen taxonomy
  (`research/events/insider.py::load_pit_gg`), and the collector can log it
  (C2 v2, not deployed).
- **Historical leg:** the admitted 2015-11 → 2019-09 panel. Family A power is
  similar to H-INS-01 (MDE ≈ 0.40–0.45 pp/month); family B is underpowered.
- **Next:** build the runner (reusing `ins_study`), counts-only preflight on the
  admitted panel, review, freeze, then request one look.

### H-SUE-01 · accounting surprise beyond the price reaction (new)
- **Mechanism:** prices underreact to the earnings surprise in the reported
  numbers (post-earnings drift: Ball & Brown 1968, Bernard & Thomas 1989).
  H-EAR-01 used the *market's* two-day reaction. This test uses the *accounting*
  surprise, a different information channel.
- **Information:**
  - first-release XBRL results disseminated by NSE: revenue, net profit, EPS,
    finance costs and PBT were parsed from a probe filing;
  - the exchange dissemination time is in the filing listing;
  - original filings only, never later revisions.
- **XBRL coverage:**
  - partial from about Aug 2018 (49%), 94% by Feb 2019;
  - the 2019-09 → 2025-10 filings already held have real XBRL in about 96%
    (68,676);
  - none before about 2018, where the link is a placeholder, so the 2014–2019
    era cannot be used.
- **Signal:** SUE = (E_q − E_{q−4}) / σ of the last 8 seasonal differences, on
  consolidated figures where filed, else standalone. It needs 8 quarters of
  first-release history, so events start around 2021.
- **Gate:**
  - top-decile SUE vs controls matched on liquidity, 12-1 momentum **and the
    two-day EAR percentile**. That isolates accounting information beyond
    what the price reaction already contains.
  - Balance ≤ 0.05.
  - Holding 60 sessions in fixed ₹10k-cost slots.
  - Economics against an executable benchmark.
  - Holm across the programme's looks.
- **Difference from failures:** new information (accounting numbers), not a
  price pattern; and it controls for the very EAR signal H-EAR-01 used.
- **Feasibility:** about 1,000 liquid issuers × ~16 quarters gives about 16,000
  events, so the top decile is about 1,600 with ~100 concurrent slots.
- **Blocker:** data acquisition **D-FUND-01** (below). The events overlap
  H-EAR-01's sample, so this is a new look on the same period and is counted
  in multiplicity.

### H-ML-01 · does a learned combination beat frozen single rules? (new, low prior; DEFERRED behind fundamentals)
- **Question:** does a regularised cross-sectional model (ridge on ranks, then
  LightGBM) predict **20-session** excess-return ranks better than the best
  frozen single feature (12-1 momentum, distance to 52-week high, low
  volatility)? The 60-session label is reported only, because it has too few
  independent blocks.
- **Inputs:** the collector's 17 point-in-time features, computed identically on
  the panel.
- **Design:**
  - expanding walk-forward on the admitted 2014–2019 panel (first test 2016-01);
  - 20-session purge and embargo (60 for the reported 60-session label); refit every 60 sessions;
  - a fixed 4-configuration grid, with PBO via CSCV across it;
  - information gate: one-sided 95% bound of mean(IC_model − IC_best frozen) > 0;
  - the executable K = 5 book reported, not gated.
- **Honest prior: low.** The information set is the same price and volume data
  whose single rules failed. Qlib's own CSI300 table shows linear models within
  0.005–0.012 IC of boosted trees. It is worth one look only because it settles
  the "would ML rescue the scanner?" question definitively.

### Not proposed
- Re-running momentum, low-vol, scanner or breakout variants.
- RL allocation (too few independent months).
- LLM-judged factor search on a fixed test set (RD-Agent's design).
- Bar-resampled replays.
- Agent consensus.

## 3. Consolidated authorization package (one place; nothing executes without your words)

| # | Decision | Type | Ready? | What it changes |
| --- | --- | --- | --- | --- |
| A1 | **D-FUND-01**: acquire first-release XBRL results 2018-01 → 2025-10 for liquid issuers | Data acquisition (free, official NSE archive) | Ready to start on approval | Up to ~75k files (~15 KB each, ≈1.1 GB raw), paced ~1/s, stored write-once with a manifest on Expansion. Outcomes untouched |
| A2 | Collector redeploy: optional-logs-after-freeze restructure, C2 v2 successor insider log, CA-parser fixes | Deploy (research collector) | After the Fri 4 Dec soak passes on `2804934b`, plus exact-SHA CI and a disposable-root rehearsal | Closes a latent freeze risk; makes H-INS-02's prospective leg collectable |
| A3 | H-INS-02 historical look | Predictive look | **SPENT 30 Nov 08:14 IST: INCONCLUSIVE (A and B)**, [result](h_ins_02_result.md) | Immutable result `6a43b577…`; no authority |
| A4 | H-SUE-01 look | Predictive look | After A1, then runner and freeze | One immutable result |
| A5 | H-ML-01 look | Predictive look | After runner and freeze | One immutable result |
| A6 | Paper engine fixes (DP-inclusive costs; CA parser; non-equity-bonus guard) | Production code | With the production-recovery stages | Paper P&L becomes ~15 bp per ₹10k round trip more honest |

**Still yours from before:** Kite login and quote check; backup destination;
power.

## 4. Calibration of the new tools on real data (no hypothesis touched)

Random, information-free scores on 2021-01 → 2025-09 prices, eligible by
trailing ₹10 cr median turnover:
- **Daily-redrawn noise, h = 20, 20 seeds:** naive and HAC t agree (median
  ratio 0.96). False positives: naive 1/20, HAC 2/20, bootstrap 2/20,
  non-overlapping 1/20, all consistent with the nominal 5%.
- **Persistent noise.** Each stock's score is an AR(1) process in rank space,
  independent of prices, like a slow factor. False-positive rate at |t| > 1.96,
  20 seeds each:

  | Daily persistence ρ | h | naive | HAC (lag ≥ h−1) | block bootstrap | non-overlapping | naive t ÷ HAC t |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0 | 5 | 0% | 0% | 10% | 5% | 0.98 |
  | 0 | 20 | 10% | 10% | 10% | 5% | 0.99 |
  | 0.95 | 5 | **40%** | 20% | 20% | 10% | 1.76 |
  | 0.95 | 20 | **65%** | 15% | 15% | 5% | 3.00 |
  | 0.995 | 5 | **50%** | 5% | 5% | 5% | 1.85 |
  | 0.995 | 20 | **50%** | 10% | 5% | 10% | 3.41 |

  **Naive daily-IC t-tests, the Alphalens and Qlib default, declare a
  persistent information-free score "significant" 40–65% of the time.** HAC
  at lag h−1 still over-rejects (up to 20%). The non-overlapping subsample is
  best calibrated. That is why the factor evaluator's primary gate is
  QuantTerm's existing overlap-robust test (offset subsamples plus residual
  widening), which earlier QuantTerm studies already used
  (`scan/signal_backtest.py`, `research/autonomy/discovery_programme.py`).
  Those earlier results were not built on naive inference.
- **No-skill executable books:** see §1.
