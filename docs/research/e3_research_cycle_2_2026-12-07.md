# E3 research cycle 2 (7 Dec 2026): can QuantTerm rank NSE stocks? Answers to the owner's seven questions

All numbers below are HISTORICAL_RESEARCH on permitted Upstox data. Every study was pre-registered and
hashed before its outcome window was computed. Spent looks are listed in §5.

## 1. Data inventory (what can actually be used)

| Dataset | Permission | Coverage obtained | Gaps / biases |
|---|---|---|---|
| Upstox daily equity candles (`upstox_api`) | PERMITTED, private research, long retention | 2,804 live NSE EQ keys requested → **2,315 served** (489 empty: recent listings or no history), 2016-01-01 → 2025-10-31, 2,438 sessions; 4,505 requests, resumable manifest + raw SHA-256 (`/root/qt_upstox`) | **Survivorship:** 12 of 1,717 suspended or delisted keys served (0.7%). Only 45 suspected unadjusted corporate actions in 801 sampled names, so candles appear split/bonus adjusted. No PIT index membership, no fundamentals. |
| Upstox index candles | PERMITTED | Nifty 50 / 500 and 10 sector indices, 2000 → 2025-10 | Price indices only (no total return). |
| Zerodha Kite | PERMITTED for operational use; **no permanent database** (terms 4(b)) | Keys configured; owner login pending | Not usable for building research history. |
| NSE bhavcopy archives (owner host) | **D2 unresolved** | Not accessed | The only survivorship-free stock panel QuantTerm has. |

**Highest-value data to unlock.** The binding limitation is survivorship-free stock history with delisted
securities and PIT index membership. In order of cost:
1. **D2 decision (free).** Lets the owner's own 2005–2025 bhavcopy panel be used on the host, where
   `research/panel/fullpanel.py` already handles EQ/BE/BZ, delistings and the reserve boundary. The
   H-XS-E3 code runs there unchanged except for the loader.
2. **Licensed NSE historical EOD data with delisted securities** (NSE Data & Analytics), or **CMIE Prowess dx**
   (prices plus PIT fundamentals and ownership). Prices are quote-based, so request quotes; nothing has been
   bought. Validation criteria: delisted ISIN coverage ≥ 95% against NSE delisting circulars; corporate actions
   reconciled to NSE CA files; per-session row counts within 1% of bhavcopy counts.

## 2. Completed registered experiments (this cycle)

| Id | Window | Verdict | Result |
|---|---|---|---|
| H-XS-E3-01 M1 12-1 momentum top 30 | dev 2018–2021 | **FAIL** (Holm p 0.051 vs 0.05) | +15.7%/yr vs equal-weight universe, raw p 0.013, IC 0.023; CAGR 31.7% vs 13.4%, Sharpe 1.14 vs 0.62; robust to costs (+15.0% at 0.50% one-way) |
| H-XS-E3-01 M2 frozen composite | dev | FAIL | +5.7%/yr, p 0.22, IC 0.046 |
| H-XS-E3-01 M3 ridge (10 features) | dev | FAIL | **−7.2%/yr**, IC 0.017 |
| H-XS-E3-01 M4 LightGBM (bounded) | dev | FAIL | −1.8%/yr, turnover 105%/month |
| Negative control (shuffled) | dev | correctly fails | −7.5%/yr, IC −0.007 |
| H-XS-E3-02 C1 12-1 momentum | confirmatory 2022-01 → 2025-08, 44 months, single look | **FAIL** | +7.6%/yr, p 0.155, IC 0.016; CAGR 25.6% vs 19.2% but Sharpe 0.93 vs 1.00; by year −10% / +35% / +12% / −14% |
| H-XS-E3-02 C2 residual momentum | confirmatory | **FAIL** | +8.1%/yr, p 0.125, IC 0.024 (IC p 0.031); Sharpe 0.98 vs 1.00 |

Reported single features (development, not gated): residual momentum f6 +17.6%/yr, 6-1 momentum +10.5%,
up-day share +9.6%. Low volatility, 52-week high, illiquidity, overnight returns and 1-month reversal showed
no excess.

## 3. Answers

1. **Does QuantTerm have measurable predictive information?** Weak, yes. The momentum family's quintiles are
   monotonic in both independent windows (top-minus-bottom about 0.9–1.2% a month), and residual-momentum IC is
   positive in the confirmatory window (0.024, p 0.031). Chart setups: none (−0.322% gross).
2. **Can it produce positive net expectancy?** The point estimate is positive after costs in both windows
   (+15.7%, then +7.6–8.1% a year vs equal-weight), but it is **not statistically established** under the
   registered tests.
3. **Does it beat simple alternatives at comparable risk?** **No.** In 2022–2025 the momentum book's Sharpe
   (0.93–0.98) did not beat the equal-weight universe (1.00). The extra return was paid for with extra risk.
4. **Is it robust across periods?** **Partly.** The excess halved from development to confirmation, and 2 of 4
   confirmatory years were negative (momentum crashes in 2022 and 2025).
5. **Does paper execution preserve it?** **UNTESTED.** No forward paper fills: there is no permitted live data
   path until the owner logs in to Zerodha.
6. **Does learning improve it?** **No.** Ridge and LightGBM on the same ten features underperformed frozen 12-1
   momentum by 9–17 pp a year in development. Learned complexity destroyed value on this panel. Recommendation:
   keep the learner shadow-only and simplify selection to frozen factors.
7. **Does the system justify its complexity?** **Not yet.** The evidence supports a small, simple core
   (passive + frozen momentum tilt + cost control). It does not support a complex setup-trading engine with
   learned policies.

## 4. What the evidence says to do next (highest value first)

1. **Re-test momentum on survivorship-free data with 3× the history** (D2 or licensed data). Twenty years of
   months raises power enough to resolve a +5–8%/yr effect. This is the single most valuable experiment
   available.
2. **Momentum with crash protection** (Daniel & Moskowitz 2016: scale exposure by recent momentum volatility).
   Pre-register on the forward or survivorship-free sample only; the 2022–2025 window is spent.
3. **Forward shadow of the frozen momentum top-30 book.** Only if the owner approves treating a FAILED candidate
   as an exploration-lane experiment. No capital, monthly, recorded prospectively.

## 5. Look ledger (this cycle)

| Window | Studies that consumed it |
|---|---|
| Upstox equity 2018–2021 decisions | H-XS-E3-01 development (4 models + reported features) |
| Upstox equity 2022-01 → 2025-09 decisions | **H-XS-E3-02, spent** (H-XS-E3-01's holdout was never opened) |
| Nifty 50/500, sectors 2000–2025-10 | H-TS-01, H-SR-01, H-TOM-01 (cycle 1) |

Hashes: H-XS-E3-01 `92395b95…`, H-XS-E3-02 `9cc7ce9c…` (also embedded in each result file).
Runs: `scripts/run_h_xs_e3_01.py`, `scripts/run_h_xs_e3_02.py` (both refuse a second run).

## 6. H-TOM-01 audit (spent holdout not reopened)

- Calendar complete: the only gap over 5 days is Diwali 2014; 2025 is partial by design.
- **Incomplete windows:** 2 in development (2000-01: the first window has no prior month-end; 2017-01: split at
  the boundary) and 2 in the holdout (2017-01's remaining 3 sessions; 2025-11 with only the 31 Oct session).
  Development with complete windows only: 203 windows, +0.790% (unchanged from +0.789%). The holdout figure is
  **not recomputed**, to respect the spent look. Its 2 incomplete windows of 107 are disclosed as a known defect.
- Costs: 0.10% per round trip is above realistic Nifty-futures costs. Feasibility: index futures or an ETF can
  execute at the close. It stays a forward shadow with no dedicated capital.
