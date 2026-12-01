# Core allocation plus limited active positions: a non-predictive assessment (30 Nov 2026)

> **Superseded 1 Dec by the Upstox-only re-run**
> (`d9_structure_rerun_results_2026-12-01.md`): an index model, because this
> study's inputs were held NSE files (D2). The pre-fix seed ranges below are
> withdrawn; a stock-level re-run waits for D2.
>
> **Re-run pending (review QT-C5-10, 30 Nov).** The independent review found two
> flaws in these numbers. The sleeve's ₹10k slots scaled with the sleeve's own
> equity, and "years behind" compounded daily differences. Both are fixed in
> code: fixed rupee caps (`BookRules.max_position_rupees`) and per-leg yearly
> compounding. The re-run was stopped to start the desk.
>
> **The tables below are the pre-fix figures.** The direction of the finding, a
> structural cash drag of several pp a year under the approved limits, is not
> expected to change, but the exact values are **not** to be relied on until
> the re-run replaces them.


**What this is.** A measurement of portfolio **structure**, not a strategy:
- **The active sleeve has no skill.** It picks random names (10 seeds) from
  stocks with ≥ ₹10 cr median turnover, using `research.execution_sim` with:
  - ₹10,000 slots and ₹1,000 risk per trade at a 10% stop, gap-aware;
  - rebalancing every 20 sessions, holding at least 60 sessions;
  - 4 bp slippage plus statutory and DP costs.
- **The core** is an index leg (index plus reported dividend yield) less the
  measured ETF tracking difference: Nifty 50 at −0.21%/yr (NIFTYBEES), Nifty 500
  at −0.72%/yr.
- **The benchmark** is the Nifty 500 theoretical proxy, the same as H-INS-02.

**Idle cash earns nothing** in these figures. The broker pays no interest on
it, and a liquid fund would itself be one more 10% "name".

**No limit is changed.** S0 is the approved structure. S5 is the only core
allowed today, because an ETF counts as one name capped at 10%
(`risk/position_sizer.py`, `risk/portfolio_risk.py`). S1–S4 would need **your
decision** on the limits. They are shown so that decision can be made on
evidence. Code: `research/allocation.py` (tests in `tests/test_allocation.py`);
runner and outputs are in [`core_active/`](core_active/).

## Results (median of 10 no-skill seeds; range in brackets)

| Structure (₹1 lakh) | 2015-01 → 2019-09: CAGR | Excess vs proxy (pp/yr) | 2020-01 → 2025-09: CAGR | Excess vs proxy (pp/yr) | Max drawdown (15–19 / 20–25) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **S0 approved:** 5 active × ₹10k, rest cash | −1.4% [−6.5, 2.1] | **−8.9** [−14.4, −5.3] | 7.8% [3.6, 10.5] | **−8.3** [−12.5, −5.8] | −24% / −20% |
| **S5 allowed today:** Nifty 50 ETF ₹10k + 4 active | 0.2% | −7.5 | 8.5% | −7.6 | −21% / −16% |
| S1 Nifty 50 core ₹50k + 5 active *(limit change)* | 3.1% | −3.8 | 14.6% | −1.3 | −25% / −29% |
| S2 Nifty 500 core ₹50k + 5 active *(limit change)* | 2.6% | −4.3 | 15.5% | −0.5 | −26% / −29% |
| S3 Nifty 50 core ₹70k + 3 active *(limit change)* | 5.3% | −2.0 | 12.7% | −3.0 | −24% / −32% |
| S4 Nifty 50 core ₹1 lakh, no active *(limit change)* | 8.3% | +0.8 | 14.1% | −1.6 | −21% / −38% |
| *Proxy (Nifty 500 − 0.72%/yr)* | *7.4%* | — | *16.0%* | — | — |

**Other quantities:**

| Quantity | S0 | S1 |
| --- | --- | --- |
| Mean cash in the active book (S0) or sleeve (S1) | **63% / 57%** | 17–30% |
| Fees, % of the account a year | 0.84–0.94% | 0.8–1.1% |
| Tracking error vs the proxy | 10.6% / 15.5% | 6.2% / 10.2% |

In the median seed, S0 trailed the proxy in **every year of 2015–19 and in 5
to 6 of the 6 years of 2020–25**.

## What it says

1. **Under the approved limits, structure costs about 8–9 pp a year before any
   skill.** Both eras agree. Most of it is idle cash: the book can deploy at
   most 50%, and stops plus minimum holds keep it nearer 40%. Any future edge
   in the active names is at least halved at the account level.
2. **The only core allowed today, one ETF at 10%, recovers about 1 pp a year.**
   That is too little to matter.
3. **A core removes the cash drag but buys full equity risk.**
   - With a 50% core, the shortfall falls to 0.5–4 pp a year. What remains is
     the no-skill sleeve's own luck and costs.
   - Drawdowns deepen with equity exposure: −38% for an all-index account in
     2020, against −20% for S0.
   - **The 10% stop on a single stock does not translate to an index core.** A
     core would need its own risk rule, such as a portfolio drawdown limit, if
     you decide to have one.
4. **Picks without skill are a coin toss on the size factor.**
   - The random sleeve returned −3.2% a year in 2015–19, when mid and small
     caps lagged, and +15.0% in 2020–25, when they boomed. The Nifty 50 core
     returned 8.3% and 14.1%.
   - The "skill needed" for a sleeve to earn its place is therefore era-dependent
     and unknowable in advance. No active strategy has a validated edge
     (H-EAR-01, H-INS-01 and H-INS-02 are all INCONCLUSIVE).
5. **Recommendation (advice only; no limit is changed).**
   - If you want the account's results to reflect market returns while
     research continues, the evidence favours a passive core, for example
     Nifty 500 or Nifty 50 ETFs.
   - Active slots would then be reserved for strategies that have passed a
     pre-registered ADVANCE and prospective confirmation.
   - That needs three decisions from you:
     - an ETF exemption from the 10% per-name cap;
     - a core risk rule;
     - a core weight.
   - **Until then the approved structure stands.** Its expected shortfall to
     the market is about 8–9 pp a year with no skill.

## Limits of this assessment

- **History is short:** two eras, about 10.5 years in total, and 10 random seeds
  per structure.
- **Simplifications:**
  - no rebalancing between core and sleeve;
  - cash earns nothing;
  - ETF STT treatment is unverified;
  - tracking differences are measured since 2019–2023, and no Nifty 500 ETF
    existed before 2023;
  - the proxy is theoretical.
- **This is not a forecast.** It shows how much each structure depends on skill,
  and it uses no signal.
