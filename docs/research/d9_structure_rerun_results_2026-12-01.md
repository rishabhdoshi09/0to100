# D9 structure re-run, Upstox-only: results (1 Dec 2026)

> **Erratum 1 (1 Dec, evening, after an independent review; post-result,
> labelled).** Every table below is regenerated from the corrected report
> (`d9_structure_report.json` sha256 `03906b84…`, re-run `--offline` on a
> byte-identical copy of the raw store, 0 requests,
> `/Users/apple/QuantTermResearch/d9-structure-20261201-erratum1`). The first
> report (sha256 `26e660c0…`) is kept unchanged in the original store.
> - **Entry costs were outside every CAGR.** It was measured from the day-0
>   NAV, which is already net of the first purchases. It is now measured from
>   the capital put in. Every gap widens by 0.01–0.05 pp/yr in W1–W3 and up to
>   0.1 in W4. Cells that moved by rounding: S0 W2 −9.3 → −9.4; S5 W1
>   −4.1 → −4.2; S1 W1 −0.4 → −0.5, W2 −3.4 → −3.5; S2 W2 −2.3 → −2.4; S4 W2
>   −2.0 → −2.1; MULTICAP S2 W1 −1.0 → −1.1, S0 W2 −8.3 → −8.4; W4 S0
>   −2.6 → −2.7; several sensitivity and break-even cells by 0.1.
> - **A sleeve could spend more than its cash** when cash ÷ slots bound the
>   slot (the purchase cost was not inside it). Negligible in size; fixed.
> - **"Most favourable / best case" was wrong.** The primary fills every slot
>   and has no stops, which favours S0 on those two axes, but its dividend
>   yield, holding period and cost are central values: DY 0%, 120-session
>   holds, 37.6 bp costs, the MULTICAP sleeve and (in W4) 80% fill all give
>   some structure a smaller gap. Even "no stops" is not provably favourable: a
>   stopped slot sits in cash through the rest of a crash. The defensible
>   statement is the range: **S0 trails the proxy on every reported row, by
>   3.7–6.0 pp/yr in W1, 8.4–11.0 in W2 and 7.7–9.8 in W3.** The prereg's own
>   phrase "primary (best case)" carried the same error.
> - **An unsupported causal claim is withdrawn:** that the pre-fix W1 figure
>   was worse "because of stock-level effects". This run does not test that,
>   and the pre-fix W2 figures were *better* than this run's primary (S0 −8.3
>   vs −9.4, S1 −1.3 vs −3.5, S2 −0.5 vs −2.4).
> - **Three transcription errors** (double rounding) are gone because the
>   tables are now generated from the JSON with one rounding.
> - **Amendment 1's heading time** said 14:55 IST; by git it was committed at
>   14:37:19, before the results (14:39–14:41). The order was honest; the label
>   was wrong. **W3 was also redefined without saying so:** the prereg starts
>   it at the equal-weight series' first common session, but once the primary
>   sleeve became the Nifty 500 it starts at the first common Nifty 50 / Nifty
>   500 session (2005-01-03). W3 was registered as descriptive and stays so;
>   the headline is W1 and W2.
> - **Verdict unchanged:** the structural drag holds on every row.

**What was run:**
- **Protocol:** `d9_structure_rerun_prereg_2026-12-01.md`, committed before
  any fetch (1e3ee99f). Amendment 1 was committed before any result was
  computed (51b05dea).
- **Code:** `research/d9_structure.py`, with tests in
  `tests/test_d9_structure.py`.
- **Requests:** 6 of the 8 budgeted, 0 errors. Nifty 500 and NIFTY500
  MULTICAP came from the Track 1 store (0 requests).
- **Raw data:** kept privately in
  `/Users/apple/QuantTermResearch/d9-structure-20261201`. Only derived
  statistics appear here.
- **No held NSE file was read** (D2). No signal was evaluated and no look was
  spent.

**What the model is:**
- **Fixed ₹10k slots.** The product's sizer defaults to the configured
  `TRADING_CAPITAL` of ₹1 lakh.
- **The sleeve has no skill:** it earns the Nifty 500 before costs.
- **Every slot is always filled, with no stops.** This favours the
  approved structure on those two axes only; it is not the most favourable
  case on every axis (erratum 1).
- **Dividend yield:** 1.2%/yr is added to every equity leg and to the
  benchmark.
- **Round-trip cost:** 45.6 bp per ₹10k slot.
- **Holding period:** 60 sessions.
- **Benchmark:** Nifty 500 + DY − 0.72%/yr.

**Cross-check against the original NSE-sourced legs:** the proxy CAGRs here
are 7.63% (W1) and 16.38% (W2), against 7.4% and 16.0% in the original.

## Results: CAGR difference against the Nifty 500 proxy, pp/yr (primary)

| Structure (₹1 lakh) | W1 2015-01 → 2019-09 | W2 2020-01 → 2025-09 | W3 2005-01 → 2026-11 | Mean invested share (W1/W2/W3) | Pre-fix median (W1/W2), withdrawn |
| --- | ---: | ---: | ---: | --- | --- |
| **S0 approved:** 5 active × ₹10k, rest cash | **−4.4** | **−9.4** | **−8.8** | 47% / 41% / 29% | −8.9 / −8.3 |
| **S5 allowed today:** Nifty 50 ETF ₹10k + 4 active | −4.2 | −9.1 | −7.1 | 48% / 45% / 45% | −7.5 / −7.6 |
| S1 Nifty 50 core ₹50k + 5 active *(limit change)* | −0.5 | −3.5 | −2.2 | 94% / 87% / 80% | −3.8 / −1.3 |
| S2 Nifty 500 core ₹50k + 5 active *(limit change)* | −0.8 | −2.4 | −2.3 | 94% / 87% / 79% | −4.3 / −0.5 |
| S3 Nifty 50 core ₹70k + 3 active *(limit change)* | 0.0 | −2.9 | −1.1 | 97% / 92% / 89% | −2.0 / −3.0 |
| S4 Nifty 50 core ₹1 lakh, no active *(limit change)* | +0.7 | −2.1 | +0.2 | 100% | +0.8 / −1.6 |

**Calendar years behind the proxy for S0:** 80% (W1), 100% (W2), 82% (W3).

**Costs of the no-skill sleeve:** about 1.0% of the account a year at
60-session holds. S4's 0.0–0.03% is its one-off ETF entry cost.

**Maximum drawdown:** S0's was smaller: −11% (W1), −19% (W2), −28% (W3). The
fully invested structures fell −21% to −38% in W1 and W2. The drawdown is
small because the money is idle: S0 takes less market risk, and earns less.

### Every sensitivity row (S0 / S5 / S1 / S2 / S3 / S4, pp/yr)

| Change from the primary | W1 | W2 | W3 |
| --- | --- | --- | --- |
| DY 0% | −3.7 / −3.5 / −0.3 / −0.7 / +0.1 / +0.7 | −8.4 / −8.3 / −3.2 / −2.1 / −2.7 / −2.0 | −7.7 / −6.4 / −1.9 / −2.1 / −1.0 / +0.2 |
| DY 1.6% | −4.7 / −4.4 / −0.5 / −0.9 / 0.0 / +0.7 | −9.7 / −9.4 / −3.6 / −2.5 / −3.0 / −2.1 | −9.2 / −7.3 / −2.3 / −2.4 / −1.1 / +0.2 |
| 20-session holds | −6.0 / −5.4 / −2.0 / −2.3 / −0.9 / +0.7 | −11.0 / −10.4 / −4.6 / −3.5 / −3.6 / −2.1 | −9.8 / −7.6 / −2.4 / −2.6 / −1.2 / +0.2 |
| 120-session holds | −4.0 / −3.9 / −0.1 / −0.4 / +0.2 / +0.7 | −9.2 / −9.0 / −3.1 / −2.0 / −2.7 / −2.1 | −8.6 / −6.9 / −2.1 / −2.3 / −1.1 / +0.2 |
| Cost 37.6 bp | −4.3 / −4.0 / −0.3 / −0.7 / +0.1 / +0.7 | −9.2 / −9.0 / −3.4 / −2.3 / −2.8 / −2.1 | −8.8 / −7.0 / −2.2 / −2.3 / −1.1 / +0.2 |
| Cost 67.6 bp | −4.8 / −4.5 / −0.8 / −1.2 / −0.2 / +0.7 | −9.7 / −9.4 / −3.7 / −2.6 / −3.1 / −2.1 | −9.0 / −7.2 / −2.2 / −2.4 / −1.1 / +0.2 |
| 80% of slots filled | −5.0 / −4.7 / −1.0 / −1.3 / −0.3 / +0.7 | −10.6 / −10.1 / −4.2 / −3.1 / −3.3 / −2.1 | −9.5 / −7.4 / −2.3 / −2.5 / −1.2 / +0.2 |

### Sleeve-proxy sensitivity (amendment 1), S0 / S2

| Sleeve proxy | W1 | W2 | W3 |
| --- | --- | --- | --- |
| **Nifty 500 (primary)** | −4.4 / −0.8 | −9.4 / −2.4 | −8.8 / −2.3 |
| NIFTY500 MULTICAP (mid/small tilt) | −4.7 / −1.1 | −8.4 / −1.6 | −8.7 / −2.3 |

The MULTICAP rows are not exactly like-for-like: MULTICAP lacks some
sessions (13 dropped in W2, 74 in W3, where it starts 2005-04-01), and CAGR is
annualised as sessions ÷ 252.

**Nifty500 EW, over its only span (2024-12-17 → 2026-11-30, W4):** S0 −2.7,
S2 −2.0. The window is short, and the proxy (Nifty 500 + DY − TD) rose only
3.4%/yr in it.

## Descriptive additions (computed AFTER the primary results; arithmetic, not tests)

| Window | Break-even sleeve alpha, pp/yr on the deployed sleeve: S0 / S5 / S1 / S2 / S3 | S0 with slots re-based to 10% of equity at each reset |
| --- | --- | --- |
| W1 (4.7 yr) | 10 / 12 / 1.2 / 2.1 / 0.0 | −4.3 pp/yr (invested 50%) |
| W2 (5.7 yr) | 29 / 36 / 12 / 8.5 / 17 | −8.4 pp/yr (invested 51%) |
| W3 (21.9 yr) | 97 / 109 / 43 / 45 / 40 | −6.6 pp/yr (invested 51%) |

**Break-even alpha** is the alpha the sleeve must earn just for the account
to match the market.

**Why it grows with the horizon:** with fixed ₹10k slots, whatever the sleeve
earns, skill included, piles up as idle cash and never compounds, while the
benchmark compounds on the whole account. The jump from W1 (10) to W2 (29)
comes mostly from the market's level (proxy 7.6%/yr against 16.4%), not from
the horizon (4.7 against 5.7 years).

**The re-based variant** keeps every percentage limit but sets
`TRADING_CAPITAL` equal to equity at each reset. It shows how the drag
splits:
- **the 5 × 10% deployment cap** is most of it;
- **never redeploying profits** adds about 1–2 pp/yr over long horizons.

## What this establishes

**1. The structural drag is confirmed without the stock-level simulation.**
- With no skill, every slot filled and no stops, the approved structure
  trails the Nifty 500 proxy by **4.4 pp/yr (2015–19), 9.4 (2020–25) and 8.8
  over 22 years**.
- On every reported row (21 sensitivity rows plus the MULTICAP sleeve) it
  trails by **3.7–6.0 pp/yr in W1, 8.4–11.0 in W2 and 7.7–9.8 in W3**.
- The pre-fix stock-level figures (W1 −8.9, W2 −8.3) bracket this run's
  primary from both sides; this run does not explain the difference. Their
  seed ranges are withdrawn; the stock-level re-run waits for D2.

**2. S5, the only core allowed today, barely helps** (−4.2 / −9.1 / −7.1).

**3. With a core of half the account or more (S1–S3), the drag shrinks to
0–3.5 pp/yr.** What remains is:
- the sleeve's own costs (about 1% of the account a year);
- the sleeve's profits sitting idle under fixed caps;
- in S1, S3 and S4, the Nifty 50 against Nifty 500 difference, which is a
  benchmark choice, not a cost.

**4. Selection skill cannot rescue S0.**
- Over a five-year window S0 needs about 10–29 pp/yr of sleeve alpha just to
  keep up.
- QuantTerm's best unproven point estimates are +3–6 pp/yr gross.
- Under S2 the hurdle is about 2–8.5 pp/yr over five years: demanding, but
  within the range a real edge could reach.

**5. Fixed rupee slots are a second, separate lever.** Over long horizons
they stop profits from compounding. The owner can change that without
touching any percentage limit, by re-basing `TRADING_CAPITAL` to equity
periodically. It is worth about 1–2 pp/yr over long horizons, and is not
needed for the core decision.

**What it does NOT say:**
- nothing about QuantTerm's selection skill;
- nothing about future returns;
- nothing about which factor tilt to choose. That is Track 1, and still
  governed by its own pre-registered rule.
