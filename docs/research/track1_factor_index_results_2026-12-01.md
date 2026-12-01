# Track 1 results: NSE factor price indices vs Nifty 500 (1 Dec 2026). DESCRIPTIVE; decision support for D9

**What was run:**
- **Protocol:** `track1_factor_index_study_prereg_2026-12-01.md`. It was
  committed before any data were fetched, and the analysis code was committed
  before the run (8e701101).
- **Data:** Upstox daily candles, 27 requests. Raw data are kept privately in
  `/Users/apple/QuantTermResearch/track1-factor-index-20261201`; only derived
  statistics are reported here.

**Caveats fixed in the protocol:**
- **Price indices only:** dividends are excluded from both sides, and value
  and low-volatility indices typically yield more.
- **In-sample history:** history before each index's launch is NSE's backfill
  and in-sample to index design.
- **No live-period claim yet:** the LIVE split waits for verified launch
  dates.
- **Short history for some keys:** several newer indices have only 1–2 years
  on Upstox.

| Index | Span (Upstox) | Ann. diff vs Nifty 500 | Beta | Alpha/mo (NW t) | Max DD (vs bench) | 2021-08 → 2025 alpha/mo (t) |
| --- | --- | ---: | ---: | --- | --- | --- |
| Nifty200 Momentum 30 | 2005-05 → 2026-11 (259 m) | **+4.5%** | 0.92 | **+0.44% (2.33)** | −63% (−61%) | −0.28% (−0.84) |
| NIFTY100 Low Vol 30 | 2005-05 → 2026-11 (250 m) | **+2.0%** | 0.76 | **+0.39% (3.71)** | **−46% (−61%)** | +0.14% (0.83) |
| Nifty50 Value 20 | 2009-02 → 2026-11 (214 m) | +1.2% | 0.86 | +0.25% (1.82) | −23% (−30%) | −0.00% (0.00) |
| NIFTY500 Multicap | 2005-05 → 2026-11 (259 m) | +1.1% | 1.06 | +0.04% (0.68) | −64% (−61%) | +0.04% (0.43) |
| Nifty500 Momentum 50 | 2024-12 → (24 m) | −6.9% | 1.11 | −0.54% (−0.91) | — | — |
| Nifty200 Value 30 | 2025-01 → (23 m) | +5.9% | 1.00 | +0.51% (0.72) | — | — |
| Nifty500 Value 50 | 2025-01 → (23 m) | +4.0% | 0.92 | +0.37% (0.58) | — | — |
| Nifty500 Low Vol 50 | 2025-04 → (20 m) | +0.9% | 0.81 | +0.19% (0.80) | — | — |

## What this does and does not say

**1. The long histories show positive long-only premia for momentum and low
volatility** against the Nifty 500, about 20 years each.
- Low volatility also carries a much smaller maximum drawdown.
- This agrees in sign with the IIMA long-short premia (WML +10.7%/yr).
- **But** most of these histories are backfilled, and therefore in-sample to
  index design. They are not out-of-sample evidence.

**2. In QuantTerm's own study window (2021-08 → 2025) every factor index was
flat or negative** against the Nifty 500. This independently reproduces
QuantTerm's null results for momentum and low volatility in that window. It
supports the gap-map reading (G5, G6) that those nulls reflect a short,
factor-unfriendly window and low power, not the absence of a premium.

**3. Selection at the index level is NOT done here.** Under the protocol:
- D9 may adopt a factor family only if its LIVE-period estimate (after a
  verified launch date) is non-negative AND the academic premium supports it;
- ETFs are chosen by methodology, cost, tracking and liquidity.

**4. Nothing here is QuantTerm alpha.** It is evidence about harvesting
documented premia cheaply, which is Track 1.

## LIVE split (after launch: out of sample), added 1 Dec 09:50 IST

**Launch dates:** from permitted secondary sources, with no NSE web
automation. Each live period starts at the first full month after launch, so
no backfilled month can enter.

| Index | Launch date and evidence | LIVE period used |
| --- | --- | --- |
| NIFTY100 Low Vol 30 | **8 Jul 2016**. Two sources: the index factsheet (Aug 2018 copy hosted on freefincal.com, read directly), whose fields give "Launch Date … July 08, 2016" and base date April 01, 2005; and the NSE Indices press-release file dated 08-07-2016 announcing the index (found by search) | Aug 2016 → Nov 2026 (115 months) |
| Nifty200 Momentum 30 | **25 Aug 2020**. The NSE Indices press-release file dated 25-08-2020 (found by search). A 16 Sep 2020 article (freefincal.com, read) calls it "a new strategy index" whose "entire history is based on backtested data" | Sep 2020 → Nov 2026 (75 months) |
| Nifty50 Value 20 | **Unverified.** One search summary says 28 Mar 2014; the copy that was read does not state it | Not split |
| Others | Launched within the last two years, or not a factor index | Not split |

| LIVE (price indices vs Nifty 500) | Ann. return diff | Beta | Alpha/mo (NW t) | Max DD (bench) | Backfilled period, for contrast |
| --- | ---: | ---: | --- | --- | --- |
| Nifty200 Momentum 30 | +0.3% | 1.05 | **−0.00% (−0.01)** | −29% (−18%) | alpha +0.44%/mo (t 2.33) |
| NIFTY100 Low Vol 30 | −1.6% | 0.76 | **+0.12% (1.07)** | **−22% (−30%)** | alpha +0.39%/mo (t 3.71) |

**What the LIVE evidence says, under the pre-registered rule:**

1. **Momentum (Nifty200 Momentum 30):** the backfilled alpha did not survive
   launch. Over six live years the alpha point estimate is −0.0021% a month:
   zero, and strictly negative.
   - The pre-registered D9 condition (a non-negative LIVE-period point
     estimate) is **not met**, by a hair.
   - Live beta was 1.05, with a deeper drawdown than the market.
   - So NSE's long-only momentum index has delivered market exposure, not
     alpha, out of sample.
   - The live sample is short for a premium of about 0.5% a month (2.49 × the alpha SE of 0.34%/mo gives an MDE of about 0.8%/mo). This is "no live evidence", not "disproved".
2. **Low volatility (NIFTY100 Low Vol 30):** the LIVE alpha is positive,
   +0.12% a month (about +1.4% a year), but not significant (t 1.07).
   - Beta was 0.76, and the maximum drawdown −22% against −30%.
   - Because price indices exclude dividends and low-vol names yield more, the
     total-return alpha is, if anything, understated.
   - The LIVE condition is **met**.
   - The academic-premium condition was pre-specified as the IIMA long-short
     library, which **has no low-volatility factor**. That condition cannot be
     met by construction. The owner decides whether other published evidence
     suffices; this document does not substitute it after the fact.
3. **Backtest decay is visible in both:** live alpha is far below backfilled
   alpha (momentum 0.44 → 0.00; low vol 0.39 → 0.12 a month). Any backfilled
   index or published backtest should be discounted accordingly.

**Not inferred:** this is not QuantTerm alpha and not a forecast. Value 20
remains unsplit until a launch date is verified.
