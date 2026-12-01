# Track 1 study, PRE-REGISTERED before any data are fetched: NSE factor indices vs Nifty 500 (1 Dec 2026)

**Purpose:**
- **Decision support for D9 (portfolio structure).** Is a long-only factor
  tilt (momentum, value, low volatility) implementable in India, and how did
  it behave AFTER each index was launched (live, out of sample) as against
  its backfilled history?
- **Not a QuantTerm strategy look.** No QuantTerm signal is evaluated, no
  outcome selects a QuantTerm candidate, and no reserved data are touched.

**Data (permitted):**
- Upstox daily candles for these 9 keys, fixed now:

  | Factor | Indices |
  | --- | --- |
  | Momentum | `Nifty200Momentm30`, `Nifty500Momentm50` |
  | Value | `Nifty200 Value 30`, `Nifty500 Value 50`, `Nifty50 Value 20` |
  | Low volatility | `NIFTY100 LowVol30`, `Nifty500 LowVol50` |
  | Multicap | `NIFTY500 MULTICAP` |
  | Benchmark | `Nifty 500` |

- **Budget:** ≤ 30 requests (≤ 3 decade windows per key). Stored privately,
  outside any checkout.

**Index launch dates** split each series into BACKFILLED and LIVE. They come
from NSE Indices' public factsheets, entered by the owner or from a permitted
source. NSE web automation is not used. Until each is entered, every result
is reported as "launch date unverified" and the backfilled/live split is not
claimed.

**Measures, fixed now, for each index against the Nifty 500 (both PRICE
indices, so dividends are excluded from both):**
1. Annualised return difference and tracking error.
2. Beta and the alpha intercept, monthly, with Newey–West SE.
3. Maximum drawdown and its relative value.
4. Each measure for (a) the full history, (b) the LIVE period only,
   (c) 2021-08 → 2025 (the window of QuantTerm's own momentum study, for
   consistency checking).

**How results may be used, decided now:**
- **The primary is the LIVE-period alpha**, reported with its CI, whatever its
  sign.
- **Backfilled-period results are labelled IN-SAMPLE** (index design used that
  history) and never used to choose a tilt.
- **D9 picks a factor family only if** it is supported by BOTH the long-run
  academic premia (IIMA long-short, 1994–2025) AND a non-negative LIVE-period
  point estimate. Results are never ranked to pick the best-performing index.
- **ETF choice within a family** follows index methodology, total expense
  ratio, tracking difference and liquidity (F-C depth), never trailing
  returns.

**Not inferred:**
- no claim of QuantTerm selection skill;
- no dividend-inclusive comparison (price indices only);
- no forecast of future premia.
