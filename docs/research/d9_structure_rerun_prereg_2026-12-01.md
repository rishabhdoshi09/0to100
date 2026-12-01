# D9 structure re-run, Upstox-only: PRE-REGISTERED before any data are fetched (1 Dec 2026)

**Why:**
- The D9 package (`docs/takeover/portfolio_structure_decision_2026-12-01.md`)
  says "the re-run must precede this decision".
- The recorded figures (`core_active_assessment_2026-11-30.md`) are pre-fix
  (review QT-C5-10). Two defects are already fixed in code:
  - the slots scaled with the sleeve's own equity; they are now fixed rupee
    caps;
  - "years behind" compounded the daily differences; it now compounds each
    leg per calendar year.
- **The original inputs cannot be re-used.** Its active sleeve drew random
  names from the panel built from held NSE files, and its index legs came
  from NSE index files. D2 is unresolved, so those files are not used for
  new analysis.
- **This re-run therefore uses Upstox data only** and replaces the stock-level
  random sleeve with an index model, stated below.

**What this is:** a measurement of portfolio **structure**. No signal is
evaluated, no predictive look is spent, and no reserved outcome is read.

## Data (fixed now)

| Leg | Upstox key | Source of the bars |
| --- | --- | --- |
| Benchmark and Nifty 500 core | `NSE_INDEX\|Nifty 500` | Already held in the Track 1 store, read offline (0 requests) |
| Nifty 50 core | `NSE_INDEX\|Nifty 50` | New fetch |
| No-skill active sleeve | `NSE_INDEX\|Nifty500 EW` (equal weight) | New fetch |

- **Budget:** ≤ 8 requests (decade windows from 2005-01-01 to 2026-11-30).
- **Store:** private, outside any checkout:
  `/Users/apple/QuantTermResearch/d9-structure-20261201`.
- **Calendar:** sessions where all three series have a usable bar. A bar
  marked as a conflict is excluded. Dropped sessions are counted and
  reported.
- **Public repo:** only derived statistics are committed, never raw values.

## Model (fixed now)

**Returns:** daily price returns, plus a constant dividend yield `DY/252`
added to every equity leg AND to the benchmark.
- **Primary:** `DY = 1.2%/yr`.
- **Sensitivity:** 0% and 1.6%.
- Upstox serves no total-return index for these keys, so `DY` is an
  assumption, labelled as such.

**Cash** earns 0, as in the original.

**Benchmark:** the Nifty 500 theoretical proxy, `Nifty 500 + DY − 0.72%/yr`,
as in the original and H-INS-02.

**Core:** a buy-and-hold ETF leg. It earns `index + DY − TD`, where
`TD = 0.21%/yr` (Nifty 50) or `0.72%/yr` (Nifty 500), the measured tracking
differences. The one-way entry cost is 14 bp on day one (`allocation.core_nav`).

**Active sleeve (no skill):** capital `C`, `n` slots.
- Each slot is a position earning the equal-weight proxy (`Nifty500 EW + DY`).
  This is the expected return of a randomly chosen liquid name; idiosyncratic
  dispersion is NOT modelled.
- Every `H` sessions every slot is closed and reopened at `min(₹10,000, sleeve
  equity / n)`: fixed rupee caps (the QT-C5-10 fix). Profits therefore pile up
  as sleeve cash, and a loss can shrink the slots.
- **Cost:** half the round-trip cost on each sale and each purchase. There is
  no exit at the end of the window (the core is treated the same way).
- **Fill share** `u`: the share of slots that are filled on average.

| Parameter | Primary | Sensitivity |
| --- | --- | --- |
| `H` (sessions between slot resets) | 60 (the approved minimum hold) | 20, 120 |
| Round-trip cost per ₹10k slot | 45.6 bp (statutory + DP + 4 bp/side, `practical_executability`) | 37.6, 67.6 |
| Fill share `u` | **1.0, the best case for the active structures** | 0.8 |
| `DY` | 1.2% | 0%, 1.6% |

Stops are not modelled. With `u = 1` they could only lower the active
structures' results (more cost, more idle slots), so the primary is the
**most favourable case for the approved structure**.

**Structures:** identical to the original.
- S0 (approved): 5 active × ₹10k, the rest cash.
- S5 (allowed today): Nifty 50 ETF ₹10k + 4 active.
- S1–S4 need a limit change. S1 is a Nifty 50 core ₹50k + 5 active, S2 a
  Nifty 500 core ₹50k + 5 active, S3 a Nifty 50 core ₹70k + 3 active, and S4
  a Nifty 50 core ₹1 lakh with no active sleeve.

**Windows:**
- W1: 2015-01-01 → 2019-09-30, and W2: 2020-01-01 → 2025-09-30. These are the
  original's windows.
- W3: from the equal-weight series' first common session to 2026-11-30.
  This one is new and descriptive.

**Measures:**
- CAGR;
- the **CAGR difference against the proxy, in pp/yr** (the headline);
- the share of calendar years behind, with each leg compounded on its own;
- maximum drawdown;
- the mean invested share of the account;
- costs as a % of the account per year.

## How results are used (decided now)

1. The primary figures replace the pre-fix medians in the D9 package, the gap
   map (G1) and the scorecard. They are labelled "index-based no-skill model
   (Upstox-only); stock-level dispersion not reproduced".
2. **If even the primary (best case) S0 trails the proxy,** the structural
   finding is confirmed without relying on the stock-level simulation.
3. **The pre-fix seed ranges are withdrawn, not replaced.** The stock-level
   re-run waits for D2.
4. **Nothing here changes a limit** or chooses a factor tilt. D9 remains the
   owner's decision.
5. **Every sensitivity row is reported, whatever its sign.**

## Amendment 1 (1 Dec, committed 14:37:19 IST, before any result was computed)

*(Heading time corrected by erratum 1: it originally read "14:55 IST", which is
after the results commit; git shows 14:37:19.)*

**What happened:**
- The fetch spent 6 of the 8 budgeted requests, with 0 errors.
- **Upstox serves `Nifty500 EW` only from 2024-12-17,** with no backfill: the
  2005–2014 window came back EMPTY, and the next window held 7 bars. The
  registered sleeve proxy therefore does not exist for W1 and W2.
- The first run stopped with an error at the first window, before any
  structure was evaluated. No result has been seen.

**What changes:**

| Role | Series | Why |
| --- | --- | --- |
| **Primary sleeve proxy** | `Nifty 500` | No skill means earning the benchmark's own return before costs, so the result is pure structure (cash, caps, costs) |
| Sensitivity | `NIFTY500 MULTICAP` | A mid/small tilt closer to an equal-weight liquid universe. Already in the Track 1 store, 0 requests |
| Sensitivity | `Nifty500 EW` | Over its own span only, 2024-12-17 → 2026-11-30 (window W4) |

**Unchanged:** every other parameter, structure, window and rule above.

## Erratum note (1 Dec evening, after the results; added, nothing above changed except the amendment heading time)

- "Primary (best case)" in *How results are used* was imprecise: the primary
  fills every slot and has no stops, but its dividend yield, holding period
  and cost are central values, so some sensitivity rows trail by less. The
  results state the range over every reported row instead.
- W3 changed definition with amendment 1 without saying so: with the Nifty 500
  as the primary sleeve it starts at the first common Nifty 50 / Nifty 500
  session (2005-01-03), not at the equal-weight series' first session. It
  stays descriptive.
- Entry costs were outside the CAGR in the first report; see the results'
  erratum 1 (corrected report re-run offline, 0 requests).
