# Upstox pilot: first authenticated measurements (30 Nov 2026)

**Status:**
- **Done:** the Upstox-only capability validation.
- **Not run:** the cross-source validation, because owner decision D2 (continued
  use of the held NSE copies) is unresolved.

**Where things are:**
- Store and report: `/Users/apple/QuantTermResearch/upstox-pilot-20261130/`
  (`manifest.jsonl`, content-addressed `raw/`, `pilot_report.json`). Internal
  SSD, about 3 MB.
- Code: `research/sources/upstox_history.py` and `upstox_capability.py`.

**Rules for this document:**
- No raw Upstox values appear here or in the repository. The repository is
  public, and Upstox's policy forbids redistribution. Only dates, counts, shares
  and ratios are reported.
- Nothing here is a predictive look.

## What was run

| Time (IST) | Call | Requests |
| --- | --- | --- |
| 19:59 | Authenticated connection check (`market/status`) | 1 |
| 20:07 | Pilot: health check, 33 daily-candle windows (11 keys × 3 decades, 2000-01-01 → 2026-11-30), Upstox corporate actions for the 8 pilot equities, one market-quote OHLC (1d) for the 11 keys | 1 + 33 + 8 + 1 |
| 20:37 | Health check and a 1-key recent-window probe; **9 unintended retries** of the delisted windows (defect D-3 below, fixed) | 1 + 9 + 1 |
| 21:00 | Health check and the 1-key recent-window probe | 1 + 1 |
| **Total** | **57 GETs**: 44 candle, 8 corporate-action, 1 quote and 4 health requests | |

**Rate limits:**
- No HTTP 429; the circuit never opened.
- The heaviest minute was about 43 requests, against a limit of 500.

**Token:**
- The Analytics Token authenticated on every call (read-only, GET-only).
- The host `.env` carries the same `UPSTOX_ANALYTICS_TOKEN` line twice (identical
  values). This is harmless, and that file is the owner's to tidy.

## Upstox-only results

### Coverage (measured, per key)

The reference calendar is Upstox's own Nifty 50 series:
- 6,690 sessions from 2000-01-03 to 2026-11-27;
- 31 of them are weekend or special sessions (Muhurat, budget Saturdays,
  DR sessions);
- no equity trades on a date the reference lacks.

| Series | First | Last | Sessions | Missing vs reference (weekday / weekend) | Notes |
| --- | --- | --- | --- | --- | --- |
| Nifty 50 | 2000-01-03 | 2026-11-27 | 6,690 | reference | — |
| Nifty 500 | 2000-01-03 | 2026-11-27 | 6,689 | 1 / 0 (2020-01-07) | 4 bars with inconsistent OHLC (2001-02-26, 02-27, 03-01; 2009-05-18) |
| India VIX | 2009-03-02 | 2026-11-27 | 4,384 | 14 / 0 | Holes 2009-12-07..11 (5) and 2013-04-22..05-03 (8), plus 2019-07-02; 3 sessions served twice with different values (2015); 2,312 bars stamped with a time of day |
| Reliance | 2000-01-03 | 2026-11-27 | 6,690 | 0 / 0 | Complete, special sessions included |
| TCS | 2004-08-25 (listing) | 2026-11-27 | 5,503 | 3 / 17 | Pre-2019 Muhurat and Saturday sessions absent |
| HDFC Bank | **2003-01-01** | 2026-11-27 | 5,895 | 25 / 21 | **22-session hole 2004-05-24 → 2004-06-22**; special sessions absent before 2019 |
| Infosys | **2003-01-01** | 2026-11-27 | 5,895 | 25 / 21 | Same hole and gaps as HDFC Bank |
| Tata Consumer (ex-TATAGLOBAL) | **2003-01-01** | 2026-11-27 | 5,895 | 25 / 21 | Same hole and gaps; one session served twice with different values (2015-12-31) |

**What this means:**
- "From January 2000" is the endpoint's limit, not per-key coverage. Three of
  the four large caps that listed before 2003 start on **2003-01-01**.
- Missing special sessions and a month-long 2004 hole in three names mean an
  Upstox-only history is not session-complete before 2019.
- The renamed company is served under its ISIN across the rename (series
  continuous).

### Delisted instruments: not served

- **Historical candles:** all three delisted ISINs answer **UDAPI100011**. That
  is Upstox's documented "doesn't match any of the recognized keys", for every
  window. The three are Mindtree (merged 2022), IDFC Ltd (merged 2024) and the
  Tata Motors DVR (2024).
- **The format check passed:** the keys are well formed, and a format error
  would be UDAPI1021.
- **Suspended file:** these keys are listed with the same `instrument_key` in
  `suspended-instrument.json.gz`, so being listed there does not mean history
  is available.
- **Quote endpoint:** it **omits unknown keys silently** (8 of 11 answered, no
  error). Any consumer must check completeness key by key.

**Consequence:**
- **Upstox history is survivorship-biased.** A company that no longer trades
  has no Upstox history, even when it delisted recently.
- Upstox cannot define a historical universe. The held NSE panels (D2) remain
  the only survivorship-complete source.

### Corporate actions

**The corporate-actions endpoint covers only about the trailing 12 months:**
- Every list returned events with ex-dates from 2026-01-16 to 2026-11-03.
- The endpoint takes no date parameters.
- The example in Upstox's own documentation (a Reliance dividend, ex
  2025-08-14) is no longer returned.

**Consequences:**
- No historical event table can come from Upstox.
- Dividend-inclusive *historical* returns cannot be built from Upstox alone.
- None of the five served pilot equities had a bonus or split inside the
  window. So the split/bonus adjustment of the candles **cannot be dated from
  Upstox**.

**Indirect Upstox-only evidence on split/bonus:**
- Across 26 years of the five large caps there is **no overnight gap of 25% or
  more**.
- Two closes moved more than 25%, both with an open gap near 1.00:
  - HDFC Bank, 2004-05-18;
  - Infosys, 2003-04-10.
  These are intraday market moves, not share-count events.
- A raw series opens near 1/F on the ex-date of any bonus or split with
  F ≥ 1.5.
- So either none of these names had such an event since its series began, or
  the candles are back-adjusted for them. Public record lists several, but the
  dated confirmation needs a historical action table (the held NSE CA table,
  D2).

**Dividends:** an indicative test pooled the 9 Upstox-dated dividend ex-dates
of 2026. It compared each market-adjusted open gap with the dividend yield:

| Measure | Value |
| --- | --- |
| Mean market-adjusted gap | −0.61% |
| Mean yield | 1.28% |
| Standard error | 0.26% |
| z against "raw" | +2.61 |
| z against "adjusted" | −2.39 |

Both hypotheses are rejected at 2σ, so the result is **UNDETERMINED**. Only a
raw reference settles it (cross-source, D2).

### Timing, restatement, cross-endpoint agreement

- **Today's bar is not in the daily candles the same evening.** The 30 Nov
  candle was **not served at 20:07, 20:37 or 21:00 IST**. The market-quote OHLC
  carried the 30 Nov bar in `live_ohlc` at 20:07, with `prev_ohlc` null.
- **Restatement:** three sessions (25–27 Nov) were re-fetched 50 minutes
  apart, with 0 changes. The full 7-year re-fetch of 8 keys is the follow-up
  (below).
- **Quote against candle:** nothing to compare yet. No candle exists yet for
  the quote's date. Follow-up below.
- **Clock:** the server `Date` header is present, and skew was about 0.5 s
  (the collector's freeze check needs it).

### Data-quality facts any consumer must handle

1. **Time-of-day stamps:** daily candles are stamped `T00:00` in some periods
   and `T09:15` (sometimes `T09:16`, `T09:51`, `T09:56`, `T08:58`) in others.
   About 716 per equity sit around 2016–2018, and 2,312 for India VIX. Key by
   session date.
2. **Duplicate sessions:** a session can be served twice in one response with
   different values (four sessions in the pilot). Neither value is chosen; the
   session is a conflict.
3. **Inconsistent bars:** Nifty 500 has 4 bars with an inconsistent OHLC, and
   India VIX has 1.

## Cross-source validation: prepared, not run (D2)

`python -m research.sources.upstox_history --root <store> --offline --cross-source --d2-confirmed --bhav /Users/apple/0to100/logs/bhav`
compares Upstox closes with the held NSE bhavcopy. It makes no request
(`--offline`), and **without `--d2-confirmed` it stops before reading
anything**.

Once D2 is confirmed, it settles these points:
- **Price agreement:** whether Upstox's close is NSE's official closing price.
  NSE's close is the last-30-minute VWAP, not the last trade.
- **Split/bonus adjustment:** whether it is applied, and since when. The
  mismatch ratios step at ex-dates.
- **Dividend adjustment:** whether it is applied.
- **Volume:** whether volume is adjusted as well.
- **ISIN changes:** whether Upstox stitches across them (HDFC Bank's current
  key serves history from 2003, through its face-value splits).
- **Special sessions:** whether they are missing in Upstox only.

## Defects found and fixed (each with a test that fails on the old code)

| # | Defect | Fix |
| --- | --- | --- |
| D-1 | `assemble()` keyed daily bars by timestamp. With Upstox's mixed time stamps, overlapping windows would count one session twice | Day, week and month bars are keyed by session date |
| D-2 | A session served twice with different values was invisible: it became two rows | Recorded as a conflict; the kept bar is marked `conflict` and excluded by consumers |
| D-3 | UDAPI100011, a definitive "not recognised", was retried on every run; **9 requests were spent this way** | `NOT_SERVED`, terminal unless `retry_not_served`; older ERROR records with that code count as terminal |
| D-4 | `pilot_chunks()` planned its last window to *today*, so a later run would re-fetch it | The end is pinned to the window already in the store |
| D-5 | A window fetched on its own end date was "complete" although the day's candle comes later | Provisional until a fetch after its end date |
| D-6 | The pilot required, and read, the held NSE files by default | Upstox-only by default; cross-source behind `--d2-confirmed` |
| D-7 | Same-day dividends (interim plus special) would be counted twice in the dividend test | Pooled per ex-date |

## Follow-up (bounded, about 11 requests; scheduled 1 Dec 07:40 IST)

`--max-requests 9 --recent-probe 2026-11-30 --probe-keys 1` re-fetches:
- the 8 provisional decade windows, now final;
- the reference probe.

It measures:
- quote against candle for 30 Nov (8 keys);
- restatement over about 1,700 sessions × 8 keys between two fetches a night
  apart;
- whether the 30 Nov candle is served by morning.

## What this means

**For the qualified-history plan:**
- Upstox cannot replace the held NSE panels. It has:
  - no delisted names;
  - no history-wide corporate actions;
  - pre-2019 session gaps.
- Upstox can **extend current constituents** and supply **prospective** data.
- Historical predictive research stays on the held panels (D2).

**For the collector (A2-b):**
- **Prices:** the evening quote snapshot, because the candles are not
  available the same evening. Each bar must be dated the session collected.
- **Adjacency:** comes from the verified calendar, with a later confirmation by
  Upstox's reference candles.
- **Corporate actions:** need a bounded per-ISIN rotation, because lists cover
  12 months only.
- **Package:** `docs/runbooks/2026-11-30-collector-a2b-upstox-package.md`.
