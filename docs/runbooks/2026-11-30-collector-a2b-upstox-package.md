# A2-b · Upstox-sourced prospective collector (PREPARED, NOT DEPLOYED)

**Status:**
- **Prepared and tested:**
  - code `research/prospective/upstox_collector.py`;
  - rehearsal `tests/test_prospective_upstox.py` (12 tests on a synthetic source
    over the verified 2026 calendar);
  - template `deploy/launchd/com.quantterm.research.prospective-upstox.plist`
    (**not loaded**).
- **Untouched:** the NSE collector (`com.quantterm.research.prospective`, code
  `2804934b`) stays paused since 30 Nov 10:16 for source permission.
- **Nothing runs** until the owner's words below.

## Why a new series, not a swap

The NSE collector's features come from `sec_bhavdata_full`:
- delivery %;
- exchange turnover;
- PREV_CLOSE adjacency.

Its identity comes from the CM bhavcopy. Upstox has none of these fields. So
the Upstox collector is a **new evidence series**:
- schema `prospective-eod-upstox/1`;
- its own root and `CONFIG.json` hash;
- recorded as `"pooling": "never pooled with prospective-eod/1"`.

No evaluation pools across that boundary, and that includes the shadow ledger.

## Design (from the measured pilot, `docs/research/upstox_pilot_2026-11-30.md`)

| Element | NSE collector | Upstox collector |
| --- | --- | --- |
| Prices | `sec_bhavdata_full` archive | `market-quote/ohlc?interval=1d` after 16:30 IST, for every ordinary NSE_EQ key (about 3,015 keys, 7 requests). Only the leg dated the session is used: `live_ohlc` in the evening, `prev_ohlc` the next day |
| Completeness | Archive present | ≥ 98% of keys answered (the endpoint drops unknown keys silently) and ≥ 97% of answers dated the session, else PENDING |
| Identity | CM bhavcopy ISIN file | Upstox's daily instrument master (public BOD file, 1 request); series keyed by ISIN |
| Adjacency | NSE PREV_CLOSE chain | Verified NSE calendar between consecutive stored sessions at freeze. **Before maturity**, Upstox's own Nifty 50 candles confirm each pair, plus a quote-vs-candle check on 5 bars (6 requests per session, the next day) |
| Features | 17 | 15: no `deliv_pct_5` or `deliv_pct_60`; turnover is an **estimate** (typical price × volume) |
| Corporate actions | NSE CA table | Upstox per-ISIN lists (about 12 months each), **≤ 150 per tick**, large movers first, each name at least weekly. Share factors only when the ratio and the details text agree, else UNRESOLVED (return withheld). Nothing on or before the seed date |
| History | 260 archived sessions | **One-time seed** from Upstox daily candles (about 3,016 requests), labelled BACKFILL_NOT_PROSPECTIVE |
| Clock | NSE server `Date` | Upstox server `Date` (now in the client's provenance) |
| Freeze, MISSED, chain, maturity, verify | as before | Same rules, same deadlines (09:00 IST next session; 10-minute margin) |

**Daily request budget (after review UPX-02):**
- 1 master;
- 7 quotes;
- 6 reference and spot checks;
- about 850 corporate-action lists, one per eligible name per session, at
  most 150 per tick.
- About **865 GETs** in all, under the 80% pacing of 500/min and 2,000 per
  30 min.

The per-name daily list is what lets an outcome mature with dividends
accounted for. A name whose list cannot be fetched settles
UNRESOLVED_CA_UNAVAILABLE five sessions later, never OK.

**Storage:** about 120 KB per session of bars plus raw responses, roughly
60 MB per year. The disk floor is 3 GiB free, as for the NSE collector.

**What it cannot do (recorded, not hidden):**
- **No full-history repair.** A session missed on two evenings running is never
  recovered:
  - the next evening's `prev_ohlc` recovers one missed evening;
  - a longer hole stays SESSION_MISSING, and returns across it are withheld.

  A bulk repair would need its own approval.
- **No stitching across ISIN changes.** A split that changes the ISIN starts a
  new series. Its liquidity history restarts, and it re-qualifies after 60
  sessions.
- **Mixed returns inside the seed window.** Seeded returns are Upstox-adjusted
  price returns, with dividend treatment UNDETERMINED (pilot). Prospective
  sessions apply Upstox-dated dividends explicitly. The two differ for the
  first 260 sessions and are labelled.
- **Unverified close definition.** Whether the quote close is NSE's official
  closing price is **unverified** until cross-source validation (D2). The
  daily spot checks measure only quote-vs-candle agreement inside Upstox.

## Gates (all required, in order)

| Gate | Evidence | Status (30 Nov, 21:15 IST) |
| --- | --- | --- |
| U1 Authenticated read-only access | `health()` ok | **Passed** (four calls, 0.28–0.34 s) |
| U2 Pilot measured | `upstox_pilot_2026-11-30.md` | **Passed**, Upstox-only. Cross-source waits for D2 |
| U3 Quote-vs-candle agreement and restatement | The 1 Dec morning follow-up: 8 keys, 30 Nov bar; 7-year re-fetch | Due 1 Dec 07:40 IST |
| U4 Exact-SHA CI and Product Acceptance | Success at the deploy SHA itself | At deploy time |
| U5 Rehearsal on a disposable root | init → seed (synthetic) → 5 ticks → `verify ok`; repeated on a real root with `--ephemeral-test` and **no seed** (no bulk) | **Passed.** 13 synthetic tests, plus one real tick at 21:04 IST 30 Nov on `/Users/apple/QuantTermResearch/rehearsal-upstox-20261130` (labelled test). Results below |

**The real rehearsal tick (U5):**
- **Requests:** 8 (1 master, 7 quote batches).
- **Coverage:** 3,015 of 3,015 keys answered; 3,012 bars dated 30 Nov (3 names
  did not trade).
- **Clock skew:** 0.16 s.
- **Freeze:** SESSION, then a FREEZE of 2,643 ordinary INE rows. All are
  SHORT_HISTORY, as expected without a seed; 854 already clear the turnover
  bar.
- **Integrity:** `verify ok`.
- **Resources:** peak RSS 141 MB; root 1.3 MB.
- **Defect found and fixed:** a crash in `fp.daily_returns` (object dtype from
  empty action frames under pandas 3; a zero divisor raised). It is fixed in
  the Upstox collector only: `fullpanel` is not changed, because its source is
  bound into panel builder digests.
| U5b Independent review | Codex review of 6c648362..f1683377: 10 findings, 9 reproduced and fixed, 1 already fixed (`docs/audits/2026-11-30-gpt-crossreview-cycle8.md`) | **Passed** |
| U6 Owner: "approve A2-b collector" | — | Not requested |
| U7 Owner: "approve Upstox seed" | One-time bulk, about 3,016 requests (about 40 min paced), about 15 MB, internal SSD | Not requested |

## Execute (only after U1–U7)

```zsh
SHA=<deploy SHA with U4 green>
NEW=/Users/apple/QuantTermResearch/code-${SHA:0:8}
git -C /Users/apple/0to100 worktree add --detach $NEW $SHA
ROOT=/Users/apple/QuantTermResearch/prospective-upstox
START=<the next session whose 09:00 deadline is at least a day away>
cd $NEW
QT_HOST_ENV_FILE=/Users/apple/0to100/.env /Users/apple/0to100/.venv/bin/python -m research.prospective.upstox_collector init --root $ROOT --start $START
# U7, a separate approval: the one-time bulk seed (ends the day before START)
QT_HOST_ENV_FILE=/Users/apple/0to100/.env /Users/apple/0to100/.venv/bin/python -m research.prospective.upstox_collector seed --root $ROOT --as-of <day before START> --owner-approved-seed
PL=~/Library/LaunchAgents/com.quantterm.research.prospective-upstox.plist
sed -e "s#__CODE__#$NEW#g" -e "s#__ROOT__#$ROOT#g" $NEW/deploy/launchd/com.quantterm.research.prospective-upstox.plist > $PL
launchctl bootstrap gui/$(id -u) $PL
# check: first tick exit 0; `python -m research.prospective.upstox_collector verify --root $ROOT` -> ok
```

**Constraints when running it:**
- Run the seed outside 18:00–21:30, behind the swap watchdog (host memory
  pressure). One heavy job at a time.
- The 2027 NSE calendar must be added before 31 Dec 2026. Otherwise every
  freeze from the first 2027 session is MISSED as CALENDAR_UNVERIFIED, exactly
  as for the NSE collector.

## Rollback

```zsh
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective-upstox
```

**What the rollback leaves in place:**
- **Nothing to remove.** The root is separate, and nothing else reads it.
- **The NSE collector is untouched** and stays paused.

## Not part of A2-b

**The desk (D3).** A desk-side Upstox price adapter, replacing bhavcopy for
the desk's history, is a separate deploy decision.

**NSE RSS clocks.** These are event dissemination clocks from the invited
`nse_rss` channel. They are not wired yet; they would be a separate, additive
log.
