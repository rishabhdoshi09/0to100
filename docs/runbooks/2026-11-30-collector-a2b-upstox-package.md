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
| U3 Quote-vs-candle agreement and restatement | The 1 Dec morning follow-up: 8 keys, 30 Nov bar; 7-year re-fetch | **Passed** 1 Dec 07:31: 8/8 equal, 0 restatements in about 13,750 sessions |
| U3b Closing semantics (A3, 1 Dec 09:16) | Evening close vs the next session's `prev_close_price`, 2,983 dated names; 16 candle cross-checks | **Material, corrected.** The evening close is the last trade: 47% of names differ (median 34 bp). `prev_close_price` = Upstox's candle close on 16/16 checked names; the evening open, high, low and volume = the candle's. Outcomes now exit at the official close (receipt captured the next session, re-derived by `verify`). Reviewed independently (`docs/audits/2026-12-01-official-close-review.md`). Unmeasured and buffered, not assumed: CA listing timeliness (maturity waits 3 sessions; `ca-lag` measures it) and dividend adjustment on ex-dates (such rows stay UNRESOLVED). Results: `docs/research/upstox_pilot_2026-11-30.md` |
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
| U6 Owner: "approve A2-b collector" | Owner, 30 Nov 21:40 IST: approved **conditionally** on U1–U7, the morning follow-up, exact-SHA CI, a final-code rehearsal, a verified seed, memory, storage, stable power, correct launchd, integrity verification | **Conditionally approved** |
| U7 Owner: "approve Upstox seed" | Owner, 30 Nov 21:40 IST: one-time, bounded, about 260 sessions, after the data-quality and host-resource gates. Plan: 3,016 keys plus the master; cap = plan + 1% retry allowance (3,047); 261 sessions retained; measured storage about 7.6 KB raw per stock + about 100 KB per seeded session file, about **50 MB** in all (not 15 MB) | **Conditionally approved** |
| U5c Final-code rehearsal (real data, 9201a588) | R2b (start 30 Nov, no seed): acquisition SESSION (8 requests), freeze of 2,641 rows, shadow ledger ran, `verify ok` (publication receipt), peak RSS 268 MB. R2a (start 1 Dec): real 10-stock seed `--as-of 2026-11-30`, 12 requests (cap 22), 261 sessions 2025-11-10 → 2026-11-27, completeness per stock, `verify ok`. Roots: `/Users/apple/QuantTermResearch/rehearsal-upstox-final-20261130/` (labelled test) | **Passed** |
| U5e Final-code rehearsal at the deploy candidate **79725e47** (CI 5/5) | R3: real 10-stock seed `--as-of 2026-11-30` after review cycle 9. Complete, 261 sessions, 12 wire requests (cap 22), master attempt recorded, `verify ok` with full re-hashing. On the first attempt the host guard correctly paused the seed before any request: the charger had come off (23:15) | **Passed** |
| U5d Resources at full scale (synthetic, offline) | 3,000 stocks × 261 sessions: seed assembly peak 168 MB RSS; first freeze **9 s at 556 MB peak RSS**; swap unchanged (1.5 GB free). The evening freeze is the heaviest moment: no other heavy job beside it | **Passed** |
| U8 Shadow ledger | `research/prospective/shadow_upstox.py`: own spec, outside the collector root, run inside each tick after the freeze | Built, tested (7 tests) |

| U5f Rehearsal at the deploy SHA **34ebdbb1** (CI 5/5) | **R4:** real 10-stock seed on a test root. Complete, 261 sessions, 12 requests (cap 22), CONFIG declares `exit_close`, `verify ok`. **R5:** today's REAL full quotes (A3) replayed offline through `capture_official` and `verify` on a labelled copy of r2b, with 0 requests. The 09:30 attempt was PENDING (14 unrolled quotes); the 15:50 attempt wrote 2,983 official closes, 1,397 differing from the evening close (matching A3 exactly), 0 suspect; `verify ok` re-derived every value from raw. Roots: `/Users/apple/QuantTermResearch/rehearsal-upstox-official-20261201/` (labelled test) | **Passed** |

## Activation record (1 Dec 2026)

| Step | Result |
| --- | --- |
| Code | Frozen detached checkout `/Users/apple/QuantTermResearch/code-34ebdbb1` at 34ebdbb1 (clean; CI 5/5 at that exact SHA) |
| init | 09:46 IST, `--start 2026-12-01`, schema prospective-eod-upstox/1, `exit_close` declared, not a test root |
| Seed | 09:46 → 10:19 IST (before the 16:30 cutoff): complete, 261 sessions, **3,007 requests (cap 3,037), 0 errors, no pauses**, label BACKFILL_NOT_PROSPECTIVE. Completeness: 3,005 stocks; 2,379 with full history; 2,902 history-eligible; 734 also turnover-eligible and ordinary; 1 without history |
| verify | ok (chain empty before the first freeze); 18 s, peak RSS 88 MB; root 43 MB |
| launchd | `com.quantterm.research.prospective-upstox` bootstrapped 12:42 IST from the frozen checkout, `--shadow-root /Users/apple/QuantTermResearch/shadow-upstox`, **no `--intel` flags**. First tick: exit 0, nothing due before 16:30, 150 CA lists (0 errors), shadow ledger ran, no errors |
| Unchanged | The NSE collector stays paused (its agent is not loaded); the series are never pooled; the production desk is not touched; live trading HARD-LOCKED |
| Expected next | ≥ 16:30 1 Dec: acquire, SESSION, FREEZE before 09:00 2 Dec, shadow prediction. 2 Dec from 09:20: official-close capture for 1 Dec (morning attempt; final after 15:45). Outcomes wait for the listing buffer |

## Execute (only after U1–U7)

**Planned start: Tue 1 Dec 2026**, the earliest session that can be collected
after every gate.
- Upstox serves a session's daily candle only after the evening, so the seed
  can end at 30 Nov only when fetched on the morning of 1 Dec.
- A seed fetched on the start day is allowed if it finishes before the start
  session's 16:30 acquisition.
- The return from the last seeded session (30 Nov) to the first live one
  (1 Dec) is always withheld as SEED_BOUNDARY.
- The 1 Dec freeze is made after its close and before the 2 Dec open. Nothing
  is backdated.
- If any gate fails on 1 Dec, the start moves to the next session after the
  failure is resolved. An unused root is simply re-initialised with the new
  start.

```zsh
SHA=<deploy SHA with U4 green>
NEW=/Users/apple/QuantTermResearch/code-${SHA:0:8}
git -C /Users/apple/0to100 worktree add --detach $NEW $SHA
ROOT=/Users/apple/QuantTermResearch/prospective-upstox
SHADOW=/Users/apple/QuantTermResearch/shadow-upstox
START=2026-12-01
cd $NEW
PY=/Users/apple/0to100/.venv/bin/python; export QT_HOST_ENV_FILE=/Users/apple/0to100/.env
$PY -m research.prospective.upstox_collector init --root $ROOT --start $START
# U7: the one-time seed, after the morning follow-up passes, finishing before 16:30 IST on START.
# Resumable: on a pause (power, swap, disk, rate limit) run the same command again.
$PY -m research.prospective.upstox_collector seed --root $ROOT --as-of 2026-11-30 --owner-approved-seed
$PY -m research.prospective.upstox_collector verify --root $ROOT          # must be ok before launchd
PL=~/Library/LaunchAgents/com.quantterm.research.prospective-upstox.plist
sed -e "s#__CODE__#$NEW#g" -e "s#__ROOT__#$ROOT#g" -e "s#__SHADOW__#$SHADOW#g" \
    $NEW/deploy/launchd/com.quantterm.research.prospective-upstox.plist > $PL
plutil -lint $PL && launchctl bootstrap gui/$(id -u) $PL
# check: the first tick after 16:30 acquires START, freezes, writes the shadow prediction; verify -> ok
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
