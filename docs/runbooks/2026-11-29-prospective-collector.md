# Prospective EOD collector — operating runbook

Research-only. No broker session, no order path, no production store, no
credential. Sources: official NSE archives (`nsearchives.nseindia.com`) and the
NSE corporate-filings API (`www.nseindia.com/api`). Code:
`research/prospective/collector.py`.

**Status (29 Nov 2026, 21:00 IST): ACTIVE.** Owner-approved and loaded at
~19:50 IST as `com.quantterm.research.prospective`, running frozen code
`/Users/apple/QuantTermResearch/code-6c88041f`, root
`/Users/apple/QuantTermResearch/prospective` (CONFIG `8b79945b…`), first
session 2026-11-30. Ticks so far exit 0 with nothing due. **No unattended freeze
has happened yet**: the first is due Mon 30 Nov after 18:30 IST (deadline Tue
08:50). A reviewed upgrade to `702607b0` (Integrated Filing results log) awaits
approval: `docs/runbooks/2026-11-29-collector-upgrade-702607b0.md`.

## What it does each evening

1. After 18:30 IST, fetches `sec_bhavdata_full` (OHLC, delivery) and the UDiFF
   CM bhavcopy (ISIN identity) for each due date, plus a ±10-day corporate-action
   snapshot and the day's results-dissemination log.
2. Proves the date is a session: content date equals the requested date, and
   NSE's own `PREV_CLOSE` chain links to the previous stored archive (≥97% of
   ≥200 continuing names). In a verified calendar year the calendar is the
   authority: a calendar session without an archive becomes `SESSION_MISSING`,
   never a holiday.
3. Before 08:50 IST on the next verified session (a Sunday Muhurat counts),
   freezes the full ordinary-equity denominator (ISIN `INE…`, traded that day)
   with eligibility reasons and 17 point-in-time features, hash-chained in
   commit order and stamped with the local clock checked against NSE's server
   `Date` header (refused beyond 120 s skew).
4. Matures every freeze at 1/5/10/20/60 sessions once the whole window is
   adjacency-verified: next-open entry (bar-simulated), total returns with
   splits/bonuses/dividends, `NO_ENTRY` and unresolved paths kept in the
   denominator, basket published only at ≥98% coverage.

A freeze that cannot be committed in time becomes an immutable `MISSED`
record with its root cause (`ARCHIVE_FETCHED_AFTER_DEADLINE`,
`IDENTITY_UNAVAILABLE`, `CLOCK_UNTRUSTED`, `CALENDAR_UNVERIFIED`,
`NOT_FROZEN_BEFORE_DEADLINE`). Nothing is ever backfilled as prospective.

**Evaluation rule (frozen in CONFIG.json):** a hypothesis registered at time T
may be evaluated only on freezes whose session is strictly after T.

## Live verification already performed (29 Nov 2026)

| Check | Result |
| --- | --- |
| Init against real NSE | 230 sessions seeded from disk, 52 fetched (10 Sep → 27 Nov), 5 holidays identified, 3 CA windows |
| First genuine prospective freeze | Session 2026-11-27, committed Sun 29 Nov 17:34 IST, deadline Mon 30 Nov 09:00; denominator 2,627, eligible 742 |
| Source provenance | HTTP 200, content date ✓, `Last-Modified` 27 Nov 18:25 GMT, PREV_CLOSE chain share 1.000 over 2,986 names |
| Clock | Local vs NSE `Date` skew 0.54 s |
| History gaps detected | 2026-02-01 (Budget, Sunday) and 2026-11-08 (Muhurat) — both documented specials |
| Restart | Repeat tick: no new work, every receipt byte-identical; `verify` ok |
| Backup | Copy-only to `/Volumes/Expansion/QuantTermResearch/prospective-rehearsal-20261127`, 349 files digest-verified, chain ok |

The rehearsal root lives in a session scratchpad under `/tmp` (deleted by
macOS after 3 idle days) and is labelled `ephemeral_test`; its Expansion copy is
the durable record. The activated root starts fresh.

## Footprint (measured)

≈2.0 MB per session (freeze JSON 1.27 MB; sec 141 KB; identity 209 KB; CA/FR
receipts small) → ≈500 MB/year; trailing history seed ≈36 MB. The tick stops
intake below `--min-free-gib` (3 GiB in the plist) so macOS swap keeps its
headroom. The 12 GiB floor in earlier documents was sized for the
Kite-depth design and is not needed by this collector.

## Activation (done 29 Nov; kept for re-creation from scratch)

```sh
# 0. Review the exact SHA to run (example uses the reviewed takeover head)
SHA=<approved sha>
CODE=/Users/apple/QuantTermResearch/code-$SHA
ROOT=/Users/apple/QuantTermResearch/prospective
cd /Users/apple/0to100 && git fetch origin claude/takeover-20261129
git worktree add --detach "$CODE" "$SHA"

# 1. Freeze the protocol and seed trailing history (labelled backfill)
cd "$CODE" && /Users/apple/0to100/.venv/bin/python -m research.prospective init \
    --root "$ROOT" --start <first session, e.g. 2026-11-30> --history-dir /Users/apple/0to100/logs/bhav

# 2. Install the agent (substitute paths), then start
sed -e "s#__CODE__#$CODE#g" -e "s#__ROOT__#$ROOT#g" \
    deploy/launchd/com.quantterm.research.prospective.plist \
    > ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
plutil -lint ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
```

## Daily operation

```sh
# status (also in $ROOT/status.json after every tick)
cd "$CODE" && /Users/apple/0to100/.venv/bin/python -m research.prospective status --root "$ROOT"
launchctl print gui/$(id -u)/com.quantterm.research.prospective | grep -E "state|last exit"

# integrity (re-hash chain, outcome->freeze and outcome->archive bindings)
/Users/apple/0to100/.venv/bin/python -m research.prospective verify --root "$ROOT"

# one manual tick (safe at any time; idempotent; refuses if another tick runs)
/Users/apple/0to100/.venv/bin/python -m research.prospective tick --root "$ROOT"

# backup: copy-only, digest-verified. Expansion shares the production disk,
# so this is NOT an independent backup; use the qualified device when approved.
/Users/apple/0to100/.venv/bin/python -m research.prospective backup --root "$ROOT" \
    --dest /Volumes/Expansion/QuantTermResearch/prospective-backup
```

## Stop

```sh
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective
```

Stopping loses nothing already committed. Sessions whose deadline passes while
stopped become `MISSED` on the next tick — by design.

## Recovery

| Symptom | Action |
| --- | --- |
| `verify` reports a chain break or changed archive | Stop. Do not edit files. Copy `$ROOT` aside, restore from the latest backup, run `verify` on the restore, compare `chain.jsonl` prefixes. |
| `Another tick holds the lock` repeatedly | Check `ps` for a hung python tick; kill only that PID; rerun one manual tick. |
| `DISK_FLOOR` in status | Intake stops by design; free space (owner-approved) then tick. Missed sessions stay missed. |
| Torn `chain.jsonl` after a crash | The next tick repairs framing atomically (logged in `log/chain_repairs.jsonl`) and re-appends the orphan record. |
| `CALENDAR_UNVERIFIED` misses | The verified calendar does not cover the next session's year. |

## Dated obligation

**Before 31 Dec 2026:** add NSE's official 2027 holiday circular to
`data/nse_holidays.json` and `data/nse_calendar_manifest.json` (verified
digest). Without it every freeze from 31 Dec 2026 fails closed as
`CALENDAR_UNVERIFIED`. Repeat each December.

## Known limitations

- Entry is bar-simulated at the official open. Displayed depth (Kite, optional
  later) is not a fill.
- CA snapshots are unioned; a cancelled action that appeared in an earlier
  snapshot would still be applied (rare; visible in `raw/ca`).
- Identity, features and the freeze are computed from NSE publications; if NSE
  later corrects a published archive, the original bytes remain the record.
