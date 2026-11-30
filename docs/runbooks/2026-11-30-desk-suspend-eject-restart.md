# Desk suspend, disk ejection and restart (30 Nov 2026)

**Purpose:** take the production desk down so the Expansion drive (and the
Mac) can travel, then bring it back with no accounting discrepancy and no lost
paper-position supervision. Live broker execution is HARD-LOCKED throughout.

**Executed once, 30 Nov 10:17–10:19 IST,** on your words ("shut it down… I need
to go somewhere"). The steps below are what was run, in order, with the
evidence each produced.

## Can the desk be suspended without accounting errors or lost supervision?

**Yes, with one dependency.** Evidence from the deployed code (`8854780a`):

| Concern | What the code does | Consequence |
| --- | --- | --- |
| A paper position while the desk is down | Paper exits are judged on **daily official bars only**, never intraday (`research/auto_research/paper_book.py::mark`) | Being down intraday changes nothing |
| Several sessions missed | At the first end-of-day settlement after restart, `research/autonomy/outcome_liveness.py::catch_up_missed_sessions` replays every skipped session **in order** (up to 45 calendar days back) through `mark()` | A stop or target hit during the downtime is settled exactly as if the desk had been up |
| Gap exits | An open below the stop fills at the open (`GAP_STOP`); an open above the target fills at the open (`GAP_TARGET`); otherwise the low and high are tested against the stop and target | No look-ahead and no optimistic fills |
| A session applied twice | `mark()` skips any session on or before `last_marked_session` | No double marking on restart |
| A paper cycle cut off by the stop | On restart the supervisor retires it as `PERMANENT_FAILED` / `ORPHANED_PAPER_CYCLE_RESTART` and **never replays it** | No duplicate paper entry. This happened today for the 27 Nov 10:48 cycle |
| Scans and paper entries missed while down | Not backfilled. A missed entry slot is simply a slot that did not happen | Honest: no back-dated decisions |

**The dependency.** Catch-up needs the missed sessions' **official bars**.
- If the desk cannot obtain them, settlement reports `BARS_UNAVAILABLE` and
  leaves the position open and unmarked (fail-closed) until it can. This
  applies, for example, while NSE downloads are paused for permission.
- It never guesses a price.
- The longest safe gap is 45 calendar days. The open RPEL position has
  `max_holding_days` 20 and `bars_held` 8, so it exits on MAX_HOLD within 12
  more sessions at the latest.

## Shutdown and eject (as executed 30 Nov)

```zsh
cd /Users/apple/0to100
# 1. nothing mid-write: no RUNNING job (a background history sync is fine; it resumes)
sqlite3 "file:/Volumes/QuantTermStorage/QuantTerm/runtime/logs/autonomy/jobs.db?mode=ro" \
  "select job_type from jobs where status='RUNNING'"                        # empty
# 2. cooperative stop (SIGTERM -> supervisor stop; freeze keepers checkpoint on clean exit)
venv/bin/python -m product.launchd_control stop
launchctl list | grep com.quantterm.desk                                    # nothing
pgrep -fl "host_entrypoint|host_supervisor|terminal_product_api|report_api|main.py autonomy|market_ops"   # nothing
# 3. checkpoint: paper state + price store, hashed with the desk stopped
M=/Users/apple/QuantTermMaintenance/20261122; R=/Volumes/QuantTermStorage/QuantTerm/runtime/logs
(cd $R && shasum -a 256 intelligence/intel_book.json intelligence/paper_config.json intelligence/runtime_state.json \
   autopilot.json us_autopilot.json trades.db oms/orders.db protection/plans.db product/fo_paper.sqlite3 \
   product/learning_policies.json bhav/store_cache.pkl) > $M/checkpoint_at_shutdown_<TS>.sha256
# 4. nothing holds the volumes, then detach the image, then eject the drive
lsof +D /Volumes/QuantTermStorage                                           # nothing
hdiutil detach /Volumes/QuantTermStorage                                    # "disk3" ejected
diskutil eject /Volumes/Expansion                                           # "Disk /Volumes/Expansion ejected"
```

**Evidence from 30 Nov:**
- **Stop:** autonomy logged "shutdown complete; scheduler lock released" with 0
  RUNNING jobs.
- **Checkpoint:** `checkpoint_at_shutdown_20261130_101801.sha256`. The equity
  paper state was byte-identical to the pre-deploy hashes. RPEL: 2 shares, stop
  1,744.5, target 2,316.1, marked through 26 Nov, bars_held 8.
- **F&O paper:** the only changed file was `fo_paper.sqlite3`, and its content
  is identical: 0 open positions, 0 closed trades, same meta row. The change is
  SQLite page bookkeeping only.

**Never during shutdown:**
- Never pull the drive while the image is attached. A USB drop with the image
  attached once crashed the whole Mac (kernel panic, 23 Nov).
- Never close the lid with the desk running on battery.

## Restart (when you are back, on AC power)

```zsh
cd /Users/apple/0to100
pmset -g batt | head -2                                     # "AC Power" — the bus-powered HDD needs it
# 1. plug in Expansion; wait for /Volumes/Expansion
mount | grep /Volumes/Expansion
hdiutil info | grep image-path                              # nothing attached yet (a leftover entry = stale; ask before detaching)
# 2. attach EXACTLY the configured WORKING image (never QuantTermStorage.sparsebundle;
#    never run scripts/quantterm_storage_preflight.sh by hand)
grep '^QT_STORAGE_BUNDLE=' .env                             # .../QuantTermStorage_WORKING_20261107.sparsebundle
hdiutil attach -nobrowse /Volumes/Expansion/QuantTermStorage_WORKING_20261107.sparsebundle   # ~50 s on the HDD
hdiutil info | grep image-path                              # only the WORKING bundle
mount | grep QuantTermStorage                               # /Volumes/QuantTermStorage, nobrowse
# 3. prove nothing changed while the drive was away
M=/Users/apple/QuantTermMaintenance/20261122; R=/Volumes/QuantTermStorage/QuantTerm/runtime/logs
(cd $R && shasum -a 256 -c $M/checkpoint_at_shutdown_20261130_101801.sha256)   # every line OK
# 4. start (same build; no reinstall needed)
venv/bin/python -m product.launchd_control start
venv/bin/python -m product.host_install status --runtime-root /Volumes/QuantTermStorage/QuantTerm/runtime --manager launchd
#   deployed_sha 8854780a…; live_execution LOCKED; host_verdict HEALTHY
curl -s http://127.0.0.1:8765/api/health | head -c 400      # READY once the first scan completes
# 5. daily Kite login (owner only): venv/bin/python main.py login
```

**Stop the restart if:**
- a checkpoint line FAILS: a paper-state restore is a separate decision of
  yours (runbook 2026-11-22, "Paper state");
- the image path is anything but the WORKING bundle;
- `host_install status` shows live anything but LOCKED.

**After restart, expect:**
- `bhav_store_resorted_on_load frames=6`. The store repair has not been
  applied.
- History catch-up for the sessions missed.
- The first EOD settlement runs `catch_up_missed_sessions` for RPEL.
- `auth_health` blocks until your daily Kite login, then revives within 5
  minutes (`AUTH_RETRY_S` 300, verified 30 Nov 10:08).

**Interaction with the source-permission pause.**
- The desk's history catch-up and EOD bars come from NSE downloads. While NSE
  permission is unresolved, the desk's own NSE requests are a decision you have
  not yet taken (see the decision package).
- If they are paused, EOD settlement fails closed with `BARS_UNAVAILABLE`, as
  described above. That is safe, but RPEL stays unmarked until a permitted
  source supplies the bars.

**Still separate, and needing your explicit words:**
- the store repair (Stage 2 re-plan and Stage 4), which requires verified
  backups and rollback first;
- the freeze-index repair (Stage 3b).
