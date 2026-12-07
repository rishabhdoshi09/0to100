# Host outages and automatic recovery (7 Dec 2026)

**Owner directive (7 Dec):** investigate the repeated sleep-related outages and implement safe automatic
service recovery. Live trading stays HARD-LOCKED.

## What keeps happening

The desk runs on a MacBook. Its runtime lives in a sparsebundle on a **USB-powered spinning disk**
("Expansion"). Every outage since 10 Nov falls into one of three classes:

| Class | Trigger | What the desk sees | Recovers by itself? |
| --- | --- | --- | --- |
| A. Host asleep | Lid closed (macOS sleeps with the lid closed even on AC unless an external display is attached), or charger off until battery Low Power Sleep | Nothing runs: no scan, paper, EOD, collector | **No.** Only power and lid settings prevent it |
| B. Drive gone | USB power drops during sleep; after wake the drive is not on the USB bus | Storage preflight fails every start: `external volume is not mounted` | Only after the drive is back on the bus (physical reconnect or re-enumeration) |
| C. Stale image | Drive returns but the image's helper holds revoked descriptors: attached, never mountable | Storage guard `Errno 5`; every re-attach fails | **Now yes** (see below). Before 7 Dec it needed the owner's "detach and remount" |

Recorded episodes (pmset log keeps about a week; earlier ones from the host notes):

| From | To | Class | Lost |
| --- | --- | --- | --- |
| 10 Nov night | 10 Nov | A (lid) | 6.7 h |
| 12 Nov 20:05 (Thu) | 15 Nov 20:22 (Sun) | A (lid, battery to 3 %) | Fri session, Sat backtest |
| 16 Nov 03:26 | 16 Nov 08:05 | A (battery 0 %) + C | morning |
| 16 Nov ~10:12 | 18 Nov 11:00 | B (drive not mounted) | 2 sessions |
| 18 Nov 15:52 | 18 Nov 21:16 | A (lid; charger off 18:56) | EOD |
| 19 Nov 19:55 | 19 Nov ~23:00 | A (battery 0 %) + C | EOD |
| 20 Nov 10:39 | 20 Nov (owner reconnect) | A (Low Power Sleep) + B | session |
| 21 Nov 09:46 | 22 Nov 08:49 | A + C | weekend |
| 23 Nov 22:40 | 26 Nov 18:20 | A (lid, battery 4 %) + C | 2.5 sessions |
| 2 Dec 19:48 (Wed) | 3 Dec morning | A (lid on battery, then Low Power Sleep at 27 %) | evening checks |
| 3 Dec 12:09 | 3 Dec 13:33 | A (charger off, Low Power Sleep at 5 %) | 1.5 h of session |
| **3 Dec 18:33 (Thu)** | **7 Dec 14:12 (Mon)** | **A (lid on battery, 100 % → 26 %) + B + no network until 14:13** | **Fri 4 Dec session; 3 Dec EOD; research sessions 3 + 4 Dec; Mon 7 Dec until 14:36** |

**7 Dec, measured:** the Mac woke at 10:55 on AC. The Expansion drive was **not on the USB bus** until
14:12:29 (`diskarbitrationd: created disk /dev/disk2`); the desk recovered by itself in under 2 minutes
(drive mounted 14:12:37, image attached 14:13:51, desk up 14:14:45). Wi-Fi had no DHCP lease until
14:13:05, which is why the research collector's ticks from 11:03 to 14:05 all failed
`MASTER_UNAVAILABLE:TRANSPORT`.

## What now recovers automatically

| Failure | Mechanism | Since |
| --- | --- | --- |
| Drive returns after an outage | Storage guard stops all children on loss, waits, re-attaches the configured image, restarts the supervisor (exact-SHA checks re-run) | 15 Nov (proved again 7 Dec: < 2 min) |
| Stale image after wake (class C) | `QT_STORAGE_PREFLIGHT_STALE_DETACH=1`: only the configured image, only when none of its volumes is mounted; a plain mount of its own volume first, then a plain detach (never `-force`), then the normal attach; every command time-bounded | **enabled 7 Dec** in the host `.env` (backup in `QuantTermMaintenance/20261207_restore`); takes effect at the next desk start |
| Missed EOD archives | Missed-EOD catch-up fetches the official sessions in order | 15 Nov |
| Open paper positions across missed sessions | EOD settlement replays every missed session's official bar, oldest first (stops/targets a GTT would have honoured) | 18 Nov |
| Stale intraday slot work after a restart | Slot jobs of a past session are retired and never queued (7 Dec: a 3 Dec slot cost 18 min before the login refresh) | **this change** |
| Research collector after an outage | Past-deadline dates cost one reference quote per tick, are never re-fetched while unrecoverable, finalize as SESSION_MISSING once a later session exists, and no longer block upkeep | **this change** |
| Owner not told | Storage-outage Telegram alert after 3 min, reminders every 3 h; research supervisor alerts | 18 Nov / 2 Dec (undeliverable while the network is down) |

## What only the owner can change (recommendation)

1. **Keep the Mac on AC with the lid open during the trading week.** Every class-A outage started with
   the lid closed or the charger off.
2. Optional, owner's password: `sudo pmset -a disablesleep 1` keeps the Mac awake with the lid closed.
   **Only with the charger connected**: on battery it drains to shutdown. Undo: `sudo pmset -a disablesleep 0`.
3. Durable fix for class B: a **powered USB hub** (or a bus-powered SSD) for the runtime disk, so the
   drive does not lose power with the laptop's port. The 26 Nov reading was 896 of 900 mA drawn.
4. Daily: the Kite login (`venv/bin/python main.py login`); a late login is handled.

Nothing in this note changes trading rules, risk limits or the live-money interlock.
