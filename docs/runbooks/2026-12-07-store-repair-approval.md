# Price-store repair: approval package (7 Dec 2026)

**Status: prepared. Nothing is applied.** Applying needs the owner's own words, given for each stage:
**"start maintenance"**, then **"apply store repair"**. Two optional extras have their own words:
"repair freeze index" and "apply quarantine". Live trading stays HARD-LOCKED throughout.

The procedure is the reviewed runbook `docs/runbooks/2026-11-22-paper-upgrade-and-store-repair.md`
(stages 2, 3, 4, 7). This note gives the decision-level summary and what changed since 22 Nov.

## What is wrong (the 22 Nov audit of a byte-identical clone)

- **Orphan rows:** 22 rows across 19 symbols, on 28 Jul, 30 Jul, 19 Aug and 20 Aug 2026. These are
  intraday overlays saved as history for names that did not trade that day. The bug that wrote them was
  fixed in the writer deployed on 30 Nov.
- **Unsorted frames:** 6 symbols (HALEOSLABS, LICNETFSEN, MUKESHB, PBMPOLY, SAICAPI, SONAL). Since 30 Nov they
  are served in date order on load, and the walk-forward refuses non-chronological frames.
- **Truncated young listings:** 665 missing rows across 50 recently listed symbols.
- **Values:** 0 changed. The repair removes 22 rows and adds 665; it alters no existing price.

## Impact, measured

- **Tonight's walk-forward** (hash sample of about 694 symbols): 4 sampled names carry orphan or unsorted
  rows (HALEOSLABS, MUKESHB, SUNLOC, VASUPRADA), with 1–2 bars each. 5 sampled names are truncated
  listings (ASHIKAG, CORDELIA, DCMSIL, PVTBANK, TURTLEMINT): fewer trades, not wrong ones. The owner chose
  to let it run (7 Dec); the first post-repair run supersedes it.
- **Learning records:** 10 proven wrong-feature observations on 22 Nov (VEDPOWER 8, ASHIKAG 2) and 90 exposed.
  That count grows daily until the repair.
- **Live scans:** they read the same store, so the 19 orphan symbols carry one stale bar each in Jul/Aug,
  and the 50 young listings compute long-window indicators on truncated history.

## What changed since 22 Nov (simplifies the window)

- **No deploy is needed with the repair.** In November the old writer (`125880a6`) would have dropped the
  repaired store's `pending` map, so stage 4 was tied to stage 6. Production has run the new writer
  since 30 Nov (now `472d331c`).
- **Full-image backup:** the 30 Nov pass printed `FINAL_PASS_OK`. Stage 3 re-verifies and refreshes it
  before anything changes.
- **Repair tool:** stage 2 runs from an export of the production SHA
  (`/Users/apple/QuantTermMaintenance/20261207_restore/code`, `EXPORTED_SHA` = `472d331c`).

## Steps, durations and gates

| Stage | What | Desk | Time | Must print |
| --- | --- | --- | --- | --- |
| 2 (tonight, read-only) | Re-plan on the current store (launchd job `com.quantterm.tonight-20261207`, log `stage2_plan.log`) | running | ~40 min | `"ready": true`, all 11 gates true; production pickle hash unchanged before/after |
| 3 "start maintenance" | Re-verify the image backup; stop the desk; verified final backup pass; SSD tier: 7 SQLite ledgers (`.backup` + `integrity_check ok`), paper state + hashes, **store pickle copy** | stopped | ~6 min + 6–15 min | `BASELINE_OK`, `FINAL_PASS_OK`, 7 ledger backups ok, pickle pair hashes equal |
| 4 "apply store repair" | `bhav_store_rebuild apply --manifest store_manifest.json` | stopped | 3–5 min | `applied True True`; post-apply audit clean (`contamination_kinds []`, `incomplete_kinds []`) |
| start | `product.launchd_control start`; the paper-state hash re-check is chained before start | starts | 4–9 min to READY | health READY; paper hashes unchanged |
| 7 | Post-checks: store audit clean, history current, first scan, next walk-forward on repaired data | running | — | — |

**Window:** outside 09:15–15:30 IST, on AC power with the lid open, with no EOD job running. Earliest
after this approval: after the 8 Dec EOD jobs (~20:00) or before 09:00 on a session day.

## Rollback (rehearsed byte-identical on a clone, 22 Nov)

`cd $M/code && python -m product.bhav_store_rebuild rollback --manifest $M/store_manifest.json` restores the
recorded pre-repair pickle. If that copy is missing, `--backup $M/backup/store_cache_pre_repair.pkl` restores
the stage-3 SSD copy. Paper and ledger state are never touched by stage 4; their hashes are re-checked
before any start.

## Stage 2 evidence (filled in after tonight's read-only run)

- plan state / ready / gates: _pending_
- diff (removed / added / changed): _pending (22 Nov: −22 / +665 / 0)_
- planned pickle audit: _pending_
- production pickle sha256 before = after: _pending_
