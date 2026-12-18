# Overnight 17–18 Dec 2026: maintenance, data, autonomous research, and three frozen looks

**Owner directive (17 Dec, ~22:50 IST):** explicit authorization of *deploy 9a17262b*, *apply store repair*,
*re-pin collector*, plus priorities 1–9 (data first, paper only, frozen protocols and holdouts preserved, no
relaxed pass marks, no forced BUY). All times IST. Times come from `date` and commit stamps.

## 1. Data

| Item | Result |
| --- | --- |
| Upstox collector, 17 Dec | FREEZE seq 12 at 22:43:29: 2,645 names, 726 eligible (16 Dec: 2,640 / 735). `verify`: ok, chain 13. |
| Collector record since 1 Dec | 8 sessions frozen (1, 2, 7, 8, 11, 15, 16, 17 Dec); 5 missed (3, 4, 9, 10, 14 Dec), each because the host was asleep or offline past the next-morning 09:00 deadline. |
| 17 Dec DNS outage | 19:03–20:33 transport pending, then the host slept until ~22:37; the first tick after froze the session on time. |
| Desk official history | Missed-EOD catch-up at 22:45: 3,506 symbols, current to 17 Dec. |
| Delivery data | Upstox has none; the 2014–2019 legacy panel's `deliv_*` columns are 0% populated. `delivery_z_60` cannot be confirmed on any permitted source. |

**Avoidable losses.** Every missed session was a sleeping or offline host past the freeze deadline. A late
backfill is not prospective evidence, so prevention is the only remedy: AC power, lid open, and the owner's
`sudo pmset -a disablesleep 1` decision (not changed by the agent). Missed sessions also delay the v5 lanes:
N1 (MAX, 21 consecutive sessions) and N4 (reversal, 5).

## 2. Production maintenance (all three authorized operations)

| Step | Result |
| --- | --- |
| Collector re-pin (22:57–22:58) | `1986af34` (= 9a17262b + the TLS-EOF fix) from a clean detached checkout; verify ok before and after; store backup `backups/prospective-upstox-20261217-225704.tar.gz` (sha256 `1a7d39fc…`); rollback `jobs/collector-repin-1986af34/rollback.sh 20261217-225704`. |
| Desk stop (23:52:34) | After `forward_outcome:2026-12-17` SUCCEEDED (566 official, signal_log 35 settled / 2 stuck). Clean: no process, port, WAL or open handle. |
| Verified backup (23:53–00:29) | Final pass onto `QuantTermStorage_BACKUP_20261122_preUpgrade`: `FINAL_PASS_OK rechecked=2849 baseline_verified=17512 deleted_since_bulk=10 files=20361 excluded=2`. |
| SSD tier (00:30) | 8 SQLite `.backup` copies (all `integrity_check` ok), paper and config JSON, the store pickle (`5f59cbb0…`, pair matches), a byte copy of the freeze ledger; `paper_state.sha256` over 11 files. |
| Store re-plan (00:31–00:40, desk stopped) | READY, 11/11 gates; removed 22 contaminated rows, added 665 missing official rows (50 young listings), changed 0 values. Same diff as every plan since 22 Nov. |
| Store apply (00:40–00:42) | `applied_ok`; pickle `78867e9a…` equals the planned hash; independent audit clean (no contamination, nothing incomplete). The old pickle is kept beside the target and on the SSD. The store's `sessions` field went 1,783 → 1,780: counter drift only (distinct dates identical, 1,780 verified archives). |
| Deploy 9a17262b (00:45–00:46) | `--ff-only` from 472d331c; install without start; paper state 11/11 OK; start. Health: every component READY except the stale scan (needs the Kite login); `host_verdict HEALTHY`; live LOCKED and verified; 59/59 parameterless GET routes without a 5xx. |

**Rollback chain** (store first: the old writer would drop `pending`): stop;
`product.bhav_store_rebuild rollback --manifest …/20261217/store_manifest.json`; `git reset --hard 472d331c`;
install `--no-start`; `shasum -c …/paper_state.sha256`; install.

**Incident (disclosed).** The runbook's pre-stop `--verify-only` read 7.7 GB from the same USB disk as the
working image while the desk ran; market_ops hit `database is locked`, entered a crash loop, and launchd
restarted the desk (22:54). The interrupted outcome job resumed as attempt 2 and succeeded. Also,
`--verify-only` against the 22 Nov manifest cannot pass after the 30 Nov final pass rewrote 2,576 files. The
full final pass (which verifies every unchanged file against that manifest) is the valid check, and it passed.
Rule: heavy backup I/O only with the desk stopped.

## 3. Nightly jobs that "completed" without fresh work (priority 8)

| Job | Finding | Action |
| --- | --- | --- |
| `tournament_cycle` (desk) | `deferred=2 success=0 timeout=2 failed=2` every night since 7 Dec. Each deferred Challenger evaluation was killed by a 12 s hard limit; after 3 nights an item is FAILED (2 FAILED, 3 READY, 2 RETRYABLE, 13 PREPARED). No Challenger was graded. In isolation one item takes 14.0 s (8 s inner budget + start + 3 MB bundle). | **Root cause found:** every frozen Challenger decision re-read and atomically rewrote the whole shadow ledger (17 MB, 5,000+ rows). On a production-size copy, the same item takes **101.5 s** (81 s CPU, 1 of 5 Challengers evaluated) with the deployed code and **12.4 s** (2.8 s CPU, 4 of 5) with the fix. Raising the limit to 60 s (`.env`, backup kept) could not help, and the 00:47 run still timed out. Fix on the dev branch: `343f330f` (one strict read and one write per bundle; the old reader also turned a damaged line into an empty ledger that the next write would erase), plus `07943f17` (child limit default). **Needs "deploy <sha>"** to reach production. |
| `research_cycle` (desk) | Always `EVIDENCE_ACQUISITION`: STR-0001 needs 30 resolved forward paper trades and has 0. | None: structural (the evidence gate admits almost no entries). |
| `research_nightly.sh` (host) | Steps 1–4 are one-shot experiments whose results exist (learning ON/OFF FAIL, autopsy v2, XS8 closed, stage-2 plan). Correct not to repeat. Its "stage 2: done" was stale: the 13 Dec plan predated later EOD appends, and tonight's re-plan superseded it. Step 5 (perf) is blocked by disk or swap. | Stopped for the maintenance window; nothing exhausted is re-run. |
| Native lifecycle (supervisor) | Heavy work deferred 85× since 15 Dec by `LOW_SWAP`. | Ran twice tonight (below). |

**Memory (priority 4).** The host has 8 GB of RAM. The research rule is to start heavy work only with
≥ 1,100 MB of free swap (kill below 500). After the desk restart, free swap sat at 870–915 MB while 62–65% of RAM
was free: the swap is held by pages of long-idle Chrome renderer tabs (about 730 + 420 + 290 + 230 + 210 MB
swapped). QuantTerm's own processes hold about 360 MB of swap; the desk API ~1 GB resident. The largest
non-QuantTerm consumer earlier in the night, a 36-hour-old `react-scripts` dev server of another project
(849 MB compressed), exited on its own. The agent killed no owner application and changed no threshold.
Consequence: research progresses only in windows where swap frees up (one at 23:10–23:44, used by the
lifecycle). Options for the owner: close idle Chrome tabs at night, or decide on a RAM-based start rule
(free memory ≥ 40% and pressure normal) for a host whose swap total no longer shrinks.

## 4. Autonomous research without an LLM (priority 7)

The research supervisor's lifecycle (`code-lifecycle-7479508f`, no LLM import:
`tests/test_no_llm_native_path.py`) ran its first two heavy steps when the governor allowed them:

1. **23:24 IST.** Tried to confirm `overnight_mean_21`, `delivery_z_60` and `reversal_5`, and refused all three
   itself (`CONSUMED_PERIOD`: the Gauntlet used their validation window).
2. Ran a native expression search (seed 7): 114 expressions on part A, the winner tested once on part B
   (2023-01..2024-10, 44 independent sessions): `ratio(ts_std(logvol, 21), deliv)`, rank IC −0.048 (se 0.009),
   p 8×10⁻⁶ < LORD++ level 0.004 → PROMISING. The X-GP screen posterior was updated to 0.667.
3. **00:45 IST.** Tried to confirm that lead, and refused it (`CONSUMED_PERIOD`: a variant of delivery and of
   MAX, linked by rank correlation, on their consumed validation window). Then `IDLE`: every primitive
   screened, next search not yet due.

**What this shows.** The loop generates, prioritizes, tests, refuses and learns without an LLM. Its binding
constraint is admissible confirmation data, not compute. It confirms only on the 2024-11..2025-10 validation
window, which is consumed for most mechanisms, so each new lead now waits for forward data.

## 5. Three frozen looks on the untouched 2014–2017 window (priorities 5 and 6)

Frozen in `57532d37` (23:10:52) before any data of the window was read. The gate (staging registry, 42
records) reported each FRESH. Window: legacy panel `legacy-cm-752d5067-2014-bridged-v2` (SSD copy,
content-hash verified), outcomes 2014-03-03..2017-12-31. 2018–2019 is left unread (E3 consumed 2018–2025 for
related reversal and overnight variants). The reserved holdout is untouched.

| Look | Rule | Status |
| --- | --- | --- |
| PR-2026-12-17-REV5-LEGACY | reversal_5, mean rank IC > 0, one-sided p < 0.025 | see §6 |
| PR-2026-12-17-OVN21-LEGACY | overnight_mean_21, mean rank IC < 0, one-sided p < 0.025 | see §6 |
| PR-2026-12-17-MAX5-EXCLUSION-LEGACY | EW book minus the top-MAX fifth vs the identical EW book, after drift-adjusted turnover costs; stationary bootstrap one-sided p < 0.05 | see §6 |

`delivery_z_60`: BLOCKED (no delivery data on any permitted source, historical or forward).

## 6. Results

| Look | Ran | Result |
| --- | --- | --- |
| PR-2026-12-17-REV5-LEGACY (`7bc11fd1b9824243`) | 05:47:48 (27.6 s; free swap 1,128 MB) | **NOT CONFIRMED** (REJECTED for this definition on this window). Rank IC **+0.019** (se 0.0105), two-sided p 0.070, **one-sided p 0.035 > 0.025**. 94 independent sessions, 599 names per date, 2014-02-28..2017-12-14. Top quintile minus basket, net: +0.9%/yr (secondary). |
| PR-2026-12-17-OVN21-LEGACY | waiting | Free swap stayed 1,030–1,080 MB after 05:48; the runner stood down for market hours. A detached after-close runner starts it after 15:46. |
| PR-2026-12-17-MAX5-EXCLUSION-LEGACY | waiting | As above. |

**Reading of the reversal result.** The sign agrees with discovery (+0.027 on 2019-10..2024-10), but the effect
is about 30% smaller and does not clear its frozen bar on fresh data. Under the registered rule this
definition is not confirmed on 2014–2017, and the window is spent for it. The v5 forward lane N4 continues
independently and is never pooled with this look.

**Learned autonomously.** The lifecycle's light step recorded it at 05:49 IST (`LEARNED_CONFIRMATION`,
confirmed false): the M-RV-STR confirmation posterior is now 0.333, with no LLM involved.
