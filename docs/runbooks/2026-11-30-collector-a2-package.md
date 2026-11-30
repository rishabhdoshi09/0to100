# A2 · Research-collector upgrade 2804934b → successor (PREPARED, NOT REQUESTED YET)

**Status:**
- **Prepared only.** Nothing has been deployed. The live collector stays on
  `2804934b` (launchd `com.quantterm.research.prospective`).
- **When it would be requested.** Only after every gate below passes, with your
  explicit words, **once**.
- **The deploy SHA.** It will be the branch commit whose CI and Product
  Acceptance are green at that exact SHA. Collector code as of this note:
  `a9b754b5`.

## What changes

| # | Change | Why | Effect on the frozen record |
| --- | --- | --- | --- |
| 1 | Optional exchange logs run **after** every freeze, in their own write-once receipts (`receipts/if/<date>.json`), under a 600 s wall-clock budget that stops 30 minutes before any open freeze deadline | Closes a latent risk that a slow Integrated Filing log delays a freeze | Freezes are unchanged; the log moves out of the source receipt |
| 2 | Successor insider log (`corporates-pit-gg` listing read twice plus each filing's XML, content-addressed, verified) | Makes H-INS-02's prospective leg collectable | **Off by default.** It runs only with `QT_COLLECTOR_PIT_LOG=1` in the plist, which is a separate decision (F1, below) |
| 3 | Corporate-action parser fixes (`research/panel/fullpanel.py`): compound bonus+split as the product; 2014–17 spellings; restructurings and non-equity bonuses withheld | Removes phantom returns on those ex-dates | **Feature values change** for names with such an action in their 260-session window. Every freeze records `code`, so evaluation can segment by code identity |
| 4 | Stricter `verify`: optional receipts, raw pages and XMLs, orphan warnings, reconciliation of complete receipts; a `zlib.error` is caught | Integrity | None |
| 5 | Reviewed: cycle-3 QT-01..09 and cycle-4 QT-01..11, all reproduced by tests and fixed | — | — |

**Source permissions (F1).** NSE's Terms of Use prohibit systematic automated
collection. Without `QT_COLLECTOR_PIT_LOG=1`, change 1 makes **no new kind of
request**: it is the same Integrated Filing listing the deployed collector
already reads, now outside the freeze path. Enabling change 2 expands automated
collection, so it needs your F1 route decision. The collector's existing access
continues under the approval you already gave, pending F1.

## Gates (all required, in order)

| Gate | Evidence required | Status (30 Nov 09:50 IST) |
| --- | --- | --- |
| G1 First unattended freeze on `2804934b` | Mon 30 Nov freeze plus receipt, `verify ok` | Due tonight; a scheduled check runs at 19:45 |
| G2 h=1 maturation | Tue 1 Dec outcome bound to the freeze, `verify ok` | Due Tue |
| G3 5-session soak | Mon–Fri freezes, no MISSED, `verify ok` daily | Due Fri 4 Dec |
| G4 Exact-SHA CI | CI and Product Acceptance **success at the deploy SHA itself** | At deploy time |
| G5 Migration rehearsal on disposable copies | Old and new code both `verify ok`, before and after a new-code tick, both directions | **Passed 30 Nov on copies of the 27 Nov rehearsal root** (below); repeat on a copy of the live root after G3 |
| G6 Your words | "Approve A2" (and, separately, "enable the insider log" only after F1) | Not requested |

**Rehearsal of 30 Nov.** The disposable copies are in the session scratchpad,
and every network call was refused:
1. old code `2804934b` verify: ok;
2. new code verify: ok;
3. a new-code tick for Sat 28 Nov 10:00:
   - no freeze due;
   - the insider log was skipped as `DISABLED_PENDING_OWNER_DECISION_F1`;
   - an Integrated Filing receipt was written as `complete: false` because the
     network was refused;
4. new code verify after the tick: ok;
5. **old code verify after the new-code tick: ok** (rollback compatible).

Collector suite: 45/45 at `a9b754b5`.

## Execute (only after G1–G6)

```zsh
SHA=<deploy SHA with G4 green>
NEW=/Users/apple/QuantTermResearch/code-${SHA:0:8}
git -C /Users/apple/0to100 worktree add --detach $NEW $SHA      # frozen, clean
ROOT=/Users/apple/QuantTermResearch/prospective
PL=~/Library/LaunchAgents/com.quantterm.research.prospective.plist
cp $PL /Users/apple/QuantTermResearch/jobs/prospective.plist.2804934b        # rollback copy
cp -c -R $ROOT /Users/apple/QuantTermResearch/prospective-backup-pre-A2       # APFS clone, before any new-code tick
# outside the 18:00-21:30 window, and never within 30 minutes of a freeze deadline:
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective
sed -e "s#__CODE__#$NEW#g" -e "s#__ROOT__#$ROOT#g" $NEW/deploy/launchd/com.quantterm.research.prospective.plist > $PL
launchctl bootstrap gui/$(id -u) $PL
# check: first tick exit 0, no errors, `python -m research.prospective verify --root $ROOT` -> ok
```

`QT_COLLECTOR_PIT_LOG` is **not** in the template. Enabling it is a separate,
later plist edit made only on your F1 words.

## Rollback

```zsh
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective
cp /Users/apple/QuantTermResearch/jobs/prospective.plist.2804934b ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
```

`2804934b` verifies a root that the new code has written. The rehearsal showed
this in step 5. Nothing written by the new code needs to be removed.

## Also proposed with A2 (each separately)

- **Shadow ledger.** Schedule `research.prospective.shadow.run` after each tick,
  read-only on the collector, writing to its own root
  (`docs/research/prospective_learning_spec.md`). Until it is scheduled, it is
  run by hand after each verified freeze.
- **2027 trading calendar.** Due in December; there is a scheduled check on
  14 Dec.
