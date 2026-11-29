# Paper recovery preparation — findings from a disposable copy (29 Nov 2026)

Source: `qt-isolated-restore-20261127` (isolated restore made 27 Nov), rescued to
`/Volumes/Expansion/QuantTermResearch/tmp-rescue-20261129/` and copied again
into a scratch directory; all reads `mode=ro`. **This does not establish current
production state**, which remains on the unmounted WORKING image. Production
storage stays unmounted and the desk and relay agents stay unloaded. Stable paper
release `537e2290` is untouched.

| Store | Finding |
| --- | --- |
| Deployment manifest | build `125880a6`, deployed 2026-11-19 02:52 UTC |
| PaperBook (`intel_book.json`) | 1 open position: **RPEL, 2 shares, entry ₹1,935.5805, decision `dec_8d443a9076afd3c6a8d2b139`**; no stop/target fields in the book row; capital ₹1,00,000; realized ₹0; 3 completed cycles, last `cyc-3c4a44d2e5dc31f6`, book sha `212ad84b…` |
| OMS (`orders.db`, integrity ok) | 1 order in total, **none for RPEL**; 0 fills |
| Protection (`plans.db`, integrity ok) | 6 plans, all ORPHANED: RPEL ×3, NAZARA, SEDEMAC, WSTCSTPAPR. **The three RPEL plans date from 18, 20 and 24 Aug 2026** (stops 1,356.3 / 1,555.5 / 1,650; targets 1,570.5 / 1,800 / 2,000) |
| Jobs (`jobs.db`, integrity ok) | 0 RUNNING; 2,416 succeeded, 430 idempotent-skipped, 74 BLOCKED, 62 cancelled, 33 permanently failed |
| Freeze ledger (`counterfactuals.jsonl.freeze.db`) | `integrity_check`: wrong number of entries in `sqlite_autoindex_freezes_1` (the known stale-index condition; repair plan exists, index-only) |

## What this changes in the reconciliation plan

1. The orphaned RPEL protection records are **stale August artefacts**, not the
   November position's exits. Reconciling them is separate from protecting the
   current position.
2. The current RPEL paper position has **no OMS or protection lineage** in this
   snapshot. Its documented stop ₹1,744.50 / target ₹2,316.10 must be recovered
   from the decision record `dec_8d443a…` or the paper journal. They must never
   be inferred from the August plans.
3. No interrupted job is visible in this snapshot (0 RUNNING). The documented
   interrupted newer cycle can only be reconciled from a current production copy.

## Remaining dependency (unchanged)

A verified independent copy of the **current** production image, then the 22 Nov
runbook stages, each with your words. Index repair stays index-only on a
disposable copy first.

## Cycle 3 addendum: RPEL decision lineage found (same disposable copy, read-only)

`logs/product/paper_autopilot_journal.json`, cycle 17, `as_of` 2026-11-11, cycle id
`2026-11-11:9088d25b0ee90a5b:…`, live lock verified LOCKED:

| Field | Value |
| --- | --- |
| Decision | `ENTER_NOW`, reason `ELIGIBLE`, **lane `EXPLORATION`**, evidence mode `EXPLORATORY_EMPIRICAL_CONFLICT` |
| Same cycle, selection authority | `BLOCK`, `HISTORICAL_EVIDENCE_PENDING` (history-first gate). The position came from the exploration lane, not the main selection |
| Entry / fill | 1,935.00 / **1,935.5805** (matches the PaperBook row exactly) |
| Stop / target / qty | **1,744.50 / 2,316.10 / 2** |
| freeze_id | `dec_8d443a9076afd3c6a8d2b139` (= the book row's decision) |
| positions_opened | `["QT_RECO_ENSEMBLE", "RPEL"]` |

Consequence: the current position's protection **has a source record**, so it
can be reconstructed with provenance (`RECONSTRUCTED_FROM_DECISION_JOURNAL`,
journal path and cycle id) and never inferred from the August plans. The OMS
order and fill records are still absent and must not be manufactured. A
reconciliation entry would state "book + journal agree; OMS lineage missing".
All of this is a production-ledger mutation and still waits for a verified
current production copy and your words per the 22 Nov runbook.

## Reconciliation rule adopted for the RPEL repair (from NautilusTrader `f6a4b064`, `docs/concepts/execution/reconciliation.md:15-40, 594-625`)

1. **Authoritative state or fail closed.** For the paper account, the
   authoritative position is the PaperBook row (RPEL, 2 sh, fill 1,935.5805).
   The repair aligns protection to it or stops. A missing OMS record is **not**
   evidence the position is flat.
2. **Synthetic records are tagged, never disguised.** The protection plan is
   written as a new record tagged `RECONCILIATION` with these fields:
   - `source=RECONSTRUCTED_FROM_DECISION_JOURNAL`;
   - the journal path, cycle id and freeze id `dec_8d443a…`;
   - the stop and target exactly as journalled (1,744.50 / 2,316.10).

   No OMS order or fill is invented. The order gap stays open and visible as
   `OMS_LINEAGE_MISSING`.
3. **The August ORPHANED plans stay untouched.** They are reconciled separately
   as stale, never reused.
4. **One stage at a time.** Each step runs on a disposable copy first, then
   waits for your words on the current production copy (22 Nov runbook).
