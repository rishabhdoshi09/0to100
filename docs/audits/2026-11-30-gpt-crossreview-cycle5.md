# Independent GPT cross-review, cycle 5 (30 Nov 2026)

**How it was run.**
- Range: `0adb7903..8854780a`, via `scripts/gpt_crossreview.sh`.
- Setup: a frozen detached checkout, a read-only sandbox, a scope file covering
  this cycle's code and claims, and no secrets.
- GPT is a reviewer, not an approver.

**How the findings were handled.** Every finding was turned into a
deterministic test and run against the code as reviewed. A finding was acted on
only when that test failed: **12 of 13 reproduced and are fixed. 1 did not
reproduce**, and its test is kept as a regression.

| ID | Finding | Reproduced? | Fix | Effect on results already produced |
| --- | --- | --- | --- | --- |
| QT-C5-01 | A partial FourD declaration let context dates promote year-to-date values to the quarter | yes | The fallback needs a complete declared span (`product/pit_xbrl.py`) | None: the 878-filing differential is unchanged (6 fact changes, all explained) |
| QT-C5-02 | An unparseable legacy original lost its key, so its revision became the original | yes | Lineage is keyed from the exchange listing; a lineage member without a clock withholds the key (`UNORDERED_LINEAGE`) | None: no study uses this layer yet |
| QT-C5-03 | Rename bridging treated a missing archive day as adjacency | yes (synthetic) | A bridge needs proven session adjacency: the parent's `non_adjacent_pairs`, else `verify_adjacency` | **None.** The v4 rules reproduce both built versions row for row (103 and 142 bridged); no bridged pair lies on any of the 5 non-adjacent dates |
| QT-C5-04 | A prediction written while its outcome was being published counted as prospective | yes | Admissible only if committed before the 09:15 IST open of the outcome's first window session; atomic write-once publication | None: the ledger has no predictions yet |
| QT-C5-05 | The H-SUE-01 draft's ±10-session control pool admitted controls announcing after the event's entry; the basis rule had no cutoff | yes (draft text) | Controls must be observable before entry (their day 0 ≤ the event's day 0); reference sets and busy names are taken at that cutoff; basis comes from the history known at the clock | Draft only; corrected before any freeze |
| QT-C5-06 | Parent action tables were not checked against their recorded hashes | yes | Every recorded parent file is verified; action tables are parsed from, and copied as, the exact verified bytes | **None.** Both built children's action tables equal the parent hashes |
| QT-C5-07 | The product reparse left rejected v2 numbers readable and did not carry the corrected period start | yes | A superseding `WITHHELD` record when v3 rejects; the corrected period is carried; availability unchanged (`product/pit_reparse.py`) | Product only, ships with A6 |
| QT-C5-08 | YTD continuity treated two unknown fiscal years as the same | yes | YTD spans must be positively established and compatible, with the same symbol and basis and an eligible original before | None |
| QT-C5-09 | Shadow evaluation scored old predictions under a changed spec and did not re-hash the freeze | yes | Registered spec and per-prediction spec are verified; freeze bytes re-hashed; window required | None |
| QT-C5-10 | Allocation sleeve slots scaled with sleeve equity; "years behind" compounded daily differences | yes | Fixed rupee cap at execution (`BookRules.max_position_rupees`); each leg compounded per year | **The assessment was re-run.** See [core_active_assessment_2026-11-30.md](../research/core_active_assessment_2026-11-30.md) |
| QT-C5-11 | The H-INS-02 note claimed inference was invariant to the structural zero months | yes (bootstrap) | The claim is withdrawn: the bound without them was never computed. The frozen verdict stands | Wording only |
| QT-C5-12 | Date-key mismatch on `datetime64` bars | **no** (bridges correctly) | Regression test kept | — |
| QT-C5-13 | A `predictions` symlink could route the ledger's writes into the collector root | yes | Resolved-path containment check, symlinked directory refused, `O_NOFOLLOW` | None |

**Verified correct by the reviewer:**
- the collector's insider-log opt-in;
- the ordinary OneD/FourD case and tag priority;
- the strict point-in-time cutoff on admitted records;
- the H-INS-02 headline verdict and its INCONCLUSIVE wording.

**Tests added:** 17, across these files:
- `test_pit_xbrl_v3.py`;
- `test_research_pit_facts.py`;
- `test_panel_bridge.py`;
- `test_prospective_shadow.py`;
- `test_allocation.py`;
- `test_fundamentals_truth.py`.
