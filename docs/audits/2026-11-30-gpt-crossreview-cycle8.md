# Codex cross-review, cycle 8: Upstox pilot and A2-b collector (30 Nov 2026)

**What was reviewed:**
- Range `6c648362..f1683377`, through `scripts/gpt_crossreview.sh` (frozen
  detached checkout, read-only sandbox).
- The scope note asked about:
  - the D2 gate;
  - request bounds;
  - point-in-time correctness;
  - adjacency and maturity;
  - corporate-action rules;
  - raw-data exposure.

**What reached Codex:**
- Only the public repository's code, tests and docs.
- The tests use synthetic fixtures only.
- The docs carry dates, counts and aggregates, with no Upstox prices.

**Protocol:**
1. My own pass came first. It produced commit 797d9ff5:
   - the seed must precede any acquisition;
   - actions are bounded by the seed's fetch date;
   - zero-volume bars are not trades;
   - a duplicate ISIN is left out.
2. Every Codex claim was then turned into a test and run against the head
   (797d9ff5). A fix was made only where the test failed.

## Results: 10 findings; 9 reproduced and fixed; 1 already fixed

| # | Sev | Claim | Test on head | Fix |
| --- | --- | --- | --- | --- |
| UPX-01 | P0 | An outcome can mature across an orphan bar (bars written, receipt not) | Failed: MATURED. The first version of the test was too short to reach confirmation, so it was lengthened | History is committed sessions only: receipts plus the seed record. Bars are content-addressed per session. Maturity requires both receipts to name the actual predecessor |
| UPX-02 | P0 | A missing or failed CA list gives an OK outcome with dividends omitted | Failed | An outcome waits until every eligible name has a CA list fetched on or after the window end. After 5 more sessions, uncovered names settle UNRESOLVED_CA_UNAVAILABLE. Lists used are bound into the outcome (`ca_sha256`). The rotation serves those names first |
| UPX-03 | P0 | `DETAILS_ONLY` was accepted; identical duplicate events multiplied a factor (4× for 2×) | Failed (both cases) | Factors need RATIO_AND_DETAILS_AGREE. Identical rows collapse; two different factors on one date are UNRESOLVED |
| UPX-04 | P0 | A late-fetched seed can double-apply a split | **Passed** on 797d9ff5 (own pass) | Also: completion is checked again at the end, and `fetched_on` is the completion date |
| UPX-05 | P0 | The freeze time is taken before the file is visible | Failed | A publication receipt is sampled after the write. A late one is quarantined and recorded MISSED (PUBLISHED_AFTER_DEADLINE). Chain recovery needs an on-time receipt; `verify` checks it |
| UPX-06 | P1 | Midnight alone completed a window missing its final session | Failed | A window is complete only when a settled reference covering it shows its last session, or two post-end fetches on different days agree, or (with no reference) it was fetched two days after its end. The old test that encoded the midnight rule was corrected |
| UPX-07 | P1 | Budgets counted logical or successful calls, not wire attempts | Failed (5 sub-cases) | The client counts every wire attempt and `acquire` caps them. The recent probe shares the candle budget. The quote check is one *attempt* per IST day. The seed bound includes the master. Reference checks, CA rotation and quote intake count attempts |
| UPX-08 | P1 | A SESSION_MISSING date never got a chained MISSED | Failed | One chained MISSED (SESSION_MISSING) per such date |
| UPX-09 | P1 | Raw payload roots inside a Git checkout were accepted | Failed (pilot and collector) | Both refuse a root inside any checkout or worktree before any request |
| UPX-10 | P2 | The filtered master parser accepted wrapped or malformed arrays | Failed (3 cases) | Exactly one top-level array, separators required, nothing after it |

**Verified correct by Codex:**
- the D2 gate;
- NOT_SERVED only for UDAPI100011;
- quote session dating, and late recovery routed to MISSED;
- lock and replay ordering;
- the plist entry point.

**Consequences for the A2-b package:**
- The daily request budget rises from about 165 to about **865 GETs**:
  - about 850 corporate-action lists, one per eligible name;
  - 7 quotes, 1 master, 6 reference checks.
- That is still under the 80% pacing, and is recorded in the runbook.
- **Rehearsal root:** the real rehearsal root predates UPX-05, so its one freeze
  has no publication receipt, and `verify` on that test root now reports it.
  That is expected. A production root starts fresh.
