# D4 · Ticker-rename bridging as new panel versions (30 Nov 2026)

**What changed:**
- Two new, write-once panel versions exist on Expansion.
- **Parent panels are unchanged.** Their hashes are verified and recorded in
  each child.
- **Frozen studies are untouched.** PIVOT-02, H-EAR-01, H-INS-01 and H-INS-02
  stay bound to their original parents.

Code is `research/panel/bridge.py`, with tests in `tests/test_panel_bridge.py`
(9).

| Version (on `Expansion/QuantTermResearch/panels/`) | Parent | Bridge code | Renames bridged | Refused | Rename entities | Terminal series |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`legacy-cm-752d5067-2014-bridged-v2`** | `72b5539d…` (2014-01 → 2019-09), content hashes verified | `d6f6d705…` (source in `evidence/`) | **103** | 16 non-adjacent | 97 | 356 |
| **`full-da58279f-2019-bridged-v3`** | `da58279f…` (2019-10 → 2025-10); content hashes computed now, flagged `content_hash_recorded_at_build: false` | `98c98be9…` (committed; source in `evidence/`) | **142** | 2 non-adjacent | 137 | 571 |

The two code versions differ only in `ISIN_LAG_MAX`. Applying the v3 rules to
the 2014–19 parent reproduces the v2 result row for row (119/119 candidate
pairs), because every legacy row carries its ISIN.

**Superseded builds.** These are marked `SUPERSEDED.txt` or `INCOMPLETE.txt`
and not deleted:
- `legacy-…-bridged-v1` (watchdog stop, empty);
- `legacy-…-bridged-v1r2` (v1 rules);
- `full-…-bridged-v1` and `full-…-bridged-v2`.

Nothing reads them.

## Rule (all conditions, else not bridged)

1. The old ticker's last row and the new ticker's first row fall on
   **consecutive panel sessions**.
2. **Same INE ISIN.** The successor takes its nearest ISIN, within one month of
   sessions (`ISIN_LAG_MAX = 23`). 2019–25 identity comes from 75 *monthly*
   security-master files, so a renamed ticker's ISIN arrives 0–21 sessions after
   its first row. That was measured over all 142 bridged pairs; TATACONSUM on
   27 Feb 2020 is one example. **The row-level ISIN is never filled in.**
3. **The new ticker's exchange PREV_CLOSE equals the old ticker's last close**
   within the builder's `PRICE_TOL` (half a paisa).
4. **No action on the first day.** No share-count action, dividend or
   unresolved action falls on the new ticker's first day.
5. The bridged return passes the builder's suspect-move bounds.
6. **One successor and one predecessor**; otherwise `AMBIGUOUS_SUCCESSION`.

A bridged row gets:
- `ret` = close / old close − 1 (`gap_ret` from the open);
- `span` 1;
- status **`RENAME_BRIDGED`**.

Every row carries **`entity`**, the first ticker of its rename chain (for
example, PIPAVAVDOC → RDEL → RNAVAL is one entity), so a position can follow
the company.

## Verification

- **Bridged returns equal the exchange's own close/PREV_CLOSE − 1 exactly**:
  max difference 0.0 on 103/103 and 142/142 rows.
- **Every other row is identical to the parent's**: `unchanged_rows_verified`,
  asserted by the build before `integrity.json` is written.
- **Refused cases are recorded.** Same ISIN but a gap of 2–442 sessions, for
  example HYDROS&S → KINGFA (271 → 1,064 over 442 sessions). The gap return is
  unknown, so no return is invented.
- **Corporate actions:** a rename on an action day is refused
  (`RENAME_ACTION_CONFLICT`); neither panel had one. Action tables are copied
  byte for byte.

## Mergers, schemes and delistings: proceeds are UNKNOWN, never the last price

`terminal.parquet` lists every series that ends before the panel's last session
without a bridged successor:
- last date, last close, and last-20-session median turnover;
- `terminal_value = UNKNOWN`;
- the note "last traded price is a mark, not realised merger/scheme/liquidation
  proceeds".

**Once-liquid at the end (≥ ₹10 cr median turnover):**
- **2014–19 (10):** RANBAXY (into Sun Pharma), ING Vysya (into Kotak), CAIRN
  (into Vedanta), BHARATFIN (into IndusInd), CAPF (into IDFC First),
  GUJRATGAS, ABIRLANUVO, DALMIABHA, DISHMAN, MAKE.
- **2019–25 (35):** including HDFC (into HDFC Bank), MINDTREE (into LTIMindtree),
  GSKCONS (into HUL), GRUH (into Bandhan), TATAMTRDVR (DVR conversion), IDFC
  (into IDFC First), ISEC, PEL, UJJIVAN, and twelve expiring rights entitlements
  (`-RE`).

Realised terms (swap ratios, cash, entitlement values) exist only in official
scheme circulars. They are not acquired, and **no proceeds are assumed**.

**Implication for protocols.** The existing overlay exits a broken slot at its
last mark, which is what H-EAR-01, H-INS-01 and H-INS-02 did. That is a
stated assumption of those spent looks, not a fact. Future protocols on the
bridged versions must pre-register one of two treatments for a terminal series:
- exclusion;
- a stress value, for example the last mark −X%.

## Found along the way

**Rights entitlements in the 2019–25 universe.** 192 `-RE` symbols (1,357 rows)
are series `BE`; 409 rows carry an INE ISIN and `ordinary = True`.
- **Studies filtering series EQ exclude them.** All the frozen studies do.
- **A consumer filtering only `ordinary` would include them.** Future protocols
  filter on the series.

## Review QT-C5-03 and QT-C5-06 (30 Nov): the code was tightened and the built versions are unchanged

- **Bridge code v4 (adjacency).** A bridge now needs proven session
  adjacency: the parent builder's `non_adjacent_pairs`, else
  `verify_adjacency`. Without it, a missing archive day would look like
  consecutive sessions.
- **Bridge code v4 (parent verification).** Every recorded parent file is
  verified, including the action tables, which are read from the exact
  verified bytes.
- **The built versions stay valid, with no rebuild.** Applying the v4 rules to
  both parents reproduces the built decisions **row for row**: 103 + 16
  refused, and 142 + 2 refused. No bridged pair lies on any of the 2019–25
  parent's 5 non-adjacent dates, and each child's action tables equal the
  parent's hashes.
- **Provenance.** The versions remain bound to the code that built them, with
  each source in its `evidence/` folder.
