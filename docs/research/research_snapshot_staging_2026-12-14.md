# Why the evaluator saw zero development sessions, and the pinned staging research snapshot (14 Dec 2026)

## Investigation

**Symptom (13 Dec).** On production data the canonical evaluator returned `NO_DATA` for the development split
(to 2024-10-31). Validation had about four months before warm-up. QuantTerm nevertheless holds official NSE
history from 2010.

**Causes, verified in code and on the host:**

1. **One snapshot producer.** Production snapshots come only from the Kite daily refresh
   (`research/intelligence/data/kite_source.py`, which requests `required − 400 days`). The active snapshot
   `cdbd3320834404d8` covers 2025-06-25 to 2026-12-11.
2. **The archives never reach a snapshot.** A bhavcopy-to-snapshot bridge exists (`from_bhav.py`), but nothing
   outside tests calls it. The verified, rename-bridged research panels (2019-10 to 2025-10 on the Expansion drive)
   never reached any snapshot.
3. **Volume was dropped on read.** `Snapshot._bar` discarded volume, so on every snapshot, production's included,
   these rules were refused as `UNAVAILABLE_DATA`:
   - `rel_volume`
   - `volume_dryup`
   - `volume_expansion`
   - `turnover`
   - `liquidity`
   - `accumulation`
4. **Memory.** Reading one dict per row would not have held a multi-million-bar snapshot on this Mac.

## Fix (staging only; production untouched)

| Component | Change |
| --- | --- |
| `research/intelligence/data/research_snapshot.py` | Builds a snapshot from a held research panel into a **staging** store. A production root is refused. See the rules below |
| `SnapshotStore.commit_snapshot_streaming` | Byte- and id-identical to `commit_snapshot`. Streams rows instead of holding them twice |
| `Snapshot` reader | Compact per-symbol arrays and a date index. Volume is carried into every bar. `Bar` uses slots |

Rules of the research snapshot builder:
- **Holdout:** no row dated on or after 2025-11-01 is written.
- **Adjustment:**
  - split and bonus back-adjustment uses the panel's own applied factors (pre-ex prices ÷ F, volume × F);
  - dividends are not adjusted, which is disclosed in the manifest.
- **Series cuts.** A series is cut at these rows, and the earlier part becomes `<entity>~n`:
  - `UNRESOLVED_ACTION`;
  - `SUSPECT_UNEXPLAINED_MOVE`;
  - `PREV_CLOSE_MISMATCH`.
- **Sanity:** every bar passes an OHLC check or is quarantined.
- **Benchmark:** NIFTY 50 from the held NSE index archive.

## Result: pinned staging snapshot

| Item | Value |
| --- | --- |
| Snapshot | `eb9f5918f6d7a51d` (verified, activated in the staging store only) |
| Source | Panel `full-da58279f-2019-bridged-v3` (2,741,627 ordinary bars, 2,526 entities, 142 bridged renames) |
| Window | 2019-10-01 to 2025-10-31, 1,507 sessions; **0 rows on or after the holdout** |
| Series | 3,762 (1,236 cuts at unexplained discontinuities); up to ~2,180 trading per day |
| Quarantined bars | 0 |
| Residual close moves over 50% | 14: long-suspension resumptions and genuine moves such as YESBANK in March 2020. The first build had 40 before previous-close mismatches were cut |
| Sessions without a benchmark | 4 special sessions with no index file: 2019-10-27, 2020-11-14, 2024-01-20, 2024-05-18 |
| Build | About 10 minutes, under a swap watchdog, run on its own |

**Data use:** held archives only (D2: private research use of held NSE data). Nothing was downloaded, and no
production store was modified.

**Limitations:**
- Dividends are not adjusted.
- Up to 2025-10 the universe is the full traded ordinary universe on each date, including later-delisted names.
  Terminal values of delisted names are their last close, not verified merger proceeds.
- 2014–2019 and 2010–2013 are not included: the panels exist but are not admitted.

## Measured evaluator outcome on the staging snapshot

Development split (to 2024-10-31), canonical evaluator plus the independent replay verifier. Run 14 Dec,
01:17–01:25 IST, under a swap watchdog: peak RSS 963 MB, no swap pressure.

| | Breakout pivot + liquidity (structural stop, 2R target) | Volume dry-up + above 50-DMA + liquidity (ATR stop/target) |
| --- | --- | --- |
| Development sessions | **1,228** (2019-11-04 to 2024-10-16) | **1,198** |
| Signals / taken / refused by the book | 45,675 / 978 / 44,697 | 98,318 / 933 / 97,385 |
| Net R per trade (gross) | +0.031 (+0.047) | −0.007 (+0.025) |
| Date-clustered p | 0.020 | 0.75 |
| Independent replay | **verified: 978/978 trades, 0 mismatches** | **verified: 933/933, 0 mismatches** |
| Time (evaluate / verify) | 88 s / 83 s | 140 s / 123 s |

**Before: 0 development sessions. Now about 1,200, and every evaluation reproduces exactly under independent
replay.**

### These numbers are not evidence

1. **Only exploratory.** The breakout rule is a variant of the post-breakout continuation idea the autopsy
   rejected. The settled-hypothesis gate classes this development look as an exploratory MATERIAL_VARIANT, and its
   confirmatory validation look is refused (consumed period). Its p-value is the evaluator's date-clustered test,
   not the overlap-robust one, and no multiplicity is charged in this measurement.
2. **Capacity-dominated selection: a design flaw found here.**
   - The book (5 positions, 1% risk, 5% total open risk) refused about 98% of signals.
   - For single-name rules, signals within a session arrive in alphabetical symbol order, so which signals become
     trades is decided by an arbitrary tie-break. It is deterministic and has no look-ahead, but it is
     unprincipled, and results depend on it.
   - **Action (P4):** a capacity-bound rule must declare its capacity ranking, a rank key or a seeded neutral
     shuffle reported in provenance. Until then, single-name capacity-bound results are flagged
     TIE_BREAK_DEPENDENT and not used as evidence.
