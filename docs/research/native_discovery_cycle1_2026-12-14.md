# Native discovery, cycle 1 (14 Dec 2026): leads, not evidence

**Engine:** `research/native_discovery` (P2 catalogue priors → P3 screening; no LLM).

**Data:** verified panel `full-da58279f-2019-bridged-v3`, development window only:
- outcomes end on or before 2024-10-31;
- validation and the reserved holdout were not read.

**Runtime:** a staging runtime root, so the registry and memory are staging copies. Production stores were not
opened.

**Order of operations:** the results ledger was ingested first, so the settled-idea gate knew every recorded
consumed period.

**Method, for each primitive:**
- settled-idea gate (DISCOVERY), then a registered, counted trial;
- `research.factor_eval`:
  - point-in-time liquid universe (20-session median turnover of at least ₹1 crore);
  - executable 10-session forward returns from the next open;
  - overlap-robust test of the daily rank IC;
- LORD++ online FDR at α = 0.05.

## Results

About 1,000 names per date. 118–121 overlap-independent sessions per test (98 for seasonality). 105 s, peak RSS
1.8 GB.

| Primitive (catalogue mechanism) | Rank IC (se) | p (two-sided) | LORD++ level | Decision | Top-quintile minus basket, net, per year |
| --- | --- | --- | --- | --- | --- |
| `delivery_z_60` (delivery share, M-MS-DELIVERY) | **+0.035** (0.005) | 1.9e-9 | 5.0e-4 | PROMISING | +3.3% |
| `max5_of_21` (MAX / lottery, M-VOL-MAX) | **−0.046** (0.010) | 9.6e-6 | 3.1e-3 | PROMISING | −2.7% (negative IC: an avoid signal) |
| `overnight_mean_21` (overnight drift, M-MS-OVERNIGHT) | **−0.033** (0.008) | 2.4e-5 | 2.9e-4 | PROMISING | −1.5% (negative IC: an avoid signal) |
| `reversal_5` (short-term reversal, M-RV-STR) | +0.027 (0.009) | 0.002 | 3.6e-3 | PROMISING | +0.3% |
| `same_month_5y` (seasonality, M-SEA-SAMEMONTH) | +0.005 (0.009) | 0.54 | 1.6e-3 | INCONCLUSIVE | — |
| `intraday_mean_21` (M-MS-OVERNIGHT) | +0.001 (0.009) | 0.93 | 1.3e-3 | INCONCLUSIVE | — |

**Learning:** each tested mechanism's posterior moved from its catalogue prior (for example overnight to 0.43;
delivery, MAX and reversal to 0.27). Every outcome, inconclusive ones included, is in the staging Scientific
Memory. The P2 ingest wrote 7 literature leads, as WATCH only.

## What this is not

- **Not tradable evidence.** Information (IC) is not net profit. Long-only economics are small:
  - delivery +3.3% a year top-minus-basket, reversal +0.3%;
  - the two negative-IC signals could work only as avoid filters in long-only cash.
- **Not confirmation.** These are discovery leads. A confirmation must be pre-registered and frozen first, on data
  these looks never used.

## Prior use found while preparing confirmation (disclosed)

The 27–28 Nov Gauntlet programmes looked at variants of three of these mechanisms on observations from 2024-08-01
to 2025-10-31:
- 20-session liquid reversal;
- 3-session delivery participation;
- 20-session overnight-versus-intraday formation;
- momentum and the next-open gap.

All were INCONCLUSIVE or REJECTED, and none was in the results ledger. They are now recorded (6 records, ledger 35),
and the gate links each catalogue mechanism to them (`gate.MECHANISM_LINKS`).

Consequences:
1. Cycle 1's development windows overlap those looks' 2024-08..2024-10 observations for reversal, delivery and
   overnight. This is disclosed. The overlap is three of 60 months.
2. **The validation window (2024-11 to 2025-10) is consumed for reversal, delivery and overnight variants.** The
   gate refuses a confirmatory look there. Their confirmation must be prospective: sessions after their own
   pre-registration and freeze, with everything observed earlier disclosed.
3. MAX (M-VOL-MAX) has no recorded prior look in that window. A pre-registered validation confirmation of
   `max5_of_21` is therefore admissible under the gate, as an avoid-signal test.

## Next

**P4 confirmation design.** Each candidate needs a frozen definition, its sample, primary statistic and threshold,
registered before data is read:
- `max5_of_21`: on validation;
- delivery, reversal, overnight: prospective.

The capacity rule that a strategy-level test needs is now in place: semantics v2, neutral order, one entry per
session, the same in research and paper.
