# 1-month reversal: not registered as a prospective lane (18 Dec 2026)

**Decision: no new lane.** The idea is distinct from the existing 5-session reversal lane (v5 N4), but it is not
eligible for an evaluation slot. The v5 N4 protocol is untouched and keeps running.

## Why it is distinct

| | v5 N4 (running) | 1-month reversal (this note) |
| --- | --- | --- |
| Formation | minus the 5-session log return | minus the 21-session return |
| Holding | 10 sessions | 21 sessions |

## Why it is not eligible

1. **Negative after costs on its own development window.** 2018-01 to 2021-12, 47 monthly decisions, top 30 names,
   next-open entry, 25 bp round trip (`research/xs_rank.portfolio`, factor `f3`):
   top book +0.80% a month net, equal-weight universe +1.35%, excess **-0.54% a month (t -1.0)**, turnover 154% a month.
   The +0.034 incremental rank IC (t +3.25) in the factor report is before costs.
2. **Rejected by the registered economic screen** (`research/prospective/candidate_screen.py`, candidate
   "STR 20-session reversal"): `REJECT_SPEED_LIMIT` at Rs 10k, Rs 50k and Rs 3 lakh slots (cost 0.19 to 0.28
   Sharpe units a year against a limit of 0.13).
3. **A near-identical variant already has a recorded result.** The 27-28 Nov Gauntlet looked at a 20-session liquid
   reversal on 2024-08 to 2025-10: inconclusive or rejected (results ledger, native discovery cycle 1 note).

## What was and was not read

Only the 2018-2021 development window was read (the same window used by H-XS-E3-01 development). The 2022-2025
confirmation window and the reserved holdout were not read. No holdout was spent by this note.

## What would change the decision

A materially lower-turnover form (for example a reversal filter applied inside a slow book) would be a new idea and
would need its own screen and registration.
