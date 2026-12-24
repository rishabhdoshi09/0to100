# PR-2026-12-25-LEADS-ERA — result (25 Dec 2026, one look)

Registration `research/preregistered/pr_2026_12_25_leads_era_replication.md` (commit d4b74fe7, 00:08 IST), driver
`research/replication/leads_era.py`, panel `legacy-cm-752d5067-2014-bridged-v2` (bridge d6f6d705…), 2014-01 → 2019-09,
point-in-time universe ≥ ₹1 crore median turnover (~607 names/date), 10-session forward returns from the next open,
overlap-robust inference (139–140 independent sessions), Holm over 5. Private result file:
`/Users/apple/QuantTermMaintenance/20261224_research/leads_era_result.json`.

| Id | Primitive | Direction | Mean rank IC (se) | Holm p | Verdict |
|---|---|---|---|---|---|
| R1 | max5_of_21 | − | −0.0652 (0.0125) | 1.0e-6 | **REPLICATED** |
| R2 | overnight_mean_21 | − | −0.0409 (0.0082) | 1.9e-6 | **REPLICATED** |
| R3 | delivery_z_60 | + | — | — | **INCONCLUSIVE**: the 2014–2019 CM bhavcopy carries no delivery field (0 scored names) |
| R4 | reversal_5 | + | +0.0191 (0.0093) | 0.020 | **REPLICATED** |
| R5 | composite (effectively R1, R2, R4: R3 absent, ≥ 3 of 4 rule) | + | +0.0618 (0.0106) | 1.1e-7 | **REPLICATED** |

Each lead's sign and size match its 2019–2024 discovery. MAX and overnight drift are as strong in an
independent earlier era, which is evidence of durable mechanisms (lottery preference; overnight retail-flow
pressure), not artifacts of one period.

## Economics (secondary, descriptive; 45.6 bp round trip)

Mean 10-session forward return by quintile (Q5 = best in the registered direction):

| | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| R1 (−MAX) | 0.10% | 0.32% | 0.38% | 0.47% | 0.51% |
| R2 (−overnight) | 0.08% | 0.39% | 0.40% | 0.45% | 0.42% |
| R5 composite | 0.11% | 0.28% | 0.40% | 0.45% | 0.53% |

(R1 and R2 rows are re-oriented from the raw quintiles, where Q5 = highest raw value.)

Rebalanced top-quintile-minus-basket every 10 sessions, annualised:

| | gross | cost drag | net | turnover/rebalance |
|---|---|---|---|---|
| R1 | +3.8% | 5.2% | −1.3% | 45% |
| R2 | +1.9% | 5.5% | −3.6% | 48% |
| R4 | −3.4% | 9.1% | −12.6% | 80% |
| R5 | +4.5% | 7.1% | −2.6% | 62% |

**The information is real; as a standalone rebalanced long book it does not survive Indian costs.** It is
asymmetric: the worst quintile (high MAX / high overnight drift) earns about 0.1% per 10 sessions, against ~0.36%
for the basket, ≈ 7%/yr worse. The best quintile is only modestly above average.

## Consequences (fixed in the registration)

1. R1, R2, R4 and R5 are eligible as **priors** for the adaptive ranker and as named exploration sources; any
   VALIDATED status still needs forward evidence (N1, N2, N4 forward lanes keep running unchanged).
2. Execution-aware use, the next registered test: an **AVOID overlay** that excludes the worst composite quintile
   from names the desk would otherwise enter. It adds no turnover, so it keeps the information without the cost
   drag. It is to be tested on the paper exploration lane prospectively, and on the replay with its own
   registration, never on the holdout.
3. R3 (delivery) stays untested historically until a permitted delivery history exists (none before 2019 here);
   its forward lane continues to record DATA_UNAVAILABLE.
