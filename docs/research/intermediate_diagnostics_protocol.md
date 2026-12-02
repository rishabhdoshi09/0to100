# Intermediate diagnostics protocol (registered 2 Dec 2026, before any outcome matured)

**Why.** The registered rules judge a 5-name book over non-overlapping
formations. Their power is about 9–20% after 12 formations, and 80% power
needs decades (`r1_r5_candidate_review_2026-12-02.md`, F8). Waiting for them
alone would leave the programme blind for years. These diagnostics answer a
narrower, earlier question: **does each candidate's ranking of the whole
cross-section carry information, and is anything broken?**

**What they are not.** Not evidence of profit. Not an advancement or rejection
route (the spec v3 rules alone do that, unchanged). Not a licence to tune. The
first outcome (h = 1 of the 1 Dec formation) matures around 8 Dec. No outcome
had been observed when this protocol and its code
(`research/prospective/diagnostics.py`) were committed.

## Measurements (all candidates, all horizons, every look)

| # | Diagnostic | Definition | Unit of evidence |
| --- | --- | --- | --- |
| 1 | Ranking quality | Spearman rank IC per daily formation between the stored rank and the realised gross, ≥ 30 names | Mean IC; stationary block bootstrap with block = horizon; effective formations = n / h |
| 2 | Long-only information | Top-quintile mean gross minus the basket, per formation | Same |
| 3 | Cost-adjusted payoff | The registered 5-name book's gross − 45.6 bp − basket, per formation (overlapping) | Same |
| 4 | Calibration | Registered `p_beat` against the realised frequency of beating the basket, in bins; Brier score against the base rate | Reliability table |
| 5 | Risk-adjusted IC | IC after neutralising outcomes against beta, volatility and log liquidity (sector and size are not in the Upstox-only data: an information gap, recorded) | As 1 |
| 6 | Persistence | Day-to-day rank correlation of each candidate's scores; daily turnover of its 5-name book | Descriptive (no outcomes) |
| 7 | Deterioration | Rank IC over the most recent third of formations against the earlier two thirds | Two intervals |
| 8 | Uncertainty | Every mean carries its dependence-aware interval and effective sample size | — |

Only formations admitted by the registered evidence discipline count:
registered spec and code, published before 09:15 of the window's first
session, chained on-time freeze, the collector's own window, no outcome present
at prediction, not a rehearsal root.

## Statistical control

1. **Schedule:** one look per calendar month (the first evening check of the
   month after the first h = 20 outcomes exist, so from about January 2027).
   `diagnostics.look` refuses a second look in a month unless it is given a
   written reason; that look is recorded as unscheduled and still counts.
2. **Ledger:** every look's full output is written as `look-NNN.json`, and its
   SHA-256 is appended to `looks.jsonl` before anyone reads it. The look count
   is part of every later report.
3. **Multiplicity within a look:** Benjamini–Hochberg over every
   candidate × horizon rank-IC test (q-values reported).
4. **Multiplicity across looks:** an O'Brien–Fleming-type boundary
   z_k = 1.96·√(24/k) over 24 planned monthly looks is printed beside each
   interval. Before k = 24, a result inside the boundary is described as
   "no reliable signal yet", whatever its nominal p-value.
5. **No selection:** all candidates and all horizons are reported, including
   failures and FEATURES_UNAVAILABLE.

## What a diagnostic may change

| Observation | Permitted response |
| --- | --- |
| A data or construction fault (for example, admitted formations missing, an impossible IC of ±1, calibration bins empty) | Investigate and fix the *infrastructure*; registered candidates are untouched |
| A ranking's IC beyond the boundary with the wrong sign | Report to the owner; the candidate keeps running to its registered rule |
| A ranking's IC beyond the boundary, positive | Report as "ranking information present"; **not** profit; no paper trial without the registered rule or the owner's decision |
| Anything else | Nothing |

A successor candidate may be registered only for a defect that is visible
**without outcomes** (construct, data, timing, like the R1–R5 review), and the
registration must say so.

## Where it runs

`python -m research.prospective.diagnostics --collector-root
/Users/apple/QuantTermResearch/prospective-upstox --ledger-root
/Users/apple/QuantTermResearch/shadow-research --looks-root
/Users/apple/QuantTermResearch/diagnostics-looks`, from the evening check
on the scheduled day. The supervisor does not run it; it only counts matured
outcomes.

## Amendment 1 (2 Dec 2026, before any outcome matured and before the first look)

Prompted by the power study (`power_study_2026-12-02.md`), which used a
simulation calibrated to the 1 Dec cross-section, features only.

1. **Inference.** The stationary block bootstrap over overlapping daily
   formations gave 21% false positives at a nominal 5% (Newey–West 15–18%).
   Bootstrap intervals are therefore reported as **descriptive only**. Every
   p-value, and the Benjamini–Hochberg family, now comes from the **alternate
   block-means t-test**: means of blocks of h formations separated by a full
   block, so they are independent. An **always-valid sequential bound** is
   reported beside it.
2. **Primary early information measure:** the rank IC computed after
   neutralising outcomes against **statistical sectors**, the top 10 principal
   components of the trailing 252 sessions of returns ending at the formation
   date (past prices only). In simulation it kept the nominal error rate and
   had about 3–4× the power of the raw IC. The raw IC and the beta/volatility/
   liquidity-adjusted IC stay reported as secondary.
3. Unchanged: the schedule (one scheduled look a month, ledgered), the
   O'Brien–Fleming boundary over 24 planned looks, the all-candidates rule and
   the permitted responses. Diagnostics still create no authority, and nothing
   here touches the registered advance/reject rules.

Looks pass `--store-root /Users/apple/QuantTermResearch/prospective-upstox` so
the statistical sectors can be computed.
