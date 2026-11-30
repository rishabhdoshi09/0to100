# H-INS-02 · Result: **INCONCLUSIVE** (both families)

This was a single owner-authorized look (directive of 30 Nov 2026, §4).
- **Run:** 30 Nov 2026, 08:12:43–08:14:47 IST (123.4 s, peak 1.39 GB), from the
  clean frozen worktree `/Users/apple/QuantTermResearch/code-0adb7903` at
  `0adb7903`.
- **Protocol:** `e8556354036b4fb0dfe70b4b5999edff7a6e946f77424757fd673a93697a43b7`.
  It was verified to MATCH before the claim.
- **Inputs:** the authorization bound 228 inputs: `returns.parquet` and
  `bars.parquet` of the admitted panel `legacy-cm-752d5067-2014`, the 225
  disclosure windows, and `index_dir_manifest_sha256` `1f21e9fc…` over the
  3,580-file index snapshot. All were re-verified by the runner before
  `claim.lock` was created.

**Files** are in [`h_ins_02/`](h_ins_02/), with identical copies on Expansion under
`QuantTermResearch/studies/H-INS-02/evidence/`, checksummed in `SHA256SUMS`:

| File | sha256 |
| --- | --- |
| `result.json` | `6a43b577…` |
| `authorization.json` | `18a6c986…` |
| `run_receipt.json` | `70987a27…` |
| `claim.lock` | `527522e6…` |
| `report.json` (pre-registered addendum) | `52f4676d…` |

The exact launcher commands are preserved as `look_launcher.sh.txt` and
`report_launcher.py.txt`.

The look is spent and the result is immutable. **NO VALIDATED EDGE.**

## Pre-registered criteria

| Criterion | Family A (all insiders) | Family B (director/KMP only) |
| --- | --- | --- |
| INFORMATION: mean monthly event − matched-control excess, gross, Holm in bound form | mean **+0.413 pp**; 97.5% bound **−0.051 pp**; 95% bound +0.013 pp | mean **+0.559 pp**; 97.5% bound **−0.178 pp**; 95% bound −0.067 pp |
| Holm rejection | **no** | **no** |
| Balance: mean \|momentum-percentile gap\| ≤ 0.05 | 0.006 ✓ | 0.007 ✓ |
| ECONOMICS base: overlay excess over the funding proxy > 0 | +0.031 pp/month ✓ | +0.039 pp/month ✓ |
| ECONOMICS stress | +0.004 pp/month ✓ | +0.032 pp/month ✓ |
| ≥ 36 months and ≥ 10 mean occupied slots | 57 months, 49.0 slots ✓ | 57 months, 13.3 slots ✓ |
| **Verdict** | **INCONCLUSIVE** | **INCONCLUSIVE** |

**Verdict rule.** Information failed under Holm while the mean was > 0, which the
protocol defines as INCONCLUSIVE.

**How Holm decided.** Holm in bound form first needs one family with a one-sided
97.5% lower bound > 0, and neither family had one, so nothing is rejected.
Family A's 95% bound is +0.013 pp. On its own that would clear a single-test
rule, but the pre-registered rule is not a single test. Testing family B cost
that margin, and that cost was accepted before the look. **It is not revisited.**

## Reported, not gated

### Schedule

| | Family A | Family B |
| --- | ---: | ---: |
| Scheduled | 480 | 130 |
| Ineligible at day −1 | 2,486 | 287 |
| Repeats within an open window | 1,683 | 160 |
| Outside the window | 668 | 56 |
| Not in panel | 503 | 62 |

These counts are identical to the preflight.

### Other measures

| Quantity | Family A | Family B |
| --- | --- | --- |
| Information by year (pp/month) | 2015 −0.42 · 2016 +0.39 · 2017 **+1.27** · 2018 +0.65 · 2019 +0.10 | 2015 −0.25 · 2016 **+2.45** · 2017 +0.25 · 2018 +0.75 · 2019 −0.72 |
| Mean monthly cost of the overlay (base / stress) | 0.052 / 0.079 pp | 0.014 / 0.021 pp |
| R1: information, price legs only (dividends set to zero) | +0.349 pp/month | +0.497 pp/month |
| R3: entry while Nifty 500 ≥ 15% below its 252-session high | 11 events, +0.25 pp/month | 2 events, −0.06 pp/month |
| R3: other entries | 469 events, +0.42 pp/month | 128 events, +0.65 pp/month |
| R4: economics vs Nifty MidSmallcap 400 (theoretical) | **UNAVAILABLE** | **UNAVAILABLE** |

- **Year 2015:** the 57 evaluated months start after the 252-session burn-in
  (January 2015), but the first disclosure is dated 13 Nov 2015. So
  **January–October 2015 are ten structural zero months**: no slot is live, and
  `overlay.slot_book` returns exactly 0 for both books. The 2015 yearly figure
  is a 12-month average whose only non-zero months are November and December.
  See the reading note below.
- **R4 is UNAVAILABLE** because the index's daily NSE files begin on 1 Apr 2016,
  after the evaluation start. That leaves more than the pre-registered 2%
  tolerance missing, so the addendum refused rather than substitute another
  index.

### R2: the executable ₹1 lakh book

The book ran under the approved limits:
- 5 names, 10% per name, 1% risk at a 10% stop, whole shares;
- 4 bp slippage per side plus statutory and DP costs;
- each family-A event bought at its entry open, the largest disclosed value
  first, and held for at least 120 sessions.

| Measure | Value |
| --- | --- |
| CAGR | **1.0%/yr** |
| Volatility | 9.3%/yr |
| Maximum drawdown | −19.3% |
| Mean positions | 3.76 |
| Mean cash | **61%** |
| Trades | 119 |
| Fees | ₹2,318 (0.50% of capital a year) |
| vs the broad event book (951 overlapping sessions) | 1.7% vs 9.6%/yr; shortfall 7.9 pp/yr, tracking error 13.3% |
| vs the Nifty 500 theoretical proxy (1,164 sessions) | 1.5% vs 8.0%/yr; shortfall 6.5 pp/yr, tracking error 12.1% |

## Reading note (found while writing up, from the code and the data dates; result unchanged)

The information series averages over all 57 months, including the ten months
before any disclosure existed (January to October 2015), when both books are
exactly zero.
- **Effect on the mean:** the reported means are diluted by about 47/57. Over
  the months that had exposure, the means are roughly 1.2 times higher.
- **Effect on inference: not claimed.** Under a normal approximation the
  t-ratio would be unchanged to first order. But the gate used a stationary
  block bootstrap of the whole series, and resampling the zero months changes
  its distribution in ways the rescaling does not capture. The bound without
  them was never computed, so **no statement is made about it** (corrected
  after review QT-C5-11). The frozen verdict is the one in `result.json`.
- **Power check:** both families keep at least 36 evaluated months, with
  about 47 months of exposure, and at least 10 mean slots.
- **Nothing recomputed:** none of this was recomputed as a statistic, and the
  look is not re-run.
- **Fix for future protocols:** start the evaluation at the first month that can
  hold an event (this rule goes into the H-SUE-01 draft).

## What it means

1. **No validated edge, in either family.** A positive mean is not validated
   alpha. Neither family's information clears its pre-registered bound.

2. **Two disjoint samples with positive means, neither proven.**
   - H-INS-01 (2019-10 → 2025-10): +0.25 pp/month.
   - H-INS-02 family A (2015-11 → 2019-09): +0.41 pp/month.

   The 2015–19 sample is not concentrated in one crash episode the way 2020
   was: it is positive in four of five years. Only 11 events were entered under
   index stress, so the "crash rebound" explanation cannot be tested here either.
   Per the pre-registration, neither persistence reading is established: no
   ADVANCE, so not shown to be recurrent; no REJECT, so not shown to be episodic.
   **No pooled or combined test of the two samples is run.** It was not
   pre-registered, and doing it now would be a look chosen after seeing both
   outcomes.

3. **The economics are almost nil against the realistic benchmark.**
   - Base excess is +0.03 pp/month (about +0.4%/yr) over the Nifty 500 proxy.
   - It is diluted by construction: at 49 mean slots of 1%, about half the
     overlay sits in the funding asset.
   - **The benchmark is a theoretical proxy.** It is the official Nifty 500 index
     with its reported dividend yield, minus 0.72%/yr. That deduction is the
     tracking difference measured *today* for the cheapest liquid Nifty 500 ETF.
     No such ETF existed in 2015–19, so the account could not have bought this
     benchmark then.
   - H-INS-01's larger economic excess was measured against a mid/small index and
     was mostly characteristic tilt (see that result's note 2). The broad-market
     comparison here removes most of it.

4. **Under the approved limits, execution would erase any such effect.**
   - The executable 5-name book returned 1.0%/yr against about 8%/yr for the
     proxy.
   - It held 61% cash on average, the same cash drag the no-skill calibration
     found (56%; `research_programme_2026-11-30.md` §1).
   - Even a proven insider edge of this size would not survive the 5 × 10%
     structure without a core allocation. That allocation is an owner decision
     and **is not requested here**.

5. **Dividends are not the story.** About 85% of the family-A information mean
   is price (R1), so the 2014–19 dividend-leg admission condition does not drive
   the result.

6. **Family B is not confirmed.** H-INS-01's post-hoc director/KMP observation was
   +1.24 vs +0.22 pp/month. Here family B is +0.56 against A's +0.41, with a
   wider bound. That is consistent with a small difference or none. It was
   expected to be weak historically (MDE about 1 pp/month).

## What is not done

These rules follow from the directive's "Do not optimize the strategy after
seeing its outcome":
- No variant of the rules is run on 2015–19 or 2019–25: no other holding
  period, value threshold, category split, control or cost.
- The three analyses withdrawn before the look (stake-change terciles,
  multi-filer clusters, within 10 sessions after results) stay uncomputed.
- No paper, recommendation or live authority follows from this result.

## What remains

- **The pre-registered prospective leg is the only decisive test left.** It is
  evaluated at the earlier of 150 scheduled family-A events or 36 months, on
  disclosures disseminated after its freeze.
- **It is not yet collectable:**
  - its source moved to `corporates-pit-gg` (3 May 2026), which is parsed and
    tested;
  - the collector upgrade (A2) is not deployed;
  - automated collection is subject to the NSE Terms of Use decision (owner
    decision F1).
- **The prospective look needs its own authorization when due.**

## Budget ledger

New looks spent in this programme:
- H-EAR-01: INCONCLUSIVE.
- H-INS-01: INCONCLUSIVE.
- H-INS-02 (historical): INCONCLUSIVE, A and B.

Not spent:
- PIVOT-02: unspent and untouched.
- A4 (H-SUE-01) and A5 (H-ML-01): unspent.

Programme multiplicity: H-SUE-01 is counted after three spent looks, none of
which rejected.
