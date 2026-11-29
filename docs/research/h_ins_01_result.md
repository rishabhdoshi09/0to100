# H-INS-01 · Result: **INCONCLUSIVE**

Single owner-authorized look, run 29 Nov 2026 21:10–21:13 IST from the frozen
worktree at `2804934b`, protocol `f1b3dbeaadd5f45933de64479ae72a5f6d8221f60b4f6957eeccf25e0a1a8041`,
supplemented panel `861f060b…`, inputs verified on Expansion. Files:
[`result.json`](h_ins_01/result.json) (sha256 `2f681a2e…`),
[`authorization.json`](h_ins_01/authorization.json), [`run_receipt.json`](h_ins_01/run_receipt.json).
The look is spent and the result is immutable. **NO VALIDATED EDGE.**

## Pre-registered criteria

| Criterion | Result | Pass |
| --- | --- | :---: |
| INFORMATION: one-sided 95% lower bound of mean monthly (event − matched control) gross excess > 0, with balance ≤ 0.05 | mean **+0.247 pp**, lower bound **−0.159 pp**; balance gap 0.004 | ✗ |
| ECONOMICS base: mean monthly overlay excess over Nifty MidSmallcap 400 > 0 | **+0.482 pp** (lower bound +0.153) | ✓ |
| ECONOMICS stress | **+0.440 pp** (lower bound +0.110) | ✓ |
| ≥ 48 months and ≥ 20 mean slots | 61 months, 67.5 slots | ✓ |

Verdict rule: information mean > 0 but bound ≤ 0 → INCONCLUSIVE.

## Reported, not gated

| Quantity | Value |
| --- | --- |
| Schedule | 714 scheduled; 2,349 outside window; 2,110 ineligible at day −1; 1,868 repeat buys; 317 not in panel; 19 after a missing session |
| Information by year (pp/month) | 2020 **+3.53** · 2021 +0.60 · 2022 +0.57 · 2023 +0.08 · 2024 −0.44 · 2025 −0.53 |
| Economics by year, base (pp/month) | 2020 +0.98 · 2021 +1.06 · 2022 +0.68 · 2023 +0.27 · 2024 +0.09 · 2025 +0.12 |
| Mean monthly cost (base / stress) | **0.067 / 0.108 pp** |
| Promoter/group vs director/KMP-only information | +0.22 vs +1.24 pp/month (small subsample) |
| Correlation of information excess with 12-1 momentum | 0.13 |
| Skipped slots | 11 for funding, 0 capacity, 0 untradeable |

## What it means

1. **Costs are solved by design.** Fixed slots cost 0.07 pp/month, against 0.40
   under H-EAR-01's re-equalisation. The H-EAR-01 post-hoc diagnosis is now
   corroborated in a different, pre-registered design.
2. **Beating the investable index is not the same as insider information.** The
   overlay beat Nifty MidSmallcap 400 with a positive lower bound. The same
   stocks did not beat their liquidity- and momentum-matched peers with
   confidence, so most of the economic excess is a characteristic tilt (the
   equal-weight-style mid/small exposure the matched controls share), not
   evidence that insiders know more.
3. **The information looks episodic.** 2020 (insider buying into the COVID crash)
   dominates. Later years decay to zero and turn negative. Without a stable
   effect, nothing here warrants paper authority.
4. The director/KMP vs promoter split is post-hoc and must not be tested on this
   sample.

## Budget ledger

New looks spent this programme: H-EAR-01 (INCONCLUSIVE), H-INS-01
(INCONCLUSIVE). PIVOT-02 unspent and untouched.

## Post-result note (29 Nov, added after the look; result unchanged)

The funding leg was the theoretical Nifty MidSmallcap 400 index with an
assumed 0.30%/yr expense. No ETF on the current NSE instrument list tracks that
plain index. `MIDSMALL` tracks *MidSmallcap400 Momentum Quality 100*. The
ECONOMICS criterion is therefore excess over a **theoretical** benchmark, not
over an executable product. The pre-registered 16 bp one-way stock cost is also
below the ₹10k-slot statutory + DP round-trip floor (37.6 bp). See
[practical_executability_2026-11-29.md](practical_executability_2026-11-29.md).
The verdict (INCONCLUSIVE, NO VALIDATED EDGE) and `result.json` are untouched.

## Post-result note 2 (30 Nov): funding-index date defect (result unchanged)

Three NSE index files carry month-day content dates: `06042023`, `10042023` and
`11042023` (for example "04-10-2023" inside the 10 Apr 2023 file). `ins_study.index_legs`
read `Index Date`, so two things went wrong:
- the Nifty MidSmallcap 400 leg lost 6, 10 and 11 April 2023, which were set to
  zero;
- 4 Oct 2023 took April's level, a phantom −25.0% overnight move on 4 Oct and
  +32.4% on 5 Oct.

The information criterion (event minus matched controls) never uses the index,
so **the verdict is unaffected**. The economics leg is affected:
- **Estimate:** about 33% of the book in the fund, with static weights. That
  inflated October 2023's monthly overlay excess by about +2.3 pp, roughly
  +0.04 pp/month on the 61-month mean.
- **Base economics:** reported +0.48 (lower bound +0.15), roughly +0.44 after
  correction, still positive.
- **Stress economics:** roughly +0.40.
- The look is not re-run.
- The same defect slightly overstates the cycle-2 basket-vs-MidSmallcap TE
  (1.26 pp/month). New code takes the date from the file name
  (`research/events/ins02_study.py::index_legs`, tested).

**Addendum (cycle-4 review, QT-08).** `ins_study.run` zeroed the event-minus-control
return on any day the event book's *post-exit* count was 0. That erases the
return of a day on which the last live slot exits. With about 67 live slots on
average, the book empties only at the sample edges, so the effect on the
61-month information mean is negligible. The verdict is unchanged. H-INS-02
uses the daily difference directly.
