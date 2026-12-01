# Profitability postmortem and gap map (1 Dec 2026)

**Scope.** Every completed, permitted result already on record. No new look is
spent, no reserved outcome is read, and no held NSE file is opened (D2).

**Sources** are the result documents in `docs/research/` (named per row) and
the takeover record. Numbers are quoted as recorded, never re-estimated.

## The answer in one paragraph

**QuantTerm's sources of loss, in order:**
1. **The account structure,** first and largest. Five ₹10k slots leave at
   least half the capital idle (`practical_executability`). The pre-fix
   no-skill simulation puts the approved book **several pp a year** behind
   the market. Its median figures (−8.9 and −8.3 pp/yr across 10 random
   seeds) are marked by their source **"not to be relied on until the re-run
   replaces them"**. The direction is expected to stand.
2. **The scanner's information,** second. Price-and-volume setups show **no
   evidence of selection alpha**: −0.17% per 10 sessions against the
   equal-weight market over 12,199 detections, CI −0.49% to +0.15%. The
   source calls this descriptive, not confirmatory. The upper bound (≈ +3.7%/yr)
   does not exclude a small useful effect; it does exclude a large one.
3. **Trade construction,** third. A tight 3% stop with a 10-session time exit
   leaves the zero-alpha selection at about −0.03R gross. Costs of about
   0.11R a trade, large because the stop makes the risk unit small, then make
   it **−0.14R net**. Whether stops would destroy a POSITIVE selection is
   untested: "there is none to destroy".
4. **The event families: insufficient evidence, not negative evidence.**
   - **Insider buying:** information point estimates +0.25 pp/mo (H-INS-01)
     and +0.41/+0.56 (H-INS-02), with lower bounds below zero. H-INS-01's
     economics against mid/small-caps had a positive lower bound (+0.15). The
     source notes a theoretical-benchmark caveat and a corrected estimate of
     about +0.44.
   - **Earnings reaction:** the primary was +0.014 pp/mo (H-EAR-01). Only a
     secondary top-reaction contrast was +0.58 gross.

**So the profitability gap is mostly structural and informational, not a
model-tuning problem.** More technical indicators, more ML on the same price
data, or retraining cannot close it.

## Gap map

Classification: **NEG** = genuine negative evidence (adequate power, the CI
excludes a useful effect). **INSUF** = insufficient evidence (a positive or
ambiguous estimate, CI includes zero, underpowered). **STRUCT** = a structural
loss that does not depend on prediction.

| # | Loss mechanism | Evidence (source) | Class | Size of the loss | Probable cause | Remedy |
| --- | --- | --- | --- | --- | --- | --- |
| G1 | **Idle capital / account structure** | Max deployment 50%, rounding residue 4.8% (`practical_executability_2026-11-29.md`, firm). **Re-run done 1 Dec, Upstox-only** (`d9_structure_rerun_results_2026-12-01.md`; the pre-fix stock-level figures are withdrawn). With no skill, every slot filled and no stops, S0 trails the proxy by **4.4 (2015–19), 9.4 (2020–25) and 8.8 (2005–26) pp/yr**, and on every reported row by 3.7–6.0 (W1), 8.4–11.0 (W2) and 7.7–9.8 (W3) (results erratum 1). Takeover cycle 4: a no-skill book has a median 8.7%/yr vs the basket's 26.9% (56% cash) | STRUCT | **4–11 pp/yr on every reported row** (re-run): the largest loss | 5 × 10% caps on ₹1L, with no core; cash earns 0 | Owner decision D9. S2 (re-run): −0.8 (2015–19), −2.4 (2020–25), −2.3 (2005–26) pp/yr |
| G2 | **No information advantage in price/volume setups** | Selection excess −0.17% [−0.49, +0.15] per 10 sessions, 12,199 detections, 78 blocks (`loss_attribution_2026-11-21.md`). STRICT tier net −0.092R [−0.186, +0.001] (`edge_diagnosis_2026-11-20.md`). Every signal with ≥ 30 trades is negative at 1,288 sessions; the walk-forward has 0 evidenced positive signals (host record) | **NEG** | 0 alpha (±0.3% per trade) | Public, crowded price patterns; the 16 scanner signals share one information family | Stop searching that family (already rejected: H-ML-01 is a repeat). Move to new information: fundamentals as observed, events, ownership (roadmap) |
| G3 | **Construction + costs: zero gross becomes negative net** | Exits: LOSS (stop) 31.2% at −0.80R; SCRATCH 33.6%; FLAT 27.5%; WIN 7.7% at +1.78R. Gross −0.025R, net −0.137R [−0.208, −0.066] (`loss_attribution`). The source: "not destroying a positive selection; there is none to destroy" | **NEG** (net) | about −0.11R/trade of costs | The small R unit (3% stop) makes fixed costs large in R | Longer holds and larger tickets cut cost per unit of risk. Stop design is retested only on a candidate that shows gross selection |
| G4 | **Small-slot cost floor** | ₹10k slot round trip ≥ **37.6 bp** (DP ₹15.34 per scrip per sell day); 45.6 with 4 bp slippage. At a 10-session hold, **9.4–16.9 pp/yr per slot** (`practical_executability`). At ≤ 50% deployment that is about **4.7–8.5 pp/yr at account level** | STRUCT | ~5–8 pp/yr on the account at the product's turnover | Fixed DP charge on small tickets, plus short holds | Fewer, larger, longer positions; monthly or slower rebalance; the core leg carries market exposure at ETF cost |
| G5 | **Market exposure mistaken for skill** | 12-1 momentum, 37 months: +0.31%/mo excess, CI [−0.41, +1.03], but beta 1.18 and alpha **−0.04%/mo** (`momentum_12_1_discovery`: "inconclusive, not proven null"). Trade beta 0.55, alpha −0.99% per trade (`loss_attribution`) | **INSUF** (the raw excess was beta; alpha unresolved) | Apparent gains are beta | A strong 2021–25 market; short sample | Every candidate reports exposure-matched excess (diagnostic) |
| G6 | **Weak pass that did not hold** | Low-vol: discovery alpha +0.43%/mo, p = 0.049 (weak; Bonferroni fails across 2). Held-out year alpha **−0.30%/mo**, p = 0.70; the source: 12 months "cannot rule out a small positive alpha", standing "unsupported: inconclusive" | **INSUF** (unsupported) | — | Weak discovery, low held-out power | B3 keeps tracking it prospectively at no cost |
| G7 | **Event families underpowered** | H-EAR-01: +0.014 pp/mo, lower bound −0.27; costs 0.40 pp/mo wipe it out; top-reaction minus all events +0.58 gross. H-INS-01: information +0.25 (LB −0.16), economics vs MidSmallcap +0.48 (LB +0.15). H-INS-02: A +0.41 (97.5% bound −0.05), B +0.56 (−0.18); the executable ₹1L book returns 1.0%/yr at 61% cash | **INSUF** | Unknown: plausibly +0.3–0.5 pp/mo gross | 57–61 months is too few; one look each; heavy 2020 dependence (H-INS-01: 2020 +3.53) | Prospective accumulation on permitted sources: PIT-gg insider log, as-observed results clock. Register the designs now and power them by time, not by re-looking |
| G8 | **Earnings-surprise information missing** | H-SUE-01 is BLOCKED_DATA: there is no affordable first-release fundamentals source (F1 routes) | — (data) | Unknown; the best-replicated anomaly family (PEAD/SUE) is unavailable | Indian first-release data is licensed | As-observed quarterly snapshots (F-A) make a prospective "results seen" clock; TrueData quote (D5) |
| G9 | **Learning changed nothing** | 188 of 1,002 settled counterfactuals ever reached learning; **0 decisions changed** (cycle 2 learning report). Adaptive replay: market effectiveness **UNMEASURED** (one settled trade per branch) (`adaptive_policy_replay_2026-11-28.md`) | Mechanism: as built it changed nothing. Effectiveness: unmeasured | — | Learning on a zero-information family cannot add information; the feedback is thin | Learn on new information families, against frozen baselines, in the shadow ledger only |
| G10 | **Inference overstated promising results** | A naive IC t-stat gives 40–65% false positives for persistent scores (takeover cycle 4). Filled-only trades show +1.79% excess, which is look-ahead (buy-stop fills on stocks that rose; unfilled ones −3.2%) | Method | Inflated past optimism | Overlapping windows, persistence, conditioning on fills | Already fixed: overlap-robust and block-bootstrap inference, full-denominator evaluation |
| G11 | **Data limits** | Corporate-action coverage only from 2021-08 (about 1,288 trustworthy sessions); D2 unresolved; Upstox lacks delisted names and has only ~12 months of corporate actions | — (data) | Caps statistical power | Licensing and permission | D2 letter (drafted); prospective collection; JKP/IIMA benchmarks (licence check) |
| G12 | **No genuine forward evidence** | One paper trade (RPEL); the NSE collector paused before its first freeze; the Upstox collector starts 1 Dec | INSUF | — | Permission pause; late start | The Upstox collector and shadow ledger, with research candidates registered before their data exist |

## Where the economic value is lost: rough magnitudes, per year, on the ₹1L book

These sizes are illustrative orders of magnitude from the cited studies. They
are not additive, and they are not a forecast.

| Rank | Mechanism | Size |
| --- | --- | --- |
| 1 | **G1 structure (cash drag)** | 4–9 pp/yr in the primary no-skill case (3.7–11.0 across every reported row), independent of skill (re-run, 1 Dec) |
| 2 | **G4 + G3 costs and construction** at the product's 10-session turnover | ~5–8 pp/yr at account level |
| 3 | **G2 information** | No evidence of alpha (a CI that excludes large effects only); the upside of a new family is unproven |

**Implication:** even a genuinely skilled stock picker inside the current
structure and turnover would struggle to beat a passive index. **Fixing
structure and turnover is a precondition for any alpha to matter.**

## Strategy by strategy: negative or insufficient?

| Strategy | Verdict | Why |
| --- | --- | --- |
| Scanner setups (16 signals) | **Negative** | Large n, tight CI, no selection alpha, negative after costs |
| Momentum 12-1 (long-only, liquid, monthly) | **Insufficient** ("inconclusive, not proven null", 37 months) | The raw excess was beta; underpowered for 0.5%/mo; IIMA WML +10.65%/yr is long-short over 32 years; the NSE Momentum-30 index was also negative in 2021–25 |
| Low volatility | **Insufficient (unsupported)** | Weak discovery; the held-out year "cannot rule out a small positive alpha" |
| Earnings reaction (H-EAR-01) | **Insufficient** | Mean ≈ 0 base; top-reaction subset +0.58 gross is untested as a primary |
| Insider purchases (H-INS-01/02) | **Insufficient, most promising** | Positive information means; economics positive vs mid/small-caps; underpowered |
| Adaptive learning | **Changed nothing; effectiveness unmeasured** | No information in its inputs; one settled trade per branch |
| H-ML-01 (ML on price features) | **Rejected before running** (repeat) | Same information as the failed rules |
| Earnings surprise (H-SUE-01) | **Untested: data blocked** | — |
| Paper trading / forward | **Insufficient** | n ≈ 1 |

## What this changes in the plan

1. **Structure before alpha.** Owner decision package for core-plus-active
   (G1, G4), with no change made.
2. **New information only.** The roadmap (`alpha_roadmap_2026-12-01.md`)
   ranks fundamentals-as-observed, events, ownership and microstructure-cost
   families. Price-only families are closed except as frozen baselines.
3. **Every candidate is judged with the economic diagnostic** (`research/learning/economics.py`):
   - market opportunity, selection, timing, costs, allocation, exposure-matched
     excess;
   - against cash, a passive index, a random selection and frozen rules.
4. **Forward evidence by registration, not re-looking.** A fixed research
   candidate set is registered before its data exist (`shadow_research`).
