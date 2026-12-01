# Profitability postmortem and gap map (1 Dec 2026)

**Scope.** Every completed, permitted result already on record. No new look is
spent, no reserved outcome is read, and no held NSE file is opened (D2).

**Sources** are the result documents in `docs/research/` (named per row) and
the takeover record. Numbers are quoted as recorded, never re-estimated.

## The answer in one paragraph

**QuantTerm's sources of loss, in order:**
1. **The account structure,** first and by far the largest. Five ₹10k slots
   leave at least half the capital idle. That alone trails the market by
   **8–9 percentage points a year before any skill**, and no plausible
   selection alpha closes a gap of that size.
2. **The scanner's information,** second. Price-and-volume setups have **no
   selection alpha**, measured with adequate power: −0.17% per 10 sessions
   against the equal-weight market over 12,199 detections, CI −0.49% to
   +0.15%.
3. **Trade construction,** third. A tight 3% stop with a 10-session time exit
   turns that zero-alpha selection into about −0.03R gross. Costs of about
   0.11R a trade, large because the stop makes the risk unit small, then make
   it **−0.14R net**.
4. **The promising families: insufficient evidence, not negative evidence.**
   Earnings reaction and insider buying have positive point estimates of
   +0.25 to +0.56 pp a month, but lower bounds below zero. They are
   underpowered at a 4–6 year sample.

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
| G1 | **Idle capital / account structure** | Max deployment 50%, rounding residue 4.8% (`practical_executability_2026-11-29.md`). The approved S0 book trails the Nifty 500 proxy by **−8.3 pp/yr** [−12.5, −5.8] with no-skill selection (`core_active_assessment_2026-11-30.md`). A no-skill ₹1L book returns a median 8.7%/yr against the basket's 26.9% (56% cash, takeover cycle 4) | STRUCT | **~8–9 pp/yr**: the largest single loss | 5 × 10% caps on ₹1L, with no core; cash earns 0 | Owner decision: a core-plus-active structure. S2 (Nifty 500 core ₹50k + 5 active) is −0.5 pp vs the proxy. Package: `portfolio_structure_decision_2026-12-01.md` |
| G2 | **No information advantage in price/volume setups** | Selection excess −0.17% [−0.49, +0.15] per 10 sessions, 12,199 detections, 78 blocks (`loss_attribution_2026-11-21.md`). STRICT tier net −0.092R [−0.186, +0.001] (`edge_diagnosis_2026-11-20.md`). Every signal with ≥ 30 trades is negative at 1,288 sessions; the walk-forward has 0 evidenced positive signals (host record) | **NEG** | 0 alpha (±0.3% per trade) | Public, crowded price patterns; the 16 scanner signals share one information family | Stop searching that family (already rejected: H-ML-01 is a repeat). Move to new information: fundamentals as observed, events, ownership (roadmap) |
| G3 | **Trade construction converts zero into negative** | Exits: LOSS (stop) 31.2% at −0.80R; SCRATCH 33.6%; FLAT 27.5%; WIN 7.7% at +1.78R. Gross −0.025R, net −0.137R [−0.208, −0.066] (`loss_attribution`) | **NEG** | −0.11R/trade from costs; stops harvest noise | A 3% stop is inside normal daily noise; the R unit is small, so fixed costs are large in R | If an active sleeve stays: longer holds, no tight stops, volatility-scaled exits; measure with the economic diagnostic (below) |
| G4 | **Small-slot cost floor** | ₹10k slot round trip ≥ **37.6 bp** (DP ₹15.34 per scrip per sell day); 45.6 with 4 bp slippage. At a 10-session hold, **9.4–16.9 pp/yr** of drag (`practical_executability`) | STRUCT | 9–17 pp/yr at high turnover | Fixed DP charge on small tickets, plus short holds | Fewer, larger, longer positions; monthly or slower rebalance; the core leg carries market exposure at ETF cost |
| G5 | **Market exposure mistaken for skill** | 12-1 momentum: +0.31%/mo excess, but beta 1.18 and alpha **−0.04%/mo** (`momentum_12_1_discovery`). Trade beta 0.55, alpha −0.99% per trade (`loss_attribution`) | NEG for long-only liquid momentum over ~4 years; INSUF over the long run | Apparent gains are beta | A strong 2021–25 market | Every candidate reports exposure-matched excess (diagnostic) |
| G6 | **Weak pass that did not hold** | Low-vol: discovery alpha +0.43%/mo, p = 0.049 (weak; Bonferroni fails across 2). Held-out year alpha **−0.30%/mo**, p = 0.70 (`lowvol_heldout`) | NEG (held-out) / INSUF | — | Probable false discovery, or regime | Treat as not supported; B3 keeps tracking it prospectively at no cost |
| G7 | **Event families underpowered** | H-EAR-01: +0.014 pp/mo, lower bound −0.27; costs 0.40 pp/mo wipe it out; top-reaction minus all events +0.58 gross. H-INS-01: information +0.25 (LB −0.16), economics vs MidSmallcap +0.48 (LB +0.15). H-INS-02: A +0.41 (97.5% bound −0.05), B +0.56 (−0.18); the executable ₹1L book returns 1.0%/yr at 61% cash | **INSUF** | Unknown: plausibly +0.3–0.5 pp/mo gross | 57–61 months is too few; one look each; heavy 2020 dependence (H-INS-01: 2020 +3.53) | Prospective accumulation on permitted sources: PIT-gg insider log, as-observed results clock. Register the designs now and power them by time, not by re-looking |
| G8 | **Earnings-surprise information missing** | H-SUE-01 is BLOCKED_DATA: there is no affordable first-release fundamentals source (F1 routes) | — (data) | Unknown; the best-replicated anomaly family (PEAD/SUE) is unavailable | Indian first-release data is licensed | As-observed quarterly snapshots (F-A) make a prospective "results seen" clock; TrueData quote (D5) |
| G9 | **Learning changes nothing** | 188 of 1,002 settled counterfactuals ever reached learning; **0 decisions changed** (cycle 2 learning report). Adaptive replay: −0.050R net, no validated edge (`adaptive_policy_replay_2026-11-28.md`) | NEG (as built) | — | Learning on a zero-information family cannot add information; the feedback is thin | Learn on new information families, against frozen baselines, in the shadow ledger only |
| G10 | **Inference overstated promising results** | A naive IC t-stat gives 40–65% false positives for persistent scores (takeover cycle 4). Filled-only trades show +1.79% excess, which is look-ahead (buy-stop fills on stocks that rose; unfilled ones −3.2%) | Method | Inflated past optimism | Overlapping windows, persistence, conditioning on fills | Already fixed: overlap-robust and block-bootstrap inference, full-denominator evaluation |
| G11 | **Data limits** | Corporate-action coverage only from 2021-08 (about 1,288 trustworthy sessions); D2 unresolved; Upstox lacks delisted names and has only ~12 months of corporate actions | — (data) | Caps statistical power | Licensing and permission | D2 letter (drafted); prospective collection; JKP/IIMA benchmarks (licence check) |
| G12 | **No genuine forward evidence** | One paper trade (RPEL); the NSE collector paused before its first freeze; the Upstox collector starts 1 Dec | INSUF | — | Permission pause; late start | The Upstox collector and shadow ledger, with research candidates registered before their data exist |

## Where the economic value is lost: rough magnitudes, per year, on the ₹1L book

These sizes are illustrative orders of magnitude from the cited studies. They
are not additive, and they are not a forecast.

| Rank | Mechanism | Size |
| --- | --- | --- |
| 1 | **G1 structure (cash drag)** | 8–9 pp/yr, independent of skill |
| 2 | **G4 + G3 costs and construction** at the product's 10-session turnover | 9–17 pp/yr of cost drag, plus stop losses on noise |
| 3 | **G2 information** | 0 alpha; the plausible upside of a new family is +3–6 pp/yr gross (G7 point estimates), and it is unproven |

**Implication:** even a genuinely skilled stock picker inside the current
structure and turnover would struggle to beat a passive index. **Fixing
structure and turnover is a precondition for any alpha to matter.**

## Strategy by strategy: negative or insufficient?

| Strategy | Verdict | Why |
| --- | --- | --- |
| Scanner setups (16 signals) | **Negative** | Large n, tight CI, no selection alpha, negative after costs |
| Momentum 12-1 (long-only, liquid, monthly) | **Negative for alpha over ~4 years**; long-run INSUF | Beta explains the excess; underpowered for 0.5%/mo; IIMA WML +10.65%/yr is long-short over 32 years |
| Low volatility | **Negative held-out** | Weak discovery, failed held-out year |
| Earnings reaction (H-EAR-01) | **Insufficient** | Mean ≈ 0 base; top-reaction subset +0.58 gross is untested as a primary |
| Insider purchases (H-INS-01/02) | **Insufficient, most promising** | Positive information means; economics positive vs mid/small-caps; underpowered |
| Adaptive learning | **Negative as built** | No information in its inputs |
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
