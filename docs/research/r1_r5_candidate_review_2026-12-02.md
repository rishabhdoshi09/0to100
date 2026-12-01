# Research candidates R1–R5: critical review (2 Dec 2026)

**Scope.** The five candidates registered in `research.prospective.shadow-research/3`
(spec `440ae98d…`, ledger registered 1 Dec 22:52 from `code-research-67413c82`).
The registered spec and every prediction stay exactly as they are: nothing here
edits a candidate. Where a defect is material, a **successor** is proposed for
separate registration (spec v4, new ledger root), before any of its outcomes
exist. No outcome of any candidate had matured when this was written: the
first, R2's 1 Dec formation, matures at the earliest in late February.

**Inputs used:** the registered spec and code, the 1 Dec freeze's *features*
(past returns, volatilities, betas; no forward return was read), and the
fundamentals source's measured shape (`research/sources/upstox_fundamentals.py`).

## Findings

| # | Candidate | Finding | Severity | Evidence |
| --- | --- | --- | --- | --- |
| F1 | R2 "residual momentum" | **R2 is numerically its own baseline.** Score = `mom_12_1 − beta_60 × median(mom_12_1)`. On 1 Dec the median 12-1 momentum was −0.5%, so the adjustment moved scores by about 0.005·β against a cross-sectional spread of 0.50: Spearman(R2, mom_12_1) = **1.0000**, top-5 overlap with B1 (plain momentum) **5 of 5**. Even in a year when the median stock rises 30%, the shift (sd ≈ 0.14) leaves the correlation near 0.96. The registered advancement rule needs a paired lower bound > 0 *against B1*, which R2 can therefore almost never meet | **Material** (construct) | Measured on the 1 Dec freeze (features only) |
| F2 | R2 | **It is not residual momentum.** Residual momentum (Blitz, Huij & Martens 2011; the OSAP signal the prior cites, t 8.2) sums *time-series* factor-model residuals over months t−12…t−2 and **divides by their volatility**. R2 subtracts a constant times beta (beta from the last 60 sessions, mostly inside the skipped month, i.e. a different window) and does not scale. The cited prior therefore does not apply; R2 should carry the plain-momentum prior | **Material** (prior) | Definition vs spec text |
| F3 | R2 | **Unscaled momentum buys volatility.** R2's 1 Dec top 5 have median daily volatility 3.7% against 2.4% for the eligible universe: the lottery-like names whose crashes residual momentum's scaling is designed to avoid | Material (risk) | Measured |
| F4 | R3 promoter increase | **Promoter % change is not an insider purchase.** Quarterly promoter % rises mechanically with buybacks (the public tenders, the promoter's share rises without a purchase), preferential allotments and warrant conversions (a capital raise, priced, often dilutive), mergers and reclassifications, as well as with open-market buying. Ranking by the *size* of the increase puts those mechanical events at the top. The data arrive about three weeks after quarter-end, against two trading days for SEBI-PIT trade disclosures. This repository's own evidence (H-INS-01: promoter/group information +0.22 pp/mo against +1.24 for director/KMP trades) already says promoters are the weakest insider class | Material (construct), prior already set to 0 | Mechanism; H-INS-01 |
| F5 | R4 revenue acceleration | **Quarter-on-quarter revenue is dominated by seasonality.** Indian fiscal Q4 (Jan–Mar) is seasonally strong in many sectors and Q1 weak; the festival quarter lifts consumer names. In each results season q/q growth therefore ranks *sectors by their season*, not firms by their surprise. The literature measure is the seasonal difference (Q_t vs Q_{t−4}), standardized (SUE / revenue surprise, Jegadeesh & Livnat 2006) | **Material** (construct) | Mechanism |
| F6 | R4, R5 vs the 50% coverage gate | **No behavioural conflict, but the registered text misstates the rule.** The code applies the 50% gate only to R1 and R2; R3–R5 need just `top_k` = 5 names (correct for event-driven candidates). The module docstring says every candidate is gated at 50%. The hashed spec does not mention the exemption; the code identity does cover it. Two real consequences: an R4/R5 formation can be 5 names long, so its rank IC (which needs ≥ 10 names) is usually undefined; and its random-selection benchmark draws from the whole universe, so it rewards the *event* effect (announcers vs everyone) as if it were *selection* | Moderate (inference) | Code lines in `candidate_scores` and `evaluate` |
| F7 | R5 results reaction | **The reaction window is misaligned.** R5 scores the freeze-day return (`gap_ret_0 + intraday_0`) of names whose new quarter was first observed within 5 days. Quarterly statements are snapshotted weekly and carry no publication date, so the freeze day can be up to about 12 sessions after the announcement: the score measures a later day's noise, not the announcement reaction (CAR[−1,+1] in the literature) | **Material** (construct) | Source cadence (7 days) and spec |
| F8 | All | **Book-level power is negligible at the registered counts.** See below: at the registered central payoffs, the advancement rule's book-level criterion has about 9–20% power at 12 formations. 80% power needs on the order of 10²–10³ non-overlapping formations, i.e. decades | Material (design) | Calculation below |
| F9 | R1, R2, R4, R5 | **Costs fail a speed limit.** At 45.6 bp per round trip (₹10k slots, the DP charge being fixed), the cost per formation is 51% of R1/R2's central expected gross (0.9%) and 76% of R4/R5's (0.6%). pysystemtrade's speed limit caps annual costs at 0.13 Sharpe units, about a third of a realistic pre-cost Sharpe (`forecast_post_ceiling_cost_SR`, `methodology_transfer_2026-12-02.md` M8); in return terms costs should stay below about a third of the expected gross edge, and none of these does. Longer holds (R1/R2 at 120 sessions) or larger slots (the D9 rebase lever) are the only cost remedies | Material (economics) | Registered numbers |
| F10 | R1 value + profitability | **Sound construct (a Greenblatt-type quality-value rank), two caveats.** ROCE is not meaningful for banks and NBFCs, which then rank on E/P alone, half-scored; and E/P and ROCE are strongly sector-dependent, so a cross-sectional rank is partly a sector bet. Not a material defect: kept as registered | Minor | Construct |

### Priors, grounded (F8 and the payoff assumptions)

Grinold's fundamental law ties a ranking signal's information coefficient to the
payoff of a top-k book: `E[excess per formation] ≈ IC × σ_cs × E[z of the top k]`.
On 1 Dec, the eligible universe's 60-session return dispersion was σ_cs ≈ 18.2%
(past `ret_60`, a stand-in for the forward dispersion), and the expected
standard-normal score of the top 5 of 739 is 2.75. So **1 pp per 60-session
formation needs an IC of about 0.02**:

| Candidate | Registered central / range per formation | Implied IC |
| --- | --- | --- |
| R1, R2 (60 sessions) | 0.9% [−1.0%, 2.5%] | 0.018 [−0.02, 0.05] |
| R4, R5 (20 sessions; σ_cs about 11%) | 0.6% [−0.5%, 1.5%] | 0.02 [−0.017, 0.05] |

These are plausible for documented anomalies, but they are guesses that were
never tied to an IC. The successors register their priors as ICs, shrunk for
publication bias (Chen & Zimmermann estimate about a quarter of in-sample
returns disappear) and for long-only, cost-paying implementation.

**Power.** A 5-name book's 60-session excess has a standard deviation of about
11% (median daily volatility of momentum selections 3.7%, about 80%
idiosyncratic, √60 sessions, √5 names). At 12 non-overlapping formations the
standard error of the mean is 3.2%, so the one-sided 95% lower bound clears zero
with probability **≈ 9% at the central 0.9%** and **≈ 19% at the optimistic
2.5%**. 80% power at 0.9% needs about 900 formations. The *rank IC* over the
whole cross-section is the more informative measurement (it uses every name, not
five): with a per-formation IC standard deviation of about 0.10, a true IC of 0.02
still needs about 150 independent formations for 80% power.

**What this means:** with one candidate and 5-name books, no confirmation of
profitability is attainable within the next several years, *whatever the truth
is*. The registered advance/reject rules remain the confirmatory gates
(unchanged). Early evidence must come from the separately registered
diagnostics (`docs/research/intermediate_diagnostics_protocol.md`), which measure
the full cross-section on overlapping daily formations with dependence-aware
inference and claim nothing about profit.

## Disposition

| Candidate | Registered series | Successor (spec v4, separate ledger root) |
| --- | --- | --- |
| R1 | Continues unchanged | None |
| R2 | Continues unchanged; labelled "beta-adjusted momentum ≈ B1" in every report; its prior is read as plain momentum's | ~~R2b residual momentum~~ **failed its distinctness check, not registered** (below). **R2c information-diffusion momentum** instead |
| R3 | Continues unchanged (prior 0) | None until a share-count source is validated. The fundamentals validation at the intel gate (7 Dec at the earliest) checks whether share-holding responses carry share counts. If they do, **R3b** = promoter shares (not %) up with total shares unchanged, which removes buybacks and allotments. Real insider purchases need SEBI-PIT trade data (D2) |
| R4 | Continues unchanged | **R4b year-on-year revenue growth**, below |
| R5 | Continues unchanged | **R5b observation-window reaction**, below, lower priority |

### R2b — residual momentum: measured, NOT registered

The proposal was BHM-style volatility-scaled residual momentum: Σe / (sd(e)·√n)
over sessions t−251…t−21, with e = r − β·m, β through the origin on the
equal-weighted eligible market, and at least 200 sessions. Its pre-stated rule
was "not registered if its rank correlation with R2 on a freeze exceeds 0.9".

**Measured on the 1 Dec freeze's history** (past returns only, the collector's
own corporate-action-aware returns, 700 names): Spearman(R2b, R2) = **0.981**;
top-5 overlap 3 of 5; top-quintile overlap 90%. The scaling does change the
5-name book's risk (median daily volatility 2.4% against R2's 3.7%), but as a
*ranking* R2b carries the same information as R2 and as plain momentum. **Not
registered.**

**Lesson for the programme:** in this universe, price-momentum variants are one
bet (R2 ≈ B1 ≈ R2b). Distinct information has to come from a different
mechanism.

### R2c — information-diffusion momentum, "frog in the pan" (price-only; can predict from registration)

- **Mechanism:** investors under-react more to information that arrives
  continuously in small amounts than to salient jumps (Da, Gurun & Warachka
  2014, RFS). Past winners whose gains came gradually keep drifting; jump-driven
  winners do not.
- **Score:** over sessions t−251…t−21, PRET = the compounded return and
  ID = sign(PRET) × (share of negative days − share of positive days); a low ID
  means continuous information. **Score = pct-rank(mom_12_1) + pct-rank(−ID)**,
  ranked among eligible names with at least 200 returns in the window; 50%
  coverage gate.
- **Distinctness, measured on 1 Dec (past returns only):** Spearman(R2c, R2) =
  **0.40**; top-5 overlap 2 of 5; top-quintile overlap 61%; median daily
  volatility of its top 5 is 2.4% (the universe's). Registered only if the
  correlation on the registration freeze stays at or below 0.9.
- **Horizon** 60 sessions; **rule** top 5, ₹10k slots, next open, no stops,
  45.6 bp; **paired baselines** B1 (plain momentum) and R2.
- **Prior** IC 0.012 [−0.01, 0.03]: DGW's continuous-minus-discrete winner
  spread, shrunk about 25% for publication bias and halved for long-only top-5
  implementation; India not tested here.

### R4b — year-on-year revenue growth (needs fundamentals; predicts from about Jan 2027)

- **Score:** (Rev_q / Rev_{q−4}) − 1 for names whose new quarter q was first
  observed within 5 days, where Rev_{q−4} comes from **any earlier snapshot** of
  the same series (the union of observed periods; Upstox returns only the
  latest four quarters, so the first usable season is the one after activation).
  Ranked within the set of new-quarter names; `top_k` gate (event-driven).
- **Horizon** 60 sessions (drift concentrates over about a quarter; 20 sessions
  fails the cost speed limit). **Baseline:** a random 5 from the same set of
  announcers (separates selection from the event effect, F6).
- **Prior** IC 0.02 [−0.01, 0.05]; India untested.

### R5b — observation-window reaction (needs fundamentals; lower priority)

- **Score:** the market-adjusted return over the sessions between the last
  snapshot of the series that lacked quarter q and the first that showed it
  (the only window that certainly contains the announcement), divided by the
  stock's 60-session volatility × √(window length). It replaces the
  misaligned freeze-day return.
- Same set, horizon, baseline and prior style as R4b. It is weakly identified
  (windows up to about 12 sessions), so it is registered as exploratory.

**Family.** The programme family grows from 5 to 8 candidates (R1–R5, R2c, R4b,
R5b); the Holm adjustment over the family (already in the evaluation design)
uses 8. R2b is recorded as measured and rejected before registration, so it does
not enter the family.

**Registration, sequenced.**
- **Spec v4 = R2c only** (`research/prospective/shadow_research_v4.py`, built
  2 Dec): own module, closure identity (`research/prospective/code_identity.py`),
  ledger root `/Users/apple/QuantTermResearch/shadow-research-v4`, run by the
  supervisor beside v3 from its own frozen checkout. **Registration enforces
  distinctness in code:** on the first freeze it predicts, Spearman(R2c, R2
  formula) must be ≤ 0.9, or nothing is written. A live in-process check on the
  1 Dec freeze and store gave 0.399, 700 names predicted, 26 s, no writes.
- **R4b and R5b later (spec v5):** they depend on fundamentals whose real field
  shapes are validated only at the fundamentals gate (7 Dec at the earliest),
  and on F8/F2 (`fundamental_feature_definitions_2026-12-02.md`). Their outcomes
  cannot exist before about March 2027, so registering after the gate is still
  before any relevant outcome.
- Activation of v4 needs the owner's approval together with the supervisor.
