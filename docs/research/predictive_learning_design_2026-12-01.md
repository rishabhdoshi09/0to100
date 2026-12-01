# Predictive targets, economically meaningful learning, and earlier evidence (1 Dec 2026)

## 5. What the system should predict, and where each prediction lives

| Target | Status | Where |
| --- | --- | --- |
| Expected net return | Built | `learning.models.Fitted.expected_excess` (training-only slope) minus slot-aware cost; shadow `expected_excess_map` (a-priori) |
| Benchmark-relative return | Built | Every outcome carries `excess` over the equal-weight eligible basket; `economics.exposure_matched_excess` |
| Probability of positive net payoff | Partial | Shadow `p_beat` (of the basket, gross). **Gap:** P(net > 0 after 45.6 bp) needs a calibrated map. Use reliability bins from the shadow ledger, fitted on matured formations only |
| Downside risk | Built | Shadow D1 (`vol_60`), downside AUC and Brier; conformal half-widths |
| Expected holding period | N/A by design | Holds are fixed by the registered horizon. With no stops, the holding period is not random |
| Probability of a stop-loss | Retired | The candidates use no stops. The postmortem (G3) shows costs turning zero gross into negative net with tight stops; the effect of stops on a positive selection is untested. If stops return, P(stop) = P(path minimum ≤ stop), estimable from volatility; not built |
| Expected transaction cost | Next (Track 3) | Statutory + DP schedule (built: `practical_executability`) + spread/depth from F-C, `spread_bp` registered. Realised versus predicted cost per name |
| Forecast uncertainty | Built | Bootstrap ensembles (formations), split-conformal intervals, block-bootstrap CIs per series |

**Are three model types enough?** Yes. The binding constraint is
information, not model capacity (postmortem G2, G9).
- **Ridge on ranks** is the interpretable default. **Rank averages** are the
  frozen-rule references.
- **Small HGB** exists only to check whether non-linearity adds anything after
  costs; under PBO it has to beat ridge.
- **No new engine:** every candidate goes through `research.learning` and the
  shadow ledgers.

## 9. Making learning economically meaningful

**The current loop changed 0 decisions** (G9). The design rule now: **learn
only where a decision can change, and only against a frozen baseline.**

| Learning signal | How it is captured | What it can change | Safeguard |
| --- | --- | --- | --- |
| Incorrect predictions / ranking errors | Per-formation rank IC and quintile spread per model (shadow ledgers) | The ridge refit (L1) after its gate | L1 must beat frozen B1 and B2 on PAIRED names with bootstrap lower bounds > 0 |
| Missed profitable opportunities | Full denominator: every eligible name's outcome is kept, not only the book's | Candidate scores' coverage and feature registry decisions | No counterfactual is treated as a fill |
| Avoided losses | Bottom-quintile and downside-event outcomes (D1 AUC) | Exclusion rules (e.g. D1 as a veto) | A veto is a registered candidate; it never edits the frozen spec |
| Unprofitable recommendations | `economics.diagnose`: timing, cost and allocation components | Execution rules (Track 3), structure (D9) | Changes become NEW registered candidates; old ones keep running |
| Overconfidence | Reliability bins, conformal coverage | The calibration map (p → realised frequency) | Fitted only on matured formations, before the prediction date |
| Regime changes | Formation dates + the market basket return per window | Descriptive split of every metric by basket up/down | No regime-switching model until two regimes each have the minimum formations |
| Execution discrepancies | Realised versus predicted cost (F-C), quote versus candle (U3) | The cost model | — |

**Counterfactual rewards are never mixed with fills.**
- Shadow outcomes are counterfactual by construction: `label PROSPECTIVE`, no
  orders.
- Actual paper fills stay in the paper books.
- No learning step promotes a strategy. Advancement only recommends an
  owner-approved paper trial.

## 10. Evidence before October 2027, without weakening any gate

The L1 learning-claim gate (36 non-overlapping h=5 formations) is unchanged.
Shorter questions can be answered sooner:

| Question | Data | Earliest answer | What it can and cannot say |
| --- | --- | --- | --- |
| Is collection correct (completeness, quote versus candle, official close, CA coverage)? | Collector receipts | First 5 sessions (Dec 2026) | Data quality only |
| Do costs match the model (realised versus predicted)? | F-C depth + fills/quotes | ~2 weeks after F-C | Execution only |
| Is any candidate clearly failing? | Shadow research rejection rules | R1/R2/R3 (h = 60, rejection after 6 formations): about 1.5 years. R4/R5 (h = 20, about 2 per season, rejection after 6): about 3 seasons | A REJECTION can come earlier than an advancement; neither is quick |
| Implementation shortfall of documented premia (factor ETF tracking, spread) | Upstox ETF prices + depth | 1–3 months | Implementation quality, not premia |
| Calibration of p_beat | Reliability bins | ~3 months of h=1/h=5 formations | Calibration, not profitability |
| Does a candidate's RANKING carry information? | Shadow research spec v3: cross-sectional rank IC over every predicted name, per formation, with a block-bootstrap CI | At `advance.min` formations, but far better powered than a 5-name book. Measured 1 Dec: a top-5 book's 60-session excess has about 6–7% idiosyncratic noise per formation; the IC uses the whole cross-section | `information_evidence` (SUPPORTED / CONTRADICTED / INCONCLUSIVE) is intermediate evidence about the ranking, never about tradable profit. Advancement needs it AND the economic rule |
| Information in a new family, tradably | Shadow research | Years (power) | Only the pre-registered rule decides |

**What stays fixed:**
- no historical look is spent;
- no reserved outcome is read;
- intermediate results are labelled DESCRIPTIVE and never raise a
  profitability score (`profitability_scorecard.md`).
