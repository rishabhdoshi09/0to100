# Independent information families: fundamental candidates, measured redundancy and economics (2 Dec 2026)

**What this is:** the research candidates for spec v5 (fundamentals and the
low-risk price family). It gives their evidence, their measured redundancy,
and their economics *before* any data or outcome is spent on them. Nothing
here is registered yet. Fundamental collection starts only after the
five-session gate (7 Dec at the earliest) and its capability checks.

**Code:** `research/learning/fundamental_quality.py` (point-in-time features
and theme composites), `research/prospective/candidate_screen.py` (economics),
`research/prospective/redundancy.py` (redundancy across formations).
Tests: `tests/test_fundamental_quality.py`,
`tests/test_candidate_screen_and_redundancy.py`.

## 1. The candidates (one per economic theme; JKP-style signed rank averages within the theme, never across)

| ID | Theme | Members (sign) | Mechanism | Strongest published evidence (OSAP `9f053398`, US, original papers) | Data | Usable from |
| --- | --- | --- | --- | --- | --- | --- |
| QF1 | Earnings quality | accruals (−), cash conversion CFO/PAT (+) | Investors fixate on earnings and miss their accrual part (Sloan 1996) | Accruals 0.87%/mo t 4.71; AbnormalAccruals t 8.43; TotalAccruals t 6.38; PctAcc t 3.29 | annual statements, cash flow | the first snapshot (4 fiscal years per response) |
| QF2 | Investment | asset growth (−), investing outflow / revenue (−) | Over-investment; q-theory: low-investment firms earn more | AssetGrowth 1.73%/mo t 8.45; Investment t 2.86 | annual | first snapshot |
| QF3 | Issuance | implied-share issuance YoY (−), equity-capital growth (−), net external financing / assets (−) | Firms issue when overvalued | ShareIss1Y t 7.08; XFIN 1.29%/mo t 5.70; NetEquityFinance t 3.82 | quarterly EPS/PAT (implied shares), annual | annual parts: first snapshot; YoY: one season later |
| QF4 | Profitability | quarterly ROA (+), ROE (+), ROIC = operating profit after tax / (assets − current liabilities) (+), operating profit / book equity (+) | Profitable firms are under-priced for their risk | roaq 0.84%/mo t 6.45; RoE t 4.50; OperProf t 2.55. *Gross profitability (GP, t 2.49) needs cost of goods sold, which is not served* | quarterly, annual, ratios | first snapshot |
| QF5 | Financial strength | Piotroski F-score from the served fields (ROA > 0, ΔROA > 0, CFO > 0, CFO > PAT, Δleverage < 0, Δcurrent ratio > 0, no equity issuance, Δoperating margin > 0, Δasset turnover > 0; scaled to 9 over ≥ 7 available tests) | Slow reaction to improving fundamentals | PS 1.96%/mo t 5.59. **Altman Z is an OSAP placebo (t 1.59) and is not used** | annual (3 years) | first snapshot |
| QF6 | Value (sector-relative) | sector P/E ÷ P/E, sector P/B ÷ P/B, sector EV/EBITDA ÷ EV/EBITDA (+; only when both positive) | Extrapolation, measured *within* the sector so it is not a sector bet (review F10) | India HML 6.61%/yr (IIMA 2025-12); cfp t 2.77 | key ratios with sector values | first snapshot |
| QF7 | Fundamental momentum | change in quarterly tax expense / assets (+), YoY revenue growth (+) | Tax expense reveals true earnings; news drifts | ChTax 1.30%/mo t 11.26; R4b YoY (review F5) | quarterly, year-ago quarter from the union of snapshots | first results season after activation |
| LR1 | Low risk (price) | trailing volatility (−), 20-session max return (−) | Lottery demand and leverage constraints over-price risky stocks | RealizedVol 0.97%/mo t 2.86; MaxRet t 2.83; IdioVol3F t 3.10. **DownsideBeta is a placebo** | prices (freeze) | now |

**Owner's list → candidates:** earnings quality and OCF vs earnings → QF1;
accruals → QF1; gross and operating profitability → QF4 (operating only;
gross not served); ROIC → QF4; financial strength and debt sustainability →
QF5 (leverage, current ratio and cash-flow tests; Altman Z rejected as a
placebo); asset growth and capital investment efficiency → QF2 (plus asset
turnover in QF5); share dilution → QF3; sector-relative valuation → QF6;
fundamental acceleration → QF7.

**Financial firms** (no current/non-current split) are excluded from QF1,
QF2, QF3's cash-flow member and QF5; their cash flows mean something else.

## 2. Redundancy, measured across 182 feature formations (features only, 6 Mar → 1 Dec 2026)

`redundancy.py` rebuilds every score as of every session the collector's
stored history supports. It uses the collector's own returns pipeline and the
freeze's exact universe rule; on 1 Dec it reproduces the freeze's 739
eligible names and every feature to within 5×10⁻⁹. The 12-month family
(B1, R2, R2c, B2) has 11 dates, because its window needs 252 sessions; the
rest have 182.

| Pair | ρ mean [min, max] | Top-quintile overlap | Top-5 overlap | Reading |
| --- | --- | --- | --- | --- |
| R2 vs momentum (B1) | **1.00** [1.00, 1.00] | 99% | 98% | One bet (review F1, now on 11 dates) |
| R2c vs R2 | **0.39** [0.35, 0.42] | 58% | 31% | Distinct, stable across dates |
| Low volatility vs low max return | 0.65 [0.54, 0.77] | 53% | 20% | One low-risk family (combined in LR1) |
| Low volatility vs low beta | 0.59 [0.42, 0.73] | 51% | 0% | Same family; low-beta books differ |
| Low volatility vs momentum | **−0.35** [−0.41, −0.31] | 3% | 0% | A different bet |
| Near 52-week high (B2) vs momentum | 0.49 | 29% | 0% | Related, not the same book |
| Reversal (20) vs near 52-week high | −0.60 | 0% | 0% | Opposites |

**Persistence (the cost driver):** low volatility keeps rank autocorrelation
0.90 after 20 sessions (58% of its top 5 replaced); 20-session reversal
−0.02 (99% replaced); lottery 0.33 (95%); momentum and R2 0.98 after 5
sessions; R2c 0.81 after 5 sessions.

**Ex-ante downside of each top-5 book** (median over dates; universe median
daily volatility 2.35%):

| Book | Daily volatility | Beta | 20-session max return |
| --- | --- | --- | --- |
| R2 / momentum | 3.68% | 1.41 | 6.8% |
| R2c | 2.35% | 0.71 | 4.9% |
| Low volatility | 1.05% | 0.31 | 2.1% |
| Low lottery | 1.47% | 0.45 | 1.1% |
| Reversal | 3.77% | 1.19 | 5.0% |

**Complementarity, stated carefully:** R2c and low risk carry information
nearly orthogonal to R2 and hold books with a fraction of R2's ex-ante risk.
That is a fact about *risk exposure*. Whether either earns anything is
unknown until outcomes exist, and no combination is proposed: combining
unvalidated signals and calling it diversification is exactly what the owner
ruled out.

## 3. Economics before evaluation (`candidate_screen.py`)

Assumptions: the anchor spread × long-only share × (1 − 0.5 haircut) ×
holding months × top-5 concentration (E[z | top 5 of 739] 2.75 / E[z | the
anchor's long leg]: 1.755 for a decile, 1.400 for a quintile, 1.159 for a 30%
sort); costs from the
repository's statutory model plus 4 bp slippage per side; tracking volatility
20% a year; speed limit 0.13 Sharpe units a year (pysystemtrade).

**Erratum 1 (2 Dec 2026, independent review L6).** The first version divided by the quintile value
1.40 for every anchor. Per OSAP `SignalDoc.csv` at `9f053398` ("LS Quantile"), the STR, QF1, QF2, QF3,
QF4, QF5 and QF7 anchors are decile sorts (their gross edges fall about 20%), LR1 and R4 are quintile
sorts (unchanged), and the IIMA anchors of R2, R2c and QF6 are 30% sorts (their gross edges rise about
21%). Costs, speed-limit units and every verdict are unchanged. The table below is restated.

| Candidate | Hold | Turnover / rebalance | Gross / formation | Cost / formation (₹10k / ₹50k) | Net / yr (₹10k) | Cost, SR units | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| R2 momentum (registered) | 60 | 0.9 | 1.51% | 0.41% / 0.30% | 4.6% | 0.086 | PASS |
| R2c (v4) | 60 | 0.9 | 1.51% | 0.41% / 0.30% | 4.6% | 0.086 | PASS |
| R4 q/q revenue (registered) | 20 | 1.0 | 0.47% | 0.46% / 0.33% | 0.1% | **0.287** | **REJECT (speed limit)** |
| STR reversal | 20 | 0.99 | 0.74% | 0.45% / 0.33% | 3.7% | **0.284** | **REJECT (speed limit)** |
| LR1 low risk | 60 | 0.8 | 0.82% | 0.36% / 0.27% | 1.9% | 0.077 | PASS, thin |
| QF1 earnings quality | 120 | 0.5 | 1.36% | 0.23% / 0.17% | 2.4% | 0.024 | PASS |
| QF2 conservative investment | 120 | 0.5 | 2.71% | 0.23% / 0.17% | 5.2% | 0.024 | PASS |
| QF3 issuance avoidance | 120 | 0.5 | 1.73% | 0.23% / 0.17% | 3.2% | 0.024 | PASS |
| QF4 profitability | 120 | 0.4 | 1.88% | 0.18% / 0.13% | 3.6% | 0.019 | PASS |
| QF5 F-score | 120 | 0.6 | 3.51% | 0.27% / 0.20% | 6.8% | 0.029 | PASS (optimistic anchor: PS is strongest among value stocks) |
| QF6 sector-relative value | 120 | 0.4 | 1.86% | 0.18% / 0.13% | 3.5% | 0.019 | PASS |
| QF7 fundamental acceleration | 60 | 0.8 | 1.46% | 0.36% / 0.27% | 4.6% | 0.077 | PASS |

**Read these as prior economics, not forecasts.** The anchors are US
in-sample long-short spreads; the haircut and long-only shares are
judgements (low for issuance, accruals and low risk, whose spreads sit mostly
on the short side). What the screen does establish:

1. **Fundamental families are economically viable at ₹10k slots *because*
   they trade slowly.** 120-session holds of slow-moving signals cost 0.02–0.03
   Sharpe units a year, against 0.08–0.29 for price signals.
2. **Fast price signals are rejected before any evaluation slot is spent:**
   20-session reversal and the registered R4 fail the speed limit at every
   slot size.
3. **Larger slots matter at the margin:** ₹50k slots cut the round trip from
   0.46% to 0.33% (the fixed DP charge). That is a structure lever (D9), not a
   change to any approved limit.

## 4. Registration plan (spec v5), before any relevant outcome

1. **After the 7 Dec gate**, fundamentals collection starts. On the first
   freeze with fundamentals observed for at least 50% of eligible names:
   compute QF1–QF6 (QF7 waits for its first results season) and LR1; run the
   M1 redundancy check (rank correlation ≤ 0.9) against every registered
   candidate *and each other*; check that the economics still pass with the
   real coverage.
2. Register the survivors in one spec v5 (new module, frozen checkout, ledger
   root), with **120-session** horizons for QF1–QF6, 60 for QF7 and LR1, and
   priors stated as the screen's gross per formation. The supervisor runs it
   beside v3 and v4.
3. **Family control** (corrected 2 Dec, protocol amendment 3): confirmatory claims come only from the fixed
   confirmatory family of 4 (R2c, QF4, QF6, SW1), each with one group-sequential
   AJ test at a 20-session information horizon, Bonferroni over the 4
   (`intermediate_diagnostics_protocol.md`, amendment 3). Every other candidate
   of v3, v4 and v5 is reported, and is exploratory. (The first version said Holm
   over the whole family.)
4. Evidence: the cross-sectional diagnostics give early information; the
   registered 5-name rules remain the only route to an advancement
   recommendation.
