# Multi-horizon research programme (2 Dec 2026)

QuantTerm is a trading system, not only a long-term investor. Each horizon
below has its own economic reason to exist, its own information, its own cost
arithmetic and its own acceptance test. **The shorter the horizon, the larger
the information advantage it must have**: at ₹10k slots a round trip costs
0.46% (0.33% at ₹50k), so a 5-session idea needs roughly 1% of gross edge per
trade to be worth anything, against about 1.5% per 60 sessions for a swing
idea and about 2% per 120–250 sessions for a fundamental one.

Exhausted directions stay closed: technical-indicator setups (no selection
alpha, −0.17% vs equal-weight), momentum variants (R2 ≡ B1, BHM ≈ R2), and fast
price reversal (fails the cost speed limit at every slot size).

## A. Tactical, 1–10 sessions: information events and liquidity dislocations

| ID | Mechanism | Information (permitted source) | Evidence | Cost arithmetic | Status |
| --- | --- | --- | --- | --- | --- |
| TA1 | **Tender-offer buyback, small-shareholder quota**: Indian tender buybacks reserve 15% for small shareholders (holding value ≤ ₹2 lakh), whose acceptance ratio is often far above the general category. A ₹1 lakh account qualifies; large funds cannot. Return = buyback premium × acceptance − price risk on the unaccepted shares | Corporate-action announcements with record dates (Upstox corporate actions: announcement, ex and record dates); offer price and entitlement need the offer letter (an exchange filing, D2) | Structural (SEBI Buyback Regulations); no clean published premium estimate for India found yet | One round trip per event plus tendering; the per-event gross must clear 0.46% plus the risk on the unaccepted part | **Most promising small-account edge, but BLOCKED ON DATA.** Checked 2 Dec: the collector's Upstox corporate-action records (1,965 events over about 12 months) contain only Dividend, Rights Issue, Split and Bonus, with **no buybacks**. Offer terms and dates live in exchange filings: D2, or the NSE research basket if eligible (`historical_data_decision_package_2026-12-02.md`) |
| TA2 | **Earnings-announcement reaction continuation**: under-reaction to the announcement; the top reaction decile keeps drifting | Results news with `published_time` (Upstox news, after the news gate) as the event clock; reaction = return from the last close before to the first close after | OSAP AnnouncementReturn t 9.25 (US); H-EAR-01 top-reaction +0.58 pp/mo gross (secondary, INCONCLUSIVE) | 10-session hold: needs ≥ ~1% gross per trade | Register after the news gate passes, as a matched event study (below) |
| TA3 | **Liquidity-provision reversal**: large one-day drops in liquid names **with no news**, on abnormal turnover, partly reverse within days (forced selling, not information) | Freeze features (`ret_1`, `turnover_ratio_5_20`, `amihud_20`) + the absence of news (needs the news gate to separate information from liquidity) | Reversal is strong in general (OSAP STreversal t 12.4) but fails on cost; conditioning on no news and liquidity shocks concentrates it | Must earn ≥ 1% in ≤ 5 sessions | Hypothesis only; registered only if the no-news filter is available and the conditional effect clears the screen |
| TA4 | **Dividend surprise**: a dividend raised (or initiated, or a special dividend) against the same company's previous one signals management's view of earnings; the market under-reacts (Michaely, Thaler & Womack) | Upstox corporate actions: every record carries an **Announcement date**, ex and record dates, dividend type and amount (verified 2 Dec; 1,825 dividend events). Event clock = max(announcement date, first observation by the collector) | OSAP DivInit 0.63%/mo t 3.37; DivOmit t 6.33 (negative) | 20-session hold; must clear 0.46% | Candidate for a prospective matched event study; it must pass the screen first |
| — | **Rights-issue avoid filter**: a rights issue is equity issuance (OSAP issuance anomalies, negative) | Upstox corporate actions (47 rights issues in about 12 months, announcement-dated) | Issuance t 4–7 | No trade: names with a fresh rights announcement are excluded from long books | A risk filter for every horizon, not a candidate |
| — | Dividend seasonality (OSAP DivSeason t 16.2, but 0.36%/mo long-short) | Upstox corporate actions | Strong, tiny | Rejected: below one round trip | **Rejected on costs** |
| — | Upper-circuit continuation | Prices | India-specific; mixed | **Not executable** long-only: no sellers at the upper circuit | **Rejected on executability** |

**Acceptance (tactical):** a matched event study. Each event is matched to
non-event names on the same day in the same statistical sector (PCA, past
prices) and the same beta/volatility/liquidity bucket. Net CAR = event return
minus matched-control return minus the round trip on event days (with an extra
10 bp per side for event-day spreads). Inference is clustered by date (events on
the same day share shocks), judged once at the pre-registered event count; a betting e-process is reported as
exploratory only (valid for a stronger conditional null, and without power at realistic effect sizes) (corrected 2 Dec, protocol amendment 3). A
pre-registered minimum number of events comes from the event-study power
calculation (`research/prospective/event_study.py`).

## B. Swing and positional, 10–60 sessions: slow information diffusion

| ID | Mechanism | Information | Status |
| --- | --- | --- | --- |
| R2c | Continuous information diffuses slowly (frog in the pan) | Prices (12-1 window, daily path) | **Registered as v4** (registers on the 2 Dec freeze) |
| SW1 | Post-earnings drift on a **seasonal** surprise: YoY revenue and net-profit growth scaled by their own history, plus the announcement reaction | Upstox quarterly summary lines (revenue, operating profit, net profit: the only quarterly fields served) + news clock | Successor to R4/R5 (spec v5, after the fundamentals gate and the first results season) |
| SW2 | **Sector-relative information**: a stock's move relative to its statistical sector (PCA, past prices) carries firm-specific news; sector moves carry common news that diffuses into laggards (lead-lag) | Prices + statistical sectors | Hypothesis; must pass the redundancy check against R2/R2c first |
| LR1 | Low risk: lottery demand and leverage constraints over-price volatile stocks | Prices | Spec v5 candidate |

**Acceptance (swing):** the factor-neutral rank IC as the information test
(the group-sequential test of protocol amendment 3 at a 20-session information horizon; e-processes and e-BH
exploratory only (corrected 2 Dec, protocol amendment 3)), the registered 5-name rule
for executable profit, and the implementation shadow (buffering, TopkDropout,
tranches) net of the statutory costs.

## C. Fundamental, 60–250 sessions: mispriced quality, investment and value

QF candidates (`fundamental_candidates_2026-12-02.md`, revised by the
pre-registration review). Information: Upstox annual statements (4 years per
response), quarterly summary lines, key ratios with sector values. Holding
120–250 sessions; turnover 0.4–0.6 of the book per rebalance; costs 0.02–0.03
Sharpe units a year. **Acceptance:** registered 5-name rules with 120-session
horizons; the factor-neutral IC at 20 sessions as the confirmatory information test (amendment 3), 60/120
sessions exploratory (corrected 2 Dec, protocol amendment 3).

## What is shared across horizons

- **One cost model:** the statutory delivery model by slot size (`research.auto_research.costs`) plus slippage; the tactical horizon adds event-day spread.
- **One evidence standard** (corrected 2 Dec, protocol amendment 3): one confirmatory test per candidate in a fixed family of 4, the group-sequential AJ test calibrated over a pre-registered dependence/skew envelope (`intermediate_diagnostics_protocol.md`, amendment 3), factor-neutral outcomes; e-processes, e-BH and every other statistic are exploratory. The first version of this bullet named e-processes and e-BH as the standard; the e-process proved powerless at realistic IC sizes and tests a stronger null than a zero mean. The registered rules stay the only route to an advancement recommendation.
- **One redundancy gate:** rank correlation ≤ 0.9 with every registered candidate across many feature formations before registration.
- **No horizon creates a BUY.** Live trading stays hard-locked.
