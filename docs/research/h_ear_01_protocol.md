# H-EAR-01 · Earnings-announcement-return drift (pre-registered, NOT run)

**Status: frozen protocol awaiting owner authorization of one new predictive
look.** No outcome after day0+1 of any event has been computed. The runner
(`research/events/ear_study.py`) refuses to execute without
`authorization.json` bound to the protocol hash, refuses reserved-period
input, and claims the single look atomically before computing anything.

Protocol + runner source SHA-256: **`800cac257c5b6e1dcbadd08d780b37cd8c8e0d21031cad95335fb5360bc10dcf`**
(printed by `python -c "from research.events import ear_study as e; print(e.protocol_sha256())"`).
Any code change produces a new hash and voids an authorization for the old one.
A real-data `preflight()` (no EARs, no outcomes, no claim) passed on 29 Nov:
1,507 sessions, 3,173 symbols, 5 market gaps on the official grid, 43,863
events mapped, gap/intraday/dividend legs reconcile with every total return.

## Question

After a quarterly results release, do the stocks with the strongest positive
two-day abnormal reaction keep outperforming the eligible NSE market, after
realistic costs, by enough to matter?

## Economic mechanism

Limited investor attention and gradual information diffusion cause prices to
underreact to firm-specific results news (Bernard & Thomas 1989; Chan,
Jegadeesh & Lakonishok 1996). The market's own announcement-window reaction is
a model-free surprise measure that does not need analyst forecasts or
fundamental values (Brandt, Kishore, Santa-Clara & Venkatachalam 2008).
Published results are treated as a hypothesis for India, not as proof.

## Why this is not a renamed failure

Every earlier test ranked generic price paths on calendar windows: scanner
patterns, 8 execution geometries, 12-1 momentum, low volatility, relative
strength, reversal, risk-adjusted continuation, turnover, overnight gap,
delivery confirmation, downside resilience and the PIVOT-01 multifactor. None
conditioned on a dated information event. H-EAR-01 ranks **only issuers that
just disclosed results**, measures **only the response to that disclosure**,
and never ranks non-announcers. Its monthly correlation with a 12-1 momentum
portfolio is reported, not assumed away. PIVOT-02 is untouched.

## Data (all official NSE, point-in-time)

| Input | Source | Coverage |
| --- | --- | --- |
| Dissemination clock | `corporates-financial-results` (to Dec-2024 quarter), `integrated-filing-results` (SEBI Integrated Filing, from Mar-2025 quarter) | 69,356 + 9,211 filings, Sep 2019 – Oct 2025 |
| Returns | Full-universe content-dated panel `da58279f…` (`research/panel`) | 1,507 sessions, 3,173 symbols, total returns |
| Identity | 75 official month-end CM bhavcopies (Aug 2019 – Oct 2025) | dated ISIN per ticker |

The earliest broadcast stamp per (ISIN, quarter-end) is used. An XBRL filing
can lag the company's first PDF announcement but can never precede it, so the
clock is lookahead-safe; lag only blurs the reaction window (bias against
finding drift).

## Frozen rules (summary of `PROTOCOL`)

- **Universe** at the close of day −1: INE ISIN, EQ series, ≥60 valid sessions
  of the last 80, 20-session median turnover ≥ ₹10 crore; the bar's dated ISIN
  must match the event issuer.
- **Day 0**: pre-open release → that session; 09:15–15:30 → that session;
  ≥15:30 or non-session → next session.
- **EAR** = Π(1+rᵢ) − Π(1+b) over day 0 and day +1 (total returns, both OK);
  known at the close of day +1.
- **Selection**: EAR ≥ the 80th percentile of EARs measured strictly earlier
  within the last 250 sessions (≥500 reference events).
- **Entry** open of day +2 (bar-simulated; no trade = NO_ENTRY, counted).
  **Hold** 50 sessions; secondary 20 (reported only).
- **Portfolio** (value-based): holdings move by the price-only overnight gap;
  entrants are funded at the open from tradeable capital only (locked holdings
  keep their marks); intraday on stock value; cash dividends on prior-close
  value reinvested at the close (the basket's convention); exits sold at
  their mark on the official-session schedule; fees on executed notional,
  16 bp one-way base, 26 bp stress. Issuer continuity is required on day −1,
  day 0, day +1 and entry; a later break freezes the holding.
- **Benchmark**: equal-weight eligible basket (available case).
- **Sample**: entries after a 250-session burn-in; last exit ≤ 2025-10-31.
- **Statistic**: mean monthly net excess vs basket; one-sided 95% lower bound
  by stationary block bootstrap (5,000, seed 20261129); Newey–West t reported.

**ADVANCE (discovery only)** if all: lower bound > 0 (base cost); stress-cost
mean > 0; selected-minus-all-events gross > 0; ≥48 months with ≥20 mean
positions. **REJECTED** if base-cost mean ≤ 0. Otherwise **INCONCLUSIVE**.
An ADVANCE requires prospective confirmation on events after the freeze date
(the collector records the results log daily) before any paper use.

## Feasibility (counts only — no outcomes)

| Measure | Value |
| --- | --- |
| Issuer-quarter events in window | 44,641 |
| Measurable eligible events | **10,449** (1,293 issuers) |
| Ineligible (illiquid / short history) | 32,659 |
| Release timing (measurable) | 63% after close, 24% market hours, 12% non-session day, 1% pre-open |
| Expected mean open positions | 75 (1.4% of days below 10) |
| Evaluated entry months | 55 |

## Power — stated before the look

Random-portfolio noise on the same universe (hypothesis-free): tracking error
1.16 pp/month at 75 names → minimum detectable effect **≈0.39 pp/month** over
55 months (80% power, one-sided 5%), and a real tilt adds systematic noise, so
the true MDE is higher. Plausible long-only net effects are ~0.2–0.5 pp/month
after ~0.13 pp/month of turnover cost. **Power is moderate: INCONCLUSIVE is a
realistic outcome even if the effect is real.** This is still the best-powered
genuinely new question available, because event conditioning removes most
non-information noise.

## Runner validation (synthetic only)

`tests/test_ear_study.py`: a planted drift advances; a null world reaches the
48-month gate and is not advanced; pre-event drift cannot leak; references are
strictly earlier; opening buys cannot dilute an overnight loss; exits are
charged at their close; market-wide missing sessions do not freeze positions;
reserved input and second or concurrent looks are refused; dividend days
match an identical basket; untradeable holdings are never sold; fees and
equal-weight targets are solved jointly on executed notional; a missing exit
session keeps its date; panels too short to evaluate are refused before the
claim. Three independent review rounds — QT-01…09, EAR-10…17, EAR-18…22 —
every finding reproduced as a failing test and fixed (27 tests).

**Residual risk, stated plainly.** Each round found fewer and smaller defects
(9 → 8 → 5; the last round's P0 concerns an exit landing exactly on one of five
missing sessions). I stopped the loop by decision: another round would likely
find further rare edge cases, not systematic bias. The real-data preflight
bounds the input side; the remaining exposure is an undiscovered accounting
edge case affecting a small number of positions.

## What authorization means

One look, this hash, this sample, one worker, ~10 minutes of compute. The
result is published immutably whatever it says. It does not grant
recommendation, paper or live authority.
