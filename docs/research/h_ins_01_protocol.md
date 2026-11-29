# H-INS-01 · Insider open-market purchases (pre-registered, NOT run)

**Status: frozen protocol awaiting owner authorization of one new predictive
look.** Protocol + runner sha256 **`f1b3dbeaadd5f45933de64479ae72a5f6d8221f60b4f6957eeccf25e0a1a8041`**
(covers `research/events/ins_study.py`, `overlay.py`, `ear_study.py`,
`insider.py`; any edit changes it). Runner refuses without a bound
authorization, refuses reserved-period input, claims the look atomically after
all outcome-free preparation. Real-data `preflight()` passed (no outcomes).

## Question and mechanism

Do liquid NSE stocks that promoters, directors or key managers buy with their own
money in the open market outperform **comparable** stocks over the next six
months, by enough to survive realistic costs **against an investable index**?
Insiders know more about their firm; an open-market purchase is a costly,
credible signal (Seyhun 1986; Lakonishok & Lee 2001; Jeng, Metrick &
Zeckhauser 2003; Cohen, Malloy & Pomorski 2012). Treated as a hypothesis for India.

## Why it is new information, not a renamed failure

The input is SEBI-PIT trading disclosures, not prices or results. The
information gate compares against controls matched on liquidity tercile and
**nearest 12-1 momentum percentile**, with a covariate-balance requirement,
so a momentum or liquidity tilt cannot pass. A synthetic world in which insiders
buy past winners without private information **beats the index yet fails this
gate** (`tests/test_ins_study.py`).

## Data and timing (all official NSE; counts below read no post-decision return)

| Item | Value |
| --- | --- |
| Disclosures Oct 2019–Oct 2025 | 138,811 (exact duplicates removed) |
| Taxonomy | 59,237 market sales · 26,253 ESOP · **23,125 open-market purchases** · 14,627 pledge · 6,153 gifts/off-market · 5,730 promoter restructuring · 3,499 other · 187 inconsistent · 16 timing errors |
| Public time | exchange dissemination (minute stamp); trade → public lag median 2 days, 90% ≤ 6 |
| Released after 15:30 | 63.8% |
| Purchase events (insider category, ≥ ₹10 lakh, equity, aggregated per symbol × entry session) | 7,377 |
| Scheduled after eligibility (₹2 cr median turnover, EQ, INE), burn-in, window, repeat rule, issuer continuity | **714** |
| Within 10 sessions after a results release | 26.5% (SEBI trading windows reopen after results; reported split) |
| Pre-event momentum percentile | mean 0.54 (no contrarian tilt) |

## Frozen rules (summary of `PROTOCOL`)

- **Entry:** open of the first session whose 09:15 open follows dissemination
  (bar-simulated; an invalid open, a missing scheduled session or an issuer
  mismatch is not an entry).
- **Hold:** 120 official sessions (exit at mark if that session is missing).
- **Repeat buys:** no second slot while one is open (counted).
- **Slots:** 1% of NAV each, at most 100, funded from **Nifty MidSmallcap 400**
  (official NSE index; reported dividend yield; −0.30%/yr expense). It is the
  closest investable proxy of the eligible basket (tracking error 1.26 pp/month;
  MIDSMALL ETF traded ≈ ₹1.2 cr/day).
- **Costs (one-way):** stock 16 bp (≥ ₹10 cr turnover) or 30 bp (₹2–10 cr); fund
  5 bp; stress × 1.6.
- **ADVANCE (discovery only) if all:**
  1. One-sided 95% block-bootstrap lower bound of mean monthly (event − matched
     control) gross excess > 0, **and** mean |momentum-percentile gap| ≤ 0.05.
  2. Mean monthly overlay excess over the funding index > 0 at base **and**
     stress costs.
  3. ≥ 48 months and ≥ 20 mean occupied slots.
- **REJECT** if the mean information excess ≤ 0; otherwise INCONCLUSIVE.
- An ADVANCE needs prospective confirmation on disclosures after the freeze
  (the collector can log them) before any paper use.

## Power, stated before the look

About 68 concurrent slots over ~56 months gives a random-selection noise floor
MDE ≈ **0.40–0.45 pp/month**. Published insider-purchase effects are typically
larger than EAR drift, but India-specific magnitude is unknown. Power is moderate.

## Implementation reality (decision-relevant even if it advances)

With 1% slots, 25% of event stocks cost more than one slot at ₹1 lakh capital; at
₹10 lakh, 0.5%. The configured `MAX_OPEN_POSITIONS=5` is incompatible with a
~70-slot book. An advance would therefore not be tradeable at the current
capital or position limits without your decision to change them.

## What authorization means

One look, this hash, the supplemented panel (digest in the authorization
record), one worker. The result is immutable whatever it says and grants no
recommendation, paper or live authority. H-EAR-01 remains recorded separately.
PIVOT-02 is untouched.
