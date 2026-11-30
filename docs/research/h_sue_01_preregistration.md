# H-SUE-01 · Accounting surprise beyond the price reaction (DRAFT, not frozen)

**Status: DRAFT.**
- No runner, no hash, no look requested.
- No outcome has been computed for any surprise definition.
- Everything below that involves numbers comes from **counts**: listings,
  filings and day −1 turnover. No return after any announcement was read.
- The look (A4) is gated separately. Freezing first needs:
  1. the original XBRL filings, which depend on A1 and owner decision F1 on
     source permissions;
  2. the 2018–2023 legacy taxonomy validated on real files;
  3. a reviewed runner.

## The question, and what it is not

**Question.** Among NSE companies announcing quarterly results, do those with a
large **reported accounting surprise** earn more over the next 60 sessions than
announcers with a neutral surprise **and the same two-day price reaction**?

**Accounting vs analyst-consensus surprise.** This is a reported accounting
surprise: this quarter's own first-release figure against the same quarter a
year earlier, scaled by the company's own history. It is **not** a surprise
against analyst consensus. No consensus estimates are held, and none would be
free. A consensus test needs a licensed estimates feed, which would be a
purchase, and is **not proposed**. Results must never be described as
"earnings beat expectations".

**Why it is not a repeat.** H-EAR-01 used the market's two-day reaction, the
EAR. H-SUE-01 conditions on the EAR: controls are matched on it. That tests
whether the **accounting numbers carry information the first two days did not
price**, which is the Bernard and Thomas (1989) drift question. The events
overlap H-EAR-01's sample (2019–2025), so this is a new look on the same period
and is counted in multiplicity (below).

## Data: point-in-time, from original filings only

- **Filings.** Exchange-disseminated original XBRL:
  - legacy `corporates-financial-results` for 2019–2024 quarters;
  - Integrated Filing from the Mar-2025 quarter.

  They are parsed by `product.pit_xbrl` v3 under the rules of
  `research/fundamentals/pit_facts.py`:
  - the clock is exchange dissemination;
  - the original is the earliest non-revision row;
  - **a failed original is never replaced by its revision**;
  - missing stays missing;
  - one basis per series, consolidated where the whole **required history known
    at the event's clock** is consolidated, otherwise standalone. A later
    filing never changes an earlier event's basis (review QT-C5-05).

  See [xbrl_parser_pilot_2026-11-30.md](xbrl_parser_pilot_2026-11-30.md).
- **Quality gates on the event quarter:**
  - parse success;
  - OneD current context;
  - the listing and the instance agree;
  - the period is 3 months;
  - all testable identities hold;
  - cross-filing year-to-date continuity holds where testable.

  Gate failures are counted and reported. The pilot excluded 3/878 filings on
  identities and 32/371 on continuity.
- **Prices:** the admitted panel `da58279f…` (2019-10 → 2025-10).
- **Reserve:** no outcome on or after 2025-11-01. The last exit is on or before
  2025-10-31.
- **Evaluation window:** from the first month that can hold an event, a lesson
  from H-INS-02's reading note. There are no structural zero months.

## Signal (one primary, chosen from counts before any outcome)

**Earnings measure.** E = profit before exceptional items and tax
(`pbt_before_exceptional`):
- **Banks** report no such line; for them E = PBT.
- **Other filers without the line** use PBT only if they also report no
  exceptional item. Otherwise the quarter has no E.

Rupee amounts are used, never EPS. The pilot found share-count fields
unreliable: wrong face values and 10× paid-up errors, so EPS × shares failed
for 2.6% of filings.

**Surprise.** SUE = (E_q − E_{q−4}) / sd(E_{q−k} − E_{q−k−4}, k = 1…4).
- All 8 prior quarters must be original releases of the same basis that pass
  the gates.
- SUE is undefined if sd = 0.

**Why 4 differences and not 8.** Counts on the held listings for ≥ ₹10 cr
names with a 60-session hold:
- 4 differences: 5,445 events over 42 event months;
- 8 differences: 3,437 events over 32 event months.

The choice is made on counts alone.

**Event.** An announcer whose SUE is in the **top quintile**. The breakpoint is
the 80th percentile of SUE over all eligible announcements disseminated in the
365 days **before** the event's clock, with at least 500 required. Same-quarter
cross-sections are never used, because late filers are unknown at an early
filer's clock.

**Second family (Holm):** revenue surprise, the same construction on revenue
from operations. For banks, interest earned.

**Reported, not gated** (each fixed now, no search):
- profitability change, the year-on-year change in the pre-exceptional PBT
  margin;
- earnings quality at half-year and annual filings, accruals = PAT − CFO (year
  to date) over total assets, as terciles;
- fundamental momentum, two consecutive top-quintile SUEs.

## Timing

- **Day 0** is the first session whose 09:15 open is after the clock.
- **EAR** is the two-day return over days 0 and +1, measured open to close.
- **Entry** is at the open of day +2, so the EAR is fully observed before entry.
- **Holding:** 60 sessions primary; 120 reported.
- **Slots:** fixed ₹10k-cost slots and the repeat rule, as in
  H-INS-01 and H-INS-02 (`ins_study`, `overlay`).

## Matched controls

**Pool:** other announcers whose SUE is in the **middle quintile**. All of the
following must be **observable before the event's entry**, the open of the
event's day +2:
- the control's dissemination;
- the control's full two-day EAR;
- every matching input.

So a control's own day 0 falls in the 10 sessions **up to and including the
event's day 0, never after**. Each control must be eligible at its own day −1.

**Defined at that same cutoff:**
- the percentile reference sets for momentum and EAR;
- the middle-quintile classification, from the same trailing-365-day
  breakpoints as the event;
- the busy-name exclusions.

*Corrected before freezing after review QT-C5-05: the earlier "±10 sessions"
window admitted controls that announce after the event's entry.*

**Matching:**
- liquidity tercile;
- nearest neighbours on the 12-1 momentum percentile **and** the EAR
  percentile;
- 10 names, at least 5 required;
- names busy as events are excluded.

**Balance gates:** mean |momentum-percentile gap| ≤ 0.05 **and** mean
|EAR-percentile gap| ≤ 0.05.

**Sector:** reported. Event and control sector composition is shown, along with
a within-sector-matched version.

**Not controlled, stated:**
- **Market capitalisation:** no reliable point-in-time share count exists (see
  the pilot), so the liquidity tercile stands in for it.
- **Beta:** reported, not matched.

## Decision (per family)

**ADVANCE (discovery only)** requires all of:
- **INFORMATION:** the monthly calendar-time (event − matched control) gross
  excess clears Holm in bound form within the study (A, B) **and** the
  programme-level Holm described below;
- both balance gates;
- **ECONOMICS:** the overlay excess over the Nifty 500 theoretical proxy
  (−0.72%/yr) is > 0 at base and stress, with DP-inclusive costs;
- at least 36 evaluated months and at least 20 mean occupied slots.

**Otherwise:**
- **REJECT** if mean information ≤ 0.
- **UNDERPOWERED** below the floor.
- Otherwise **INCONCLUSIVE**.

**Reported, not gated:**
- the 120-session hold;
- yearly figures;
- the executable ₹1 lakh book (`research.execution_sim`);
- the ≥ ₹2 cr universe;
- the three conditioning splits above.

## Multiplicity: programme level, stated before the look

Three looks are already spent, and none rejected: H-EAR-01, H-INS-01 and
H-INS-02 (A and B). H-SUE-01 adds two hypotheses.

The programme's new-look family therefore has **6 hypotheses**. Holm's first
step needs a one-sided p < 0.05/6, which is a **one-sided 99.17% lower bound
> 0**.

This is deliberately strict. After three INCONCLUSIVE results, a fourth family
tested at its own 5% would be the "keep trying until one passes" pattern this
programme exists to prevent.

## Power (from counts and H-INS-02's measured variance; an estimate, not a result)

**Counts (60-session hold):**
- ≥ ₹10 cr names: 5,445 eligible announcements over 42 event months, giving
  about **1,090 top-quintile events** and about **74 concurrent slots**.
- ≥ ₹2 cr names: 9,491 announcements and about 130 slots.

**Minimum detectable effect (80% power).** Scaling H-INS-02 family A's monthly
standard deviation by slots and assuming about 45 evaluated months:

| Universe | Programme-level Holm (99.17%) | Within-study level (97.5%) |
| --- | ---: | ---: |
| ≥ ₹10 cr | **about 0.7 pp/month** | about 0.6 |
| ≥ ₹2 cr | about 0.55 pp/month | — |

**Honest prior.** The drift beyond the price reaction in recent large-market
evidence is a fraction of this. **The historical look is more likely to end
INCONCLUSIVE than ADVANCE.** Its value is that it can REJECT, and that it
freezes the rules for the prospective leg.

That leg would add about 1,500 eligible ≥ ₹10 cr announcements a year. The
collector's results log (C1) already records the Integrated Filing listings
with their clocks, but not the XBRL instances. Collecting those depends on the
same route decision (F1). This is for the owner to weigh when A4 is requested.

## Prospective leg (part of this pre-registration)

The same rules are applied to announcements disseminated after the freeze. They
are evaluated once, at the earlier of 1,000 top-quintile events or 36 months.
That look needs its own authorization.

## What authorization would mean (when frozen)

One historical look, on the bound hash, filings manifest and panel. The result
is immutable and grants no paper, live or promotion authority.
