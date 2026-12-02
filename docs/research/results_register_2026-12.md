# Results register, 2–9 December 2026 (owner directive of 2 Dec)

**Directive.** Feature freeze; use the existing system for economic research; complete the five-session
qualification; return concrete results by 9 Dec, each classified **PASS**, **FAIL** or **BLOCKED**. No new
features, models or audits. D2 blocked; no purchases without separate approval; live trading hard-locked.

**Owner approvals (2 Dec):** free BharatStock verification; permitted collection of SEBI buyback documents for
the registered study; D9 as a parallel shadow evaluation with existing account limits unchanged.

**Rule for this register:** each item's decision rule is written here and committed BEFORE its outcome data are
read. A verdict is reported exactly as the rule gives it.

| ID | Item | Decision rule (fixed before data) | Status |
| --- | --- | --- | --- |
| Q5 | Five-session qualification of the Upstox collector (1, 2, 3, 4, 7 Dec) | PASS if every session is SESSION with an on-time FREEZE and shadow, v3 and v4 predictions before 09:15, official-close receipts OK for 1–4 Dec, `verify` ok throughout and every error explained; otherwise FAIL | Sessions 1–2 PASS; 3, 4, 7 Dec scheduled |
| B1 | Tender-buyback small-shareholder trade, 2018 to date (`buyback_programme_2026-12-02.md`) | PASS if the era-C-adjusted mean excess return over the risk-free rate has a lower 95% bound above zero (inference clustered by month), after costs and tax; FAIL otherwise; BLOCKED if fewer than 30 events have both offer terms and small-shareholder final acceptance from permitted sources | Collection approved |
| V1 | BharatStock free-tier verification (`data_sources_pit_2026-12-02.md`) | PASS if `filed_date` is present for ≥ 90% of sampled periods and < 2% of periods differ from the held Upstox as-observed values beyond rounding; FAIL otherwise; BLOCKED without a free key | Needs the owner's free key |
| D9-S | D9 parallel structure shadow (`structure_shadow.py`, no account change) | Operational PASS if it runs every session with no window mismatch and no missing index bars unexplained; the economic comparison is reported, and classified BLOCKED until at least one 60-session holding period has completed (about late February 2027) | Running from 3 Dec |
| E2 | Corporate-action announcement event study on held data (below) | Per test as below; Holm across E2-B, E2-R, E2-D at family α 5% | Registered here |

## E2: corporate-action announcements (registered 2 Dec 2026, before any outcome is read)

**Data (already held, permitted):** the Upstox collector's corporate-action lists (`prospective-upstox/ca`,
fetched 30 Nov – 2 Dec; trailing ~12 months; announcement, ex and record dates) and its corporate-action-aware
daily total-return panel (263 sessions, 11 Nov 2025 – 2 Dec 2026), assembled exactly as
`structure_shadow.inputs_from_roots` assembles it. No new request.

**Events.** Deduplicated by (ISIN, action, announcement date). Event session = the first session on or after
the announcement date; entry at the next session's open (the engine's event clock). Kept only if the event
session has at least 60 sessions of history before it and 20 after it in the panel, and the name's median
20-session turnover before the event is at least ₹10 crore (the collector's universe floor).

| Test | Events | Direction | Horizon | Costs | Hypothesis basis |
| --- | --- | --- | --- | --- | --- |
| **E2-B** | Bonus and split announcements | Long | 20 sessions | Round trip at a ₹10k slot (0.456%) + 0.20% event spread | Post-split/bonus drift (Ikenberry, Rankine & Stice 1996; Indian announcement evidence) |
| **E2-R** | Rights-issue announcements | Avoid (negative) | 20 sessions | None (avoiding costs nothing) | Negative reaction to equity issuance (Loughran & Ritter 1995; rights issues as dilution) |
| **E2-D** | Dividend announcements with announced dividend ≥ 2% of the close on the event session | Long | 20 sessions | As E2-B | Dividend-announcement drift (Michaely, Thaler & Womack 1995) |

**Statistic.** `research/prospective/event_study.study` unchanged: matched abnormal return against the 5 nearest
non-event names that day on beta, volatility, log turnover and 5 statistical-sector loadings, all from the 60
sessions up to the event session; per-date means (date clustering); one-sided t across dates.

**Verdicts.** For each test: **PASS** if the net mean is in the hypothesised direction and its Holm-adjusted
one-sided p < 0.05; **FAIL** otherwise; **BLOCKED** if fewer than 20 event-dates survive the filters. A PASS is
historical exploratory evidence about the last year only (one market regime): it can nominate a rule for
prospective registration, never trade by itself.

**Known limits, stated now.** One year of history; small event counts for bonus, split and rights; no
survivorship issue within the panel's year, but corporate actions are only as complete as Upstox's 12-month
lists; dividend announcements cluster in the results season and are confounded with earnings news (E2-D is
read with that caveat).

## B1 amendment (2 Dec 2026 22:14 IST, before any offer letter or price is read)

**Found while collecting:** SEBI hosts each tender offer's Letter of Offer and pre-offer public announcement,
but not the post-buyback announcement that states the final acceptance by category (checked on three
entries). Final acceptance is therefore not available from the approved source.

**Bounds evaluation (logically valid without acceptance data).** A small shareholder who tenders every share is
accepted for at least the entitlement and at most every share, and the net result rises with acceptance
(`tests/test_buyback_sim.py`). So, per event, the result under actual acceptance lies between the
**entitlement-only** result and the **full-acceptance** result. Applied to the registered rule:

- **PASS** if the entitlement-only results already have an era-C mean excess return over the risk-free rate
  whose lower 95% bound (clustered by record-date month) is above zero;
- **FAIL** if the full-acceptance results have a mean excess return at or below zero;
- **BLOCKED** (acceptance data needed) otherwise, reported with the distribution of each event's break-even
  acceptance.

**Scope and inputs.** Era C: tender buybacks settled on or after 1 Apr 2026, with record and settlement dates
inside the collector's held price history (11 Nov 2025 – 2 Dec 2026), so no new price request. Offer terms
(buyback price, ISIN, record date, payment/return date, small-shareholder entitlement) from each Letter of
Offer on SEBI's site. Entry: the close of the last session before the record date, the largest holding under
₹2 lakh at that close with a 10% buffer; exit of unaccepted shares: the close of the first session after the
payment/return date; costs and era-C tax as in `research/events/buyback_sim.trade`, risk-free 6.5% a year. An
event whose Letter of Offer cannot be parsed for these fields is listed as unparsed, not dropped silently.
