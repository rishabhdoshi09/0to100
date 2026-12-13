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
| Q5 | Five-session qualification of the Upstox collector (1, 2, 3, 4, 7 Dec) | PASS if every session is SESSION with an on-time FREEZE and shadow, v3 and v4 predictions before 09:15, official-close receipts OK for 1–4 Dec, `verify` ok throughout and every error explained; otherwise FAIL | **FAIL** (8 Dec): 3 and 4 Dec MISSED (host outages); 1, 2 and 7 Dec pass; `verify` ok; restart on 5 new consecutive sessions |
| B1 | Tender-buyback small-shareholder trade, 2018 to date (`buyback_programme_2026-12-02.md`) | PASS if the era-C-adjusted mean excess return over the risk-free rate has a lower 95% bound above zero (inference clustered by month), after costs and tax; FAIL otherwise; BLOCKED if fewer than 30 events have both offer terms and small-shareholder final acceptance from permitted sources | **BLOCKED** (2 Dec; see results) |
| V1 | BharatStock free-tier verification (`data_sources_pit_2026-12-02.md`) | PASS if `filed_date` is present for ≥ 90% of sampled periods and < 2% of periods differ from the held Upstox as-observed values beyond rounding; FAIL otherwise; BLOCKED without a free key | **FAIL** (7 Dec): `filed_date` 72/72; value rule 7/12 periods differ (definitional, see V1) |
| V1b | BharatStock against FIRST-RELEASE company filings (registered 7 Dec 2026 ~19:35 IST, before any V1b data is read; V1 above stands unchanged) | See "V1b protocol": historical-backtest / prospective-only / unsuitable by fixed rules | **UNSUITABLE** (7 Dec; rule (2) fails on profit before tax; 3 of 14 companies, stopped by owner redirect; see V1b) |
| V2 | DalalOS as an affordable research source from FY2018-19 (registered 7 Dec 2026 ~19:55 IST; no DalalOS data endpoint has been called; only its public docs and OpenAPI schema were read) | See "V2 protocol": historical FY2019+ / historical with a survivorship bound / prospective-only / unsuitable by fixed rules | **UNSUITABLE** (7 Dec ~20:15 IST): R1 96.3% < 98% (one L&T FY2025 filing mis-parsed); S2 4/20 delisted covered; R2, R3 pass; R4 unverified |
| XS8 | Cross-sectional family of 8 (momentum 6-1, sector-relative, sector rotation, vol-adjusted, trend persistence, Amihud, turnover trend, regime-conditioned), frozen spec `research/preregistered/pr_2026_12_07_xs_family.json` sha256 `9d298ca0c1ccfa8c…`, registered 7 Dec 2026 before any return of these scores is computed | Stage A 2014–2019 legacy panel (Holm 0.05 across 8 + net top-minus-basket > 0 incl. −50% delisting stress) → Stage B 2019-10–2025-10 → Stage C holdout 2025-11–2026-11 once | Registered |
| D9-S | D9 parallel structure shadow (`structure_shadow.py`, no account change) | Operational PASS if it runs every session with no window mismatch and no missing index bars unexplained; the economic comparison is reported, and classified BLOCKED until at least one 60-session holding period has completed (about late February 2027) | Running from 3 Dec; panel limitation noted below |
| E2 | Corporate-action announcement event study on held data (below) | Per test as below; Holm across E2-B, E2-R, E2-D at family α 5% | E2-B **BLOCKED**, E2-R **BLOCKED**, E2-D **FAIL** (2 Dec; see results) |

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

## Results (2 Dec 2026)

### E2: corporate-action announcements

| Test | Events (dates) | Matched net mean, 20 sessions | t | Verdict |
| --- | --- | --- | --- | --- |
| E2-B bonus/split, long | 20 (19) | −4.5% | −1.79 | **BLOCKED** (19 < 20 dates) |
| E2-R rights issue, avoid | 6 (6) | −0.6% | −0.34 | **BLOCKED** (too few) |
| E2-D dividend ≥ 2% of price, long | 42 (24) | −3.6% | −2.44 | **FAIL** (wrong sign; Holm p 0.99) |

**A data defect, found and corrected while running.** `UpstoxStore.actions()` returned no corporate actions, so
the held panel was not the registered total-return panel. Measured on the held data: ex-dividend-day returns
fall by 1.07× the dividend yield over 1,760 ex-days (the candles are **not** dividend-adjusted), while 77 of 80
bonus/split ex-days show no price break (the candles **are** split/bonus-adjusted). The reported run adds every
held dividend on its ex-date and applies no bonus/split factor (none of the 80 showed an unadjusted break).
As first computed (price-only), E2-D was −4.9% (t −3.26) and E2-B −4.9% (t −2.02); a first correction that also
applied bonus/split factors created 77 phantom jumps and was discarded. **E2-D's verdict is FAIL under every
version.** Private outputs: `/Users/apple/QuantTermResearch/studies/E2-corporate-actions-20261202`.

**What it means.** No long rule here. High-yield dividend announcers underperformed matched peers by about 3%
gross over the next month in this one-year sample; that is a candidate **avoid** rule for prospective
registration, not a finding (it was not the registered direction).

**Wider consequence (recorded, not changed under the freeze).** Every consumer of the collector's panel sees
price-only returns around ex-dividend days: the D9 structure shadow (its stock books and its price-index core
both omit dividends), and price features of the research ledgers. The ledgers' realised outcomes are not
affected: they hold rows with an ex-date in the window UNRESOLVED.

### B1: tender-offer buybacks, bounds evaluation (era C)

**Collection.** SEBI's public listing shows the 25 most recent tender offers (filed 21 May – 16 Nov 2026);
older pages sit behind a form token, which I did not try to get around. 70 documents fetched two seconds apart,
hashed, kept privately (`/Users/apple/QuantTermResearch/studies/B1-buyback-20261202/raw`). **Correction:** the
amendment said SEBI does not host post-buyback announcements; it hosts them for 9 of the 25 (4 machine-readable).

**Events.** 15 priced (all small-shareholder eligible); 10 unparsed or unpriceable, listed with reasons (5
without a machine-readable Letter of Offer or with unparsed fields, 3 paying after the held price window, 2
ISINs not in the held panel).

| Bound | Mean excess over the risk-free rate | Lower 95% (7 months) |
| --- | --- | --- |
| Entitlement-only acceptance | −1.9% | −3.5% |
| Full acceptance | +9.7% | +4.4% |

**Verdict: BLOCKED** (the result depends on final acceptance). Medians: buyback price 16.0% above the entry
close; unaccepted shares −5.2% by the sale; small-shareholder entitlement 12.5%; break-even final acceptance
18.9% (quartiles 0.6% – 31.4%; one event never breaks even).

**Descriptive only (3 events with machine-readable final acceptance):** Kajaria 40.8% accepted (excess +5.5%
in 26 days), Transport Corporation of India 65.3% (+4.3% in 21 days), Shardul Securities 100% (+1.7% in 22
days; it needed 84%). All three cleared break-even, but three events cannot settle the rule.

**What unblocks it.** Final small-category acceptance for at least 30 era-C events: the remaining post-buyback
announcements are filed with the exchanges (BSE corporate filings) and on company websites. Using them needs
the owner's approval of the source; NSE stays excluded (D2).

### V1: BharatStock verification

**FAIL by the registered rule** (run 7 Dec 2026, owner's free key; 26 of 60 free requests used; nothing bought;
raw responses kept privately outside the repository).

- **Key and plan:** `/v1/status` 200; free plan; the point-in-time `as_of` view is Developer-only (documented).
- **Sample:** 20 names (banks, NBFCs, insurers, industrials, two December year-end MNCs, an SME half-yearly filer,
  a delisted name). 18 returned 4 quarterly periods each (the free one-year window): 72 periods.
- **`filed_date`:** populated on **72 of 72** periods (100%, rule ≥ 90%). The lag after period end was 8–59 days
  (median 28), all inside the 45-day (quarter) and 60-day (year-end) listing deadlines. December year-end labels
  are correct. Bank and insurer lines were present on every bank and insurer period. `basis_changed` was false on
  all periods; 64 consolidated and 8 standalone.
- **Coverage gaps:**
  - the SME half-yearly filer (listed, active, exact ticker) returned **no** quarterly or annual periods;
  - the delisted name is retained (`is_active: false`) but has no periods inside the free window.
- **Values vs the held Upstox as-observed snapshots (30 Nov):** the only overlap is 2 companies, 12 periods
  (8 quarterly, 4 annual). The live API returns rupees; Upstox returns crores (ratio 10^7), so values were
  converted first.
  - **Rule:** a period "differs" if revenue or net profit (total, or attributable to owners) is more than 0.5%
    and more than ₹0.05 crore apart. These details were fixed before computing but after the register entry;
    stated here.
  - **Result:** **7 of 12 periods differ (58%; rule < 2%) → FAIL.**
  - **Pattern:** profit before tax and EPS agree to 0.00% in every annual period, and one company's annual figures
    agree within 0.03%. Revenue differs by 0.1–1.75% and net profit by 0.1–1.0%: consistent with different
    revenue-line definitions between the two vendors, not with restated history. The test cannot separate the
    two: Upstox is itself a current, revised source.
- **Not run:**
  - step 2, `filed_date` against held release dates (needs D2);
  - the 2013–2024 history (outside the free window), where the vendor's changelog reports `filed_date`
    backfills and unit corrections.

**What would change the verdict:** a reference of FIRST-RELEASE values (the held as-filed XBRL filings, D2) over
more companies and years, with a pre-registered field mapping. By the registered rule, the paid Developer month
(D-PIT-1) is not recommended on this evidence.


### V1b protocol: BharatStock against first-release filings (registered before testing)

**Registered** 7 Dec 2026, about 19:35 IST, before any V1b reference document or new BharatStock response is read. V1
(FAIL) is preserved as recorded above; V1b does not replace it.

**Reference (independent, permitted):** each company's own financial-results document for the period, as first
disseminated: the results filing on BSE, or the identical document on the company's investor-relations site. The
earliest filing for that period is the first release. Not Upstox, and not the held NSE copies (D2). Every document
is recorded with URL, sha256, retrieval time and document date; documents stay private.

**Sample:** up to 14 companies across sectors (banks, an NBFC, an insurer, IT, FMCG, auto, pharma, capital goods,
energy, a December year-end MNC, a mid or small cap), within the free plan's 60 BharatStock requests per day.
- **Periods:** the annual years FY2025 and FY2026, and the latest quarter.
- **Basis:** the consolidation basis BharatStock returns.

**Fields:**
- revenue from operations;
- other income;
- total income;
- profit before tax;
- profit for the period (total);
- profit attributable to owners;
- basic EPS.

**Units:** reconciled to ₹ crore using each document's stated unit; BharatStock rupees ÷ 10^7.

**Classification of each field-period:**
- **MATCH:** within half a unit of the document's last reported digit, plus 0.01%.
- **Otherwise:** UNIT, BASIS (consolidated vs standalone), DEFINITION (e.g. revenue including other operating
  income, or other income inside revenue), PERIOD (year-to-date or six-month vs quarter), RESTATED_CURRENT (equals
  the later filing's comparative column, not the first release) or UNEXPLAINED.

**Point-in-time test:** wherever a later filing's comparative differs from the first release (a restatement or
reclassification), record which of the two BharatStock returns. The FY2025 first release (results of about May
2025) is compared with the FY2025 comparative in the FY2026 results; the latest quarter is compared with its
"preceding quarter" column where available. `filed_date` is checked against the reference document's dissemination
date (±1 calendar day).

**Decision rule (fixed now):**
- **Suitable for historical backtesting** only if all of these hold:
  1. `filed_date` is within ±1 day of the reference date for ≥ 95% of periods;
  2. after UNIT and BASIS reconciliation, ≥ 98% of field-periods MATCH the first release (a DEFINITION difference
     is accepted only if the vendor documents it and it is consistent across companies);
  3. on restated field-periods, BharatStock returns the first release in ≥ 90%, with at least 5 restated
     field-periods observed (fewer than 5 = point-in-time property UNVERIFIED);
  4. the vendor's documentation evidences 2013–2024 coverage including delisted companies, and its restatement
     policy.
- **Suitable only for prospective research** if (1) and (2) hold but (3) fails or is UNVERIFIED, or (4) is not
  evidenced. Values may then be used only as captured going forward (as-observed snapshots), with `filed_date`
  plus one session as the availability clock.
- **Unsuitable** if (1) or (2) fails.

**Feature admission:**
- A financial feature may enter the existing walk-forward pipeline historically only under the first verdict, and
  only if every field it uses MATCHES.
- Under the second verdict it enters only from as-observed snapshots, prospectively.

### V1b: result (7 Dec 2026, about 19:40 IST)

**Verdict by the registered rule: UNSUITABLE.** Rule (2) fails, so neither historical backtesting nor the
prospective-only route is open to the dataset as a whole. V1 (FAIL) stands unchanged.

**Scope actually tested.** 3 of the registered 14 companies (L&T, Sun Pharma, ITC), consolidated basis. The owner
redirected the work on 7 Dec to a professional-data procurement evaluation, so the sample stopped there. No
further BharatStock requests were made for V1b: it reused responses already held from V1, 29 of 60 for the UTC
day. References were the companies' own results documents from their investor-relations sites. BSE pages refuse
automated clients, and TCS and Infosys sites returned 403; neither block was circumvented. Documents, hashes and
the field-level table stay private (`QuantTermResearch/bharatstock-v1b-20261207`).

| Check | Result |
| --- | --- |
| (1) `filed_date` vs the document date, ±1 day | 4 of 4 checked periods agree (one at +1 day) |
| (2) field-periods that MATCH the first release | **48 of 53 (90.6%)**, against the ≥ 98% rule |
| Revenue, other income, total income, profit, owners' profit, basic EPS | 48 of 48 MATCH, exact to the paisa after ÷ 10^7 |
| Profit before tax | **0 of 5 match** where the period has exceptional items or an associates' share above the PBT line |
| (3) Restated field-periods observed | 0. L&T's FY2025 first release equals its FY2025 comparative in the FY2026 results. The point-in-time property is UNVERIFIED |
| (4) Vendor documentation | Not evidenced. The vendor states its figures are "the values we hold today for those periods, including later corrections, not the numbers as first published". Annual P&L coverage is sparse before FY2022-23, delisted companies are "being added", and the changelog revises historical periods almost daily, including 7 Dec |

**The profit-before-tax defect.** BharatStock's `profit_before_tax` is not the filed PBT:
- On L&T it equals profit *before exceptional items* and tax in 3 of 3 periods with exceptional items: the New
  Labour Code charge in the December 2025 quarter, a gain in March 2026, and the FY2026 total.
- On ITC (March 2026 quarter and FY2026) it equals profit before exceptional items, *less the share of profit of
  associates and joint ventures*.
- The vendor documents the field as "as filed" (`exceptional_items` is a separate field), so this DEFINITION
  difference is not documented. It does not qualify for the rule's exception.
- It matched only on Sun Pharma, whose exceptional items were nil and whose associates' share sits below PBT.

**Feature admission (registered rule).** No BharatStock field enters the walk-forward pipeline, historically or
prospectively. For the record, outside the rule: on this small sample, revenue, other income, total income,
profit, owners' profit and basic EPS were exact to the first release with correct filing dates, and profit before
tax was not. Admitting those fields would need a new registered test on a larger sample, with restated periods
observed. Even then, the vendor's own statement keeps any use prospective: as-observed snapshots, with
`filed_date` plus one session as the availability clock.

**Vendor enquiry.** Sent 7 Dec to support@bharatstockapi.com: per-year coverage FY2013-14 to FY2024-25, delisted
coverage, restatement policy, retention of first-published values, and a private licence for model training. No
reply yet. A reply can change (4), not (2).

### V2 protocol: DalalOS from FY2018-19 (registered before testing)

**Context.** On 7 Dec the owner relaxed the mandatory 2013 start for initial research, and kept integrity,
point-in-time accuracy and licensing non-negotiable. DalalOS documents statements parsed from each period's own
exchange XBRL filing (`source_document_url`), a version ledger (`original` / `revised` / `corrected_reparse`),
the exchange `filed_at` and `announced_at`, and its own `first_available_at` and `latency_trusted`. It
documents no handling of delisted companies. Its terms permit internal research, models and permanent local
retention.

**Budget.** Free plan only: 50 REST credits a month, 3 years of history. No purchase. Coverage claims before
about Dec 2023 cannot be tested on the free plan. They stay UNVERIFIED until the owner approves one paid month.

**Tests.**
- **R1, first release:** the 53 V1b field-periods (L&T, ITC, Sun Pharma; FY2025 to Q2 FY2027) against the same
  private first-release documents, with the same MATCH rule (half a unit of the last digit + 0.01%). Profit
  before tax is the filed figure after exceptional items. Requirement: ≥ 98% MATCH.
- **R2, clocks:** `filed_at` or `announced_at` within ±1 day of the document's dissemination date on every
  checked period. Requirement: ≥ 95%.
- **R3, provenance:** among returned periods, the share with `derivation_method: reported` and a
  `source_document_url` for that period's own filing. Requirement: ≥ 95%. Derived periods (a year less nine
  months) are excluded from features.
- **R4, revisions:** the versions route for the sampled companies. Record the share of periods with more than one
  version, and classify each as `revised` or `corrected_reparse`. Whether a later filing's *comparative* column
  is recorded is answered by the vendor or by an observed case. Fewer than 5 restated field-periods observed
  makes the restatement property UNVERIFIED. This limits the verdict but does not fail it, because each period's
  values come from its own filing.
- **S1, survivorship exposure:** an independent sample frame of delisted companies, BharatStock
  `/v1/stocks?status=delisted` (its own completeness caveat stated). It is counted by year of last trade from
  FY2018-19, by exchange. This gives the share of the FY2018-19 to FY2026-27 universe that later disappeared.
- **S2, survivorship coverage:** up to 20 companies from that frame, last traded within DalalOS's free 3-year
  window, queried on DalalOS. Measured: the share with statements for the periods before delisting.

**Decision rule (fixed now).**
- **Unsuitable** if R1 or R2 fails.
- **Prospective only** if R1 and R2 pass but R3 fails. Values are then captured going forward as-observed, with
  `filed_at` plus one session as the availability clock.
- **Historical research FY2019+** if R1, R2 and R3 pass and S2 ≥ 90%.
- **Historical research with a survivorship bound** if R1, R2 and R3 pass and S2 < 90%. Every historical result
  then reports the share of universe-periods lacking fundamentals because the company later delisted. It also
  reports a stress result with those firm-periods entered at the delisting outcome (last traded price, or −100%
  where none). A result whose sign flips under the stress is INCONCLUSIVE.
- **Any historical verdict** stays conditional on the paid-month coverage check (FY2019–FY2023 counts per fiscal
  year) before features enter the walk-forward. Until then features enter only prospectively.

**Feature admission.** A feature enters the existing walk-forward only from fields that MATCH in R1, at
`filed_at` plus one session. No look is spent from the 52-look budget until a pre-registered strategy test
uses them.

### V2: interim (7 Dec 2026, about 19:57 IST): S1 measured, the rest awaits a DalalOS key

**S1, survivorship exposure.** Frame: BharatStock `/v1/stocks?status=delisted`. 3 requests; 33 of 60 used for
the UTC day.
- The frame holds **407 companies, all NSE**: no BSE-only delisting is in it. It also misses at least 2 known NSE
  cases: DHFL (2021) and Hexaware (2020). So it is a **lower bound**.
- **280 NSE companies last traded on or after 1 Apr 2018 (FY2019 to date):** 37, 58, 29, 37, 31, 26, 17, 27 and
  18 for FY2019 to FY2027 to date. That is about 35 a year.
- Against QuantTerm's current universe of about 2,000 NSE EQ names, at least **about 12% of the names alive at
  some point since April 2018 have since disappeared**, about 1.5% a year.
- The disappeared include large and mid caps: HDFC Ltd, Mindtree, IDFC Ltd, GSK Consumer Healthcare, Shriram
  City Union, INOX Leisure, GRUH, Equitas Holdings, Tata Steel BSL, Lakshmi Vilas and 8 merged PSU banks (18
  notable names).
- A fundamentals source without delisted companies would therefore drop a non-trivial, non-random slice: merger
  targets and failures.

**S2, survivorship coverage.** Not run: it needs a DalalOS API key, from the owner's free account. 69 frame
companies last traded within DalalOS's free 3-year window, so the 20-company sample is feasible on the free
plan. R1–R4 also wait on the key.

### V2: result (7 Dec 2026, about 20:15 IST): **UNSUITABLE** by the registered rule

**Run.** The owner's free key was verified (HTTP 200). The key was read inside the process and never printed.
- 10 of 50 monthly REST credits used, under a local cap of 40. One burst hit the free plan's 10-requests-a-minute
  limit; those calls returned 429, were charged nothing, and were retried with spacing.
- Raw responses, the request ledger and the scoring stay private
  (`QuantTermResearch/dalalos-v2-20261207`).

| Test | Result | Rule |
| --- | --- | --- |
| R1, first release (the V1b set: L&T, ITC, Sun Pharma, 54 field-periods) | **52 of 54 MATCH, 96.3%** | ≥ 98%: **FAIL** |
| R2, clocks (8 filings with a dated reference document) | Earliest version's `filed_at` within ±1 day: **8 of 8**. Served `filed_at`: 7 of 8 | ≥ 95%: PASS |
| R3, provenance | **85 of 85** served periods `as_filed`, parsed from their own filing's BSE XBRL instance | ≥ 95%: PASS |
| R4, revisions | 150 versions on 36 periods: 36 `original`, 81 `corrected_reparse`, 33 `revised`. The "revised" versions differ from the original by seconds to minutes (another XBRL instance of the same filing); their `changed` lists are parser field gains and losses. **0 company restatements observed** | UNVERIFIED |
| S2, delisted coverage (20 frame companies, deterministic by ISIN hash, last traded within the free 3-year window) | **4 of 20** have statements before their last NSE trade. 16 are `not_found` by ISIN and by symbol (for example Tata Metaliks, Ujjivan Financial, Tinplate, ISMT, Dhani, Rolta); the same lookup resolves active companies. The 4 found may still be BSE-listed | < 90% |

**Why R1 fails.**
- Both misses come from **one filing, L&T's FY2025 results** (filed 9 May 2025). There `net_income` carries the
  owners' profit (₹15,037 crore against the filed total of ₹17,673 crore), and `net_income_owners` is empty.
- The same filing's Q4 FY2025 quarter has the same defect. Its old XBRL format leaves `pretax_basis`,
  `exceptional_items` and the owners line empty.
- Everything else matched exactly to the paisa, including EPS.
- Profit before tax matched under DalalOS's documented and consistent definition: `pretax_income` is before the
  associates' share, and the printed line, where the share sits above tax (ITC), is
  `pretax_income_after_associates`. Under the strict field alone R1 is 50 of 54 (92.6%).

**Point-in-time and look-ahead.**
- Each period comes from that period's own filing, never from a later comparative, so later restatements do not
  leak backwards.
- The served `filed_at` is never earlier than the first filing. For L&T's FY2026 results (approved and filed
  5 May) it is the 7 May re-filing, which is conservative.
- `announced_at` is empty on every version checked.
- **Every historical version is a backfill:** the earliest `first_available_at` is 1 Sep 2026 and
  `latency_trusted` is false throughout. DalalOS's own as-it-happened record therefore starts in September 2026.

**Survivorship.**
- Delisted companies are largely absent: 4 of 20 found.
- With at least about 12% of names since April 2018 gone (S1), any FY2019+ history from DalalOS is
  survivorship-biased by construction.
- A paid plan adds history depth, not the missing companies.

**Licence.** Fine for this use: internal research, models, retention after cancelling. It forbids using its
outputs to build a competing dataset, which is not our use.

**Decision.** The registered rule gives UNSUITABLE (R1). No DalalOS field enters the walk-forward. **One month of
Pro (₹699) is not recommended:** it buys FY2019–FY2023 depth for a source that failed R1 and lacks most delisted
companies. The free key is kept; a re-test is possible only under a newly registered protocol after DalalOS fixes
the parse defect and answers the delisted-coverage question (asked 7 Dec).

## E3 research cycle 1 (7 Dec 2026): registered before data, one look each

| Id | Verdict | Report |
|---|---|---|
| H-TS-01 trend-following market exposure | **FAIL** (holdout not opened) | `e3_research_cycle_1_2026-12-07.md` |
| H-SR-01 sector-index momentum rotation | **FAIL** (holdout not opened) | same |
| H-TOM-01 turn-of-the-month flow effect | **PASS** by the registered rule; holdout weak (p 0.054) and decaying, so forward shadow only | same; ledger `research/tom_shadow.py` |
| H-XS-E3-01 stock ranking (M1 momentum, M2 composite, M3 ridge, M4 LightGBM), dev 2018–2021 | **FAIL** (M1 Holm p 0.051); ML worse than frozen momentum | `e3_research_cycle_2_2026-12-07.md` |
| H-XS-E3-02 momentum / residual momentum, confirmatory 2022–2025 (window spent) | **FAIL** (+7.6/+8.1%/yr, p 0.155/0.125; Sharpe ≤ equal-weight) | same |

## V3: DalalOS Pro as QuantTerm's fundamental and corporate-data provider (registered 13 Dec 2026, 11:42:59 IST in commit 4afc72e7, before any V3 test call; heading time corrected in the next commit)

**Context.**
- V2 (7 Dec, free plan) was UNSUITABLE. R1 scored 96.3% (one L&T FY2025 parse defect). S2 found 4 of 20 delisted
  companies. Every version was a backfill (`first_available_at` ≥ 1 Sep 2026, `latency_trusted` false).
- The owner bought Pro (₹699/month) on 13 Dec. Plan check, made before this registration (2 calls, 0 credits): the
  existing key reports `plan_max_history_years 10`, `clipped_by_plan false`.
- The vendor states coverage of annual results back to FY2018-19 for about 2,250 companies.
- **Terms** (read 13 Dec): internal research and models are allowed; data may be retained after cancelling; no
  redistribution; no use as ground truth for a competing dataset; no bulk requests outside normal API use.
- **Budget:** 20,000 REST credits a month. V3 is capped locally at 1,500. Requests are spaced to at most 60 a
  minute, run one at a time, GET only. Raw responses stay private in `QuantTermResearch/dalalos-v3-20261213`.
- **V2's verdict stands for V2.** V3 is a new protocol with fresh samples. R1a re-uses V2's set **only** to check
  whether the defect was fixed.

**Ground truth (independent of DalalOS):**
- **GT-A:** the 9 held first-release documents behind V1b/V2 (L&T, ITC, Sun Pharma).
- **GT-B:** the held NSE results-announcement archive (symbol, ISIN, period, consolidation flag, `filingDate`,
  `broadCastDate`, `exchdisstime`; Sep 2019 – Oct 2025).
- **GT-C:** Upstox fundamentals, a permitted independent vendor, for the latest fiscal year only. There both
  vendors should hold the first-release figure. Earlier Upstox years may be restated comparatives.
- **GT-D:** the held BharatStock delisted frame (407 NSE companies; 280 last traded from FY2019).

**Tests (each dataset judged independently).**
- **P0, plan:** confirmed above.
- **R1a, defect re-check:** V2's 54 field-periods against GT-A, MATCH rule as V2. Reported. Not the acceptance gate.
- **R1b, fresh accuracy (gate):**
  - Sample: 25 companies with consolidated FY2025-26 annual results, drawn by `sha256(ISIN + "V3")` ascending
    from GT-B issuers still trading. V1b/V2 companies are excluded.
  - Fields: revenue from operations, profit before tax (filed line), net profit (total), net profit
    attributable to owners, basic EPS.
  - Comparison: DalalOS `original` version against GT-C, MATCH as V2 after unit normalisation.
  - Each disagreement is checked against the filing document DalalOS links. Where that copy is the only
    arbiter, the case is labelled vendor-copy. Unresolved disagreements count as non-MATCH.
  - **Requirement: ≥ 98% MATCH** of comparable field-values. A field one vendor lacks is reported as
    missingness, not as a match.
- **R2, clocks (gate):** for 40 company-periods drawn by hash from GT-B (FY2019-20 to FY2025-26 Q2, consolidated
  where filed), the original version's `filed_at` must be within ±1 calendar day of GT-B `broadCastDate`.
  **Requirement ≥ 95%.**
- **R3, provenance (gate):** among R1b/R2 periods returned, the share parsed from that period's own filing
  (`as_filed` / `reported`, with a source document). **Requirement ≥ 95%.**
- **R4, revisions and restatements (descriptive):**
  - Versions for the R2 companies across FY2019+.
  - Counts: `original`, `revised`, `corrected_reparse`, and lag (days from the original `filed_at`).
  - A "genuine restatement" is a `revised` version whose `filed_at` is ≥ 30 days after the original.
  - Fewer than 5 observed leaves the restatement property UNVERIFIED.
- **R5, reconstruction (gate for "historical"):** for 10 R2 periods, check whether the as-first-filed statement can
  be rebuilt for every served field: the original payload, or original plus the `changed` lists. Requirement: 10
  of 10. Otherwise only the served latest version is usable, and historical use is limited to periods without
  `revised` versions.
- **S2b, delisted coverage:**
  - Sample: 40 GT-D companies last traded between 1 Jul 2019 and 30 Jun 2026, drawn by `sha256(ISIN + "V3")`,
    excluding V2's 20.
  - Measure: the share with any statement for a period ending before the last trade (by ISIN, then by symbol).
- **C1, coverage by fiscal year:** a 60-company hash sample of GT-B issuers that filed in FY2019-20. Measure the
  share with annual statements for FY2018-19 through FY2024-25.
- **D1–D12, other datasets (each descriptive):** one bounded probe each to record history depth, fields, clocks
  and survivorship.
  - Datasets: index events, market-cap history, price-band hits, F&O ban list, pledge trend, shareholding,
    insider trades, bulk/block deals, corporate actions, delivery trends, security history (BE/BZ series),
    identity (ISIN) history.
  - Each gets a verdict: USABLE-HISTORICAL / USABLE-PROSPECTIVE / NOT-USABLE, plus a licence note (exchange-derived
    data stays internal).

**Decision rule for fundamentals (fixed now):**
- **UNSUITABLE** if R1b < 98% or R2 < 95%.
- **PROSPECTIVE ONLY** if R1b and R2 pass but R3 or R5 fails. Values are captured going forward, available at
  `filed_at` + 1 session.
- **HISTORICAL FY2019+** if R1b, R2, R3 and R5 pass and S2b ≥ 90%.
- **HISTORICAL WITH A SURVIVORSHIP BOUND** if they pass and S2b < 90%. The V2 stress rule applies: report the share
  of missing delisted firm-periods, enter them at the delisting outcome, and a sign flip means INCONCLUSIVE.
- **In every historical case:**
  - the availability clock is `filed_at` + 1 session, never `first_seen_at`, because all history is backfill;
  - features enter the walk-forward only from fields that MATCH in R1b;
  - no look is spent until a pre-registered strategy test uses them.

### V3: result (13 Dec 2026, committed 12:02:27 IST in fe960688): fundamentals **UNSUITABLE** for historical research by the registered rule; other datasets judged individually

**Run.**
- 62 of 20,000 Pro credits used, under the local cap of 1,500.
- The versions route, unknown companies and no-data answers were not charged.
- Raw responses, the request ledger and all scoring stay private (`QuantTermResearch/dalalos-v3-20261213`).
- No DalalOS-served value is reproduced here, because the terms forbid redistribution and the repository is public.

| Test | Result | Rule |
| --- | --- | --- |
| R1a, defect re-check (V2 set) | **0 values changed** since 7 Dec. The L&T FY2025 owners-versus-total defect is **not fixed** | reported |
| R1b, fresh accuracy (25 companies, FY2025-26 consolidated annual, against Upstox) | Gate fields **88 of 99 MATCH, 88.9%**: revenue 23/24, PBT 24/25, net profit 22/25, basic EPS 19/25. Non-gate: other income and total income 22/24 each | ≥ 98%: **FAIL** |
| R2, clocks (28 served of 40 sampled company-periods, against the NSE dissemination archive) | **22 of 28 within ±1 day, 78.6%**. 5 are 2–10 days later (conservative); **1 is 6 days earlier** (look-ahead direction) | ≥ 95%: **FAIL** |
| R3, provenance | `figures_basis as_filed` 28/28 (BSE XBRL 22, NSE XBRL 6). A public source document for 22/28; the NSE XBRL has no public URL | strict "with a source document" 78.6%: FAIL |
| R4, revisions | 119 versions on 28 periods: 28 original, 88 `corrected_reparse`, 3 `revised` (0–3 days after the original). Change classes: 82 reparse, 5 restamp, 2 figures changed, 2 empty filing time. **0 genuine restatements** (≥ 30 days) | restatement handling UNVERIFIED |
| R5, reconstruction | As-filed figures present on **28/28** originals and on every version (`include=figures`) | PASS |
| Backfill | Earliest `first_available_at` 1 Sep 2026; `latency_trusted` false on every version | as V2 |
| S2b, delisted coverage (40 GT-D companies, last traded Jul 2019 – Jun 2026, excluding V2's 20) | **0 of 40** (39 not found by ISIN or symbol, 1 no data) | survivorship-biased by construction |
| C1, coverage (60 companies that filed in FY2019-20) | Known: 42/60. Annual statements FY2018-19 29/60, FY2019-20 33, FY2020-21 35, FY2021-22 40, FY2022-23 39, FY2023-24 40, FY2024-25 41 | descriptive |

**R1b disagreements: 11 gate field-values across 9 companies, none adjudicated.**
- The documents route is empty for 9 of the 10 disputed companies, and no other permitted filing source is reachable.
- Categories:
  - EPS shown to one decimal by Upstox (2, rounding-like);
  - revenue gross versus net of excise (1, definitional);
  - DalalOS's own `attribution_status: failed_reconciliation` (2 companies);
  - large unexplained gaps in PBT, EPS and net profit, including one sign difference.
- Even if every rounding and definitional case resolved in DalalOS's favour, R1b could not reach 98%.

**Decision.** UNSUITABLE (R1b and R2). No DalalOS fundamental field enters the walk-forward or any historical
study.
- **Prospective use is possible but not adopted yet.** It would capture new filings as they appear (live-stored
  versions become `latency_trusted`), with every gate field cross-checked against Upstox and disagreements flagged.
  It is a P1 data-truth item, not now.
- **Other datasets (each judged alone):** see `docs/research/dalalos_v3_acceptance_2026-12-13.md`.
