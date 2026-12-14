# DalalOS Pro: data-provider acceptance report (V3, 13 Dec 2026)

**Question:** can DalalOS Pro (₹699/month) be QuantTerm's trustworthy fundamental and corporate-data foundation?

**Answer:**
- **Historical fundamentals: no.** Accuracy, timestamps and survivorship all fail the pre-registered gates, and every
  historical record is a September 2026 backfill.
- **Several corporate datasets: yes, prospectively,** with short histories.

Protocol registered before testing in `results_register_2026-12.md` (V3, commits 4afc72e7 / 4a56738b). Direct REST
only; no MCP, no LLM. 62 of 20,000 credits used.

## 1. Access and licence

| Item | Finding |
| --- | --- |
| Key | The existing `DALALOS_API_KEY` in the host `.env` (owner-only, git-ignored) has Pro access: `plan_max_history_years 10`, `clipped_by_plan false`. No new key needed |
| Plan | 20,000 REST credits a month (reset on the 1st, IST), 120 requests a minute, 15 concurrent, 10 years of history |
| Credit metering | Charged: answers with data (most 1; ranges cost fiscal years − 1; bulk about 1 per 25 rows). Free: not found, no data, rate-limited, continuation pages, and the versions route as observed |
| Licence | Private research, internal tools and models allowed; retention permanent; no redistribution or public display (Business+ only); exchange-derived data internal; never ground truth for a competing dataset; no bulk requests outside normal API use |
| Registry | `data/source_permissions.py`: `dalalos_api`, PERMITTED, with the use limits above (branch `claude/discovery-audit-20261212`) |

## 2. Fundamentals: measured

| Property | Measured | Gate |
| --- | --- | --- |
| Accuracy against an independent vendor (Upstox), 25 companies, latest fiscal year | 88.9% of 99 gate values | ≥ 98%: FAIL |
| V2 parse defect (L&T FY2025 owners versus total) | unchanged | not fixed |
| Filing time against NSE dissemination (28 periods) | 78.6% within ±1 day; 1 case 6 days early | ≥ 95%: FAIL |
| Provenance | 100% as filed from exchange XBRL; 78.6% with a public document | strict FAIL |
| Point-in-time reconstruction | 100%: every version carries its as-filed figures | PASS |
| Restatements | 0 genuine restatements in 119 versions (88 are re-parses) | UNVERIFIED |
| As-it-happened history | none before 1 Sep 2026 (all backfill) | backtests must use `filed_at` + 1 session, never `first_seen_at` |
| Delisted companies | 0 of 40 (V2: 4 of 20) | survivorship-biased |
| Coverage of FY2019-20 filers | 70% known; FY2018-19 annuals 48%, FY2024-25 68% | thin before FY2022 |

**Can complete original statements be reconstructed from the revision records?**
- **Yes, for the periods DalalOS holds:** every version carries the as-filed figures.
- **But the record is incomplete.** Missing companies (most delisted names, about 30% of FY2019-20 filers) cannot be
  reconstructed. Some fields are known to be wrong (owners versus total).

## 3. Other datasets (each judged alone)

| Dataset | History found | Survivorship | Verdict |
| --- | --- | --- | --- |
| Index membership events (announced and effective dates, document links) | Nifty 50 from Feb 2022 | n/a | USABLE-PROSPECTIVE (+ short history) |
| Daily market cap | from 2 Mar 2024 only | delisted HDFC Ltd not covered | USABLE-PROSPECTIVE only |
| Price-band hits (all series) | from 12 Nov 2023 | not tested | USABLE-PROSPECTIVE (+ about 2 admissible years: Nov 2023 – Oct 2025; Nov 2025 – Nov 2026 is the XS8 holdout) |
| F&O ban list | current day only | n/a | USABLE-PROSPECTIVE (collect daily) |
| Promoter pledge | from Dec 2022 (16 quarters) | not tested | USABLE-PROSPECTIVE (+ short history) |
| Shareholding pattern | at least from Dec 2021 (vendor claims 2018 for about 1,300 companies) | not tested | USABLE-PROSPECTIVE (+ short history) |
| Insider trades | depth not established (365-day windows; test company had no trades) | not tested | NOT NEEDED historically (SEBI-PIT 2015–2019 held) |
| Bulk and block deals | BSE partial from about 2024; NSE unavailable | not tested | USABLE-PROSPECTIVE, limited |
| Corporate actions (with price factors) | from Jul 2017 | not tested | cross-check only (held) |
| Delivery trends | from 2016 | n/a | REDUNDANT (held from 2010) |
| Daily security history, any series | from 2016, including delisted HDFC Ltd to its last day | covers delisted | CANDIDATE to fill the live store's missing BE/BZ sessions; BE/BZ not yet verified |
| Identity (ISIN, former names) history | available | n/a | USABLE utility |

## 4. What this unblocks in the knowledge catalogue

- **Prospectively from Dec 2026:** F&O-ban events (`M-FF-FOBAN`), exact circuit hits (`M-MS-CIRCUIT`), index changes
  (`M-FF-INDEX`), pledge risk (`M-FF-PLEDGE`) and bulk/block deals (`M-DR-BULKDEAL`).
- **With short admissible histories** (discovery only, never the XS8 holdout):
  - circuit hits Nov 2023 – Oct 2025;
  - index events Feb 2022 – Oct 2025;
  - pledge Dec 2022 – Oct 2025.
- **Still blocked:** quality, value, accruals and true earnings surprise (`M-FUN-*`, `M-DR-PEAD`). This needs a
  point-in-time, survivorship-complete fundamentals source; DalalOS is not one.

## 5. Acquisition and update plan (not started; P1 data-truth work, after the current research)

- **No historical bulk acquisition of fundamentals.** It would be paying for data that failed the gates.
- **Prospective collection, estimated 2,500–3,500 credits a month (≤ 18% of the allowance):**

| Item | Frequency | Approx. credits/month |
| --- | --- | --- |
| F&O ban list | daily | ~22 |
| Price-band hits (bulk) | daily | ~50 |
| Bulk/block deals | daily | ~50 |
| Financial filing change feed (saved cursor) | daily | ~60 |
| Financials for each changed filing | on change; about 2,000 per results season | ~700 average |
| Shareholding and pledge for the universe | quarterly, ~2 × 2,000 | ~1,350 average |
| Index events | weekly | ~5 |
| Upstox cross-check of each new filing's gate fields | on change | 0 (Upstox) |

- **Storage:** private, append-only, raw response hash and both clocks per record.
- **Collection runs** under the supervisor's resource governor, off market hours.

## 6. Limitations of this evaluation

- The accuracy reference is a second vendor. Disagreements could not be adjudicated, because no permitted
  original-filing source was reachable (DalalOS's documents route was empty for 9 of 10 disputed companies). Under the
  registered rule they count against DalalOS.
- Samples are small (25 companies for accuracy, 28 periods for clocks, 40 delisted companies, 60 for coverage). The
  failures are large relative to sampling error.
- Survivorship on the non-fundamental datasets was not tested, except market cap (fails) and security history
  (passes on one delisted name).

## 7. Recommendation

- Keep the subscription for **prospective corporate-event collection** only if those datasets are wanted now:
  F&O-ban events, circuit hits, index changes, pledge, bulk/block deals. They are cheap within the allowance.
- Otherwise cancel at period end. Data already retrieved may be kept.
- The point-in-time fundamentals gap remains a **vendor decision** (LSEG Worldscope PIT, CMIE Prowess or S&P, quotes
  pending).
