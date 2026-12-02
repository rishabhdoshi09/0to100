# Point-in-time Indian financial statements: sources at schema and licence level (2 Dec 2026)

**Question (owner priority 1).** Is there an affordable, legitimate source of historical financial statements for
NSE/BSE companies that is usable without look-ahead, so fundamental candidates can be studied on history instead
of waiting years for prospective snapshots?

**Method.** Each vendor's own reference, pricing and terms pages, read on 2 Dec 2026 (plain GETs; nothing sent
about this project). Private copies with SHA-256 hashes: `/Users/apple/QuantTermResearch/source-terms-20261202`.
No account was created, nothing was bought, no correspondence was sent. This answers the ChatGPT audit's
QT-DATA-01 at schema and licence level.

## What "point-in-time" has to mean here

1. **Release date per period**: when each period's results first became public (features may use a period only
   after it).
2. **Values as released**, not later restatements (a restated prior year must not leak into an earlier formation).
3. **Delisted companies** retained (no survivorship bias).
4. **Licence** covering private storage, backtesting and signal evaluation for personal trading, and ideally a
   privately trained statistical model.

No affordable source found meets (2) with stored vintages; the best ones meet (1), (3) and (4) and serve each
period's own as-filed figures, which limits (2) to corrections and re-filings.

## Sources

| Source | Release date per period | Values | History / coverage | Licence for private research + trading | Price | Verify free? |
| --- | --- | --- | --- | --- | --- | --- |
| **BharatStock** (bharatstockapi.com) | **`filed_date`**: "the date the period's results were first filed with the exchange... A later revised or re-filed copy of the same results does not move it"; `as_of` filter | Current best-known values "including any later corrections, not a snapshot of what was first published"; EPS "as filed for that period"; `basis_changed` flags consolidated/standalone switches; `consolidation_type` per row; bank/NBFC/insurer formats; half-yearly filers flagged (`filed_period_days`) | NSE + BSE, delisted retained ("keep their historical record"); financials back to at least 2013 (examples in its changelog); 11+ years of prices | **Developer plan and above**: "personal, internal model evaluation, validation, backtesting, and statistical research... generating forward-return labels... granted by default"; private copies may be kept after lapse. A separate Model Training License covers models "that you distribute, license, sell, or embed in a product" (ambiguous for a privately trained model) | Developer **₹1,500/month** (8,000 requests/day); Free 60/day, 1 year | **Yes**: free key, 60 requests/day, 1 year of history (schema only) |
| **Tapetide** (tapetide.com) | `available_from` per period ("the date it became public"); index membership and identifiers on a date | Not stated (as released or restated) | ~8,000 NSE/BSE stocks; depth not stated | Pro+ "for personal use"; full terms not yet read | Pro+ **₹1,499/month or ₹10,788/year** | No: no programmatic access on Free; paid plans non-refundable |
| **EODHD** | `filing_date` field per yearly/quarterly entry (population for India unverified) | **Not versioned**: "A correction overwrites the existing record, and change timestamps are not stored" | Non-US fundamentals "from 2000"; India **not named** for fundamentals; delisted flag exists | Non-professional users "permitted to store, manipulate, and analyze the data" for "their own personal investment activities" | Fundamentals **$59.99/month** (excludes prices; 10 calls per request) | No: demo key is US-only |
| Global Datafeeds | `GetFinancialResults`, `FinResultPeriod`, results calendar endpoints exist | Not stated | Not stated | Not read | Not published | No |
| IndianAPI.in, TrueData Corporate Data API | Not stated | Not stated | Not stated | Not read | ₹399–3,999/month (IndianAPI.in); TrueData on request | IndianAPI.in free tier |
| CMIE Prowess | (CMIE's standard: since 1990) | Curated; as-reported vintages not confirmed | Best in India | Institutional framing | Prowess **₹2,35,000/yr**; Prowess_dx **USD 4,350/yr** | No |
| NSE corporate data | Official | Official | Official | NSE's research data-sharing policy excludes trading/profit use | EOD corporate data **₹5,00,000/yr** | No |
| Upstox fundamentals (already integrated) | None (latest 4 periods, no dates) | As observed at each snapshot | Current constituents only | Permitted (private storage) | Free | Already verified (pilot, 30 Nov) |

Sources: bharatstockapi.com (`/`, `/reference`, `/terms`); eodhd.com (fundamentals page, `/help/methodology`,
`/help/plans`, terms and conditions); tapetide.com comparison page (vendor-written, so its self-description is
marketing; its notes on others were cross-checked where possible); docs.globaldatafeeds.in; CMIE price notices;
NSE data policy as cited in the ChatGPT audit.

## Assessment

- **BharatStock is the only source that is both affordable and verifiable before paying**, with the fields
  point-in-time work needs (original `filed_date`, as-filed per-period values, consolidation basis, delisted
  history) and a licence that explicitly allows personal backtesting and signal evaluation on Developer.
- **Its two open questions** are (a) upstream rights: it sources financials "from public statutory and regulatory
  disclosures" and does not claim an exchange licence for them (prices are "Exchange Data", licensed only for
  internal use); and (b) whether "current best-known values" ever replace a period's as-filed figures with a later
  restated comparative. (b) can be tested; (a) is the owner's legal judgement.
- **Tapetide** has the right field (`available_from`) and a lower annual price, but cannot be verified without a
  non-refundable purchase, and its terms are not yet read.
- **EODHD** is legitimate but unversioned, India coverage is unconfirmed, and it cannot be tested for India free.
- **No affordable source stores original vintages.** The mitigation is design, not data: use each period only
  after its `filed_date` (plus a lag), prefer each period's own as-filed figures, use within-filing comparisons
  (the latest pair restated together), and measure the restatement rate directly (below).

## Verification protocol (free tier; needs the owner to create a key)

Run only with a free key the owner creates; 60 requests/day; nothing is bought.

1. **Schema**: for 20 names across sectors (banks, NBFCs, insurers, industrials, a December year-end MNC, a
   half-yearly filer, a recently delisted name), confirm the fields above exist and how often `filed_date` is null.
2. **Release dates**: compare `filed_date` with the results-dissemination clocks already held (`research/events`,
   H-EAR-01) for the overlapping year and report the agreement rate, **only if the owner's D2 decision permits
   using those held NSE inputs**; otherwise check a sample against the companies' own BSE announcement dates by
   hand.
3. **Restatement leakage**: compare the vendor's last-year quarterly values with the Upstox as-observed snapshots
   held since 30 Nov (`upstox-fundamentals-pilot-20261130`) for the same periods; count differences beyond
   rounding (counts only; the repository is public).
4. **Decision rule** (stated before running): proceed only if `filed_date` is populated for at least 90% of
   periods, agrees with the reference release date within one session for at least 95% (where step 2 ran), and fewer than 2% of
   periods differ from the as-observed values beyond rounding.

## Recommended path (owner decision D-PIT-1)

1. Owner creates a BharatStock free key (an account in the owner's name, so not something I do).
2. I run the verification protocol (one or two days of the free quota).
3. If it passes: **one month of Developer (₹1,500)** to pull the full history once (about 2,000 listed and
   delisted names × quarterly and annual pages is roughly 5,000–8,000 requests, one day at 8,000/day); the terms
   allow keeping the private copy after the month ends. Optional written confirmation from the vendor that a
   privately trained statistical model is "internal use" (a draft question is below; not sent).
4. Then the fundamental candidates (QF1–QF7, SW1) can be evaluated on 2013–2026 history with release-date
   discipline, as **historical exploratory evidence**, while the prospective confirmatory test runs unchanged.

**Draft question to the vendor (not sent; owner's choice):** "On the Developer plan, may I train a statistical
or machine-learning model on the financials for my own private trading only, never distributed, licensed,
sold or embedded in any product? And do the financials of a period ever take values from a later filing's
restated comparative, or always from that period's own filing (plus your parsing corrections)?"

## Not recommended

- NSE's research data-sharing route: its policy excludes trading/profit use.
- Scrapers of Screener.in, Tickertape or exchange sites: no licence, and exchange terms prohibit automated
  collection.
- Buying EODHD or Tapetide before a free verification is possible.
