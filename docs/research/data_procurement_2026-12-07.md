# Fundamentals data procurement: evaluation and recommendation (7 Dec 2026)

**Owner directive (7 Dec).** We will pay for reliable professional data. Evaluate CMIE Prowess (ProwessDx),
LSEG Worldscope Point-in-Time, S&P Compustat Global Snapshot, Capitaline, DalalOS and licensed NSE/BSE corporate
data. Separate one-time historical purchases from recurring subscriptions. Ask for India-only and individual
pricing. Purchase nothing without approval. Live trading stays HARD-LOCKED.

**Requirement.**
- Indian listed equities, FY2013-14 to 2026.
- Figures as first published, with announcement timestamps.
- Restatements kept as history, not overwritten.
- Delisted companies and corporate actions.
- Machine-readable bulk delivery.
- A licence for private research, local retention, ML and the owner's own automated trading.

**Status.** Desk research on vendors' own published documents is complete. Enquiries are drafted in Gmail for
the owner to review and send; nothing has been sent or bought. Sources are listed at the end; private copies and
sha256 hashes are in `QuantTermResearch/procurement-20261207`.

## Bottom line

1. **No vendor has published the facts that decide this purchase for India.** Those facts are India coverage by
   year, how restatements are handled, and the price.
   - Only **LSEG Worldscope Point-in-Time** documents a genuine point-in-time history across the whole period:
     global daily point dates since August 2006, 45,300 inactive companies.
   - **CMIE Prowess** has the deepest India coverage: since 1990, listed and delisted companies, corporate
     actions, total returns. Its point-in-time history depends on its "vintages", whose depth is undocumented.
2. **Two candidates are out:**
   - BharatStock: V1b, unsuitable by the registered rule.
   - Capitaline: no point-in-time evidence, and its standard terms say "no data can be lifted".
3. **DalalOS is the best cheap prospective layer, not a historical source.**
   - For: versioned filings with exchange and capture timestamps, and permissive terms (internal models,
     retention after cancelling).
   - Against: results history starts in FY2018-19 (about 1,500 companies; about 3,900 from FY2021-22), no
     delisted handling, and a 10-year maximum look-back.
4. **Exchange data is the authoritative first-release source.**
   - NSE's EOD Corporate Data costs ₹5,00,000 a year + GST.
   - BSE holds historical corporate data from 2006.
   - Either one gives the true announcement clock and resolves the D2 licensing question properly. But it is raw
     filings: standardising it is our engineering, the work the owner wants to stop.

**Recommendation:** get quotes and samples from LSEG, CMIE, S&P and NSE in parallel. Accept a vendor only after
its sample passes the registered V1b test. Buy the cheapest one that passes.

## Evidence by vendor

| Vendor / product | Point-in-time, as published | India 2013+ coverage | Delisted | Corporate actions | Bulk / API | Licence for private research, ML, own trading | Published price |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LSEG Worldscope Point-in-Time** | **Documented.** Point dates monthly 1992–99, weekly 1999–2006, daily since Aug 2006; the point date is when a value entered or changed in the feed (vendor capture, not the exchange timestamp) | India is a covered market; count not published | 45,300 inactive companies globally | Separate LSEG content | Quantitative Analytics FTP, QA Direct, WRDS | Enterprise licence; terms not published | Not published: quote |
| **CMIE Prowess** (commercial) / **Prowess dx** (academic) | **Partial.** Database delivered as dated "vintages" (snapshots); Prowess dx released vintages in Mar 2025, Sep 2025, Dec 2025, Mar 2026 and Sep 2026; "trace-back to original values" (secondary source). Vintage history and announcement dates undocumented | Over 40,000 companies (listed and unlisted), time series since 1990; quarterly results for listed companies | "No deliberate survival bias" | Yes, with daily total returns | Prowess dx: bulk text download; Prowess: Extract Data API and Excel add-in | **Prowess dx is "specially designed for academia"**, so a commercial Prowess licence is needed for trading use | Not on CMIE's site. Reported in our 30 Nov and 2 Dec notes from CMIE price notices (not re-verified 7 Dec): Prowess ₹2,35,000–2,50,000 a year (₹2.7 lakh from 1 Jan 2027); Prowess dx USD 4,350 a year |
| **S&P Compustat Global + Snapshot** | Snapshot (point-in-time) is documented for North America since 1987; the Xpressfeed guide names Snapshot North America and Global packages, but no global or India start date is published | Coverage starts at different dates by country; India not published | Includes inactive companies | Yes | Xpressfeed, Snowflake, Databricks | Enterprise licence | Not published: quote. S&P refused our automated download (403); not retried |
| **NSE Data & Analytics, Corporate Data** | **First-release source.** Exchange filings: results, announcements, corporate actions, results calendar. Whether revisions are kept as versions: ask | All NSE-listed; depth by year: ask | Exchange record | Yes | Data feed | Licensed internal use; SEBI's research data policy is for non-commercial academic use, so our use likely needs the commercial licence | **₹5,00,000 a year (EOD Corporate Data)**; ₹10,60,000 (real-time Corporate Data); + GST; +50% per extra delivery channel (domestic tariff, effective 1 Apr 2026). International real-time Corporate Data: USD 17,500 a year |
| **BSE corporate data** | First-release source. Historical results, shareholding and corporate actions from 2006 | All BSE-listed | Exchange record | Yes | Data feed | Licensed internal use | Not in the public 2024 tariff sheet: quote |
| **DalalOS** | **Versioned prospectively:** `original` / `revised` / `corrected_reparse`, with `filed_at` (exchange, IST), `first_seen_at`, `announced_at`. A revision is recorded only when the company re-files that period | Annual results from FY2018-19 for about 1,500 companies; from FY2021-22 for about 3,900 of 5,600. **Nothing before FY2018-19** | Not covered (no delisting concept in the API schema) | Yes (5-year default window) | REST and MCP; change feed with non-expiring cursors | **Permissive:** internal research and models allowed; raw responses may be kept locally with no expiry, also after cancelling; no redistribution | Free (50 REST credits a month, 3 years of history); Plus ₹199; **Pro ₹699**; Business ₹2,499; Business+ ₹4,999 a month (taxes included) |
| **Capitaline** | No point-in-time or restatement policy published; standardised from annual reports | 35,000–55,000 companies (sources differ) | Not stated | Yes | Online application; data feed products exist | **Restrictive:** "No data can be lifted and used in any form"; subscriber's own use only | ₹1,50,000 a year single user, list price (CFA Society India offer document; ₹15,000 for CFA members' personal use only) |
| **BharatStock** | **No.** "The values we hold today … not the numbers as first published" | Sparse annual P&L before FY2022-23 | "Being added" | Yes | REST | — | (₹1,500 a month Developer plan) |

**BharatStock (V1b, registered rule): UNSUITABLE.** Its profit before tax is not the filed figure: it is taken
before exceptional items, and on ITC also before the associates' share. Details are in the results register, V1b.

## Ranking

1. **LSEG Worldscope Point-in-Time.** It is the only product with documented as-of history covering 2013–2026,
   including inactive companies, so it is the most likely to pass the test unchanged.
   - Risks: India depth is unknown, and the point date is LSEG's capture date, which may lag announcements for
     small caps (the NSE/BSE announcement dates can tighten it).
   - Probably the most expensive. Retention after termination must be negotiated.
2. **CMIE Prowess (commercial licence).** The best India data: delisted companies, corporate actions, total
   returns, quarterly results since 1990, and bulk extraction.
   - It qualifies as point-in-time only if CMIE confirms historical vintages back to 2013 (or retained
     first-published figures) and announcement dates.
   - Reportedly about ₹2.35–2.7 lakh a year, far cheaper than the global vendors. **Prowess dx's academic licence does not fit trading use**; the
     enquiry asks for the commercial terms.
3. **S&P Compustat Global + Snapshot.** Point-in-time is documented only for North America; the India Snapshot
   start year is unknown. Consider it only if its quote and sample beat LSEG.
4. **NSE licensed Corporate Data (with BSE as the history and second source).** It is the only source of the true
   announcement timestamp, and the legitimate route out of D2. It costs ₹5.9 lakh a year with GST, and it is raw:
   it complements a standardised vendor, it does not replace one.
5. **DalalOS Pro.** A low-cost prospective capture layer (versions + timestamps + good licence) and a cross-check
   for 2019 onwards. It cannot serve 2013–2018 or delisted companies.
6. **Capitaline.** Not recommended: no point-in-time evidence, and the licence forbids lifting data.

Not on the owner's list, from our 2 Dec notes: **Tapetide** Pro+ (₹10,788 a year) has an `available_from` date per
period, but offers no programmatic access on its free plan, so it cannot be tested before purchase.

## Cost

| Item | Type | Cost | Status |
| --- | --- | --- | --- |
| NSE EOD Corporate Data | Recurring, a year | ₹5,00,000 + 18% GST = **₹5,90,000** | Published tariff; one-time historical purchase price asked |
| NSE real-time Corporate Data | Recurring, a year | ₹10,60,000 + GST | Published; not needed (EOD suffices) |
| DalalOS Pro | Recurring, a month | **₹699** (annual billing 16% cheaper), taxes included | Published |
| Capitaline (single user) | Recurring, a year | ₹1,50,000 + GST | List price; not recommended |
| LSEG Worldscope Point-in-Time | One-time and recurring | — | **Quote requested** (form text drafted) |
| CMIE Prowess (commercial) | Recurring, a year | ₹2.35–2.7 lakh, reported, plus GST | **Quote requested** (drafted), including a one-time historical price and vintage depth |
| S&P Compustat Global Snapshot | One-time and recurring | — | **Quote requested** (form text drafted) |
| BSE historical corporate data | One-time and recurring | — | **Quote requested** (drafted) |

The total cost cannot be stated honestly until the four quotes arrive. The decision needs: the price of one
point-in-time vendor (LSEG, or CMIE if its vintages qualify), plus optionally ₹5.9 lakh a year for NSE
timestamps, plus optionally DalalOS at ₹8.4k a year.

## How the purchase will be verified (no new architecture)

Each vendor's sample is judged by the **registered V1b protocol** (results register):
- `filed_date` within ±1 day;
- ≥ 98% of field-periods match the first release;
- ≥ 90% first release on at least 5 restated field-periods;
- documented coverage including delisted companies.

The first-release reference documents already held (L&T, ITC, Sun Pharma; private) are reused, so no new manual
PDF work is needed. The enquiries ask each vendor for samples that include delisted companies and known
restatements, so test (3) can finally be observed. A purchased dataset enters the existing walk-forward only
through its point-in-time dates, plus one session.

## Owner actions

1. **Review and send the drafts** (Gmail): CMIE (VP Sales, from CMIE's contact page), NSE
   (marketdata@nse.co.in), BSE (datafeed@bseindia.com) and DalalOS (hello@dalalos.in). Paste the LSEG and S&P
   texts into their contact forms. Capitaline: an address is needed, and the evaluation does not recommend it.
2. **DalalOS free test.** It needs an account in the owner's name: no card, 50 REST credits a month, 3 years of
   history. If the key is put in `.env` as `DALALOS_API_KEY`, the test uses about 10 credits. It compares filing
   versions for L&T, ITC and Sun Pharma with the held first-release references, and checks the PBT definition and
   `filed_at`.
3. **No purchase** until a sample passes. DalalOS Pro (₹699 a month) is the only item worth starting before the
   quotes arrive, and only with the owner's explicit approval.

## Sources (vendors' own documents unless noted)

- NSE domestic pricing, effective 1 Apr 2026: https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_Domestic_clients_20260309171343.pdf
- NSE international pricing: https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_International_clients_20260309171502.pdf
- NSE data list under the SEBI research data-sharing policy: https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Data%20list%20under%20NSE%20Data%20Sharing%20Policy%20for%20Research%20and%20Analysis_20250728.pdf
- BSE market data products: https://www.bseindia.com/market_data_products.html?flag=eod
- BSE tariff, Oct 2024: https://bseindia.com/downloads1/Information_Products_Pricing_Sheet_Equity_October_1_2024.pdf
- LSEG data for quant research brochure (Worldscope point-in-time point dates):
  https://www.lseg.com/content/dam/data-analytics/en_us/documents/brochures/lseg-data-for-quant-research-brochure.pdf
- LSEG Worldscope Fundamentals: https://www.lseg.com/en/data-analytics/financial-data/company-data/fundamentals-data/worldscope-fundamentals
- S&P Compustat Financials (point-in-time: North America only): https://marketplace.spglobal.com/en/datasets/compustat-fundamentals-(8)
- S&P Xpressfeed user guide (Snapshot North America and Global packages; third-party host): https://w3.loibl.com/uni/xf_understanding_the_data.pdf
- CMIE Prowess dx: https://prowessdx.cmie.com/
- CMIE vintages (IIM user guide): https://iimidr.ac.in/wp-content/uploads/2025/10/User-Guide-CMIE-Prowessdx.pdf
- Capitaline CFA Society India offer: https://cfasocietyindia.org/wp-content/uploads/Media-Uploads-Membership/Member-offers/Member-Offer-Document_for-Society_Capitalin2.pdf
- DalalOS pricing: https://dalalos.in/pricing
- DalalOS terms: https://dalalos.in/terms
- DalalOS coverage: https://dalalos.in/docs/coverage
- DalalOS revisions: https://dalalos.in/docs/changes-and-revisions
- DalalOS OpenAPI: https://mcp.dalalos.in/v1/openapi.json
- BharatStock: results register V1 and V1b (`docs/research/results_register_2026-12.md`)

## Strategy update (owner, 7 Dec ~19:50 IST): minimum sufficient dataset at reasonable cost

The 2013 start is relaxed for initial research. Integrity, point-in-time accuracy and licensing are not.

1. **Cheapest credible path first: DalalOS from FY2018-19, judged by the registered V2 protocol** (results
   register).
   - Survivorship exposure is measured: at least about 12% of names alive since April 2018 have since been
     delisted, including large merger targets. So DalalOS is acceptable for historical research only if it
     holds delisted companies' pre-delisting statements (S2 ≥ 90%). Otherwise results carry a survivorship
     bound and a stress test.
   - Revision limits are tested on the held first-release documents (R1–R4).
   - The free plan covers about 3 years. One paid month (₹699, owner approval) would verify the FY2019–FY2023
     coverage counts.
2. **Institutional quotes ask for one-time historical bulk purchases first,** with perpetual local retention, for
   FY2018-19 onwards and FY2013-14 onwards. They also ask for individual-researcher pricing and a representative
   sample of active, delisted and restated companies.
   - **Sent 7 Dec ~19:56 IST** (Gmail, from the owner's account): CMIE (VP Sales), NSE Data & Analytics
     (marketdata@nse.co.in), BSE (datafeed@bseindia.com), DalalOS (hello@dalalos.in).
   - **Need the owner's details on a web form** (drafts ready): LSEG (India sales line +91 22 6180 7525) and S&P
     Global Market Intelligence.
   - Capitaline is not approached (not recommended).
   - BharatStock was asked on 7 Dec and has not replied.
3. **Acceptance:** every vendor sample is judged by the same registered rules (V1b/V2) before any purchase. A
   purchase is the cheapest dataset that passes, and only with the owner's approval.
4. **Nothing waits on this.** Paper trading, the walk-forward, the learning ON vs OFF test and performance work
   continue on the existing price-based pipeline. Fundamentals enter only after a dataset passes.

## Update, 7 Dec ~20:30 IST: two cheap sources tested, one vendor reply

**DalalOS (V2): UNSUITABLE by its registered rule.** Results register, V2.
- First release R1 is 52 of 54; one filing was mis-parsed. Delisted coverage is 4 of 20.
- History is a September 2026 backfill, with no announcement timestamps.

**BharatStock replied on 7 Dec** (support email, summarised):
- **Coverage:** profit-and-loss coverage from FY2013-14, but on about 1,000–1,600 companies a year until FY2017-18,
  then about 3,100–5,000. The balance sheet is mostly from FY2022-23 and the cash flow from FY2021-22.
- **Delisted companies:** 407 held, 368 of them with financials. The vendor says this is "a small part" of the
  companies that left the market, that no year is complete, and that a backtest over its universe is not free of
  survivorship bias.
- **Values and versions:** one value per period, taken from that period's own filing (later comparatives are not
  applied). Same-period re-filings and corrections are applied in place, with no version history and no
  changed-on date.
- **Licence:** training a model needs a separate written Model Training Licence. The Developer plan covers
  backtesting and evaluation only.
- None of this changes V1/V1b. It confirms that test (4) is not evidenced.

**What the two cheap tests established:**
- Both cheap API vendors take each period's value from that period's own filing, which is the right
  point-in-time construction. Neither, however, holds delisted companies.
- Survivorship is therefore the binding constraint. At least about 12% of NSE names alive since April 2018 have
  since disappeared, including large merger targets.
- The minimum sufficient dataset must include delisted companies. Among the candidates, only **CMIE Prowess**
  ("no deliberate survival bias") and **LSEG Worldscope** (45,300 inactive companies) claim that.
- Exchange corporate data (NSE/BSE) covers delisted companies by construction, but is raw filings.
- The CMIE, NSE and BSE quotes and samples (requested 7 Dec) are therefore what decides the purchase. Cheaper
  sources cannot fix survivorship.
