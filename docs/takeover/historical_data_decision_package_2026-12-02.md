# Owner decision package: reducing the historical-data bottleneck (2 Dec 2026)

**Why it matters, in numbers.** The power study (`docs/research/power_study_2026-12-02.md`)
shows how long the prospective route takes. Even the best valid design
(factor-neutral IC) has only about 57% power for an IC of 0.03 after 3 years
of forward data. A decade of legitimately licensed, point-in-time history
gives about 40 non-overlapping 60-session formations per signal, enough for
roughly 80% or better power at that IC. It would be spent as **one
pre-registered, ledgered historical look per hypothesis**, not repeated
searching. That is the research value of better data: years of waiting
replaced by a few authorised looks.

**What we need, and what we lack today:**

| Need | Have (permitted) | Missing |
| --- | --- | --- |
| Original (as-first-published) financial statements | Upstox: latest 4 periods, no publication time | History, publication timestamps, originals vs restatements |
| Publication timestamps | NSE results dissemination clocks held (D2: frozen, no new analysis) | A permitted source |
| Delisted securities | — (Upstox master lists current instruments only) | Survivorship-aware prices |
| Historical index membership | — | Nifty 500 / 200 membership history |
| Corporate actions | Upstox: ~12 months, dated | Deep history |
| Dated news and events | Upstox news: 7 days, from the news gate onward | History |

## Options, verified as far as public pages allow (2 Dec)

| # | Source | What it offers (verified) | Cost (verified / not) | Permissions and limits | Research value |
| --- | --- | --- | --- | --- | --- |
| 1 | **NSE research data-sharing policy** (SEBI circular of 20 Dec 2024; NSE "Data list under the NSE Data Sharing Policy for Research and Analysis", 28 Jul 2025, read in full) | **Freely available basket:** bhavcopy archives, security-wise OHLC, bulk/block deals, historical index data, FII/DII activity, **financial results (annual and quarterly), shareholding pattern (quarterly), corporate announcements, corporate actions, financial results calendar**, primary-market data incl. delistings. **Chargeable "voluminous" basket (> 2 GB):** historical EOD data, corporate data (fundamentals, announcements, shareholding, corporate actions), historical securities master, tick data | Free basket: free. Voluminous basket: "at cost" (amount not stated) | **For non-commercial academic research.** Whether a private individual's research for their own trading qualifies is **not stated**; it must be asked, not assumed. Automated collection from nseindia.com remains governed by NSE's terms (D2) | **Highest**, if eligible: original filings with dissemination times, shareholding, corporate actions, delisting events, and index history. That closes almost every gap |
| 2 | NSE Data & Analytics subscriptions | EOD corporate data (fundamentals, announcements, shareholding) by SFTP after 20:00 IST; historical EOD products | **₹5,00,000 a year** (domestic, per site) for EOD Corporate Data, per NSE's subscription page and its March 2026 domestic price file (search result; the PDF itself was not machine-readable here). Historical EOD price products: ask marketdata@nse.co.in | Licensed internal use; redistribution needs written consent | High, but **five times the approved ₹1 lakh account per year**: not economic at today's capital |
| 3 | CMIE Prowess dx | Financials since 1990; 50,000+ companies (listed and unlisted); built for bulk academic download | Not public; institutional subscriptions | Academic/institutional licence; delisted coverage and as-first-reported vs restated **not stated** in the guides read | High for financial history (it powers the IIMA factor library); PIT-ness unverified |
| 4 | ACE Equity (Accord Fintech), Capitaline | 30,000–40,000 companies, 15+ years of financials and prices | Not public | Institutional; PIT not stated | Medium–high; PIT unverified |
| 5 | **EODHD** (API) | 940 delisted NSE symbols listed; fundamentals for non-US from about 2000; fundamentals for delisted codes via the same endpoint | **$59.99/month** (fundamentals plan, personal use; list price on a cached page) | Personal licence; NSE fundamentals' depth and **whether they are as-originally-reported are not stated** (likely restated); ticker-reuse hazard documented by the vendor | Medium: survivorship-aware **prices** for price-family research; fundamentals probably not point-in-time |
| 6 | BSE corporate data | XML/XBRL corporate announcements; licensed via Deutsche Börse for international customers | Not public; one anecdote "₹9 lakh + GST" (unverified) | Licensed | Similar to option 2, likely as costly |
| 7 | NSE Indices constituent history | End-of-day index constituent data by subscription (indices@nse.co.in) | Not public | Licensed | Needed for survivorship-aware universes |
| 8 | Upstox (already permitted) | Years of daily candles for **currently listed** instruments; 12 months of corporate actions; latest-4-period fundamentals | Free with the account | Permitted for private storage | Low for evaluation (survivorship-biased), useful for **features** and redundancy studies only |
| 9 | IIMA four-factor library | Market, SMB, HML, WML daily since 1993, survivorship-bias-adjusted | Free with citation | Factor returns only; history restated each release | Attribution and priors only |

## Recommendation (no purchase, no acquisition; each step needs your words)

1. **Ask NSE (one email, by you): does non-commercial research by a private
   individual, not tied to an academic institution, qualify for the research
   data basket, and on what terms?** If yes, option 1 resolves most of D2's
   research use legitimately and cheaply. This is the single most valuable
   question available. (A draft can be prepared on request.)
2. **If you have an academic affiliation** (or would collaborate with one),
   Prowess dx through that institution is the strongest point-in-time
   history. Confirm with CMIE whether annual-report values are stored as first
   published.
3. **Optional, low cost: a one-month EODHD trial ($60)**, used only to
   *verify* its NSE delisted coverage, history depth and whether its
   fundamentals are restated, before anything is built on it. Survivorship-aware
   prices alone would let price-family hypotheses (low risk, R2c) get one
   pre-registered historical look. Needs your approval as a purchase.
4. **Do not buy** NSE or BSE corporate data subscriptions at ₹5–9 lakh a year
   while the account is ₹1 lakh. The research value does not justify five to
   nine times the capital per year.
5. Meanwhile, prospective collection compounds. Fundamentals start at the
   7 Dec gate, and every month adds history that no vendor can backdate.

**What this package does not do:** no data was acquired, no restricted
archive was opened, and the held NSE files remain frozen under D2.

Sources read on 2 Dec 2026: NSE data-sharing data list (PDF, 28 Jul 2025);
NSE corporate-data and EOD-historical subscription pages (via search
results); EODHD pricing page and delisted-data documentation; IIM library
guides to CMIE Prowess dx, ACE Equity and Capitaline; NSE Indices data
subscription page; BSE market-data products page.
