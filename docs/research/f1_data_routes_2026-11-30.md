# F1 · A legitimate, affordable data route for QuantTerm (30 Nov 2026)

## How this was established

**Evidence:** every page relied on was read on 30 Nov and preserved with
SHA-256 in `/Users/apple/QuantTermResearch/source-terms-20261130b/`
(`SHA256SUMS`). The earlier NSE Terms-of-Use evidence is in
`Expansion/QuantTermResearch/source-terms-20261130/`.

**Labelling:** a fact is marked **[verified]** only when it was read verbatim on
the provider's own page. A **[reported]** fact comes from a provider page that
was read only partly, or from a secondary source.

**Nothing was bought, subscribed to or signed up for.** One ordinary request was
made per policy page.

## The decisive facts

1. **NSE research-data route: not available for personal trading research.**
   - [verified] NSE's Data for Research page: "Data provided for research
     purposes is **strictly limited to academic and non-commercial use**." It
     serves "approved research projects" under SEBI's 20 Dec 2024 policy.
   - [reported] That policy covers accredited academic institutions.
   - Applying for personal trading research would misrepresent the purpose, so
     **route (a) is closed.**
2. **NSE's own website forbids automated collection, but invites RSS.**
   - [verified] The Terms of Use: "User is prohibited to conduct any systematic
     or automated data collection activities (including scraping…)".
   - [verified] The RSS page: "RSS subscriptions enable users to
     **automatically receive** content that frequently changes… By
     **automatically retrieving** updates…".
   - **Feeds** [verified]: 23 of them, including `Financial_Results`,
     `Integrated_Filing_Financials`, `Corporate_action`, `InsiderTrading`,
     `Board_Meetings`, `Shareholding_Pattern`, `Online_announcements`,
     `Sast_Regulation29` and `Sast_Regulation31`.
   - **Item contents** [verified]: company, period, basis, audited status and a
     `pubDate` timestamp (for example `03-Nov-2026 10:29:23`), with a link to
     the listing page. **There are no financial values.**
3. **The licensed NSE route is priced out.**
   - [verified] NSE Data & Analytics tariff, effective 1 Apr 2026: "EOD
     Corporate Data … **5,00,000** (INR per annum per site)", plus taxes.
   - [reported] CMIE Prowess costs ₹2.5 lakh (₹2.7 lakh from 1 Jan 2027). It is
     standardised data, with no stated vintage or first-release values.
4. **Upstox explicitly permits exactly what QuantTerm's research needs**, for
   private use.
   - [verified, `upstox_api_usage_policy.html`]: "You do not need a separate NSE,
     BSE or exchange market data licence for private use through Upstox APIs."
   - Allowed, "For your own private use only":
     - "Store market data locally, including bid and ask depth";
     - "Keep raw and normalised data long term" ("No retention limit");
     - "Use stored data for backtesting, ML research…";
     - "Paper trade with virtual capital".
   - Not allowed: redistribution, and showing the data to other users.
   - **Cost and history** [reported]: "The standard plan costs nothing". Daily
     candles go back to **January 2000**; minute candles from January 2022.
   - **Limits** [reported]: 50 requests/s, 500/min, 2,000 per 30 min. An Upstox
     account is required.
5. **Kite Connect is fine for live use but restricts permanent databases.**
   - **Cost** [verified]: ₹500/month including historical candles
     (zerodha.com/products/api).
   - **Storage** [verified], Kite terms §4(b): "Unless expressly permitted by
     Zerodha … you will not… **build databases, or otherwise create permanent
     copies** of such content".
   - **Automation** [verified], §2(e): "not meant for placing fully automated
     trades".
   - **Limits** [reported]: historical 3 requests/s, quote 1 request/s.
   - **Consequence:** the desk's live quotes and charts on Kite are fine. A
     permanent research price database built from Kite needs Zerodha's express
     permission.

## Source matrix

**Abbreviations:** PIT = point in time; CA = corporate actions. "Personal
trading / research" means the use is permitted for the owner's own trading and
quantitative research.

| Source | Historical prices | First-release financials + clock | CA | Announcements / insider | Automation allowed | Retention / backup | Personal trading / research | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Upstox API (standard)** | Daily since 2000, minute since 2022 [reported]; delisted equities: not stated; CA adjustment: not stated (to test) | Income statement by ISIN, annual/quarterly; **no publication date, first-release not stated** → not PIT-qualified | Not stated | No | **Yes** (the API) | **Yes**, no retention limit, private [verified] | **Yes**, private [verified] | **₹0** + an Upstox account |
| **Kite Connect** | "Spanning back several years"; expired tokens unavailable [verified]; CA adjustment not stated | No | No | No | Yes (the API) | **No permanent database** unless Zerodha permits [verified] | Personal trading yes [verified]; research storage restricted | ₹500/month (in use) |
| **NSE website / API** (current collector and desk) | Bhavcopy since 2010, content-dated | Original XBRL from about 2018, dissemination clock | Yes | Yes | **No** [verified ToU] | Personal download allowed by the copyright clause [verified earlier]; automated storage not | Unresolved | Free |
| **NSE RSS feeds** | No | **Clock + metadata only**, no values | Notices | Yes (announcements, insider, SAST, board meetings, results) | **Yes, invited** [verified] | Not stated | Not stated | Free |
| **NSE EOD Corporate Data (licensed)** | No | Licensed corporate data | Yes | Yes | Yes (licensed) | Per licence | Per licence | **₹5,00,000/yr + tax** [verified] |
| **NSE research data** | — | — | — | — | — | — | **Academic, non-commercial only** [verified] | — |
| **TrueData** | Charts API: 1-min, 5-min and EOD [reported] | "6+ years of standardized financial data"; first-release and clock not stated | Not stated | Announcements, SAST, insider [reported] | Yes (API) | Not stated | "Personal / Proprietary Algo Trading… and Analysis" [reported] | API: on application. Says it is an authorised NSE/BSE/MCX vendor [reported] |
| **BharatStock** | EOD 10–11 years from bhavcopy; delisted kept; rename continuity; split/bonus factor [reported] | As-filed XBRL, but "**the values we hold today… including any later corrections, not a snapshot of what was first published**" [reported]; `filed_date` is a date only → **fails first release** | Yes | Insider, shareholding | Yes | Internal use including backtesting [verified]; internal stores need not be cleared after lapse [reported] | Backtesting yes [verified]; personal trading not stated | ₹500–₹5,000/month [reported]; **no exchange-vendor authorisation stated** |
| **CMIE Prowess** | No | Standardised, since 1989; vintage not stated | — | — | — | — | — | ₹2.5–2.7 lakh/yr [reported] |
| **Dhan Data API** | Daily "back upto the date of its inception"; intraday 5 years [reported] | No | No | No | Yes | Not stated (platform terms bar "data mining") | Not stated | ₹499/month [reported] |
| **ICICI Breeze** | Daily, 1/5/30-min; NSE only [reported] | No | No | No | Yes; 100/min, 5,000/day | Not stated | Not stated | Free [reported] |
| **Angel SmartAPI** | Not loadable | — | — | — | — | — | — | Free [reported] |
| **BSE corporate data** | — | XML/XBRL corporate data under licence (Deutsche Börse agreement or BSE EOD subscription) [reported] | Yes | Yes | Licensed | Per licence | Per licence | Not published |

## Recommended combination (lowest cost that meets the actual requirements)

| Need | Route | Monthly cost |
| --- | --- | ---: |
| Historical and daily prices, index candles, intraday, research store, paper | **Upstox API, standard plan** (stored locally, private use; verified permission) | **₹0** |
| Live quotes for the desk | **Kite Connect** (already paid; on-demand use, no permanent DB) | ₹500 (existing) |
| Announcement, results, board-meeting, insider, SAST and CA **clocks** (prospective) | **NSE RSS feeds** (invited automation) | ₹0 |
| Survivorship-complete history before today, CA history, 2015–19 insider history | **Already-held NSE downloads**, classified below; no new automated acquisition | ₹0 |
| First-release financial **values** (H-SUE-01 historical) | **No affordable legitimate route found.** The licensed NSE product is ₹5 lakh/yr; BharatStock and Upstox serve corrected or undated values | — |

**Total new spend: ₹0.** The only action needed is an Upstox account and API app
in your name. It is free, but the KYC is yours to do.

**Gaps this combination leaves, stated honestly:**
- **Delisted equities are not stated by Upstox.** The prospective collection is
  unaffected, because names are captured while they are live. Historical
  survivorship relies on the held NSE panels.
- **Delivery percentage** exists only in NSE bhavcopy. The collector's two
  delivery features become unavailable on Upstox, and that is recorded as a
  feature change, not filled in.
- **Corporate-action adjustment of Upstox candles is unknown.** Raw and
  adjusted candles around a known split must be compared on the first
  authenticated call, before any use.
- **Index total return** is not available. Price indices are, and the
  dividend-yield leg from NSE files stays unresolved.
- **First-release fundamentals:** see H-SUE-01 below.

## Previously acquired datasets: use classification

| Dataset (all from NSE) | How acquired | Classification |
| --- | --- | --- |
| CM bhavcopy 2010–2025, CA 2019–25, identity zips, index files | Owner-approved scripted downloads (cycles 1–3) | **HELD, PERSONAL-USE** |
| 78,567 results listings, 142,700 + 191,195 PIT disclosures | Scripted API requests | HELD, PERSONAL-USE |
| 878 XBRL filings (`logs/research_evidence`) | Product backfill (scripted) | HELD, PERSONAL-USE |
| Collector root (29–30 Nov) | Approved collector | HELD; collection **paused** 30 Nov 10:16 |

**What HELD, PERSONAL-USE means.** It applies to the bhavcopy, CA, identity and
index files; the results listings and PIT disclosures; and the 878 XBRL
filings.
- The copyright clause permits downloading "for personal, non-commercial or
  educational purpose".
- The acquisition *method* (automation) conflicts with the Terms of Use.
- **Unresolved:** continued private, non-redistributed analysis of these
  copies. The quoted clause covers *downloading* for the stated purposes; it
  does not say that copies acquired by automation may go on being used, and
  whether trading research is "non-commercial" is decision D2 below. Until D2,
  use is limited to the analyses already scoped (correction, review QT-13).
- **Not allowed:** new automated acquisition, uploads, or sharing.

**Your confirmation is needed (decision D2).** Is research for your own trading
"non-commercial" in NSE's sense? That is your judgment. Until you confirm, I use
held NSE data only for analyses already scoped (parser validation, the spent
looks' records). **I run no new predictive look on it.**

## H-SUE-01 consequence

The historical look needs first-release XBRL values with dissemination clocks.
**No route found is both legitimate and affordable:**
- **NSE licence:** ₹5 lakh a year.
- **BharatStock:** by its own statement, serves corrected values.
- **Upstox:** gives no publication date.
- **Manual download** (permitted personally) can validate the 2018–2023
  taxonomy on a stratified sample of about 200 filings, but cannot supply
  75,000.

**Therefore:**
- H-SUE-01's historical leg is **deferred on data**.
- Its **prospective** leg can run on compliant inputs: RSS clocks plus values
  read from each filing. Collecting the linked filing automatically is still an
  NSE-website request, so it needs your F1 decision or a manual step.
- A TrueData quote (no purchase) would tell us whether its corporate data is
  first-release and time-stamped. That is the only remaining candidate.
