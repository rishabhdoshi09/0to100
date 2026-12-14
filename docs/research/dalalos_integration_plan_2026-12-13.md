# DalalOS integration plan: a complementary, verified provider (13 Dec 2026)

**Owner directive (13 Dec):**
- Maximise reliable value from the purchased DalalOS Pro subscription.
- Validate every dataset independently, and use only what passes.
- Verify fundamentals field by field against permitted independent sources.
- Quarantine anything inaccurate, ambiguous, incomplete or mistimed.
- Keep original responses, clocks, revisions and provenance privately.
- Give QuantTerm's research access only to validated data.
- Keep thresholds, look-ahead protection, holdouts and the P0–P6 roadmap unchanged.

**Timing.** This plan is written now; its acquisition and collection steps run inside **P1 (data truth)**, after
tonight's research jobs and decision report.

## 1. What V3 already established

- **Historical fundamentals fail the gates:**
  - accuracy 88.9%;
  - clocks 78.6%;
  - 0 of 40 delisted companies;
  - all history backfilled from September 2026.

  They will not enter historical studies.
- **Reconstruction works:** every version carries its as-filed figures.
- **Several event datasets are usable with short histories, or prospectively.**

## 2. Discrepancy investigation (13 Dec, after V3; 10 credits)

The 11 disputed gate values (25-company sample, FY2025-26 consolidated) were classified. Each vendor satisfies the
basic accounting identities on every disputed company (total income = revenue + other income; PAT = PBT − tax;
net = owners + minority), so the disputes are **definitions, vendor-derived fields, or extraction**, not arithmetic.

| Class | Values | Evidence | Rule adopted |
| --- | --- | --- | --- |
| Definition: profit scope | 3 | Upstox "Profit After Tax" equals DalalOS `net_income_continuing` exactly. DalalOS `net_income` is the filed total, including associates and discontinued operations | Compare like for like; DalalOS `net_income` = filed total |
| Definition: revenue basis | 1 | Gross versus net of excise (oil marketer) | Keep the filed line; record `revenue_basis` |
| Vendor-derived EPS (`eps_basis: recomputed`) | 3 | Recomputed EPS matched in 3 of 6 cases; filed EPS matched in 16 of 19 | Recomputed EPS → **DERIVED_BY_VENDOR** (never "filed EPS") |
| Vendor-flagged attribution (`attribution_status: failed_reconciliation`) | covers 2 companies | DalalOS's own owners/minority split failed | Owners profit and EPS → **VENDOR_FLAGGED** |
| Suspected extraction error | 2 | One company's DalalOS PBT is inconsistent with its PAT given the filed tax; its EPS differs too | **QUARANTINED** pending the filing |
| Unresolved | 2 | Two filed-EPS values differ (3% and 47%) | **QUARANTINED** pending the filing |
| Consolidated versus standalone mix-up | 0 | No dispute resolved by swapping statement types | n/a |

- With like-for-like definitions and the derived and flagged fields excluded, agreement is about 96%. That is still
  below 98%.
- **Conclusion: no fundamental field *type* is admitted on trust. Every *value* is verified individually**
  (section 4).
- **Adjudication needs the original filings.** BSE refuses automated access (HTTP 403 on its terms pages), and
  automated NSE collection is barred. The owner can download the 4 disputed filings by hand; the list is in the
  private folder.

## 3. Dataset acceptance gates (V4, registered here before any V4 data is read)

Each dataset is judged alone. Thresholds follow the existing standards: ≥ 98% agreement for values, ≥ 95% for
clocks, ≥ 90% for survivorship coverage.

| # | Dataset | Independent reference | Test and threshold | If it passes | If it fails |
| --- | --- | --- | --- | --- | --- |
| G1 | Financial statements (current filings) | Upstox fundamentals (latest period), accounting identities | **Per value:** VERIFIED when both vendors agree like-for-like within tolerance, the identities hold, and DalalOS raises no quality flag. **Per field type:** ADMITTED for single-source use only at ≥ 98% agreement on ≥ 100 values | VERIFIED values → research; admitted types may be used single-source | Values stay QUARANTINED, DERIVED or SINGLE_SOURCE (not admitted) |
| G2 | Filing clocks (new filings, captured live) | NSE RSS dissemination time (permitted feed) | `filed_at` within ±1 day of NSE dissemination ≥ 95%; `first_seen_at − filed_at` distribution reported | `filed_at` + 1 session is the availability clock | Use NSE dissemination + 1 session; DalalOS clock not trusted |
| G3 | Corporate actions (2017+) | Held corporate-action archive (2019–2025) | 200 events: ex-date and ratio match ≥ 98% | Cross-check and gap-fill source | Not used |
| G4 | Daily security history, any series (2016+) | Held bhavcopy EQ; research panels (EQ+BE+BZ) | 100 symbol-months: OHLCV match ≥ 99.5%; BE/BZ sessions present ≥ 95%; 40 delisted names covered ≥ 90% | Fill the live store's missing BE/BZ sessions (after a store-repair decision by the owner) | Not used |
| G5 | Price-band hits (Nov 2023+) | Held bhavcopy (band-limit closes) | 60 dates: agreement ≥ 95% on EQ names; later-delisted names present | Exact circuit events for discovery (Nov 2023 – Oct 2025) and forward | Use our own approximation only |
| G6 | Index membership events (2022+) | Constituents route consistency; announcement before effective | 4 indices: 100% announced ≤ effective; events reconcile with constituents ≥ 98% | Index-change events (discovery Feb 2022 – Oct 2025) and forward | Not used |
| G7 | Shareholding and promoter pledge | Upstox shareholding (latest quarter) | 50 companies: promoter, FII, DII and pledged % within 0.01 pp ≥ 98%; `filed_at` inside the regulatory window | Ownership and pledge features (Dec 2021 / Dec 2022 onward) | Not used |
| G8 | F&O ban list (current only) | F&O universe; consecutive-day logic | Captured before 09:15; symbols ⊂ F&O list; no impossible transitions, over 20 sessions | Daily ban events, forward | Not used |
| G9 | Bulk/block deals (BSE partial, about 2024+) | none | Completeness labelled PARTIAL | Descriptive use only (SINGLE_SOURCE) | n/a |
| G10 | Insider trades | Held SEBI-PIT successor feed | Recent quarter overlap: match ≥ 98% | Forward insider events | Keep own feed |
| G11 | Corporate announcements (Reg-30) | Held NSE results archive (2019–2025) | Results announcements: time within ±1 day ≥ 95% | Event clocks (structured fields only) | Not used |
| G12 | Identity history (ISIN, names) | Held monthly identity files | 100 cases match ≥ 98% | Symbol/ISIN mapping aid | Not used |
| G13 | Daily market cap (Mar 2024+) | shares × close from held data | Agreement ≥ 98% | Forward size feature | Not used |

**Not admitted to native research:** earnings calls, guidance, records and BRSR text. QuantTerm's intelligence is
LLM-free, and no validated numeric extraction exists for them. Their metadata may be stored.

## 4. Verification statuses and QuantTerm access (wired into P1's information states)

| Value status | Meaning | Research access |
| --- | --- | --- |
| VERIFIED | Two independent sources agree like-for-like; identities hold; no vendor flag | OBSERVED |
| SINGLE_SOURCE | One source only, on a field type ADMITTED by its gate | OBSERVED, flagged single-source |
| SINGLE_SOURCE_UNADMITTED | One source, field type not admitted | UNRELIABLE |
| DERIVED_BY_VENDOR | The vendor computed it (for example recomputed EPS) | UNRELIABLE |
| VENDOR_FLAGGED | The vendor's own reconciliation failed | UNRELIABLE |
| QUARANTINED | Sources disagree or the value is suspected wrong, pending adjudication | UNRELIABLE |
| NOT_YET_AVAILABLE | The availability clock is after the decision time | NOT_YET_AVAILABLE |
| STALE | Older than the field's freshness limit | STALE |

**Availability clock:**
- historical (backfilled) records: `filed_at` + 1 session;
- live-captured records: the later of `filed_at` + 1 session and our own `captured_at`;
- never `first_seen_at` alone.

**Holdout:** rows dated Nov 2025 – Nov 2026 are tagged and invisible to research unless a frozen XS8 protocol asks
for them.

## 5. Private data store

- **Location:** `/Users/apple/QuantTermResearch/dalalos-store/` (SSD). A nightly copy goes to Expansion. Never the
  public repo.
- **Contents:**
  - `raw/<sha256>.json.gz`: exact response bytes;
  - `ledger.jsonl`: request, parameters, status, credits, both clocks, hash;
  - `tables/<dataset>/`: append-only normalised rows with entity (ISIN), keys, value, vendor version id,
    `filed_at`, `first_seen_at`, `captured_at`, payload hash, verification status, reference used and quarantine
    reason.
- **Rules:**
  - corrections are new rows, never overwrites;
  - V2 and V3 raw responses are ingested first.
- **Upstox cross-check responses** are stored the same way (`upstox_raw/`).

## 6. Credit plan (20,000 a month, reset on the 1st, IST)

| Phase | When | Work | Credits (estimate; confirmed by probes first) |
| --- | --- | --- | --- |
| A. V4 validation (G3–G13) | P1, week 1 | Samples as above | ~1,500 |
| B. Historical event acquisition, **only for datasets that pass** | P1, December | Price-band hits Nov 2023 – Oct 2025 (~500 dates); index events (all major indices); shareholding and pledge for the ~2,000-name universe; security history BE/BZ gap fill (~1,000 symbols); corporate-action gap fill | ~10,000 |
| C. Prospective collection | daily from P1 | F&O ban list, price-band hits, bulk/block deals, filing change feed and changed financials (with an Upstox check), announcements; shareholding and pledge quarterly | ~3,000 a month (+ ~2,000 in results months) |
| Reserve | | Retries, adjudication, new probes | ≥ 3,000 a month |

- **December:** ~1,500 + ~10,000 + ~1,500 ≈ 13,000 of the ~19,900 left.
- **Every collector:**
  - enforces a local monthly cap;
  - spaces requests (≤ 60 a minute);
  - uses free routes first (versions, not-found, continuation);
  - never re-downloads a payload whose hash is held.

## 7. Execution sequence (P1, after the decision report)

1. Register V4 (this section) as frozen. Run G3–G13 validation.
2. Build the store and ingest V2/V3 raw responses.
3. Acquire historical event data for datasets that pass.
4. Run incremental collectors as supervisor jobs: off market hours, under the resource governor, restartable,
   idempotent.
5. Wire the access gate into P1's information states and Scientific Memory (dataset gate results recorded as
   experiments).
6. Report each dataset's verdict, coverage, freshness and credits used.

## 8. Owner actions (optional)

- **Adjudication:** download the 4 disputed results filings (list in the private folder). This settles whether the
  remaining disputes are DalalOS errors.
- **Point-in-time fundamentals vendor:** decide on the vendor quotes; the survey is below. No purchase without
  approval.

## 9. Alternative fundamental providers (public pages read 13 Dec; no purchase)

| Provider | What its pages state | Point-in-time / delisted | Delivery and price | Fit |
| --- | --- | --- | --- | --- |
| CMIE Prowess | Over 100,000 Indian companies, from 1989; from MCA and exchange filings, standardised | not stated | Interactive query and Excel; ₹2.5 lakh rising to ₹2.7 lakh from 1 Jan 2027 (period not stated; research IP plan ₹3.75–4.05 lakh) | Deepest Indian history; PIT and delisted handling must be confirmed with CMIE (quote pending since 7 Dec) |
| LSEG Worldscope / Company Data | 120,000+ companies, 150+ exchanges; "standardised & as-reported financials ... point-in-time"; rest-of-world history from the 1990s | PIT stated globally; India specifics and delisted not stated | Workspace, Datastream, DataScope, APIs; contact sales | Only provider stating PIT; India coverage to confirm (web-form draft ready, owner to submit) |
| S&P Compustat Global Snapshot | page refused (403) | n/a | contact sales | Enquiry draft ready |
| Capitaline (CMOTS) | 55,000 listed and unlisted companies; 10+ years of financials | not stated | Login and Excel add-ins; price not stated | Unclear; CMOTS also supplies Screener.in |
| ACE Equity (Accord Fintech) | login wall | n/a | n/a | Not assessed |
| Tijori | 10-year statements (free); 6,000+ historic operating metrics (₹330/month) | not stated; likely current-vintage series (inference) | Web; no API stated | Not PIT |
| Trendlyne | Data downloader for subscribers | not stated | Terms forbid use "in a searchable, machine-readable database" without written authorisation | Not suitable without a licence |
| Screener.in | 10 years of financial data (from CMOTS) | not stated | Terms: "personal, non-commercial transitory viewing only" | Not suitable |
| EODHD, Financial Modeling Prep, NSE Data & Analytics, BSE data products | pages failed (404 / 403 / timeout) | n/a | n/a | Retry by hand or enquire |

**Reading.**
- No public page confirms all of: as-first-released values, restatement history, announcement timestamps and
  delisted coverage for India.
- LSEG states PIT and CMIE has the deepest Indian history; both need direct confirmation.
- DalalOS stays the working source for **current** filings (verified per value) and corporate events. A PIT,
  survivorship-complete vendor remains the owner's decision.

## Amendment A1 to V4: four corrections (prospective; committed before any V4 test or V4 data read)

**Source:** ChatGPT review of commit 72a4c8a9, relayed by the owner on 13 Dec. The V4 text above stays frozen as
registered. Where A1 conflicts with it, **A1 governs**. No threshold is lowered.

**A1.1: cross-vendor agreement is not original-filing verification.** The single status VERIFIED is replaced by two:

| Status | Rule | Research access |
| --- | --- | --- |
| FILING_VERIFIED | The value matches the company's original filing document (owner-supplied, or a source the registry permits), like-for-like, within tolerance | OBSERVED |
| CROSS_VENDOR_AGREED | DalalOS and an independent vendor agree like-for-like; identities hold; no vendor flag. Both may share one extraction error, because both read the same XBRL | OBSERVED, provenance `cross_vendor`; never reported as "verified" |

- A stratified audit sample of CROSS_VENDOR_AGREED values is checked against original filings whenever filings are
  available.
- If audited agreement falls below 98% (point estimate, n ≥ 50) for a field type, that type's CROSS_VENDOR_AGREED
  values are downgraded to UNRELIABLE until fixed.

**A1.2: historical availability never comes from an unverified vendor filing date.** The "historical records:
`filed_at` + 1 session" rule in section 4 is withdrawn. Availability is now taken from an **independent**
timestamp:
- **Historical periods:** the held NSE dissemination archive time (`broadCastDate` / `exchdisstime`, Sep 2019 – Oct
  2025) + 1 session.
- **Live capture:** the later of our own `captured_at` and the NSE RSS dissemination time + 1 session.
- **No independent timestamp:** the record is NOT admissible for any historical study (state
  `NOT_YET_AVAILABLE` / UNKNOWN). It may still be stored.
- The DalalOS `filed_at` is kept as provenance only. Disagreement with the independent time is recorded (V3 R2:
  78.6% within ±1 day).

**A1.3: index changes and F&O bans need an independent reference, not internal consistency.**

- **G6 (index events)**
  - Reference: NSE Indices' own announcements (press releases / circulars) for a sampled set of reconstitutions.
  - Route: obtained through a registry-permitted route, or downloaded by the owner by hand. Automated NSE
    collection is barred.
  - Threshold: event, announcement date and effective date match ≥ 98%.
  - Until this test is run and passed, index events are stored but QUARANTINED (not admitted).
- **G8 (F&O ban list)**
  - Reference: NSE's published securities-in-ban list for at least 20 sampled sessions, obtained the same way.
  - Threshold: daily set match ≥ 98% of sessions.
  - Until passed, ban events are collected prospectively but QUARANTINED.
  - The internal checks in V4 G6/G8 stay as additional requirements.

**A1.4: no single-source fundamental value is admitted because its field type passed an aggregate threshold.** The
SINGLE_SOURCE row in section 4 and the G1 "per field type ADMITTED for single-source use" clause are withdrawn:
- **Single-source fundamental values are always UNRELIABLE** for research, whatever the field type's measured
  accuracy.
- Field-type accuracy is kept only for monitoring and for prioritising adjudication.
- Non-fundamental datasets that pass their own independent gates (G3–G5, G7, G10–G13) are unaffected. G9 (bulk/block,
  no second source) stays descriptive only.

**Effect on the credit plan.** None on budgets.
- Phase B acquisition proceeds only for datasets that pass after A1.
- Index events and F&O bans are still collected (cheap), but enter research only after their independent gates
  pass.
