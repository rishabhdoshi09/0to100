# Historical public availability of quarterly revenue

The dated-extract pilot qualified four consolidated issuer-quarters across Reliance, TCS and BASF. Every public date is backed by a newspaper masthead or an issuer attestation enclosing the published extract. The versioned receipt records the exact PDF checksum, source, page, quarter, reporting basis and figures. Only the printed quarterly revenue and same-quarter prior-year comparison are admitted. BASF values in millions were converted to crores. The September 2024 BASF extract was acquired but lacks its consolidated prior-year quarter column. The standalone table supplies a different comparison basis, so that document remains outside the comparable panel. No earlier date was assigned to the comparative value.

| Issuer and fiscal quarter | Public by | Earliest eligible daily entry | Prior-close liquid universe | Complete 20-session frontier window |
| --- | --- | --- | ---: | --- |
| Reliance, Sep 2024 | 2024-10-15 | 2024-10-16 | 337 | Yes |
| TCS, Dec 2024 | 2025-01-11 | 2025-01-13 | 327 | Yes |
| Reliance, Dec 2024 | 2025-01-17 | 2025-01-20 | 325 | Yes |
| BASF, Dec 2024 | 2025-02-06 | 2025-02-07 | 327 | No |

There are two nonoverlapping windows among the three liquid frontier matches, zero exact public clocks for these extracts and zero verified matched non-event controls. The liquid universe counts reflect the existing trailing turnover gate and verified price-history requirements. They measure the size of a potential acquisition pool. Issuer selection in the pilot reflects document availability and may overrepresent large companies. A follow-up panel should freeze its price/liquidity cohort before collecting disclosures, retain acquisition failures in its denominator and target complete comparable sequences across earlier earnings seasons. Acquire dated sector and event inventories before labeling any control as a non-event.

## Timing and study boundaries

A reviewed dated extract qualifies as `VERIFIED_PUBLIC_AVAILABILITY_BOUND`. Its earliest candidate entry is the first verified session strictly after the latest-public date, subject to the existing special-session and reserved-period exclusions. The prior close supplies price and liquidity history only. An authenticated exact dissemination record is needed for immediate event studies, and its clock must be bound to the relevant version of the facts. Unverified clocks and comparisons remain excluded. The audit preserves the original PIT warehouse and produces a distinct scratch readiness result. A hash confirms that local bytes match the manually reviewed attachment. Review of the dated evidence and figures is a separate step.

The first feasible slower hypothesis is whether year-over-year revenue growth adds information beyond price momentum under this delayed-entry protocol. Chronological power analysis, comparable quarterly sequences, verified point-in-time controls, and an authorized registered discovery look are still required. The current planning floor is 20 nonoverlapping windows, before accounting for further dependence. This audit tested availability only and spent zero predictive looks. Profitability and probabilities remain unmeasured.

## Data economics

| Route | Verified offering | Unresolved purchasing question |
| --- | --- | --- |
| Official issuer and exchange archives | Free copies of the four admitted extracts and the excluded BASF September extract. Some issuer and exchange endpoints returned HTTP 403 during bounded acquisition. | Can the same approach cover a representative historical cohort including delisted issuers, comparable versions and dated controls? |
| NSE End of Day Corporate Announcement | Official page lists ₹500,000 per annum domestically or USD 8,000 internationally. Daily post-20:00 IST SFTP delivery includes corporate announcements, fundamentals and shareholding. [NSE product and tariff](https://www.nseindia.com/static/market-data/corporate-data-subscription) | Availability of pre-November 2025 snapshots, original attachments, revisions and their public clocks is unverified. Retention, research use licensing, historical membership, delisted coverage and total-return treatment need confirmation. |
| CMIE Prowess | ProwessIQ advertises Indian company financials. Prowessdx lists quarterly statements, corporate actions, daily total returns and dated company name changes. Prowessdx is restricted to educational institutions and nonprofit research organizations. [ProwessIQ](https://www.cmie.com/kommon/bin/sr.php?kall=wproducts&portal_code=030010010100000000000000000000000000000000000&prd=prowessiq&tabno=7010) · [Prowessdx eligibility](https://www.cmie.com/kommon/bin/sr.php?kall=wproducts&portal_code=030010040010000000000000000000000000000000000&prd=prowessdx&tabno=7010) | Price, applicable licensing, historical original filings, public dissemination and revision clock quality, delisted universe and dated sector/index membership require confirmation before this could justify a purchase. |

Earlier official index deltas and the Sanofi demerger entitlement remain separately documented in the [original filing acquisition report](original_filing_acquisition_2026-11-28.md). This batch added no complete historical constituent roster, verified dividend cash settlement or earlier price sessions.

## Reproduction

Copy the two existing isolated Gauntlet checkpoints and `public_availability_receipt.json` to an isolated writable runtime under `/tmp`. Download the four source URLs from the receipt to its `artifacts` subdirectory using their listed filenames. Run `python -m research.autonomy.economic_readiness BASE FRONTIER RECEIPT --artifacts ARTIFACTS` with `QT_RUNTIME_ROOT` set to that runtime. The run uses the checkpoint's verified calendar and only queries whether a forward outcome exists. It writes `economic-bounded-public-readiness.json` in the scratch logs.
