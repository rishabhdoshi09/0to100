# D2: legitimate routes for continued private use of the held NSE archives (30 Nov 2026)

**Status:**
- **Unresolved.** The held NSE copies are not used for any new analysis.
- **Everything already held is preserved.** Nothing is deleted.
- **No automated NSE collection resumes.**
- **The Upstox approval does not extend to these datasets.**

**Evidence:** the pages are hashed in `/Users/apple/QuantTermResearch/source-terms-20261130b/`.
- **The copyright clause** allows downloading "for personal, non-commercial or
  educational purpose".
- **The Terms of Use** prohibit systematic or automated collection. The archives
  were collected by script.
- **The research-data programme** (SEBI framework, ≤ 2 GB) is academic and
  non-commercial only.

## Routes, cheapest first

1. **Written permission from NSE** for private, single-user, non-redistributed
   research use of the archives already held. They were downloaded from public
   pages and are not redistributed.
   - **Who:** NSE Data & Analytics, the data-licensing contact on
     nseindia.com.
   - **What the request should state:**
     - the datasets: bhavcopy 2010–2025, corporate actions, identity files,
       index files, results listings, PIT disclosures, and 878 XBRL filings;
     - storage: local only;
     - no display to anyone, no redistribution;
     - no new automated collection.
   - **Status:** a draft is the owner's to send, since it speaks for the owner.
     The research-data draft in `docs/takeover/f1_research_data_request_draft.md`
     can be adapted. If permission is granted, D2 is confirmed with written
     evidence.
2. **The owner's own judgement** that personal trading research is
   "personal, non-commercial" under the copyright clause. The automated *manner*
   of collection remains a Terms-of-Use breach, which permission (route 1)
   would cure and judgement alone does not.
3. **A licensed re-acquisition.** NSE EOD data products, or the corporate data
   licence at about ₹5 lakh a year, are fully compliant but costly.
4. **Rebuild from permitted sources.** Upstox gives current constituents only:
   delisted names are not served, and corporate actions cover about 12 months.
   It cannot replace the survivorship-complete panels.

## What D2 unlocks, and what stays blocked until then

**Unlocks:** the cross-source validation, which is already built behind
`--d2-confirmed`. It settles:
- Upstox's official-close semantics on history;
- the dating of split and bonus adjustments;
- dividend adjustment;
- ISIN stitching.

**Blocked until then:** all historical research on the 2010–2025 panels.
