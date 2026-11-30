# NSE source permissions: what the terms say (30 Nov 2026, 08:02 IST)

Fetched from www.nseindia.com with the research session. The pages are
preserved with SHA-256 at
`/Volumes/Expansion/QuantTermResearch/source-terms-20261130/`.

| Page | Clause (verbatim) |
| --- | --- |
| `/nse-terms-of-use` | "User is prohibited to conduct any systematic or automated data collection activities (including scraping, data mining, data extraction and data harvesting) on or in relation to our Website / Mobile Application." |
| `/nse-terms-of-use` | "…any information or content or data on the Website / Mobile Application shall not be copied, modified, … stored (either in hardcopy or in an electronic retrieval system), … distributed in any form, without prior written permission of NSE. Unless the information or Content is available for download, not to aggregate, copy or duplicate…" |
| `/nse-copyright` | "Users may view, print copies and download the Content for personal, non-commercial or educational purpose without in any way amending, altering, deleting or modifying any part of the Content and provide full acknowledgement that the Content originated from this Website/Mobile Application." |
| `/nse-disclaimer` | "Research-oriented data (not including any data for commercial, speculative or investigative purposes), can be downloaded/accessed/made available without cost, provided it does not exceed in aggregate the volume threshold of 2GB set by SEBI via SEBI Circular dated December 20th, 2024. Access to and use of such data shall be governed by applicable requirements/terms and conditions stipulated by NSE" |

Neither www.nseindia.com nor the archive host publishes a `robots.txt`.

## Consequences

1. **D-FUND-01 (A1) bulk acquisition is not started.** A scripted 75,000-file
   download is "systematic or automated data collection". Your authorization was
   explicitly subject to source permissions, and the terms do not grant them.
   The research-data allowance (free, ≤ 2 GB in aggregate under the SEBI
   circular) is governed by NSE's terms. It does not override the automation
   clause, and its access route is not a scripted website crawl.
2. **No new automated collection was added.** The fundamentals parsing pilot
   uses the **878 original XBRL filings QuantTerm already holds** in
   `logs/research_evidence` (product backfill, earlier cycles). It reads them
   only and makes no network requests.
3. **Existing automated access predates this reading and needs your decision.**
   It covers:
   - the approved research collector (~10–40 requests per evening);
   - the earlier owner-approved bhavcopy and CA backfills;
   - the 2015–2019 disclosure download;
   - the product's own daily NSE refreshes.

   I did **not** stop the approved collector. That would discard today's first
   unattended freeze, and the decision is yours. I am not expanding automated
   collection until you decide.
4. **Legitimate routes for fundamentals, in order of fit:**
   - (a) a research-data request to NSE under the SEBI 20 Dec 2024 framework
     (needs your identity as requester; ≤ 2 GB free);
   - (b) a licensed feed (NSE Data & Analytics, or a vendor), which is a purchase
     and needs your approval;
   - (c) manual personal downloads, which the copyright clause permits but which
     do not scale to 75k files.

**Owner decision F1:** choose (a), (b) or (c) for D-FUND-01, and decide whether
the existing automated collection (collector included) continues under your
risk acceptance, is paused, or moves to an authorized channel.
