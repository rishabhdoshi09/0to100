# Original historical filing acquisition

**NO VALIDATED EDGE.** The data task acquired financial statement bytes and normalized facts for the first time in the isolated economic programme. Zero predictive looks were spent, and no new historical feature is eligible until its exact filing clock is verified.

| Measure | Result |
| --- | ---: |
| Original PDF copies downloaded | 9 |
| Distinct payloads | 8 |
| Original quarterly statement payloads | 6 |
| Consolidated issuer-quarters transcribed and reconciled | 6 |
| Statement issuers | 4 |
| Linked original filing publication clocks | 0 |
| Matched eligible non-event controls | 0 |
| Complete 20-session windows with timestamp-qualified financial facts | 0 |
| Independent periods with timestamp-qualified financial facts | 0 |

The batch is a source-availability pilot across four issuers. It does not establish representative liquid-equity coverage. BASF’s December filing has identical bytes at NSE and BSE and counts once. The existing warehouse retains both artifact locations. The reviewed tables provide quarterly revenue, pretax profit, tax, PAT, EPS and selected pretax and cost components. Monetary totals are normalized to crores from explicitly declared INR million or INR crore source units, EPS remains INR per share, and the current-quarter PBT less tax reconciles to PAT within rounding. The importer does not infer comparable quarterly debt or cash flow from annual or cumulative statements. It permits repeat verified imports and rejects edits to an existing original transcription. The receipt retains source, hash, statement page and observed issuer identifiers. Full point-in-time security identity is incomplete. [NSE BASF original](https://archives.nseindia.com/corporate/Result_04022025192955.pdf) · [BSE matching original](https://www.bseindia.com/xml-data/corpfiling/AttachHis/7a26d72f-5400-4a7e-9c21-6cb573769e25.pdf) · [BASF quarterly issuer archive](https://www.basf.com/in/en/india-investors/financial-statements-presentations/quarterly-results-basf-india) · [TCS audited quarterly original](https://archives.nseindia.com/corporate/TCS_CORPCS_09012025161251_SE_Letter-_financialssigned.pdf)

Sanofi’s later clarification says that its standalone December-quarter XBRL reported EPS as ₹40 while the signed PDF reported ₹39.64. The warehouse retains the clarification separately. The January-to-October evidence cannot treat the later document as known at the original event. The Zydus December statement disclosed provisional purchase-price allocation, and a later quarter shows strong seasonality. These cases require matched operating bases and versioned facts; sequential changes are not earnings surprises. [Sanofi original](https://archives.nseindia.com/corporate/COSECSANOFI_28022025165924_BSENSEIntegratedFiling.pdf) · [Sanofi clarification](https://archives.nseindia.com/corporate/COSECSANOFI_19032025170844_Clarification_to_NSE_-_Q4_Financials.pdf) · [Zydus December original](https://archives.nseindia.com/corporate/SEintimationOutcomeofBM_04022025122632.pdf) · [Zydus June original](https://archives.nseindia.com/corporate/ZYDUSWELL_30072025125214_SEintimationOutcomeofBM.pdf)

## Independent dependency work

| Workstream | Acquisition progress | Resumption condition |
| --- | --- | --- |
| Earnings | Six verified original statement payloads and one original clarification. NSE structured historical metadata previously reset the HTTP/2 stream. The bounded dated BSE metadata request returned HTTP 403. An Infosys issuer file request also returned 403. A Reliance release exceeded the file cap. | An authorized exchange listing or company release record must tie the exact statement format, basis and version to a public clock. Check the stored bytes against the recorded hash at that time. |
| Corporate announcements | One original Sanofi demerger allotment disclosure. It verifies a June 13, 2024 record date and 1:1 entitlement. | A dated event inventory and release clocks must cover event and control names. [Allotment disclosure](https://archives.nseindia.com/corporate/SANOFI_19062024101049_Disclosure_allotment_of_shares_1862024.pdf) |
| Index and security membership | Official NSE Indices notice identifies four Nifty 50 changes effective March 28, 2025. Its direct archive download timed out. This is an official delta observed on the source, with no full constituent or sector snapshot. | Acquire a complete dated starting roster and subsequent notices with security-identity mapping. [NSE Indices notice](https://www.niftyindices.com/Press_Release/ind_prs21022025.pdf) |
| Earlier prices | Existing earlier verified price audits were identified. No new earlier-period price windows can be linked to this filing batch at a verified public clock. | Acquire period-matched public filing timestamps and use the existing calendar and Gauntlet validation. |
| Economic returns | The original demerger establishes entitlement. An exchange-published notice records the recommended ₹117 Sanofi dividend and record date, subject to shareholder approval. The dividend PDF exceeded this batch’s download cap. | Verify final payment, ex-date eligibility, settlement and tradeable value before recording economic returns. [Dividend notice](https://nsearchives.nseindia.com/corporate/COSECSANOFI_16042025165016_Intimationupload.pdf) |

The last timing-only audit had six strict price windows and three nonoverlapping 20-session periods. Those remain timing evidence. A financial study needs exact artifact-level clocks, comparable seasonal history, dated eligible controls and at least 20 independent windows before power analysis and a separate preregistration. The proposed earnings acceleration and post-release drift studies therefore remain blocked. No production evidence or BUY authority was granted.

## Reproduction

Download only the URLs in `docs/research/original_filing_acquisition_receipt.json` to the `artifacts` folder of an isolated `QT_RUNTIME_ROOT` under `/tmp`. Put a copy of the receipt under the same root. Run `python -m scripts.phase_a_original_filing_import RECEIPT`. This offline import is capped at 16 files, 8 MiB per file and 64 MiB per batch. It performs zero network retries and writes to the existing scratch PIT warehouse. The original PDFs remain scratch artifacts. Monetary values were reviewed against original document pages and transcribed in the versioned receipt. A successful import persists the next dependencies without starting a predictive job.
