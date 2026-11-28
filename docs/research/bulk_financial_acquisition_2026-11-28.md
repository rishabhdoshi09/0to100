# Frozen liquidity cohort and financial backfill

The acquisition denominator is 64 historically liquid names drawn in fixed hash order from the 336 eligible Indian cash equities in the February 21, 2024 Gauntlet frontier cross-section. That frontier requires contiguous trailing history and average daily turnover of at least ₹10 crore. Selection reads symbol and date only. It does not use future returns or source availability. The roster is representative of its scoped eligible sample to the extent the archive admits the underlying equities. It does not correct upstream survivorship or incomplete historical security identity. Eight quarter-end targets cover March 2023 through December 2024. The 512 issuer-quarter cells are an acquisition denominator, including any pre-listing quarters and missing documents. Earlier statements may supply lagged comparisons for decisions after cohort formation.

| Observed metric | Result |
| --- | ---: |
| Frozen names | 64 |
| Expected acquisition cells | 512 |
| Names attempted by the bulk job | 1 |
| Names completed | 0 |
| Original financial filings acquired | 0 |
| Newly eligible issuer-quarters | 0 |
| Newly covered independent periods | 0 |
| Predictive looks spent | 0 |

The first NSE acquisition request, for HDFCBANK, reached its read timeout in 8.687 seconds. The circuit breaker persisted the failed attempt and kept all 64 names pending. An additional direct NSE historical API probe reset the HTTP stream, the public listing request timed out, and an original exchange XBRL retrieval timed out. The authorized BSE results endpoint returned HTTP 403. These are measured source failures, not missing issuer disclosures. There is no successful bulk throughput estimate.

## Resume and research boundaries

Run `python -m scripts.phase_a_bulk_financials BASE FRONTIER` with `QT_RUNTIME_ROOT` pointing to the existing isolated scratch checkpoint. The script binds both input hashes and refuses to replace the cohort. Each invocation processes up to eight issuers and starts no more downloads after 90 seconds. It uses a 1 MiB response cap and a 128 MiB scratch content budget. It preserves exchange metadata, attachment URLs and original bytes under their hashes. A permanent missing attachment is recorded per URL and allows subsequent attachments to proceed. A blocked endpoint requires a change in source availability before explicitly retrying with `--retry-source`.

The structured path currently supports native NSE XBRL consolidated quarters and validated revenue denominated in INR. It rejects conflicting attachment clocks, nonquarterly contexts and uncorroborated issuer symbols. Current listing metadata and an attachment hash captured today are insufficient to prove that today's bytes were the historical published version. The scratch PIT warehouse retains the listing clock and quarantines the values from normal evidence consumers. A historical or versioned export binding its public record to original bytes, or a separately corroborated public extract through the existing availability validator, is required before historical predictions. Profitability, cash-flow and valuation fields are outside the currently tested structured adapter.

A monthly fundamental study needs repeated as-of comparisons after cohort formation, with incomplete filings retained as coverage exclusions. The first feasible economic question remains whether comparable year-over-year operating revenue growth adds value over the same eligible price-only universe. Monthly formation calls for price-only, equal-weight eligible, passive and cash comparisons. Exact immediate release clocks and matched non-event controls are unnecessary for this design. It still requires contemporaneous availability and identity, enough independent periods, preregistration and an authorized discovery look. No experiment is unlocked by this run.

## Independent data work

The official archive requests for the missing August 8, 2022 cash-market file and the February 21, 2024 dated ISIN copy both timed out. Those rows were left unchanged. The issuer’s historical dividend table independently corroborates TCS’s ₹10 interim and ₹66 special payments on February 3, 2025 against the January 17 record date. This is payment-date evidence for economic returns. The simulator still needs exchange ex-date and exposure entitlement to book the amount. [TCS historical payment table](https://www.tcs.com/investor-relations/stock-information)

## Source decision

The manually reviewed official extracts remain useful individually. This run has no successful official free bulk listing route. Before any purchase, obtain a representative historical export containing original document bytes or immutable original-file references, version-specific broadcast or auditable date bounds, revision lineage, historical NSE identifiers, delisted names and quarter/accounting basis. The corporate-action component must carry cash amounts, entitlement, ex-date and payment evidence, with research and retention rights confirmed. Test the files on the already frozen cohort and compare them to the known official extracts before onboarding. NSE's current announcement feed and CMIE's financial histories were documented in the earlier availability report. Neither public description confirms that complete package. [Earlier source comparison](public_availability_2026-11-28.md)
