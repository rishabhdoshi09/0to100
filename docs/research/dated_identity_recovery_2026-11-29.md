# Dated identity and recovery evidence

The four previously recovered NSE cash-market archives contain **7,272 EQ symbol-date rows**, including **749 INF-prefix rows** and seven IN9-prefix rows. The latter groups are kept outside the ordinary-equity candidate set for this check. Both original ZIPs and normalized CSVs matched the existing receipts. Grouping rows by ISIN across all four dates revealed **53 identifiers with symbol transitions**. Three have INE-prefix identifiers and corroborating NSE cash-market listing notices. The other 50 are INF-prefix identifiers. This is direct evidence that the EQ series flag alone is insufficient for an ordinary-equity universe. It does not establish that every INE-prefix instrument is an eligible ordinary equity. [Original archive receipts](pivot01/recovered.json)

| Prior symbol | Symbol effective on | Effective NSE cash-market date | Observed ISIN | Adjacent archived prior close |
| --- | --- | --- | --- | ---: |
| GATI | ACLGATI | 2023-11-30 | INE152B01027 | ₹137.05 |
| WELSPUNIND | WELSPUNLIV | 2023-12-14 | INE192B01031 | ₹158.95 |
| L&TFH | LTF | 2024-04-23 | INE498L01015 | ₹163.75 |

The archived EQ row on the effective date reports the preceding old-symbol EQ close as its prior-close reference in all three transitions. The six adjacent files matched the already recorded calendar or checkpoint hashes. The 2024-04-23 archive also contains six LTF non-EQ series, so the join must use dated instrument identity and series. This establishes three auditable rename continuities in pre-reserve development data. It does not authorize series bridging, revisions to frozen trials, or gains attributed to a rename. The archive coverage and experiment counts remain unchanged. [GATI listing notice](https://nsearchives.nseindia.com/content/circulars/CML59502.pdf) · [Welspun listing notice](https://nsearchives.nseindia.com/content/circulars/CML59625.pdf) · [L&T Finance listing notice](https://nsearchives.nseindia.com/content/circulars/CML61613.pdf)

To reproduce, hash each original and normalized file against the corresponding archive receipt. Count rows with `SERIES == EQ` grouped by the first three characters of the ISIN. Group those records by exact ISIN, retaining the dated complete symbol set. Reconcile ordinary-share candidates with the cash-market listing notice. Read only the two archived sessions straddling the circular date, compare their SHA-256 digests with the earlier calendar or checkpoint receipt and compare the close-to-prior-close reference on the unique EQ rows.

| Archive date | SHA-256 |
| --- | --- |
| 2023-11-29 | `67647b7f521551a689e2064736a15231d921d983f268f3082fa0a898d6d89e52` |
| 2023-11-30 | `9075edabeb73183bedf7702dd6d94cd8520b746c48862d13dc35b0e8b321b653` |
| 2023-12-13 | `4a83ed31aeb999c39aa465ecc32e9f0d1a10691017407d27dd03cae7765e8a0a` |
| 2023-12-14 | `506847d4cac318222efee2cc387386e8f96be8cb77beafb66775539001863742` |
| 2024-04-22 | `8895b87e0b701cffd6824233c018762abc14d9f553b6fdc076c84ee330adfcfd` |
| 2024-04-23 | `fbbc328cdce14fbb68bc09c82ac5f18d5794c0e3e2594e7b9c3c716e46d3f383` |

## Data and host gates

- A dated institutional ownership or corporate-event study needs original timestamped disclosures, comparable release vintages, delisted identity and disposition, and the benchmark universe at each decision date. A payout or delisting study additionally needs the relevant ex-date, entitlement, realized consideration and multi-leg price reconciliation. Missing proceeds remain unresolved.
- A liquidity or execution study needs licensed first-party opening quote timestamps, verified identity changes, displayed depth, matched executable comparisons and observed order outcome evidence before claiming fill calibration. Opening depth alone does not supply a fill label.
- The later disposable OMS and protection database pair still contained zero RPEL orders and three RPEL protection plans marked ORPHANED. That corroborates the dated November 27 isolated preflight snapshot. It does not establish current production position state or authorize manufacturing lineage. Freeze-index rehearsal on the older copy remains separate from entitlement and interrupted-cycle reconciliation.
- Two read-only power samples showed charge increasing from 44% to 46%. Internal free space was 7.41 GiB and Expansion approximately 411.4 GiB. Time Machine reported no configured destination. The research archive directory on Expansion cannot supply an independent copy of production on the same disk. A spare checked physical drive or approved independently hosted storage with license clearance, encryption and a verified restore remains required. No storage relocation or deletion was performed.
- Legitimate Kite recovery requires the normal owner-authenticated login, an entitled isolated credential, and a quote-only check against the documented endpoint. Retain a sanitized response classification, verify current source timestamps, and keep the production broker and market-data entitlement separate. The previous 403 did not identify its cause. [Kite session documentation](https://kite.trade/docs/connect/v3/user/) · [Kite errors](https://kite.trade/docs/connect/v3/exceptions/)
