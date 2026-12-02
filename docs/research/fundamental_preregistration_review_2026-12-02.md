# Pre-registration review of QF1–QF7 and LR1 (2 Dec 2026)

**Status:** review before registration; nothing is registered. Findings marked
VERIFIED were checked against the structure (never the values) of the private
30 Nov pilot payloads.

## Findings

| # | Topic | Finding | Consequence |
| --- | --- | --- | --- |
| P1 | **Quarterly vs annual (VERIFIED, critical)** | In the `income-statement?time_period=quarterly&fs=true` response, only the summary lines (revenue, operating_profit, net_profit) are quarterly (Dec 2025 → Sep 2026). The **full statement inside the same response is annual** (Mar 2023 → Mar 2026): PBT, tax, PAT, EPS. The feature code merged both under one period key, so "Mar 2026" combined Q4 revenue with full-year PAT and EPS | Fixed: quarterly features use the summary lines only; annual PAT, tax and EPS come from annual statements |
| P2 | **Change in quarterly tax (OSAP ChTax, t 11.26) is infeasible** (VERIFIED) | No quarterly tax line is served | Removed from QF7 |
| P3 | **Consolidated vs standalone** (VERIFIED) | Every pilot statement carries `type: "consolidated"`, `units_in: "crore"`. Firms without subsidiaries may return standalone | Fixed: the statement type is recorded, histories are kept per type and never spliced; consolidated is preferred |
| P4 | **Share dilution** | Implied shares = PAT / EPS. Ind AS 33 restates prior-year EPS for bonus issues and splits, so a comparison **within one response** is consistent, but one **across snapshots** is not (an older snapshot's pre-bonus EPS against a newer restated one shows fake issuance). EPS is served to 2 decimals (VERIFIED); a small EPS makes the ratio unreliable. Consolidated PAT may include minority interest while EPS uses profit attributable to owners (a level bias that largely cancels year on year) | Fixed: dilution = annual implied-share change computed only within one observation; requires \|EPS\| ≥ 1 and a rounding bound under 0.5% |
| P5 | **Equity capital** | Equity capital = shares × face value. A **bonus issue raises it** (a capitalisation of reserves, not dilution); a split leaves it unchanged | Removed from QF3 and from the F-score's "no issuance" test (now uses implied shares) |
| P6 | Financial-firm exclusion | The rule "no `Current Assets` line ⇒ financial" is unverified: the pilot held no bank | Verified at the fundamentals gate with ≤ 3 requests on a bank before any registration |
| P7 | Sector comparability | Key ratios carry `sector_value`, but the taxonomy is not documented | At the gate: names sharing identical sector values define the groups; compare with statistical sectors (PCA) before QF6 is registered |
| P8 | Original vs revised | Upstox serves the latest (restated) figures. A feature at a freeze uses only observations made by then, so there is no look-ahead. The first snapshot's 4 years are "as restated by first observation", not as first published | Stated in the spec; history before activation is never presented as as-first-published |
| P9 | **Long-only transferability** | Anomaly premia from issuance, accruals and asset growth sit mostly in the **short** leg: overpriced stocks that short-sale constraints protect (Stambaugh, Yu & Yuan 2012). India's shorting constraints are tighter still. Profitability/quality, value and earnings drift have meaningful **long** legs | Issuance, accruals and asset growth are demoted to exploratory |
| P10 | Realistic turnover | Annual statements change once a year (most March fiscal years, results by May); price-driven ratios (P/E, P/B) move monthly | Turnover measured from the first two months of snapshots before horizons are fixed |
| P11 | **Multiplicity costs power** (measured) | At IC 0.03 the group-sequential test has 60% power alone, 24% inside an 8-candidate Bonferroni family. **Corrected 2 Dec (amendment 3):** those figures assumed independent Gaussian ICs; the design valid under the dependence/skew envelope has 27% alone and 7% inside the family of 4 over two years | The confirmatory family is kept to 4 |

## Prioritised set

**Confirmatory** (group-sequential, factor-neutral IC on the primary horizon, Bonferroni over the family). **Amendment 3 (2 Dec):** the confirmatory information horizon is 20 sessions for every family member, on non-overlapping formations, looks at 12, 18 and 24 valid formations; the horizons in the table below remain each candidate's registered holding period and are reported as exploratory information horizons:

| Candidate | Why it earns a slot | Primary horizon |
| --- | --- | --- |
| R2c information diffusion (v4, registering on the 2 Dec freeze) | Distinct price mechanism (ρ 0.35–0.42 with momentum on 11 dates), low ex-ante risk | 60 |
| **QF4 quality / profitability** (ROA, ROE, ROIC, operating profitability) | Strong evidence, a real long leg, low turnover | 120 |
| **QF6 sector-relative value** | A long leg; within-sector so not a sector bet; complements quality (value and quality usually correlate negatively) | 120 |
| **SW1 earnings drift on seasonal surprise** (YoY quarterly revenue and net-profit growth, plus the announcement reaction when news is available) | Earnings-information diffusion, long leg works; replaces the defective R4/R5 | 60 (from the first results season) |

**Exploratory** (reported, never confirmatory): QF1 accruals, QF2 asset growth,
QF3 issuance (short-leg anomalies), QF5 F-score (overlaps QF4/QF1), LR1 low
risk (distinct, but weak Indian evidence: LowVol30 +0.12%/mo, t 1.07). They
inform the learner's posterior, never an advancement.

**Registration conditions (spec v5, after the 7 Dec gate):** P6 and P7
verified; ≥ 50% coverage of eligible names on the first fundamentals freeze;
pairwise score correlation ≤ 0.9 among the confirmatory set and against every
registered candidate across all available formations; turnover measured
(P10); planned looks and the family size written into the spec before the
first prediction.
