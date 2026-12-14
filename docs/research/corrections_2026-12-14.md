# Corrections to research conclusions (owner, 14 Dec 2026)

The owner corrected three conclusions on 14 Dec 2026. Each one supersedes the statements listed under it. The
original documents are kept unchanged except for a dated errata banner pointing here. Nothing is deleted, and no
result is altered.

## C1. Momentum is promising, not a confirmed profitable edge

**Correct statement.** Long-only, cost-aware momentum has shown a positive sign in several samples:
- IIMA 1994–2014 (published);
- XS8 stage A 2015–2017 (rank IC 0.02–0.04);
- E3 2018–2025 (+7.6% a year, p 0.155);
- relative strength inside the setup pool (gross IC +0.054).

**No test has confirmed it as a profitable edge.** None of these samples is individually significant at the
required level, and XS8's family failed the Holm correction. "Positive in every sample seen" describes a
direction, not an edge. It must not be read as evidence of net profit, and it justifies no allocation.

**Supersedes:**
- `decision_report_2026-12-13.md` §9 "Worth pursuing" and §10, to the extent they imply more than a promising,
  unconfirmed lead;
- the 12 Dec cloud summary to the owner ("the only candidate with a consistent edge").

## C2. The 2010–2013 panel is neither admissible nor unseen for momentum

**Correct statement** (from `prior_use_2010_2013_2026-12-13.md`, which already established it):

**Not admissible.**
- 2010 has 40 liquid suspect corporate-action moves with zero applied factors.
- There are no ISINs in 2010 and only part of 2011.
- Dividend capture is far below the 2020+ baseline.

Using the panel would manufacture returns at unadjusted gaps. Admission needs the full validator adjudication.

**Not unseen for momentum.**
- Momentum's sign over 2010–2013 was known from the IIMA study before any rule was chosen, and that study is
  cited among the reasons to pursue momentum.
- The gate classifies a confirmatory momentum look there as `CONSUMED_PERIOD`.
- A test there could only be a disclosed replication on another source: exploratory evidence, not confirmation.

**Consequence.** Momentum's only genuinely fresh confirmation sample is forward data, from sessions after its own
pre-registration and freeze. The v5 lanes record plain 12-1 momentum forward as their comparison book at every
formation. That is comparison data, not a registered confirmation of momentum.

**Supersedes:**
- `decision_report_2026-12-13.md` §10 ("on a sample nobody has looked at ... the 2010–2013 panel");
- §12 P4 ("the first confirmatory use is the §10 momentum test on 2010–2013");
- any plan that schedules a momentum confirmation on 2010–2013.

## C3. D2 permits held-archive research, not automated NSE collection

**Correct statement (owner's words, 14 Dec 2026):** *"D2 permits the established held-archive research scope,
not unrestricted automated NSE collection."*

| Use | Status |
| --- | --- |
| Private research on the held NSE archives on the owner's host, in the established scope | **Permitted (D2)** |
| New automated NSE collection (`nse_web`, `nse_indices`), including the desk's daily bhavcopy refresh | **Not permitted** |
| Real NSE data in public cloud CI | **Not permitted.** It would be automated collection on a third-party runner |

This is the reconciliation of `source_permission_reconciliation_2026-12-13.md`, now with an owner-authored
record. That document had noted that no owner-authored record existed.

**Consequences:**
- D2 does not make Product Acceptance (real data) green. That needs a permitted EOD source; it stays
  `BLOCKED_NO_PERMITTED_EOD_SOURCE`.
- D2 does not supply delivery data for a prospective lane. The v5 delivery lane is `DATA_UNAVAILABLE`.

**Supersedes:**
- `master_takeover_2026-12-08.md` §5 "D2 pending" and §13 item 2;
- `cloud_cycle2_state.md` "D2 stays undecided";
- `cloud_progress_2026-12-08.md` Task 1, which offered "`QT_SOURCE_ALLOW=nse_web,nse_indices` for the CI job
  (D2 approval)" as a way to turn CI green. **D2 does not permit that.**
- The same wording in the 8 Dec issue #333 report. The next #333 report carries this correction.
