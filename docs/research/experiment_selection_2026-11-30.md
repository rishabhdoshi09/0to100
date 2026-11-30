# Which experiments deserve a look? Value-of-information grading (30 Nov 2026)

## The tool

`research/autonomy/experiment_selection.py` (tests in
`tests/test_experiment_selection.py`) grades a proposal before any look is
requested. It uses stated, pre-outcome inputs only:
- **Power** at a stated plausible effect, from the design's MDE and its gating
  α, which includes programme multiplicity.
- **Data availability.**
- **Source permission**, from `data/source_permissions.py`: every required
  capability needs a source whose automated-access permission is established.
- **Incremental information:** a channel that already tested negative is
  refused.
- **Execution:** the effect must exceed its own cost drag.
- **Budget:** a look must still be available.

Proposals with power below 0.5 at the plausible effect are refused, because the
look would be wasted.

## The current queue

Priors are stated assumptions, recorded with the verdicts.

| Proposal | MDE / gating α | Plausible effect (source) | Power at plausible effect | Verdict |
| --- | --- | --- | ---: | --- |
| H-SUE-01 v1 historical | 0.70 pp/mo, α 0.05/6 | 0.30 pp/mo (modern PEAD beyond EAR; prior range 0.2–0.4) | 0.16 | **BLOCKED_DATA**: no affordable, legitimate first-release values |
| H-SUE-01 v2 historical | 0.35, α 0.05/5 | 0.30 | 0.65 | **BLOCKED_DATA**: powered if the data existed |
| H-SUE-01 v2 prospective (36 months) | 0.45, α 0.05/5 | 0.30 | 0.42 | **BLOCKED_PERMISSION**: filing values come only from NSE web hosts |
| H-INS-02 prospective | 0.60, α 0.05/5 | 0.30 (H-INS-01 +0.25, H-INS-02 A +0.41) | 0.23 | **REJECT_UNDERPOWERED** |
| H-ML-01 | ΔIC 0.010, α 0.05/5 | 0.005 (Qlib CSI300) | 0.23 | **REJECT_REPEAT**: the same price/volume information as the failed single rules, and also underpowered |
| PIVOT-02 (frozen, untouched) | ~1.0 | 0.2 | 0.13 | **REJECT_UNDERPOWERED** (recorded only) |

## What this says

- **No proposal today justifies spending a look.** A4 and A5 stay unspent, and
  that is the right outcome, not a delay.
- **The bottleneck is data and permission, not ideas.** The single most
  valuable step is the H-SUE-01 v2 historical design, which would be adequately
  powered at 0.65. It is blocked only by the lack of legitimate first-release
  values.
- **Information beats complexity.** The ML proposal adds no new information,
  which is why it ranks last, whatever its sophistication.

**The highest-value actions are therefore:**
1. the F1 decisions;
2. starting genuine prospective collection on permitted sources (Upstox
   prices, NSE RSS clocks), so evidence accrues;
3. a TrueData quote to test whether any affordable source has first-release
   values.

**Caveat.** `insider_disclosures` and `corporate_announcements` count as
permitted only through NSE RSS. Whether the RSS items carry the fields a study
needs, such as an insider's category, value and mode, is **unverified**.

## Update (30 Nov, 23:00 IST): what the Upstox route changes

Methods carried over from the audited open-source work
(`docs/research/open_source_audit_2026-11-30.md`):
- **Qlib:** point-in-time data handling, and IC/ICIR with rank IC as the
  primary information measure.
- **RD-Agent:** a hypothesis → experiment → feedback loop gated by
  pre-registration.
- **ML4T:** walk-forward with purging and embargo, and alpha factor evaluation
  net of costs.

None of these licenses a new look. They define how a look is designed and
judged once one is justified.

**What changes:**
- **Historical tests stay blocked.** The panels need D2. Upstox history has
  survivorship bias (delisted names not served) and only about 12 months of
  corporate actions.
- **H-ML-01 stays rejected as a repeat.** Upstox adds no new historical
  price/volume information.
- **The new information is prospective only.** The top three below start
  accruing on the A2-b collector, or on its budgeted F-A/F-B/F-C add-ons
  (`docs/research/upstox_financial_intelligence_plan_2026-11-30.md`).

| Rank | Candidate (prospective, registered before data) | Economic rationale | Information permitted? | Power outlook | Execution |
| ---: | --- | --- | --- | --- | --- |
| 1 | Shadow ledger B1–B4, D1 and L1 on the Upstox series | Tests whether any fixed rule or learner ranks names out of sample | Yes (Upstox prices) | Claim earliest about Oct 2027 (36 h=5 formations) | Measurement only |
| 2 | Results-seen clock: the first observation of a new quarter (F-A), then drift over h=5 and h=20 | Post-earnings drift. The observed clock is an upper bound on disclosure, so the effect measured is conservative | Yes (as observed) | Needs about 2 results seasons before a design can be powered | Large caps only (cost) |
| 3 | News event clock (`published_time`, F-B), abnormal return h=1 and h=5 | Attention and underreaction | Yes | Unknown until volume per name is measured | Liquid names |
| 4 | Depth and spread features (F-C) as execution-cost predictors | Lowers the cost drag that kills small effects | Yes | Cost measurement, not alpha | Direct |

**Rule kept:**
- No weak technical strategy is re-tested.
- No look is spent until a candidate passes this grading with power ≥ 0.5 at a
  stated, sourced plausible effect.
