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
