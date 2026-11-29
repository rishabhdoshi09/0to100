# QuantTerm accelerated workstreams

Baseline `da47245487eb4cfc092a7748e498c3b54b5ead38`. Stable paper release `537e22902b32ac61a91f38fd7acf7cba57569cb4`. Overall readiness remains **4.5/10**. No predictive look was spent and no production or experimental job was activated.

## Selection and product audit

Official archives and Kite observations enter the unified scanner, which turns price and participation signals into pattern scores. `scan/auto_scan.py` overlays current-price drift, scores combinations against pooled evidence and sorts by verdict and adjusted score. The EV overlay runs after sorting. The resulting ranking is therefore a mixture of pattern heuristics, evidence vetoes and execution freshness rather than a direct order of expected net payoff. `product/decision_ranking.py` layers source-scoped policy adjustments. `product/decision_service.py` and the protected paper path share selection eligibility and portfolio authority, including cash, exposures and capacity. `product/recommendation_truth.py` independently requires exact lineage and generation for recommendation authority.

`scan/ev_engine.py` estimates on closed selected cases sharing any signal. This recycles correlated signals as comparables. It does not observe the intended population of unranked opportunities and nonfills. It rescales pooled R using the new candidate's stop, despite no demonstrated payoff stability across those geometries. Its point expectancy weights break-even outcomes with losses in the presence of measured losses and its Wilson confidence calculation holds payoff magnitudes fixed. These are material assumptions in a lower-bound diagnostic, especially when gap loss and the size of wins vary. The Home card now displays a nonpositive lower bound as **Unproven**, preserving the measured value and all recommendation and execution gates.

The legacy Jarvis, Command Center and Institutional Terminal contexts still call an independent pipeline. A ticker-substring sector proxy and score-based failure risk in that path cannot substitute for dated sector membership or calibrated probabilities. Their rows must not be pooled with the canonical universe. Two evidence methods in the exploratory paper lane can share the same historic signal log. Agreement is insufficient as an independence claim. Preserve single-source OMS/book accounting and current Telegram and scheduler paths until the distinctions can be independently reviewed in an authorized live soak.

The scanner lost 0.322% gross per modeled BUY fill. PIVOT-01 worsened forecast MSE from 0.00792492 to 0.00793775 and lagged the basket by 0.576 pp/month gross and 0.774 after base costs. Cost stress widened the difference to 0.896 pp/month. This identifies weak selection and excessive turnover as distinct issues. Comparable mechanical trade geometry changes cannot recover the missing predictive information. The archive sample and dependence-aware interval still limit conclusions across regimes.

## Learning audit

Frozen decisions enter outcome settlement, lineage-checked observations, policy aggregation, scoped authority checks and the shared portfolio selector. Fixtures show mature evidence can change subsequent decisions. The archived adaptive smoke logged zero changed decisions, one settlement per branch and no advantage. Model inputs still aggregate heterogeneous quantities, including actual R, counterfactual R and fixed credit for missed winners. The current overlay affects selection and abstention, so there is no measured improvement to calibration, sizing or holding time. Simulated authority and forward authority are separate gates. The source collision checks and controlled sparse, contradictory, persistent and reversing regimes are regression evidence. A synthetic decision change provides no market or calibration result.

## Runnable isolated lifecycle

The fixture runner imports only the existing collector and job queue. It exercises identity join, freeze, opening receipts, five horizons, immutable outcome acknowledgements, an export of settled decision/error rows and clean recovery. The lifecycle intentionally retains selected, rejected and unranked names. Its report is marked fixture-only and does not enter the policy store. It checks opening and maturity hashes against the freeze and acknowledged jobs.

From the research checkout, with the development Python environment:

```sh
mkdir -p /private/tmp/qt-lifecycle-accelerated
/Users/apple/0to100/.venv/bin/python -m research.autonomy.prospective_runner run --root /private/tmp/qt-lifecycle-accelerated
/Users/apple/0to100/.venv/bin/python -m research.autonomy.prospective_runner status --root /private/tmp/qt-lifecycle-accelerated
```

The run is foreground only. Use Ctrl-C to stop a fixture run. Repeat the same run to recover, allowing up to five minutes for a lease from an interrupted writer to expire. An acknowledged but missing or edited outcome is an integrity error. Restore that fixture from a verified copy before proceeding. The end-to-end check produced 15 synthetic learning inputs across five horizons, one displayed ask, two missing quotes, and identical results on restart. No live start command, credential or collector activation is present.

## Operational and data evidence

Two read-only samples showed the Mac charging from 44% to 46% on AC, with about 7.4 GiB free on the SSD. This supports bounded development and does not qualify the host for unattended operation. Read-only SSD relocation candidates remain explicitly scoped to regenerable non-ERP material or separately authorized independent storage. VS Code and its caches, all ERP projects, QuantTerm environments, archives and existing backups are protected. No deletion or relocation occurred. [SSD scope and prior inventory](prospective_ssd_preflight_2026-11-29.md)

The older isolated RPEL snapshot has one open position and a decision identifier, zero matching OMS orders and three orphaned protection records. An older job snapshot showed zero RUNNING records, which cannot reconcile the documented interrupted newer cycle. Prior disposable index planning reproduced four stale entries and repaired only the index with identical rows. Current recovery still needs an independent production copy. The existing recovery runbook is the source of truth for reconciliation and rollback. [Recovery runbook](../runbooks/2026-11-22-paper-upgrade-and-store-repair.md)

Three dated same-ISIN NSE rename transitions and six hash-matched cutover files now corroborate identity continuity. The dated evidence did not introduce new bar observations or economic returns. The presence of 749 fund-ISIN rows among 7,272 EQ-tagged rows makes the ordinary-equity identity filter necessary. [Dated identity receipt](dated_identity_recovery_2026-11-29.md)

## Prioritized continuation

| Priority | Task and measurable acceptance | Dependency |
| --- | --- | --- |
| 1 | Verify quote success and same-session exchange timestamps for an authorized sample. Confirm rights to retain market observations for this research and keep displayed depth separate from fills. | Fresh owner-authorized Kite authentication and provider entitlement. The quote path has no mutation endpoint. |
| 2 | Reach 12 GiB free on the internal SSD, with sustained power and verified independent encrypted restore. Keep Expansion archives immutable. | Separately authorized safe capacity and backup location. |
| 3 | Bind a verified same-day ordinary-equity roster and prior-session liquidity to a real clock and regular/special-session calendar. Execute a sanctioned isolated live freeze, opening receipt, maturity and restart run before any scientific inference. | Verified sources, storage, backup and separate activation approval. |
| 4 | Reconcile current RPEL identity, intended stop and target, OMS history, scheduler state, audit projections, cash and accounting. | Current verified independent production copy and explicit production authorization for all later changes. |
| 5 | Evaluate whether time- and quantity-bound opening observations improve entry-availability predictions over a pooled rate and gap-only comparator. Freeze a full-universe missingness denominator, chronological embargo, session-level uncertainty, reliability and Brier/log loss before analysis. Add execution or payoff evaluation only with an authorized fill benchmark. | New independent observations and separate research authorization. |
| 6 | Test delayed economic response to comparable filings. Match on dated sector, liquidity and risk, separate pre-entry repricing from later returns, and compare against simple price-only models and after-cost passive exposure. | Original versions and provable public availability plus a separately authorized budget. |
| Hold | PIVOT-02 remains unspent until its original feasibility gate clears. Preserve all negative results and reserved evidence. | More independent months or a qualifying original-protocol dataset. |

**NO VALIDATED EDGE.** Production remains unmounted, both production agents are disabled and live trading remains HARD-LOCKED.
