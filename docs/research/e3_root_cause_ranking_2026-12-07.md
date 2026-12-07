# Root-cause ranking of QuantTerm's negative expectancy (E3, 7 Dec 2026)

This is a **retrospective diagnosis**, built from the existing measured evidence plus this cycle's tests.
Nothing here is a validated strategy. The 3,705-trade ledger and the D2 NSE panel live on the owner's
host and are not accessible here, so the stage-by-stage ablation (MFE/MAE, time-to-peak, exit/stop
contribution per trade) is **BLOCKED here**. The runnable spec is at the end.

| Rank | Root cause | Measured evidence | Economic impact | Corrective action (status) |
|---:|---|---|---|---|
| 1 | **No predictive information in setup selection.** The loss is there before costs. | Scanner gross expectancy −0.322% per modelled BUY and score–return rank correlation ≈ 0 (`outcome_discovery_2026-11-28.md`, `strategic_intelligence_reset_2026-11-27.md`). All 15 isolated signals lost after costs and lagged the **matched random** control. Exit variants could not repair it. | The −0.111R net is mostly **negative gross alpha**. Costs and exits only add to it. | Stop tuning chart setups (done: frozen). Ask the ranking question directly: H-XS-E3-01 (this cycle). |
| 2 | **Structural cash drag and small slots.** About 61% of capital sat in cash under the approved caps. | D9: the book trails the passive core by 4.4 / 9.4 / 8.8 pp a year (`portfolio_structure_decision_2026-12-01.md`, `d9_structure.py`). | **Largest measured rupee loss**, larger than the selection loss. | Core plus overlay is the right structure. Here, H-TS-01 showed market timing does not remove the drag efficiently (−2 to −3.5 pp CAGR). |
| 3 | **Turnover-driven cost drag at short horizons.** | 4.7–8.5 pp/yr cost drag at h = 20 for ₹10k slots (`research_roadmap_2026-12-02.md`). The challenger "lagged the passive basket before costs, then lost more through turnover". | Turns marginal edges negative. | Rank buffers and monthly rebalancing (built into H-XS-E3-01); cost sensitivity reported. |
| 4 | **Wrong economic family.** | Of everything tested, only the flow/calendar family (H-TOM-01) showed a development effect that survives multiple-testing correction. Price-pattern, trend and sector rotation all failed. | Points research at flows and structure, not indicators. | H-TOM-01 forward shadow (live). Expiry and index-rebalance hypotheses proposed. |
| 5 | **Research power.** | Many prior tests had fewer than 20 independent blocks. Under the H-XS-E3-01 power calculation, 48 dev months detect only mean excess above about 1.1% a month. | Small real effects read as FAIL. | Power stated before every study; event-level designs preferred (more independent observations). |
| 6 | **Data defects (now fixed).** | BE/BZ sessions dropped, racy archive-verdict cache, label-cache and rank-IC defects (E3 F2–F5). | Small biases; corrected. | Fixed with tests. |
| 7 | **Learning cannot be judged yet.** | About one settled forward trade per branch. | Unknown. | BLOCKED until forward outcomes accrue; ON/OFF harness exists (`learning_scorecard.py`). |

## Owner-host ablation (runnable on the host; blocked here)

Same eligible universe, same decision dates, same next-open execution and costs. For each of the 3,705
historical entries, compute:
1. a random eligible pick on the same date (200 draws);
2. the equal-weight eligible basket;
3. top-K 12-1 momentum;
4. the exposure-matched Nifty 500.

Then compare forward returns at h = 1/5/10/20/60, MFE/MAE, time-to-peak, the contribution of the
stop/target versus a time exit, and costs. The gross-versus-random difference attributes selection
skill; the remainder splits into exits, stops and costs.
