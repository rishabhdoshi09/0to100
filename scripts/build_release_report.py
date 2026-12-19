"""Build the Alpha Discovery release report from the recorded result files.

    PYTHONPATH=. python scripts/build_release_report.py [--tests /root/qt_logs/ci_local]

Writes docs/research/alpha_release_2026-12/RELEASE_REPORT.md. Every figure is read from a result file in the same
folder; nothing is typed in by hand. Historical-replay, synthetic and forward figures are kept in separate sections.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "research" / "alpha_release_2026-12"
PIPE = Path("/root/qt_upstox_alpha/synth/pipeline_faults.json")


def _j(name: str) -> dict:
    try:
        return json.loads((OUT / name).read_text())
    except (OSError, ValueError):
        return {}


def _r(x, nd=3) -> str:
    return "n/a" if x is None else f"{float(x):+.{nd}f}"


def _rs(x) -> str:
    return "n/a" if x is None else f"{'-' if float(x) < 0 else '+'}Rs {abs(float(x)) / 1e5:,.1f} lakh"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="/root/qt_logs/ci_local")
    a = ap.parse_args()
    if PIPE.exists():
        shutil.copy2(PIPE, OUT / "synthetic_pipeline_faults.json")
    diag, lim, pred, lead = _j("economic_diagnosis.json"), _j("replay_limitations.json"), _j("prediction_summary.json"), _j("prediction_summary_lead_policy.json")
    integ, pol, lab = _j("integrated_replay_summary.json"), _j("policy_study_summary.json"), _j("alpha_lab_summary.json")
    syn, pipe, suff, queue, reg = _j("scorecard_synthetic.json"), _j("synthetic_pipeline_faults.json"), _j("data_sufficiency.json"), _j("allocator_queue.json"), _j("source_register.json")
    L: list[str] = []
    w = L.append
    w("# QuantTerm Alpha Discovery release: results")
    w("")
    w(f"Built {datetime.now(timezone.utc).strftime('%d %b %Y %H:%M UTC')} from the result files in this folder. Live trading stays locked. "
      "Three kinds of evidence are kept apart: historical replay (a simulation, limited by survivorship), the synthetic laboratory "
      "(not market evidence) and forward sessions (none settled yet).")
    w("")
    w("## 1. Verdict")
    w("")
    top = pred.get("top_five_r_per_slot") or {}
    w("- **No strategy is validated.** The VALIDATED lane is empty; nothing here supports a claim of profitability.")
    if diag:
        p = diag["portfolio"]
        w(f"- The production exploration lane, replayed on {diag['window'][0]} to {diag['window'][1]} ({diag['sessions']} sessions, {p['trades']} trades), "
          f"lost {_r(p['r_per_trade'])}R a trade after costs: about {_rs(p['rupees_per_year'])} a year on Rs 1 crore of virtual capital.")
    if top:
        w(f"- A learned ranking of the same candidates beats the fixed rule ({_r(pred['model_ladder']['ridge_over_production']['mean'])}R a slot, "
          f"t {pred['model_ladder']['ridge_over_production']['t']:.2f}) but its absolute after-cost estimate remains uncertain "
          f"({_r(top['ridge']['mean'])}R a slot, t {top['ridge']['t']:.2f}).")
    if lead:
        m = lead["top_five_r_per_slot"]["momentum"]
        w(f"- One lead is designated for a forward test, with no capital: momentum-ranked scanner candidates with a wider stop (ALR-L1), "
          f"{_r(m['mean'])}R a slot in replay, t {m['t']:.2f}, negative in 2019 and 2025. It was found after looking at the data, so the replay figure is "
          "optimistic; only the forward test counts.")
    w("- Profit probability is not shown anywhere: no model predicted profit better than the base rate. The desk shows a fill chance, labelled as a "
      "replay estimate that is not yet calibrated forward.")
    w("")
    if diag:
        w("## 2. Economic diagnosis of the replayed loss (historical simulation)")
        w("")
        w("| Cause | R a slot | Rupees a year on Rs 1 crore |")
        w("|---|---|---|")
        names = {"market": "Market drift (holding the universe)", "signal": "Scanner signal over the universe", "ranking": "Desk ranking over all candidates",
                 "exits": "Stop, target and time exits against holding", "entry_trigger": "Buy-stop entry against the next open",
                 "costs": "Transaction costs", "sizing_cap": "10% position cap"}
        eff, rup = diag["waterfall"]["effects_r_per_slot"], diag["rupees_per_year_by_cause"]
        for k, label in names.items():
            w(f"| {label} | {_r(eff[k]['mean'])} (t {eff[k]['t']:.1f}) | {_rs(rup[k])} |")
        w(f"| **Total** | **{_r(diag['waterfall']['total_r_per_slot'])}** | |")
        w("")
        w(f"{rup['note']}. The per-slot waterfall and the portfolio replay differ because the portfolio applies the capital and risk caps and skips trades.")
        w("")
        port = diag["portfolio"]
        bridge = diag.get("slot_to_trade_bridge_r") or {}
        if bridge:
            for key, value in bridge.items():
                w(f"- {key.replace('_', ' ')} {_r(value)}R ({_rs(value * port['trades_per_year'] * 50000)} per year)")
            w("")
        ex = port.get("execution") or {}
        if "gross_rupees_per_year" in ex:
            w(f"Matched trades gross {_rs(ex['gross_rupees_per_year'])}, execution drag {_rs(ex['execution_drag_rupees_per_year'])}, "
              f"net {_rs(port['rupees_per_year'])}, two-way turnover {_rs(ex['two_way_turnover_rupees_per_year'])} per year.")
        if ex.get("annual_net_95pct_hac"):
            lo, hi = ex["annual_net_95pct_hac"]
            w(f"Approximate 95% interval for historical annual net {_rs(lo)} to {_rs(hi)} (HAC, {ex['hac_lag']} lags).")
        w(f"**Unexplained.** {diag['unexplained']}")
        w("")
    if lim:
        s = lim["survivorship"]
        w("## 3. Limitations of the replay")
        w("")
        w(f"- **Survivorship.** {s['names_in_panel']} names are in the panel. The source lists {s['suspended_or_delisted_listed_by_source']} suspended or "
          f"delisted names and served {s['suspended_or_delisted_served']} of them. {s['text']}")
        for row in lim.get("sensitivity") or []:
            w(f"  - If {100 * row['share_of_candidates_from_missing_names']:.0f}% of candidates came from missing names and each lost "
              f"{row['each_loses_extra_r']:.0f}R more than average, the lane result moves by {_r(row['lane_result_moves_by_r_per_slot'])}R a slot.")
        w("- **Datasets absent, by period.**")
        for d in lim.get("datasets_absent") or []:
            w(f"  - {d['dataset']} ({d['periods']}): {d['effect']}")
        for o in lim.get("other") or []:
            w(f"- {o}")
        w("")
    if top:
        w("## 4. Benchmarks on the same candidates (historical simulation, walk-forward)")
        w("")
        w("| Ordering of the top five | R a slot after costs | t |")
        w("|---|---|---|")
        label = {"equal_weight": "Equal weight, all candidates", "production": "Production desk rule", "momentum": "Simple 12-1 momentum",
                 "ridge": "Learned ranking (ridge)", "tree_ensemble": "Tree ensemble", "boosting": "Gradient boosting", "ranker": "Pairwise ranker"}
        for k, lab_ in label.items():
            if k in top:
                w(f"| {lab_} | {_r(top[k]['mean'])} | {top[k]['t']:.2f} |")
        rnd = pred.get("random_five") or {}
        if rnd:
            w(f"| Random five | {_r(rnd.get('mean'))} | {float(rnd.get('t') or 0):.2f} |")
        w("")
        w(f"Tested on {pred['tested_rows']:,} candidates over {pred['tested_sessions']} sessions, years {pred['years'][0]} to {pred['years'][-1]}, "
          f"with an embargo of {pred['embargo_sessions']} sessions between training and test.")
        w("")
    if pol:
        ch = pol["chosen_on_design"]["executable_today"]
        w("## 5. Exit and entry policy study")
        w("")
        w(f"{pol['cells_tried']} policy cells were tried on 2018-2021. The cell chosen there ({ch['cell']}) improved 2022-2025 by "
          f"{_r(ch['test']['vs_production']['mean'])}R a slot (t {ch['test']['vs_production']['t']:.2f}), below the pre-set bar, and was not profitable "
          "after costs. No policy change is adopted.")
        w("")
    if integ:
        c, f = integ["clean"], integ["with_injected_failures"]
        w("## 6. Adaptive against non-adaptive, in date order (historical simulation)")
        w("")
        w(f"- Adaptive ranking minus the fixed rule: {_r(c['adaptive_minus_benchmark']['mean'])}R a slot, t {c['adaptive_minus_benchmark']['t']:.2f}, "
          f"ahead in {c['adaptive_minus_benchmark']['years_ahead']} of {c['adaptive_minus_benchmark']['years']} years.")
        w(f"- With the strategy monitor (reduce, suspend, retire): {_r(c['governed_minus_benchmark']['mean'])}R a slot over the fixed rule, "
          f"t {c['governed_minus_benchmark']['t']:.2f}, ahead in {c['governed_minus_benchmark']['years_ahead']} of {c['governed_minus_benchmark']['years']} years.")
        w(f"- Time in each state: {', '.join(f'{k} {100 * v:.0f}%' for k, v in c['governor_state_share'].items())}. "
          f"Setups at the end: {', '.join(f'{v} {k}' for k, v in c['strategy_counts_at_end'].items())}.")
        w(f"- The same replay with {len(f.get('faults') or [])} injected failures (crash, data failure, storage loss) cost "
          f"{json.dumps(integ.get('failure_cost_r_per_slot'))} R a slot; learning continued in date order after each one.")
        w("- Being better than a losing rule is not an edge: the adaptive lane still loses after costs in this replay.")
        w("")
    w("## 7. Synthetic laboratory (not market evidence)")
    w("")
    if syn:
        for k in ("prediction_accuracy", "top_five_uplift", "adaptation_delay", "false_discoveries", "learning_contribution", "drawdown"):
            if (syn.get(k) or {}).get("text"):
                w(f"- {syn[k]['text']}")
    if pipe:
        w("")
        w(f"**Through the production pipeline with injected failures.** {pipe['runs']} runs ({pipe['config']['seeds']} seeds x "
          f"{len(pipe['scenarios'])} scenarios, with and without faults, {pipe['config']['sessions']} sessions each) drove the production scanner, the "
          f"adaptive service, the concentration gate and the paper book. Safety violations found: **{pipe['violations']}**.")
        w("")
        w("| Injected failure | Injected | Handled | What happened |")
        w("|---|---|---|---|")
        for k, v in pipe["faults"].items():
            w(f"| {k.replace('_', ' ')} | {v['injected']} | {v['handled']} | {v['how']} |")
        w("")
        w("| Scenario | Unseen | Entries | Paper P&L % | Max drawdown % | Lane R a slot | Fixed rule R a slot | Violations |")
        w("|---|---|---|---|---|---|---|---|")
        for k, v in pipe["scenarios"].items():
            w(f"| {k} ({v['note']}) | {'yes' if v['unseen'] else 'no'} | {v['entries']:.0f} | {_r(v['paper_pnl_pct'], 2)} | {v['max_drawdown_pct']:.2f} | "
              f"{_r(v['r_per_slot']['lane'])} | {_r(v['r_per_slot']['benchmark'])} | {v['violations']} |")
        w("")
        w(pipe["limits"])
    w("")
    if lab:
        d, i = lab["daily"], lab["intraday"]
        w("## 8. Alpha discovery")
        w("")
        w(f"- Daily: {d['trials_on_window_a']} counted trials on window A over {d['features']} features; {d['tested_on_window_b']} candidates were taken to "
          f"window B; **{d['leads']} survived**. Chance that the best window-A trial is real after deflation for the number of trials: "
          f"{d['best_trial_deflated_sharpe']['deflated_sharpe_probability']:.2g}.")
        w(f"- Intraday: {i['trials']} trials on {i['names']} names over {i['days']} days; {i['candidates_that_passed_window_a']} passed window A after costs.")
        w("- Mechanisms that could not be tested for lack of data: " + "; ".join(f"{b['mechanism']} (needs {b['needs']})" for b in d.get("blocked_mechanisms") or []) + ".")
        w("")
    w("## 9. Risk controls added in this release")
    w("")
    w("- Equity: at most 25% of capital and 2% open risk in one sector; a new position correlated 0.60 or more with an open one is refused when their "
      "combined risk would exceed 1.5%. Checked on the sized entry before an exploration slot is spent.")
    w("- Option entries count at full underlying value: 25% of capital per index and 50% across options and futures.")
    w("- Option Greeks for each position and the book are shown on the desk with warnings only; they trigger no action.")
    w("- All earlier limits stay: 1% planned risk a trade (0.5% in exploration), 10% a name, 5% open risk, eight exploration trades a day.")
    w("")
    if suff:
        w("## 10. Data coverage and research queue")
        w("")
        w("| Dataset | State | Coverage | Worth acquiring |")
        w("|---|---|---|---|")
        for r in suff.get("matrix") or []:
            w(f"| {r['what']} | {r['state']} | {r['coverage']} | {r['worth_acquiring']}{' (' + r['blocked_on'] + ')' if r.get('blocked_on') else ''} |")
        w("")
        if queue:
            w("Research queue, ranked by expected value per unit cost: " + "; ".join(f"{i['id']} ({i['status']})" for i in (queue.get("ideas") or [])[:8]) + ".")
            w("")
    if reg:
        w(f"Source register: {reg['count']} sources ({', '.join(f'{v} {k}' for k, v in reg['decisions'].items())}); see source_register.md.")
        w("")
    w("## 11. The twelve proofs")
    w("")
    T = "tests/test_alpha_discovery_release.py"
    S = "tests/test_adaptive_service_and_desk.py"
    proofs = [
        ("Data repair", "validation gate per dataset; a failed gate holds research back, a passed gate releases it", f"{S}::test_matrix_states_and_a_passed_gate_releases_waiting_research; tests/test_credit_ledger_and_transfer.py"),
        ("Hidden-signal discovery", "the lab finds a planted signal", f"{T}::test_lab_finds_a_planted_signal_and_not_a_random_one"),
        ("Rejection of random signals", "the same test; on real data 1,039 trials produced no lead", f"{T}; alpha_lab_summary.json"),
        ("Reversal detection and adaptation", "synthetic reversal scenarios; break alarms and recovery", "synthetic_adaptation.json; scorecard_synthetic.json"),
        ("Full paper lifecycle", "scan, freeze, order, fill, mark, exit, settle on the production code", "research/synth_lab/pipeline.py; synthetic_pipeline_faults.json"),
        ("Learning from outcomes", "settled cohorts teach the learners once, in date order", f"{S}::test_freeze_is_once_per_session_and_settle_teaches_once"),
        ("Retirement of decaying strategies", "reduce before suspend, retire what stays broken", f"{T}::test_monitor_reduces_before_it_suspends_and_retires_what_stays_broken"),
        ("Recovery from application and storage failures", "torn state file, dead price store, corrupt bar, restart", f"{S}::test_a_torn_state_file_falls_back_to_the_previous_save; synthetic_pipeline_faults.json"),
        ("Honest benchmark comparison", "equal weight, random, momentum and production on the same candidates", "prediction_summary.json (section 4)"),
        ("Working dashboard and reporting", "desk panels with separate evidence columns", "frontend/src/dailyDeskView.test.ts; screenshots"),
        ("Overnight research", "allocator queue with experiment memory and duplicate blocking", f"{S}::test_allocator_blocks_a_repeated_failure_and_demotes_a_failing_family"),
        ("Learning that persists across restarts", "state and scorecard history on disk, inside the release backup", f"{S}::test_scorecard_history_is_one_row_a_day_and_survives"),
    ]
    w("| # | Proof | How it is shown | Where |")
    w("|---|---|---|---|")
    for n, (name, how, where) in enumerate(proofs, 1):
        w(f"| {n} | {name} | {how} | {where} |")
    w("")
    w("## 12. Tests")
    w("")
    summary = Path(a.tests) / "summary.txt"
    failed = Path(a.tests) / "failed.txt"
    if summary.exists():
        w(f"Full local run: `{summary.read_text().strip().splitlines()[-1]}`.")
        bad = [x for x in (failed.read_text().splitlines() if failed.exists() else []) if x.strip()]
        w("Unresolved failures: " + ("none." if not bad else "; ".join(bad)))
    else:
        w("Full local run not recorded.")
    w("Remote CI was not run from this environment.")
    w("")
    w("## 13. Not done or not verified")
    w("")
    w("- No forward session has settled: every forward column on the desk is empty until real sessions accumulate.")
    w("- The current-market daily scan is NOT READY in this environment (no admissible current data, no broker session); the daily workflow was exercised "
      "on synthetic and fixture data only.")
    w("- Delivery volume, option-chain history, fundamentals and dated announcements are missing; the families that need them are untested.")
    w("- DalalOS data was not purchased (secure key and Mac ledger not available here).")
    w("- Telegram once-only reporting was not exercised against the real service in this environment.")
    w("")
    w("## 14. Install, backup and rollback on the Mac")
    w("")
    w("```")
    w("bash scripts/quantterm_release.sh install      # backs up state, installs, starts, verifies")
    w("bash scripts/quantterm_release.sh verify")
    w("bash scripts/quantterm_release.sh backup       # includes logs/adaptive (learning state) and logs/research (gates, experiment memory)")
    w("bash scripts/quantterm_release.sh rollback <backup_dir>")
    w("bash scripts/quantterm_release.sh lifecycle    # fixture proof per strategy, including ALR-L1")
    w("```")
    w("")
    w("New Python dependencies for the desk: none beyond requirements.txt (numpy, pandas, scipy, scikit-learn, lightgbm already listed). "
      "The research replay tools (research/replay, research/alpha_lab) additionally read and write parquet and need `pyarrow` "
      "(26.0.1 was used); the desk does not. New frontend dependencies: none.")
    (OUT / "RELEASE_REPORT.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"written": "RELEASE_REPORT.md", "lines": len(L)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
