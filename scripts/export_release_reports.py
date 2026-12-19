"""Copy the release's measured results into the repository as small summaries (no market data, no symbols' prices).

    PYTHONPATH=. python scripts/export_release_reports.py

Reads the full reports under the replay store and the synthetic store and writes
docs/research/alpha_release_2026-12/*.json, which the desk, the scorecard and the allocator read.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUT = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12"
SIM = "HISTORICAL SIMULATION · survivorship-limited panel · NOT EVIDENCE OF AN EDGE"
SYN = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _w(name: str, data) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, default=str))


def _r(v, nd=4):
    return round(float(v), nd) if isinstance(v, (int, float, np.floating)) and v is not None else v


def limitations(replay: Path) -> dict:
    """What the replay cannot see, and how far that could move its numbers."""
    import pandas as pd
    from research.alpha_lab import panel as P
    from research.replay import dataset as DS
    df = DS.build()
    df = df[df["date"] >= pd.Timestamp("2018-01-01")]
    F = P.load()
    close = F["close"]
    sym = P.symbols()["symbol"]
    last = close.apply(lambda s: s.last_valid_index())
    cutoff = close.index[-60]
    gone = {str(sym.get(k) or k).upper() for k, d in last.items() if d is not None and d < cutoff}
    is_gone = df["symbol"].isin(gone)
    uni = _load(Path("/root/qt_upstox/universe.json")) or {}
    base = float(df["bs_y"].mean())
    sens = [{"share_of_candidates_from_missing_names": s, "each_loses_extra_r": 1.0, "lane_result_moves_by_r_per_slot": round(-s * 1.0, 4)}
            for s in (0.01, 0.02, 0.05, 0.10)]
    return {"evidence_class": SIM, "window": [str(df["date"].min())[:10], str(df["date"].max())[:10]],
            "survivorship": {"names_in_panel": int(close.shape[1]), "suspended_or_delisted_listed_by_source": uni.get("suspended_listed", 1724),
                             "suspended_or_delisted_served": uni.get("suspended_served", 12),
                             "panel_names_that_stopped_trading_before_the_end": len(gone),
                             "candidate_rows_from_those_names": int(is_gone.sum()), "share_of_candidate_rows": _r(is_gone.mean()),
                             "their_mean_r_per_signal": _r(df.loc[is_gone, "bs_y"].mean()) if is_gone.any() else None,
                             "all_candidates_mean_r_per_signal": _r(base),
                             "text": "Names that later left the exchange are almost all missing, so candidates that ended in a collapse or delisting "
                                     "are under-represented. The direction of the bias is upward (results look better than they were)."},
            "sensitivity": sens,
            "sensitivity_text": "If the missing names had supplied the stated share of candidates and each had lost one R more than average, the lane's "
                                "result would move by the amount shown. A 2% share would already erase the lead's +0.034R a slot by more than half.",
            "datasets_absent": [
                {"dataset": "delivery volume", "periods": "all of 2017-2025", "effect": "delivery-based scanner reasons never fire; the delivery family is untested"},
                {"dataset": "intraday bars", "periods": "before 2022; after 2022 only 152 instruments at 30 minutes", "effect": "entries and exits are settled on daily bars; a stop and a target inside one bar resolve to the stop"},
                {"dataset": "bid, ask and depth", "periods": "all", "effect": "fills are at the trigger or the open plus the fixed slippage in core.costs; no queue or impact model"},
                {"dataset": "derivatives history (open interest, option chains)", "periods": "all", "effect": "index F&O is not part of the replay"},
                {"dataset": "corporate-action events", "periods": "all", "effect": "returns use the source's adjusted series; a one-day move above 45% is masked as unknown"},
            ],
            "other": ["The universe is filtered at Rs 1 crore median daily turnover as of each session.",
                      "The replay years 2017-2025 were already used by earlier studies: nothing here is a confirmation.",
                      "The account simulation uses a fixed Rs 50,000 risk a trade and does not compound."]}


def memory_seed(trials, stage_a, stage_b, intraday, pol, pred, pred_x5) -> None:
    """The experiments this release ran, as the allocator's starting memory: what failed, why, and on which data."""
    from research.allocator import fingerprint
    rows = []
    data = "daily_prices:2,316 instruments, 2016-01-01 to 2025-10-31"

    def add(family, mechanism, verdict, trials_n, result, cause, source, at, regime="2017-2024, all regimes", data_=data):
        rows.append({"at": at, "fingerprint": fingerprint(family, mechanism, data_), "family": family, "mechanism": mechanism, "data": data_,
                     "verdict": verdict, "trials": int(trials_n), "result": result, "failure_cause": cause, "regime": regime,
                     "evidence_class": SIM, "source": source})
    count: dict[str, int] = {}
    for t in trials:
        for f in t.get("families") or []:
            count[f] = count.get(f, 0) + 1
    tested = {tuple(r["families"]): r for r in stage_b.get("results") or []}
    at_a, at_b = stage_a.get("run_utc", ""), stage_b.get("run_utc", "")
    for fam, best in (stage_a.get("by_family_best") or {}).items():
        went = [r for fams, r in tested.items() if fam in fams]
        cause = ("its best window-A candidates did not hold on window B: " + "; ".join(f"{r['name']} t={r['t']:+.2f}" for r in went)) if went else \
                f"no candidate cleared the window-A bar (best t {best['t']:+.2f}, bar {2.5}) after costs and the family cap"
        add("price_volume_daily", fam, "FAILED", count.get(fam, 1), {"best_window_a": best, "window_b": [{"name": r["name"], "t": r["t"]} for r in went]},
            cause, "research.alpha_lab.discover (alpha-lab-v1)", at_b or at_a)
    rules: dict[str, list] = {}
    for r in intraday.get("ranked") or []:
        rules.setdefault(r.get("rule", "?"), []).append(r)
    for rule, rs in rules.items():
        best = max(rs, key=lambda r: r.get("t", 0))
        add("intraday", rule, "FAILED", len(rs), {"best_t": best.get("t"), "best_net_annual": best.get("net_annual")},
            f"no variant cleared t >= 2.5 on window A after intraday costs (best t {best.get('t', 0):+.2f})",
            "research.alpha_lab.intraday (alpha-lab-intraday-v1)", intraday.get("run_utc", ""), regime="2022-01 to 2023-06",
            data_="intraday_bars:152 instruments, 30-minute, 2022-01-03 to 2025-10-31")
    if pol:
        ch = pol["chosen_on_design"]["executable_today"]
        add("exit_policy", "ten exit policies x four entries on the scanner's top five", "FAILED", pol["cells_tried"],
            {"chosen": ch["cell"], "test_vs_production": ch["test"]["vs_production"], "test_r_per_slot": ch["test"]["r_per_slot"]},
            f"the cell chosen on 2018-2021 ({ch['cell']}) improved 2022-2025 by {ch['test']['vs_production']['mean']:+.3f}R a slot, t "
            f"{ch['test']['vs_production']['t']:+.2f}, below the pre-set bar of 2.24; no cell was profitable after costs with t >= 2",
            "research.replay.policy_study", pol["run_utc"], regime="design 2018-2021, test 2022-2025")
        add("execution", "enter at the signal session's close instead of the next day's trigger (needs a scan before the close)", "INCONCLUSIVE", 10,
            {"close_vs_production_test": pol["cells"]["close|X0_production"]["top_five_test"]["vs_production"]},
            "better than the buy-stop by about 0.03R a slot in the replay, but it needs a scan before the close and real quotes: not executable yet",
            "research.replay.policy_study", pol["run_utc"])
    if pred:
        lad = pred["model_ladder"]["ridge_over_production"]
        add("ranking_models", "learned ranking of scanner candidates (ridge on within-session ranks)", "LEAD", 6,
            {"over_production": lad, "top_five_r_per_slot": pred["top_five_r_per_slot"]["ridge"]["mean"]},
            "beats the fixed desk rule but is not profitable after costs on the account", "research.replay.predict", pred["run_utc"], regime="2019-2025")
        add("ranking_models", "profit probability once filled (logistic, boosting)", "FAILED", 2, {"brier_skill": pred["probabilities"]["profit"]["boosting"]["brier_skill"]},
            "no skill over the base rate out of sample", "research.replay.predict", pred["run_utc"], regime="2019-2025")
    if pred_x5:
        m = pred_x5["top_five_r_per_slot"]["momentum"]
        add("momentum", "momentum-ranked scanner candidates, wide stop: registered forward test", "LEAD", 12,
            {"r_per_slot": m["mean"], "t": m["t"], "by_year": m["by_year"], "rupees_per_year": m["portfolio"]["rupees_per_year"]},
            "", "research.replay.predict --policy stop|X5_stop_1.5x", pred_x5["run_utc"], regime="2019-2025; 2019 and 2025 negative")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiment_memory.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def main() -> int:
    replay = Path("/root/qt_upstox_alpha/replay")
    disc = Path("/root/qt_upstox_alpha/discovery")
    diag, pol, integ = _load(replay / "economic_diagnosis.json"), _load(replay / "policy_study.json"), _load(replay / "integrated_replay.json")
    pred = _load(replay / "prediction_report.json")
    pred_x5 = _load(replay / "prediction_report_stop_X5_stop_1.5x.json")
    seed = _load(Path(__file__).resolve().parents[1] / "product" / "adaptive" / "seed_state.json") or {}
    fill = _load(Path(__file__).resolve().parents[1] / "product" / "adaptive" / "fill_model.json") or {}
    if diag:
        _w("economic_diagnosis.json", diag)
    if pol:
        cells = {k: {w: {a: _r(v[f"top_five_{w}"][a]) for a in ("r_per_slot", "t", "fill_rate", "win_rate", "profit_factor")} | {
            "vs_production": _r(v[f"top_five_{w}"]["vs_production"]["mean"]), "vs_production_t": _r(v[f"top_five_{w}"]["vs_production"]["t"], 2)}
            for w in ("design", "test")} for k, v in pol["cells"].items()}
        _w("policy_study_summary.json", {k: pol[k] for k in ("schema", "evidence_class", "run_utc", "design_window", "test_window", "candidates",
                                                               "top_five_slots", "cells_tried", "simulator_max_difference_from_production_r",
                                                               "production", "chosen_on_design")} | {"cells": cells})
    for name, p in (("prediction_summary.json", pred), ("prediction_summary_lead_policy.json", pred_x5)):
        if p:
            _w(name, p)
    if integ:
        d = integ["clean"]["adaptive_minus_benchmark"]
        _w("integrated_replay_summary.json", dict(integ, adaptive_minus_benchmark={"mean": d["mean"], "se": abs(d["mean"] / d["t"]) if d["t"] else None,
                                                                                    "t": d["t"], "days": d["days"]}))
    a_sel, a_b = _load(disc / "alpha-lab-v1" / "selection.json"), _load(disc / "alpha-lab-v1" / "stage_b.json")
    a_tr = _load(disc / "alpha-lab-v1" / "trials_a.json")
    a_st = _load(disc / "alpha-lab-v1" / "stage_a.json")
    i_sel, i_a = _load(disc / "alpha-lab-intraday-v1" / "selection.json"), _load(disc / "alpha-lab-intraday-v1" / "stage_a.json")
    alpha = {"evidence_class": SIM}
    if a_sel and a_b:
        alpha["daily"] = {"programme": a_sel["programme"], "window_a": a_sel["window_a"], "window_b": a_sel["window_b"], "rules": a_sel["rules"],
                          "selection_sha256": a_sel["sha256"], "trials_on_window_a": len(a_tr or []),
                          "trials_by_method": (a_st or {}).get("trials"), "features": (a_st or {}).get("features"),
                          "best_trial_deflated_sharpe": (a_st or {}).get("best_trial_deflated_sharpe"),
                          "best_by_family_on_window_a": (a_st or {}).get("by_family_best"), "blocked_mechanisms": (a_st or {}).get("blocked_mechanisms"),
                          "tested_on_window_b": a_b["tested"], "leads": a_b["leads"], "baselines": a_b["baselines"],
                          "results": [{k: r.get(k) for k in ("name", "families", "t", "net_excess_annual", "gross_excess_annual", "turnover", "p_one_sided",
                                                             "bh_pass", "verdict", "ic_mean", "top5_net_excess_annual")} | {"window_a_t": r["a"]["t"],
                                                                                                                              "window_a_net_excess_annual": r["a"]["net_excess_annual"]}
                                      for r in a_b["results"]]}
    if i_sel:
        alpha["intraday"] = {"programme": i_sel["programme"], "window_a": i_sel["window_a"], "window_b": i_sel["window_b"], "rules": i_sel["rules"],
                             "candidates_that_passed_window_a": len(i_sel["candidates"]),
                             "trials": (i_a or {}).get("trials"), "days": (i_a or {}).get("days"), "names": (i_a or {}).get("names"),
                             "costs": (i_a or {}).get("costs"),
                             "best_on_window_a": [{k: r.get(k) for k in ("key", "t", "net_annual", "hit_rate")}
                                                  for r in sorted((i_a or {}).get("ranked") or [], key=lambda r: -r.get("t", 0))[:5]]}
    _w("alpha_lab_summary.json", alpha)
    lim = limitations(replay)
    _w("replay_limitations.json", lim)
    memory_seed(a_tr or [], a_st or {}, a_b or {}, i_a or {}, pol or {}, pred or {}, pred_x5 or {})

    # --- intelligence scorecard, replay section ---
    if diag and integ and pred:
        c = integ["clean"]
        pb = pred["probabilities"]
        tops = pred["top_five_r_per_slot"]
        lead = (pred_x5 or {}).get("top_five_r_per_slot", {}).get("momentum", {})
        _w("scorecard_replay.json", {
            "available": True, "evidence": SIM, "window": integ["window"], "sessions": integ["sessions_measured"],
            "prediction_accuracy": {"fill_brier_skill": _r(pb["fill"]["boosting"]["brier_skill"]), "fill_brier_skill_live_model": _r((fill.get("walk_forward") or {}).get("brier_skill")),
                                    "profit_given_fill_brier_skill": _r(pb["profit"]["boosting"]["brier_skill"]), "rank_ic_ridge": _r(pred["rank_ic"]["ridge"]["mean"]),
                                    "text": "The chance of a fill is predictable (Brier skill 0.33). Profit once filled is not: no model beat the base rate."},
            "calibration": {"fill_gap": _r(pb["fill"]["boosting"]["calibration_gap"]), "profit_gap": _r(pb["profit"]["boosting"]["calibration_gap"]),
                            "text": "Fill probability is calibrated to within one point; no profit probability is shown because it has no skill."},
            "top_five_uplift": {"production_over_equal_weight": _r(tops["production"]["vs_equal_weight"]["mean"]), "production_t": _r(tops["production"]["vs_equal_weight"]["t"], 2),
                                "ridge_over_equal_weight": _r(tops["ridge"]["vs_equal_weight"]["mean"]), "ridge_t": _r(tops["ridge"]["vs_equal_weight"]["t"], 2),
                                "online_learner_over_production": _r(c["adaptive_minus_benchmark"]["mean"]), "online_learner_t": _r(c["adaptive_minus_benchmark"]["t"], 2),
                                "text": "The fixed desk rule picks no better than the average candidate. Learned rankings pick about 0.04R a slot better."},
            "net_expectancy": {"r_per_slot": {a: _r(v["mean"]) for a, v in c["arms"].items()}, "t": {a: _r(v["t"], 2) for a, v in c["arms"].items()},
                               "rupees_per_year": {a: round(v["portfolio"].get("rupees_per_year") or 0) for a, v in c["arms"].items()},
                               "lead_ALR_L1_r_per_slot": _r(lead.get("mean")), "lead_ALR_L1_t": _r(lead.get("t"), 2),
                               "text": "After costs the lane loses with the fixed rule, loses less with the learner, and is about flat when losing setups are suspended."},
            "adaptation_delay": {"regime_changes_detected": c["event_counts"].get("learner:REGIME_CHANGE", 0), "champion_replacements": c["event_counts"].get("learner:REPLACE", 0),
                                 "text": "Real history has no labelled break dates, so delay is measured in the synthetic section only."},
            "false_discoveries": {"daily_candidates_tested_once": (alpha.get("daily") or {}).get("tested_on_window_b"), "survived": (alpha.get("daily") or {}).get("leads"),
                                  "intraday_candidates_past_design": (alpha.get("intraday") or {}).get("candidates_that_passed_window_a"),
                                  "exit_policy_chosen_on_design_held_on_test": bool(pol["chosen_on_design"]["executable_today"]["improvement_held_on_test"]) if pol else None,
                                  "leads_registered_for_forward_test": 1,
                                  "text": "Every candidate found on the design window failed on the test window. One lead is registered for a forward test."},
            "drawdown": {"rupees": {a: round(v["portfolio"].get("max_drawdown_rupees") or 0) for a, v in c["arms"].items()},
                         "text": "Simulated account, fixed Rs 50,000 risk a trade, 2018-2025."},
            "learning_contribution": {"adaptive_minus_benchmark_r": _r(c["adaptive_minus_benchmark"]["mean"]), "t": _r(c["adaptive_minus_benchmark"]["t"], 2),
                                      "years_ahead": f"{c['adaptive_minus_benchmark']['years_ahead']} of {c['adaptive_minus_benchmark']['years']}",
                                      "governed_minus_benchmark_r": _r(c["governed_minus_benchmark"]["mean"]), "governed_t": _r(c["governed_minus_benchmark"]["t"], 2),
                                      "sessions_without_entries_governed": c["arms"]["governed"]["sessions_without_entries"],
                                      "with_live_feature_set": (seed.get("replay_with_live_features") or {}).get("adaptive_minus_benchmark"),
                                      "text": "Learning ON beat OFF by 0.019R a slot, not conclusively (t 1.7). Suspending losing setups added more, mostly by not trading."},
            "data_quality": {"names": lim["survivorship"]["names_in_panel"], "delisted_served": lim["survivorship"]["suspended_or_delisted_served"],
                             "delisted_listed": lim["survivorship"]["suspended_or_delisted_listed_by_source"],
                             "text": "Survivorship-limited: 12 of 1,724 suspended or delisted names are in the panel. Delivery and derivatives history are absent."}})

    # --- synthetic section ---
    syn = _load(Path("/root/qt_upstox_alpha/synth/adaptation.json"))
    faults = _load(Path("/root/qt_upstox_alpha/synth/pipeline_faults.json"))
    if syn:
        sc = syn["scenarios"]
        changing = [k for k, v in sc.items() if v.get("detection_delay")]
        still = [k for k, v in sc.items() if "false_alarms_per_100" in v]
        delays = [sc[k]["detection_delay"]["median"] for k in changing if sc[k]["detection_delay"]["median"] is not None]
        avg = lambda key, keys=None: float(np.mean([sc[k][key] for k in (keys or sc) if sc[k].get(key) is not None]))   # noqa: E731
        better = sum(1 for k in sc if (sc[k].get("regret_vs_best_fixed") or 0) < (sc[k].get("benchmark_regret_vs_best_fixed") or 0))
        found = sum(sc[k]["detection_delay"]["detected_or_recovered"] for k in changing)
        of = sum(sc[k]["detection_delay"]["of"] for k in changing)
        fa = max(sc[k]["false_alarms_per_100"] for k in still)
        fr = max(sc[k]["false_rollbacks_per_100"] for k in still)
        unmeasured = {"value": None, "text": "Not measured in the laboratory."}
        _w("scorecard_synthetic.json", {
            "available": True, "evidence": SYN, "seeds": len(syn["seeds"]), "scenarios": len(sc),
            "prediction_accuracy": {"rolling_ic_improvement": {k: sc[k].get("rolling_ic_improvement") for k in sc},
                                    "text": f"Ranking skill of the adaptive lane minus the fixed rule: {avg('rolling_ic_improvement', changing):+.3f} "
                                            f"on changing markets, {avg('rolling_ic_improvement', still):+.3f} on unchanged and random ones."},
            "calibration": unmeasured, "net_expectancy": {"value": None, "text": "Planted outcomes: an expectancy here says nothing about markets."},
            "drawdown": {"value": None, "text": f"The drawdown safety stop was in force for {100 * avg('share_stopped'):.0f}% of sessions on average."},
            "data_quality": {"value": None, "text": f"{len(syn['seeds'])} independent seeds, {len(sc)} scenarios, "
                                                    f"{sum(1 for k in sc if k.startswith('u_'))} of them unseen when the settings were chosen."},
            "top_five_uplift": {"adaptive": {k: sc[k].get("top5_adaptive") for k in sc}, "benchmark": {k: sc[k].get("top5_benchmark") for k in sc},
                                "told_the_regime": {k: sc[k].get("top5_told_regime") for k in sc},
                                "text": f"Top five, average of {len(sc)} scenarios: adaptive {avg('top5_adaptive'):+.3f}R a slot, fixed rule "
                                        f"{avg('top5_benchmark'):+.3f}R, a learner told the regime {avg('top5_told_regime'):+.3f}R."},
            "adaptation_delay": {"median_sessions_by_scenario": {k: sc[k]["detection_delay"] for k in changing},
                                 "text": f"A planted change was detected in {found} of {of} cases; the median delay across scenarios is "
                                         f"{float(np.median(delays)) if delays else 0:.0f} sessions. Gradual changes are mostly not detected as breaks.",
                                 "median_of_medians": float(np.median(delays)) if delays else None,
                                 "recovery_sessions": {k: sc[k].get("recovery_sessions") for k in changing},
                                 "ten_session_measure": {k: {"adaptive": sc[k].get("ten_session_adaptive"), "benchmark": sc[k].get("ten_session_benchmark"),
                                                             "withheld_feedback": sc[k].get("ten_session_legacy")} for k in changing}},
            "false_discoveries": {"false_alarms_per_100_sessions": {k: sc[k]["false_alarms_per_100"] for k in still},
                                  "false_rollbacks_per_100_sessions": {k: sc[k]["false_rollbacks_per_100"] for k in still},
                                  "text": f"On unchanged and random markets: at most {fa:.2f} false break alarms and {fr:.2f} false rollbacks per 100 sessions."},
            "learning_contribution": {"text": f"Cumulative regret against the best fixed choice is lower for the adaptive lane than for the fixed "
                                              f"rule in {better} of {len(sc)} scenarios.",
                                      "regret_vs_best_fixed": {k: sc[k].get("regret_vs_best_fixed") for k in sc},
                                      "benchmark_regret_vs_best_fixed": {k: sc[k].get("benchmark_regret_vs_best_fixed") for k in sc},
                                      "withheld_feedback_regret_vs_best_fixed": {k: sc[k].get("legacy_regret_vs_best_fixed") for k in sc},
                                      "transition_loss": {k: {"adaptive": sc[k].get("transition_loss"), "benchmark": sc[k].get("transition_loss_benchmark"),
                                                              "withheld_feedback": sc[k].get("transition_loss_legacy")} for k in changing}},
            "reported_design": syn.get("reported_design"), "without_drawdown_stop": syn.get("without_drawdown_stop"),
            "pipeline_faults": faults, "config": syn.get("config")})
        _w("synthetic_adaptation.json", syn)
    print(json.dumps({"written": sorted(p.name for p in OUT.glob("*.json")), "at": datetime.now(timezone.utc).isoformat()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
