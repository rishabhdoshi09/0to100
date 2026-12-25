"""Integrated simulated trading month: five market regimes, operational interruptions and data failures.

    PYTHONPATH=. python -m research.synth_lab.sim_month --seeds 3 --workers 2 --out <dir>/sim_month.json

Drives the SAME production path as research.synth_lab.pipeline (scanner, adaptive service freeze/settle/learn,
concentration gate, paper book with India cash costs + 3 bp slippage) over one month (22 sessions) per regime, once
clean and once with every fault of the pipeline packed into the month. Each run is then classified:

* ENGINEERING_DEFECT: a safety/integrity property was violated (a fault not handled, a limit breached, a session
  frozen or settled twice, a corrupt bar changing the book...). Fix the code; the P&L of that run is not evidence.
* ECONOMIC_LOSS: every property held and the month still lost money after costs. That is the strategy, not a bug.
* ECONOMIC_GAIN / FLAT: every property held; result >= 0.

The P&L of a synthetic month is not market evidence and is never used to tune anything.
SYNTHETIC LABORATORY · NOT MARKET EVIDENCE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

MONTH_SESSIONS = 22
# Every pipeline fault, packed into one month (session index inside the month).
FAULTS_MONTH = {2: "torn_state_file", 4: "duplicate_delivery", 6: "hollow_scan", 8: "price_store_down",
                10: "missed_session", 12: "stale_scan_replayed", 15: "corrupt_bar_at_mark", 18: "process_restart"}
FLAT_BAND_PCT = 0.05            # |month result| below this share of capital = FLAT


def month_scenarios():
    from research.synth_lab.market import Scenario
    return [
        Scenario("month_profitable", market_drift=0.0010, signal=((0, 1.0),), note="rising market, planted signal on"),
        Scenario("month_random", market_drift=0.0, signal=((0, 0.0),), note="no drift, no signal: pure noise"),
        Scenario("month_adverse", market_drift=-0.0015, signal=((0, -1.0),), note="falling market, signal reversed"),
        Scenario("month_sideways", market_drift=0.0, market_vol=0.005, signal=((0, 0.3),),
                 note="flat low-volatility market, weak signal"),
        Scenario("month_regime_reversal", market_drift=0.0008, signal=((0, 1.0), (11, -1.0)),
                 events=(("crash", 10, -0.06),), note="signal works, 6% crash on session 10, then flips sign"),
    ]


def month_scenarios_v2():
    """Acceptance set (26 Dec): the five regimes plus stress regimes with their events INSIDE the month."""
    from research.synth_lab.market import Scenario
    return month_scenarios() + [
        Scenario("month_gaps", events=(("gaps", 0, 0.03),), note="large overnight gaps through stops and triggers"),
        Scenario("month_illiquid", events=(("illiquid", 5, 0.02),), note="volume collapses in half the names from session 5"),
        Scenario("month_false_breakouts", signal=((0, 0.0),), events=(("fakeout", 0, 0.06),),
                 note="breakouts on volume that reverse; no planted signal"),
        Scenario("month_crash", events=(("crash", 10, -0.09),), note="one-session 9% fall on session 10, then high volatility"),
    ]


SKILL_ARMS = ("benchmark", "adaptive", "lane", "equal_weight")


def skill_metrics(rs: list[dict]) -> dict:
    """Selection skill and confidence honesty from the pipeline's own per-slot R arms (no new assumptions).
    selection_skill_r = lane R per slot - equal-weight R per slot (what choosing names added);
    false_confidence = runs whose learner ends in TRUST although the market had no planted signal."""
    import numpy as np
    def arm(k):
        xs = [r.get("r_per_slot", {}).get(k) for r in rs if r.get("classification") != "ENGINEERING_DEFECT"]
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None
    a = {k: arm(k) for k in SKILL_ARMS}
    skill = (a["lane"] - a["equal_weight"]) if a["lane"] is not None and a["equal_weight"] is not None else None
    adapt = (a["adaptive"] - a["benchmark"]) if a["adaptive"] is not None and a["benchmark"] is not None else None
    return {"r_per_slot": a, "selection_skill_r": skill, "adaptive_minus_fixed_r": adapt,
            "trust_end_states": sum(1 for r in rs if str(r.get("final_state")) == "TRUST"),
            "capital_entries_per_session": (float(np.mean([r.get("entries", 0) / max(1, r.get("sessions") or 1) for r in rs])) if rs else None)}


NO_SIGNAL = {"month_random", "month_false_breakouts"}


def classify(run: dict) -> str:
    if run.get("violations"):
        return "ENGINEERING_DEFECT"
    if any(not f.get("handled") for f in run.get("faults") or []):
        return "ENGINEERING_DEFECT"
    total = float(run.get("paper_pnl_pct") or 0.0) + float(run.get("unrealized_pnl_pct") or 0.0)
    if total <= -FLAT_BAND_PCT:
        return "ECONOMIC_LOSS"
    if total >= FLAT_BAND_PCT:
        return "ECONOMIC_GAIN"
    return "FLAT"


def summarize(runs: list[dict]) -> dict:
    import numpy as np
    by: dict[str, dict] = {}
    for r in runs:
        r["classification"] = classify(r)
        r["month_result_pct"] = round(float(r.get("paper_pnl_pct") or 0.0) + float(r.get("unrealized_pnl_pct") or 0.0), 3)
    for name in sorted({r["scenario"] for r in runs}):
        rs = [r for r in runs if r["scenario"] == name]
        cls: dict[str, int] = {}
        for r in rs:
            cls[r["classification"]] = cls.get(r["classification"], 0) + 1
        rr = [x for r in rs if r["classification"] != "ENGINEERING_DEFECT" for x in r.get("closed_r") or []]
        by[name] = {
            "runs": len(rs), "classes": cls,
            "engineering_violations": [v for r in rs for v in r.get("violations") or []][:10],
            "faults_unhandled": [f for r in rs for f in r.get("faults") or [] if not f.get("handled")][:10],
            "month_result_pct_clean": [r["month_result_pct"] for r in rs if not r["faults_injected"]],
            "month_result_pct_faulty": [r["month_result_pct"] for r in rs if r["faults_injected"]],
            "realized_pct_mean": float(np.mean([r["paper_pnl_pct"] for r in rs])),
            "costs_pct_mean": float(np.mean([r.get("costs_pct") or 0.0 for r in rs])),
            "max_drawdown_pct": max(r["max_drawdown_pct"] for r in rs),
            "closed_trades": len(rr), "mean_r": (float(np.mean(rr)) if rr else None),
            "win_rate": (float(np.mean([x > 0 for x in rr])) if rr else None),
            "entries_mean": float(np.mean([r["entries"] for r in rs])),
            "final_states": sorted({str(r["final_state"]) for r in rs}),
            **skill_metrics(rs),
        }
        if name in NO_SIGNAL:
            by[name]["false_confidence_runs"] = by[name]["trust_end_states"]
    return by


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sessions", type=int, default=MONTH_SESSIONS)
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=("v1", "v2"), default="v1", help="v1 = registered month set; v2 = acceptance set")
    a = ap.parse_args()
    os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_simmonth_rt_"))
    from data import egress_guard
    egress_guard.install()
    from research.synth_lab.pipeline import EVIDENCE, run_one
    want = {s for s in a.scenarios.split(",") if s}
    pool = month_scenarios_v2() if a.set == "v2" else month_scenarios()
    scen = [s for s in pool if not want or s.name in want]
    jobs = [(sc, seed, faulty, a.sessions, FAULTS_MONTH) for sc in scen for seed in range(1, a.seeds + 1)
            for faulty in (False, True)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        runs = list(ex.map(run_one, jobs))
    by = summarize(runs)
    eng = sum(1 for r in runs if r["classification"] == "ENGINEERING_DEFECT")
    report = {"evidence_class": EVIDENCE, "run_utc": datetime.now(timezone.utc).isoformat(),
              "what_ran": "production scanner, adaptive service, concentration gate and paper book; one month per regime",
              "config": {"set": a.set, "seeds": a.seeds, "sessions": a.sessions, "fault_sessions": FAULTS_MONTH,
                         "flat_band_pct": FLAT_BAND_PCT},
              "runs": len(runs), "engineering_defect_runs": eng,
              "economic_loss_runs": sum(1 for r in runs if r["classification"] == "ECONOMIC_LOSS"),
              "scenarios": by,
              "per_run": [{k: r.get(k) for k in ("scenario", "seed", "faults_injected", "classification",
                                                   "month_result_pct", "paper_pnl_pct", "unrealized_pnl_pct",
                                                   "costs_pct", "entries", "closed_trades", "max_drawdown_pct",
                                                   "exit_reasons", "final_state", "violations")} for r in runs],
              "not_measured": "missed winners / avoided losers and probability calibration need per-candidate outcomes the "
                              "pipeline does not emit; capital utilisation is approximated by entries per session",
              "limits": "Daily bars; one month cannot show skill; the learner barely settles inside a month (10-session "
                        "labels), so the fixed rule orders most lanes. Synthetic P&L says nothing about real markets."}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"runs": len(runs), "engineering_defect_runs": eng,
                      "classes": {k: v["classes"] for k, v in by.items()}}, default=str)[:2000])
    return 0 if eng == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
