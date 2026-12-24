"""Why does adaptation help or hurt? Session-level diagnostics on synthetic markets with KNOWN change points.

    PYTHONPATH=. python -m research.synth_lab.adaptive_diagnostics --out <dir>      (resumable, one JSON per run)

Seeds 2000..2004 (disjoint from the registered comparison's 1000..1009 and the 22 Dec pipeline's 0..1), clean runs,
100 sessions, production code via research.synth_lab.pipeline.run_one. Per run, from the frozen decisions, the
settled forward rows and the ranker's own state:
- adaptation speed: sessions from the true change point to the first defensive action (REDUCE / SAFETY_STOP /
  ROLLED_BACK) and to the first changepoint break;
- false detection: defensive actions or breaks before any change (or at all, in scenarios without one);
- churn: champion switches and state changes;
- value: adaptive − benchmark R per slot before and after the change (settled rows, by decision session).
SYNTHETIC LABORATORY: mechanics only, never market evidence.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

SEEDS = tuple(range(2000, 2005))
SESSIONS = 100
CHANGE = {"bull": None, "random_walk": None, "disappearing_signal": 50, "sudden_reversal": 50, "u_short_signal": 30,
          "u_crash_then_reversal": 45, "crash": 40, "volatility_shock": 40}
DEFENSIVE = ("REDUCE", "SAFETY_STOP", "ROLLED_BACK")


def one(scenario: str, seed: int) -> dict:
    from product.adaptive import service as SV
    from research.synth_lab import market as M
    from research.synth_lab.pipeline import run_one
    mk = M.make(scenario, seed, sessions=SESSIONS)
    eidx = {str(mk.days[mk.first_eval + e].date()): e for e in range(SESSIONS)}
    trace = []
    orig = SV.Service.freeze

    def freeze(self, scan, **kw):
        out = orig(self, scan, **kw)
        if out.get("frozen"):
            trace.append({"e": eidx.get(str(out.get("session"))), "state": out.get("state"),
                          "influence": out.get("influence"), "champion": out.get("champion")})
        return out
    work = Path(tempfile.mkdtemp(prefix="diag_"))
    prev = tempfile.tempdir
    tempfile.tempdir = str(work)
    SV.Service.freeze = freeze
    try:
        res = run_one((scenario, seed, False, SESSIONS))
        base = next(work.glob("synth_*"))
        rows = [json.loads(x) for x in (base / "forward.jsonl").read_text().splitlines()] if (base / "forward.jsonl").exists() else []
        rk = SV.Service(base).load().ranker
        breaks = [eidx.get(str(b)[:10]) for b in rk.breaks]
    finally:
        SV.Service.freeze = orig
        tempfile.tempdir = prev
        shutil.rmtree(work, ignore_errors=True)
    cp = CHANGE.get(scenario)
    trace.sort(key=lambda t: (t["e"] is None, t["e"]))
    champs = [t["champion"] for t in trace]
    states = [t["state"] for t in trace]
    defensive_e = [t["e"] for t in trace if t["state"] in DEFENSIVE and t["e"] is not None]
    diff = {}
    for r in rows:
        a, b = (r.get("arms") or {}).get("adaptive"), (r.get("arms") or {}).get("benchmark")
        e = eidx.get(str(r.get("session")))
        if a is None or b is None or e is None:
            continue
        diff.setdefault("pre" if cp is None or e < cp else "post", []).append(a - b)
    out = {"scenario": scenario, "seed": seed, "change_point": cp, "frozen": len(trace),
           "champion_switches": int(sum(1 for i in range(1, len(champs)) if champs[i] != champs[i - 1])),
           "state_changes": int(sum(1 for i in range(1, len(states)) if states[i] != states[i - 1])),
           "sessions_by_state": {s: states.count(s) for s in set(states)},
           "breaks": [b for b in breaks if b is not None],
           "defensive_sessions": len(defensive_e),
           "first_defensive_after_change": (min([e for e in defensive_e if e >= cp], default=None) - cp
                                            if cp is not None and any(e >= cp for e in defensive_e) else None),
           "first_break_after_change": (min([b for b in breaks if b is not None and b >= cp], default=None) - cp
                                        if cp is not None and any(b is not None and b >= cp for b in breaks) else None),
           "false_defensive": len([e for e in defensive_e if cp is None or e < cp]),
           "false_breaks": len([b for b in breaks if b is not None and (cp is None or b < cp)]),
           "adaptive_minus_benchmark": {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in diff.items()},
           "r_per_slot": res["r_per_slot"], "final_state": res["final_state"]}
    return out


def summarise(runs: list[dict]) -> dict:
    by = {}
    for r in runs:
        by.setdefault(r["scenario"], []).append(r)
    out = {}
    for sc, rs in by.items():
        def m(key):
            v = [r[key] for r in rs if r.get(key) is not None]
            return float(np.mean(v)) if v else None
        pre = [r["adaptive_minus_benchmark"].get("pre", {}).get("mean") for r in rs]
        post = [r["adaptive_minus_benchmark"].get("post", {}).get("mean") for r in rs]
        out[sc] = {"runs": len(rs), "change_point": rs[0]["change_point"], "champion_switches": m("champion_switches"),
                   "state_changes": m("state_changes"), "false_defensive": m("false_defensive"), "false_breaks": m("false_breaks"),
                   "detect_defensive_delay": m("first_defensive_after_change"), "detect_break_delay": m("first_break_after_change"),
                   "detected_runs": sum(1 for r in rs if r.get("first_defensive_after_change") is not None),
                   "adaptive_minus_benchmark_pre": float(np.mean([x for x in pre if x is not None])) if any(x is not None for x in pre) else None,
                   "adaptive_minus_benchmark_post": float(np.mean([x for x in post if x is not None])) if any(x is not None for x in post) else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for sc in CHANGE:
            f = out / "runs" / f"{sc}_{seed}.json"
            if f.exists():
                continue
            r = one(sc, seed)
            from core.atomic_io import atomic_write_text
            atomic_write_text(f, json.dumps(r, default=str))
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    s = summarise(runs)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
