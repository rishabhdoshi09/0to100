"""PR-2026-12-26-CONTRACT-CHALLENGER: does a learner taught on paper-execution labels beat the incumbent? (synthetic)

    PYTHONPATH=. python -m research.synth_lab.contract_challenger --out <dir> [--workers 2]     (resumable)

Registered 26 Dec 2026 before any of these seeds was run (docs/research/preregistration_contract_challenger_2026-12-26.md).
Seeds 4100..4109, all 17 scenarios of research.synth_lab.market, 100 decision sessions, no injected faults.

Per scenario x seed: ONE synthetic market, ONE production scan per session (research.synth_lab.pipeline._scan), frozen
into two production adaptive services that differ only in the contract that labels their settled cohorts:

* incumbent  = product.adaptive.service.Service(base, warm_start=False)            (settle_plan, 10 sessions)
* challenger = Service(base, contract=PAPER_PRODUCTION_EOD)                          (trade_contract.settle, 11 sessions)

Both arms cold-start. Every lane pick of both arms is then evaluated under the SAME execution contract,
PAPER_PRODUCTION_EOD, on the 11 sessions after the decision (the market is generated with that tail so every decision
is final). Evaluation never feeds back into learning; learning and settlement only see bars up to the current session.

SYNTHETIC LABORATORY: says nothing about real-market profit and authorises nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

REG_ID = "PR-2026-12-26-CONTRACT-CHALLENGER"
SEEDS = tuple(range(4100, 4110))
SESSIONS = 100
TOP = 5
RISK_PCT = 0.5                 # one budget = 0.5% of capital (the contract's sizing)
REVERSAL_AT, REVERSAL_LEN = 50, 30
BOOT_DRAWS, BOOT_SEED = 10_000, 20261226
ARMS = ("incumbent", "challenger")
EVIDENCE = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"


def _contract():
    from product.trade_contract import PAPER_PRODUCTION_EOD
    return PAPER_PRODUCTION_EOD


def _spearman(a, b) -> float | None:
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(float)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate_pick(contract, plan, frame, i: int) -> dict:
    """One lane order placed after decision index ``i``, settled under ``contract`` on the next required sessions."""
    from product.trade_contract import settle
    n = contract.required_sessions
    f = frame.iloc[i + 1: i + 1 + n]
    bars = {k: f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")} if len(f) == n else None
    o = settle(contract, plan, bars)
    return {"status": o.status, "label": o.is_label, "filled": o.filled, "y": o.y if o.is_label else None,
            "r": o.r if o.filled else None, "exit_offset": o.exit_offset}


def run_pair(scenario: str, seed: int, sessions: int = SESSIONS, *, names: int = 60) -> dict:
    """Both arms on one market. Deterministic for (scenario, seed, sessions, names); no wall-clock field is returned."""
    import logging
    logging.disable(logging.WARNING)
    import numpy as np
    from product.adaptive import service as SV
    from research.synth_lab import market as M
    from research.synth_lab.pipeline import _scan

    contract = _contract()
    tail = contract.required_sessions
    mk = M.make(scenario, seed, names=names, sessions=sessions + tail)
    work = Path(tempfile.mkdtemp(prefix=f"cc_{scenario}_{seed}_"))
    try:
        bases = {a: work / a for a in ARMS}

        def svc(arm: str):
            if arm == "challenger":
                return SV.Service(bases[arm], contract=contract)
            return SV.Service(bases[arm], warm_start=False)

        symbols = sorted(mk.frames)
        sector = {s: f"SECTOR{j % 10}" for j, s in enumerate(symbols)}
        indexed = {s: f.set_index("date") for s, f in mk.frames.items()}
        score = mk.truth["score"]
        per = {a: {"lane_r": [], "ic": [], "influence": [], "state": [], "orders": 0, "fills": 0, "fill_r": [],
                   "unknown": 0, "pnl_by_day": {}} for a in ARMS + ("benchmark",)}
        bench_match, frozen, decisions = True, 0, []
        for e in range(sessions):
            i = mk.first_eval + e
            cut = {s: f.iloc[: i + 1] for s, f in indexed.items()}
            hist = lambda s, cut=cut: cut.get(s)                                   # noqa: E731
            store = {s: mk.frames[s].iloc[max(0, i - 299): i + 1].reset_index(drop=True) for s in symbols}
            scan = _scan(store)
            for r in scan.get("records") or []:
                r["sector"] = sector.get(str(r.get("symbol")), "")
            session = str(mk.days[i].date())
            cal = [str(d.date()) for d in mk.days[: i + 1]]
            snaps = {}
            for a in ARMS:
                out = svc(a).freeze(scan, history=hist)
                svc(a).settle(history=hist, calendar=cal)
                snaps[a] = SV._read(bases[a] / "cohorts" / f"{session}.json") if out.get("frozen") else None
            if not all(snaps.values()):
                continue
            frozen += 1
            if snaps["incumbent"]["picks"]["benchmark"] != snaps["challenger"]["picks"]["benchmark"] or \
                    snaps["incumbent"]["symbols"] != snaps["challenger"]["symbols"]:
                bench_match = False
            strength = mk.strength(i)
            truth = [strength * score[s] for s in snaps["incumbent"]["symbols"]]
            dec = {"e": e, "session": session, "candidates": len(snaps["incumbent"]["symbols"])}
            picks_by = {"incumbent": snaps["incumbent"]["picks"]["lane"], "challenger": snaps["challenger"]["picks"]["lane"],
                        "benchmark": snaps["incumbent"]["picks"]["benchmark"]}
            for a, picks in picks_by.items():
                snap = snaps["incumbent"] if a == "benchmark" else snaps[a]
                ys, unknown = [], 0
                for k in picks:
                    sym = snap["symbols"][k]
                    ev = evaluate_pick(contract, snap["plans"][k], indexed[sym], i)
                    per[a]["orders"] += 1
                    if not ev["label"]:
                        unknown += 1
                        continue
                    ys.append(ev["y"])
                    if ev["filled"]:
                        per[a]["fills"] += 1
                        per[a]["fill_r"].append(ev["r"])
                        day = e + 1 + ev["exit_offset"]
                        per[a]["pnl_by_day"][day] = per[a]["pnl_by_day"].get(day, 0.0) + RISK_PCT * ev["y"]
                slots = TOP - unknown
                per[a]["unknown"] += unknown
                per[a]["lane_r"].append(float(sum(ys) / slots) if slots > 0 else None)
                if a in ARMS:
                    per[a]["ic"].append(_spearman(snap["final"], truth) if strength != 0 else None)
                    per[a]["influence"].append(float(snap["influence"]) if not snap.get("lane_suspended") else 0.0)
                    per[a]["state"].append(snap["state"])
                dec[a] = [snap["symbols"][k] for k in picks]
            decisions.append(dec)
        own = {a: svc(a).forward() for a in ARMS}
        finals = {a: svc(a).load().ranker.state for a in ARMS}
    finally:
        shutil.rmtree(work, ignore_errors=True)

    def mean(xs):
        v = [x for x in xs if x is not None]
        return float(np.mean(v)) if v else None

    def drawdown(pnl: dict) -> float:
        if not pnl:
            return 0.0
        curve = np.cumsum([pnl.get(d, 0.0) for d in range(0, max(pnl) + 1)])
        curve = np.concatenate([[0.0], curve])
        return float((np.maximum.accumulate(curve) - curve).max())

    es = [d["e"] for d in decisions]
    arms = {}
    for a in ARMS + ("benchmark",):
        p = per[a]
        post = [r for e, r in zip(es, p["lane_r"]) if REVERSAL_AT <= e < REVERSAL_AT + REVERSAL_LEN]
        arms[a] = {"lane_r_per_slot": mean(p["lane_r"]), "orders": p["orders"], "fills": p["fills"],
                   "fill_rate": (p["fills"] / (p["orders"] - p["unknown"])) if p["orders"] - p["unknown"] > 0 else None,
                   "mean_r_per_fill": mean(p["fill_r"]), "unknown": p["unknown"],
                   "total_pct_capital": float(sum(p["pnl_by_day"].values())), "max_drawdown_pct": drawdown(p["pnl_by_day"]),
                   "post_reversal_lane_r": mean(post),
                   "lane_r_series": [None if r is None else round(r, 6) for r in p["lane_r"]]}
        if a in ARMS:
            arms[a].update(ic_vs_truth=mean(p["ic"]), mean_influence=mean(p["influence"]),
                           trust_share=(sum(1 for s in p["state"] if s == "TRUST") / len(p["state"])) if p["state"] else None,
                           final_state=finals[a],
                           own_label_forward={k: own[a].get(k) for k in ("sessions_settled", "error")} |
                           {"adaptive_minus_benchmark": (own[a].get("adaptive_minus_benchmark") or {}).get("mean")})
    return {"registration": REG_ID, "scenario": scenario, "seed": seed, "sessions": sessions, "names": names,
            "contract_id": contract.contract_id, "label_contracts": {"incumbent": SV.label_contract_id(),
                                                                    "challenger": contract.contract_id},
            "frozen": frozen, "benchmark_identical": bench_match, "arms": arms, "decisions": decisions,
            "evidence": EVIDENCE}


def _job(args) -> str:
    scenario, seed, sessions, out = args
    from data import egress_guard
    egress_guard.install()                     # also in spawned worker processes
    f = Path(out) / "runs" / f"{scenario}_{seed}.json"
    if f.exists():
        return f"{f.name} exists"
    work = Path(tempfile.mkdtemp(prefix="cc_rt_"))
    prev, tempfile.tempdir = tempfile.tempdir, str(work)
    try:
        r = run_pair(scenario, seed, sessions)
    finally:
        tempfile.tempdir = prev
        shutil.rmtree(work, ignore_errors=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(f, json.dumps(r, default=str))
    return f.name


# ------------------------------------------------------------------------------------------------------- statistics --
def _seed_means(rows, fn):
    by = {}
    for r in rows:
        v = fn(r)
        if v is not None and math.isfinite(v):
            by.setdefault(r["seed"], []).append(v)
    return {s: sum(v) / len(v) for s, v in sorted(by.items())}


def _diff(metric: str):
    def fn(r):
        a, b = r["arms"]["challenger"].get(metric), r["arms"]["incumbent"].get(metric)
        return None if a is None or b is None else float(a) - float(b)
    return fn


def sign_flip_p(x) -> float | None:
    """Exact two-sided sign-flip permutation p of the mean (all 2^n flips; n <= 16)."""
    import itertools
    x = [float(v) for v in x]
    n = len(x)
    if n < 2 or n > 16:
        return None
    obs = abs(sum(x)) / n
    hits = sum(1 for s in itertools.product((1, -1), repeat=n) if abs(sum(a * b for a, b in zip(s, x))) / n >= obs - 1e-12)
    return hits / 2 ** n


def holm(ps: dict) -> dict:
    items = sorted((p, k) for k, p in ps.items() if p is not None)
    out, run_max = {}, 0.0
    for i, (p, k) in enumerate(items):
        run_max = max(run_max, min(1.0, (len(items) - i) * p))
        out[k] = run_max
    return out


SECONDARY = (  # name, metric, scenario filter, better direction (+1 higher, -1 lower, 0 descriptive)
    ("ic_vs_truth", "ic_vs_truth", None, 1),
    ("fill_rate", "fill_rate", None, 0),
    ("mean_r_per_fill", "mean_r_per_fill", None, 1),
    ("max_drawdown_pct", "max_drawdown_pct", None, -1),
    ("adaptation_after_sudden_reversal", "post_reversal_lane_r", "sudden_reversal", 1),
    ("false_confidence_random_walk", "mean_influence", "random_walk", -1),
)


def summarise(rows: list[dict]) -> dict:
    import numpy as np
    from scipy import stats
    d = [(r["scenario"], r["seed"], _diff("lane_r_per_slot")(r)) for r in rows]
    d = [x for x in d if x[2] is not None]
    if len(d) < 10:
        return {"registration": REG_ID, "status": "INSUFFICIENT", "runs": len(d)}
    by_seed = {}
    for _, s, v in d:
        by_seed.setdefault(s, []).append(v)
    seeds = sorted(by_seed)
    rng = np.random.default_rng(BOOT_SEED)
    boots = np.empty(BOOT_DRAWS)
    for b in range(BOOT_DRAWS):
        pick = rng.choice(len(seeds), len(seeds), replace=True)
        vals = [v for j in pick for v in by_seed[seeds[j]]]
        boots[b] = float(np.mean(vals))
    lo, hi = float(np.percentile(boots, 5)), float(np.percentile(boots, 95))
    verdict = "CHALLENGER_IMPROVES" if lo > 0 else "CHALLENGER_HARMS" if hi < 0 else "NO_DETECTABLE_DIFFERENCE"
    seed_means = [float(np.mean(by_seed[s])) for s in seeds]
    pos, nz = sum(1 for m in seed_means if m > 0), sum(1 for m in seed_means if m != 0)
    p_up = float(stats.binom.sf(pos - 1, nz, 0.5)) if nz else None
    p_down = float(stats.binom.cdf(pos, nz, 0.5)) if nz else None
    fragile = (verdict == "CHALLENGER_IMPROVES" and not (p_up is not None and p_up < 0.05)) or \
              (verdict == "CHALLENGER_HARMS" and not (p_down is not None and p_down < 0.05)) or \
              (verdict == "NO_DETECTABLE_DIFFERENCE" and ((p_up or 1) < 0.05 or (p_down or 1) < 0.05))
    per = {}
    for sc in sorted({s for s, _, _ in d}):
        v = np.array([w for s, _, w in d if s == sc])
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        p = float(2 * stats.t.sf(abs(v.mean() / (sd / math.sqrt(len(v)))), len(v) - 1)) if len(v) > 1 and sd > 0 else None
        per[sc] = {"n": int(len(v)), "mean_d": float(v.mean()), "wins": int((v > 0).sum()), "p_two_sided": p}
    for k, p in holm({k: v["p_two_sided"] for k, v in per.items()}).items():
        per[k]["p_holm"] = p
    sec, ps = {}, {}
    for name, metric, only, better in SECONDARY:
        sub = [r for r in rows if only is None or r["scenario"] == only]
        sm = _seed_means(sub, _diff(metric))
        x = list(sm.values())
        p = sign_flip_p(x) if len(x) >= 2 else None
        ps[name] = p
        means = {a: _mean([r["arms"][a].get(metric) for r in sub]) for a in ARMS}
        sec[name] = {"metric": metric, "scenarios": only or "all", "better": {1: "higher", -1: "lower", 0: "descriptive"}[better],
                     "seeds": len(x), "mean_d": (float(np.mean(x)) if x else None), "p_sign_flip": p, **means}
    for k, p in holm(ps).items():
        sec[k]["p_holm"] = p
    for name, _m, _o, better in SECONDARY:
        s = sec[name]
        s["holm_significant"] = bool(s.get("p_holm") is not None and s["p_holm"] < 0.05)
        s["holm_harm"] = bool(s["holm_significant"] and better != 0 and s["mean_d"] is not None and s["mean_d"] * better < 0)
    sec["calibration"] = {"status": "NOT_APPLICABLE", "why": "neither arm emits a probability under the paper contract "
                          "(fill model absent from the pinned tree; its target is the counterfactual contract)"}
    harm = sec["max_drawdown_pct"]["holm_harm"] or sec["false_confidence_random_walk"]["holm_harm"]
    bench_ok = all(r.get("benchmark_identical") for r in rows)
    arm_means = {a: {"lane_r_per_slot": _mean([r["arms"][a].get("lane_r_per_slot") for r in rows]),
                     "total_pct_capital": _mean([r["arms"][a].get("total_pct_capital") for r in rows])}
                 for a in ARMS + ("benchmark",)}
    return {"registration": REG_ID, "evidence": EVIDENCE, "status": "OK", "runs": len(d), "seeds": len(seeds),
            "primary": {"metric": "lane R per slot under PAPER_PRODUCTION_EOD, challenger - incumbent",
                        "mean_d": float(np.mean([v for _, _, v in d])), "lower_95": lo, "upper_95": hi,
                        "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED, "cluster": "seed"},
                        "wins": int(sum(1 for _, _, v in d if v > 0)), "seed_means": dict(zip(seeds, seed_means)),
                        "sign_test": {"positive_seeds": pos, "nonzero": nz, "p_one_sided_up": p_up, "p_one_sided_down": p_down},
                        "verdict": verdict + ("_FRAGILE" if fragile else "")},
            "recommend_forward_shadow": bool(verdict == "CHALLENGER_IMPROVES" and not fragile and not harm),
            "benchmark_identical_all_runs": bench_ok, "arm_means": arm_means,
            "secondary": sec, "per_scenario": per}


def _mean(xs):
    v = [float(x) for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--smoke", default="", help="scenario:seed:sessions (a smoke run, not the registered experiment)")
    a = ap.parse_args(argv)
    os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_cc_rt_"))
    from data import egress_guard
    egress_guard.install()
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if a.smoke:
        sc, seed, n = a.smoke.split(":")
        if int(seed) in SEEDS:
            raise SystemExit("smoke runs may not use a registered seed")
        print(_job((sc, int(seed), int(n), str(out))))
        return 0
    if not a.summarise_only:
        from research.synth_lab import market as M
        jobs = [(sc, seed, SESSIONS, str(out)) for seed in SEEDS for sc in M.SCENARIOS
                if not (out / "runs" / f"{sc}_{seed}.json").exists()]
        if a.workers > 1 and jobs:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for msg in ex.map(_job, jobs):
                    print(msg, flush=True)
        else:
            for j in jobs:
                print(_job(j), flush=True)
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    rows = [r for r in rows if r.get("registration") == REG_ID and r.get("seed") in SEEDS and r.get("sessions") == SESSIONS]
    res = summarise(rows)
    from core.atomic_io import atomic_write_text
    atomic_write_text(out / "summary.json", json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_scenario", "secondary")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
