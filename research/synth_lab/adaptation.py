"""Adaptation measured with outcomes fed back in date order, each only when its holding period has ended.

    PYTHONPATH=. python -m research.synth_lab.adaptation [--seeds 30] [--out FILE]

Arms on identical inputs:
  benchmark      the fixed, non-adaptive rule
  adaptive       product.adaptive.ranker.AdaptiveRanker (the lane actually traded: benchmark blended with the
                 champion learner by the governor's influence)
  legacy         the earlier experiment reproduced: one expanding regression, no opinion for its first 36
                 cohorts, and feedback withheld for 90 sessions
  told_regime    a learner that is TOLD each regime change (restarts at the true break): the fair ceiling
  best_fixed     the best single fixed rule in hindsight (fitted on the whole run)

Measures, each against the benchmark and never alone: detection delay, rolling ranking improvement,
cumulative regret (against best_fixed and told_regime), transition loss, false alarms per 100 sessions on
unchanged and random markets, recovery time, and the ten-session measure after a break.
Top-five results use the TRUE expected outcome of the picks (so noise does not blur regret); the governor
itself only ever sees realised outcomes.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

from product.adaptive import learners as L
from product.adaptive.ranker import AdaptiveRanker, Config, _ic
from research.synth_lab import EVIDENCE_CLASS
from research.synth_lab import streams as ST

DEV_SEEDS = tuple(range(10))
EVAL_SEEDS = tuple(range(100, 130))
LEGACY_COLD = 36
LEGACY_WITHHELD = 90
TOP = 5


def _top(score, value, k=TOP):
    return float(value[np.argsort(-score, kind="mergesort")[:k]].mean())


def run(sc: ST.Scenario, seed: int, cfg: Config | None = None, *, safety_stops: bool = True) -> dict:
    cfg = cfg or Config(horizon=sc.horizon)
    if not safety_stops:
        cfg = Config(**{**asdict(cfg), "drawdown_stop_pct": 1e9})
    ranker = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], cfg)
    data = list(ST.generate(sc, seed))
    T = len(data)
    Xall = np.vstack([d[1] for d in data])
    yall = np.concatenate([d[2] - d[2].mean() for d in data])
    fixed = np.linalg.lstsq(Xall, yall, rcond=None)[0]
    legacy, legacy_seen = L.Stats(sc.dim), 0
    told = L.Stats(sc.dim)
    breaks = sc.breaks()
    arms = ("benchmark", "adaptive", "legacy", "told_regime", "best_fixed", "ideal")
    exp = {a: np.zeros(T) for a in arms}
    ic = {a: np.zeros(T) for a in ("benchmark", "adaptive", "legacy")}
    observed = {a: np.zeros(T) for a in ic}
    influence, state = np.zeros(T), []
    queue: deque = deque()
    for t, X, y, label, signal, bench in data:
        while queue and queue[0][0] + sc.horizon + 1 <= t:                      # holding period ended: feedback, in order
            d, Xd, yd = queue.popleft()
            ranker.feedback(str(d), yd, now=str(t))
            told.add(Xd, yd - yd.mean())
        if t in breaks:
            told.reset()                                                         # this arm is told the regime changed
        lag = t - LEGACY_WITHHELD
        while legacy_seen <= lag and legacy_seen < T:
            _, Xl, yl, *_ = data[legacy_seen]
            legacy.add(Xl, yl - yl.mean())
            legacy_seen += 1
        out = ranker.decide(str(t), [str(i) for i in range(len(y))], X, bench, regime=label)
        queue.append((t, X, y))
        th_l = legacy.theta() if legacy_seen >= LEGACY_COLD else None
        th_t = told.theta()
        s = {"benchmark": bench, "adaptive": out["final"], "legacy": X @ th_l if th_l is not None else bench,
             "told_regime": X @ th_t if th_t is not None else bench, "best_fixed": X @ fixed, "ideal": signal}
        for a in arms:
            exp[a][t] = _top(s[a], signal)
        for a in ic:
            observed[a][t] = _top(s[a], y)
            ic[a][t] = _ic(s[a], y)
        influence[t] = out["influence"]
        state.append(out["state"])
    events = ranker.journal
    detections = [int(e["session"]) for e in events if e["action"] == "REGIME_CHANGE"]
    res = {"scenario": sc.name, "seed": seed, "sessions": T, "breaks": breaks, "detections": detections,
           "rollbacks": sum(e["action"] == "ROLLBACK" for e in events), "safety_stops": sum(e["action"] == "SAFETY_STOP" for e in events),
           "replacements": sum(e["action"] == "REPLACE" for e in events), "mean_influence": float(influence.mean()),
           "share_stopped": float(np.mean([s in ("SAFETY_STOP", "ROLLED_BACK") for s in state])),
           "final_champion": ranker.champion}
    for a in arms:
        res[f"top5_{a}"] = float(exp[a].mean())
    for a in ic:
        res[f"ic_{a}"] = float(ic[a].mean())
    # A realized equal-slot R curve, not account P&L. Score selection on the
    # same sessions, removing the common shock via the full cohort mean.
    universe = np.array([d[2].mean() for d in data])
    for a, returns in observed.items():
        curve = np.r_[0.0, returns.cumsum()]
        res[f"max_dd_r_{a}"] = float((np.maximum.accumulate(curve) - curve).max())
        if all(seg.ic == 0 for seg in sc.segments):
            excess = returns - universe
            centered = excess - excess.mean()
            lag = min(sc.horizon, T - 1)
            v = centered @ centered + 2 * sum(
                (1 - i / (lag + 1)) * (centered[i:] @ centered[:-i]) for i in range(1, lag + 1))
            # Single final one-sided 5% screening rule. Never a promotion test.
            res[f"null_positive_{a}"] = int(v > 0 and excess.sum() > 1.64485362695 * np.sqrt(v))
    res["rolling_ic_improvement"] = float((ic["adaptive"] - ic["benchmark"]).mean())
    res["regret_vs_best_fixed"] = float((exp["best_fixed"] - exp["adaptive"]).sum())
    res["regret_vs_told_regime"] = float((exp["told_regime"] - exp["adaptive"]).sum())
    res["benchmark_regret_vs_best_fixed"] = float((exp["best_fixed"] - exp["benchmark"]).sum())
    res["legacy_regret_vs_best_fixed"] = float((exp["best_fixed"] - exp["legacy"]).sum())
    if breaks:
        delays, trans, trans_b, trans_l, rec, rec_l, ten, ten_b, ten_l = [], [], [], [], [], [], [], [], []
        rec_b = []
        for i, b in enumerate(breaks):
            end = breaks[i + 1] if i + 1 < len(breaks) else T
            hit = [d for d in detections if b <= d < end]
            delays.append(hit[0] - b if hit else None)
            w = slice(b, min(end, b + 60))
            trans.append(float((exp["told_regime"][w] - exp["adaptive"][w]).sum()))
            trans_b.append(float((exp["told_regime"][w] - exp["benchmark"][w]).sum()))
            trans_l.append(float((exp["told_regime"][w] - exp["legacy"][w]).sum()))
            ten.append(float(exp["adaptive"][b:b + 10].mean()))
            ten_b.append(float(exp["benchmark"][b:b + 10].mean()))
            ten_l.append(float(exp["legacy"][b:b + 10].mean()))
            rec.append(_recovery(exp["adaptive"], exp["ideal"], b, end))
            rec_b.append(_recovery(exp["benchmark"], exp["ideal"], b, end))
            rec_l.append(_recovery(exp["legacy"], exp["ideal"], b, end))
        res.update({"detection_delay": delays, "transition_loss": float(np.mean(trans)), "transition_loss_benchmark": float(np.mean(trans_b)),
                    "transition_loss_legacy": float(np.mean(trans_l)), "ten_session_adaptive": float(np.mean(ten)),
                    "ten_session_benchmark": float(np.mean(ten_b)), "ten_session_legacy": float(np.mean(ten_l)),
                    "recovery_sessions_benchmark": rec_b, "recovery_sessions": rec, "recovery_sessions_legacy": rec_l})
    else:
        res["false_alarms_per_100"] = 100.0 * len(detections) / T
        res["false_rollbacks_per_100"] = 100.0 * (res["rollbacks"] + res["safety_stops"]) / T
    return res


def _recovery(arm, ideal, b, end, window: int = 20, share: float = 0.5):
    """Sessions after a break until the arm's rolling expected top-five result regains half of what a perfect ranking earns."""
    for t in range(b + window, end + 1):
        best = ideal[t - window:t].mean()
        if best <= 0:
            return None
        if arm[t - window:t].mean() >= share * best:
            return t - b
    return None


def _agg(rows: list[dict]) -> dict:
    out = {"runs": len(rows)}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if k in ("recovery_sessions_benchmark", "detection_delay", "recovery_sessions", "recovery_sessions_legacy"):
            flat = [v for r in vals for v in r]
            got = [v for v in flat if v is not None]
            out[k] = {"detected_or_recovered": len(got), "of": len(flat), "median": float(np.median(got)) if got else None,
                      "p90": float(np.quantile(got, 0.9)) if got else None}
        elif isinstance(vals[0], (int, float)) and k not in ("seed", "sessions"):
            out[k] = round(float(np.mean(vals)), 4)
    return out


def reported_design(seeds=EVAL_SEEDS) -> dict:
    """The earlier experiment, reproduced independently: phase rank IC of the withheld-feedback learner, and the same phases for the adaptive ranker."""
    sc = ST.library()["reported_design"]
    rows = []
    for seed in seeds:
        data = list(ST.generate(sc, seed))
        legacy = L.Stats(sc.dim)
        for _, X, y, *_ in data[:150]:                       # trained on the predictable phase only; later feedback withheld
            legacy.add(X, y - y.mean())
        th = legacy.theta()
        ranker = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
        queue: deque = deque()
        ph = {"legacy_ic": [[], [], []], "legacy_top5": [[], [], []], "adaptive_ic": [[], [], []], "adaptive_top5": [[], [], []],
              "benchmark_top5": [[], [], []]}
        cold = None
        for t, X, y, label, signal, bench in data:
            while queue and queue[0][0] + sc.horizon + 1 <= t:
                d, Xd, yd = queue.popleft()
                ranker.feedback(str(d), yd, now=str(t))
            out = ranker.decide(str(t), [], X, bench, regime="")
            queue.append((t, X, y))
            if cold is None and out["adaptive_available"]:
                cold = t
            p = t // 150
            ph["legacy_ic"][p].append(_ic(X @ th, y))
            ph["legacy_top5"][p].append(_top(X @ th, y))
            ph["adaptive_ic"][p].append(_ic(out["final"], y))
            ph["adaptive_top5"][p].append(_top(out["final"], y))
            ph["benchmark_top5"][p].append(_top(bench, y))
        unlearn = next((t - 300 for t in range(320, 450) if np.mean(ph["adaptive_ic"][2][t - 320:t - 300]) > 0), None)
        rows.append({"cold_start_sessions": cold, "unlearning_sessions": unlearn,
                     **{f"{k}_{name}": float(np.mean(v[i])) for k, v in ph.items() for i, name in enumerate(("predictable", "random", "reversed"))}})
    out = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4) for k in rows[0]}
    out["runs"] = len(rows)
    out["reported"] = {"ic_predictable": 0.636, "ic_random": -0.008, "ic_reversed": -0.698, "top_five_during_reversal": "-1.63%",
                       "cold_start_formations": 36, "feedback_withheld_sessions": 90}
    out["note"] = ("Outcomes here are in R, not percent, and the generator is this laboratory's own, so the reported figures are "
                   "matched in design (planted correlations) and not expected digit for digit.")
    return out


def _one(args):
    sc, seed, cfg, kw = args
    return sc.name, run(sc, seed, cfg, **kw)


def measure(seeds=EVAL_SEEDS, scenarios: dict | None = None, cfg: Config | None = None, workers: int = 6, **kw) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    scenarios = scenarios or {**ST.library(), **ST.unseen()}
    tasks = [(sc, s, cfg, kw) for name, sc in scenarios.items() if name != "reported_design" for s in seeds]
    rows: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, r in ex.map(_one, tasks, chunksize=2):
            rows.setdefault(name, []).append(r)
    return {name: _agg(rs) for name, rs in rows.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    seeds = EVAL_SEEDS[: a.seeds]
    rep = {"evidence_class": EVIDENCE_CLASS, "seeds": list(seeds), "config": asdict(Config()),
           "reported_design": reported_design(seeds), "scenarios": measure(seeds),
           "without_drawdown_stop": measure(seeds, {k: v for k, v in {**ST.library(), **ST.unseen()}.items()
                                                    if k in ("unchanged", "random_market", "sudden_reversal", "u_recurring_fast")},
                                            safety_stops=False)}
    text = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(text[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
