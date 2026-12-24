"""PR-2026-12-25-ADAPTIVE-VS-FROZEN: does the adaptive ranking beat the frozen non-adaptive ranking? (synthetic)

    PYTHONPATH=. python -m research.synth_lab.adaptive_vs_frozen --out <dir>      (resumable: one JSON per run)

Registered 25 Dec 2026 before any of these seeds was run. Seeds 1000..1009 (never used before; the 22 Dec pipeline used
0..1), all 17 scenarios of research.synth_lab.market, 100 sessions, no injected faults, production code paths via
research.synth_lab.pipeline.run_one. Primary: paired difference d = adaptive − benchmark R per slot per run.
Inference: mean over runs with a seed-clustered standard error (scenarios within a seed share nothing but the seed, so
runs are treated as independent units, and as a check, clustered by seed). Verdict: IMPROVES if the one-sided 95% lower
bound of the overall mean d > 0; HARMS if the upper bound < 0; otherwise NO_DETECTABLE_DIFFERENCE. Per-scenario results
are descriptive (Holm-adjusted two-sided p reported). SYNTHETIC LABORATORY: says nothing about real-market profit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SEEDS = tuple(range(1000, 1010))
SESSIONS = 100


def summarise(rows: list[dict]) -> dict:
    import numpy as np
    from scipy import stats
    d = [(r["scenario"], r["seed"], r["r_per_slot"]["adaptive"] - r["r_per_slot"]["benchmark"]) for r in rows
         if r["r_per_slot"].get("adaptive") is not None and r["r_per_slot"].get("benchmark") is not None]
    if len(d) < 10:
        return {"status": "INSUFFICIENT", "runs": len(d)}
    x = np.array([v for _, _, v in d])
    by_seed = {}
    for _, s, v in d:
        by_seed.setdefault(s, []).append(v)
    seed_means = np.array([np.mean(v) for v in by_seed.values()])
    se_run = x.std(ddof=1) / math.sqrt(len(x))
    se_seed = seed_means.std(ddof=1) / math.sqrt(len(seed_means)) if len(seed_means) > 1 else float("nan")
    se = max(se_run, se_seed) if math.isfinite(se_seed) else se_run
    df = max(1, len(seed_means) - 1)
    q = stats.t.ppf(0.95, df)
    lo, hi = x.mean() - q * se, x.mean() + q * se
    verdict = "IMPROVES" if lo > 0 else "HARMS" if hi < 0 else "NO_DETECTABLE_DIFFERENCE"
    per = {}
    for sc in sorted({s for s, _, _ in d}):
        v = np.array([w for s, _, w in d if s == sc])
        t = v.mean() / (v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 and v.std(ddof=1) > 0 else float("nan")
        p = float(2 * stats.t.sf(abs(t), len(v) - 1)) if math.isfinite(t) else None
        per[sc] = {"n": int(len(v)), "mean_d": float(v.mean()), "p_two_sided": p, "wins": int((v > 0).sum())}
    ps = sorted((v["p_two_sided"], k) for k, v in per.items() if v["p_two_sided"] is not None)
    run_max = 0.0
    for i, (p, k) in enumerate(ps):
        run_max = max(run_max, min(1.0, (len(ps) - i) * p))
        per[k]["p_holm"] = run_max
    return {"status": "OK", "runs": int(len(x)), "seeds": int(len(seed_means)), "mean_d": float(x.mean()),
            "se": float(se), "se_by_run": float(se_run), "se_by_seed": float(se_seed), "lower_95": float(lo),
            "upper_95": float(hi), "wins": int((x > 0).sum()), "verdict": verdict, "per_scenario": per}


def main(argv=None) -> int:
    from research.synth_lab import market as M
    from research.synth_lab.pipeline import run_one
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if not a.summarise_only:
        for seed in SEEDS:
            for sc in M.SCENARIOS:
                f = out / "runs" / f"{sc}_{seed}.json"
                if f.exists():
                    continue
                import shutil, tempfile
                work = Path(tempfile.mkdtemp(prefix="avf_"))
                prev, tempfile.tempdir = tempfile.tempdir, str(work)      # run_one's runtime lives here, removed after
                try:
                    r = run_one((sc, seed, False, SESSIONS))
                finally:
                    tempfile.tempdir = prev
                    shutil.rmtree(work, ignore_errors=True)
                r.pop("_pnl", None)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, default=str))
                tmp.replace(f)
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    res = summarise(rows)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "per_scenario"}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
