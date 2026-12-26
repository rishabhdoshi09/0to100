"""Participation timing on an equal-weight basket (selection held neutral) -- owner directive P4, 26 Dec 2026.

    PYTHONPATH=. python -m research.synth_lab.participation_timing_basket --runs <harness run dir> --arm governor_eligible

Reads the acceptance harness's run files (``runs/<family>__<seed>.json``: the policy arm's per-session decisions) and
its cached production scans (``gen/``), rebuilds each market from its realisation (research side only; the policy
never sees it), and scores the policy's EXPOSURE series alone on two baskets that involve no selection:

* ``eligible``: equal weight across every name with a valid plan in that session's scan, held close to next close;
* ``universe``: equal weight across all names.

timed return_t+1 = exposure_t x basket_return_t+1 - one-side cost x |exposure_t - exposure_t-1|; the comparison is
against the same basket at exposure 1 every session (cost charged once at the start). Basket rebalancing costs are
identical for both and are left out. Reports the paired difference per family and per group, seed-level.

DEVELOPMENT ONLY (seeds 52600-52799). SYNTHETIC LABORATORY · NOT MARKET EVIDENCE.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ONE_SIDE_COST = 0.0016            # half of core.costs round trip (0.22% + 0.10% slippage)


def score_run(doc: dict, gen: dict, arm: str) -> dict | None:
    from research.synth_lab import participation_scenarios as PS
    real = doc["real"]
    rec = doc["arms"].get(arm)
    if not rec or not rec.get("decisions"):
        return None
    mk = PS.build(real)
    names = sorted(mk.frames)
    close = np.column_stack([mk.frames[s]["close"].to_numpy(dtype=float) for s in names])
    col = {s: j for j, s in enumerate(names)}
    xs = [float(d[1]) for d in rec["decisions"]]
    n = min(len(xs), len(gen["sessions"]))
    out = {}
    for basket in ("eligible", "universe"):
        timed, full, prev = [], [], 0.0
        for e in range(n):
            i = mk.first_eval + e
            if i + 1 >= close.shape[0]:
                break
            if basket == "eligible":
                idx = [col[p[0]] for p in gen["sessions"][e].get("plans") or [] if p and p[0] in col]
            else:
                idx = list(range(len(names)))
            r = float(np.mean(close[i + 1, idx] / close[i, idx] - 1.0)) if idx else 0.0
            x = xs[e] if idx else 0.0
            timed.append(x * r - ONE_SIDE_COST * abs(x - prev))
            full.append((1.0 if idx else 0.0) * r - ONE_SIDE_COST * abs((1.0 if idx else 0.0) - (prev_full if e else 0.0)))
            prev, prev_full = x, (1.0 if idx else 0.0)
        tr, fr = np.asarray(timed), np.asarray(full)
        out[basket] = {"timed_pct": float((np.prod(1 + tr) - 1) * 100), "full_pct": float((np.prod(1 + fr) - 1) * 100),
                       "timed_maxdd_pct": _dd(tr), "full_maxdd_pct": _dd(fr), "mean_exposure": float(np.mean(xs[:n]))}
        out[basket]["diff_pct"] = out[basket]["timed_pct"] - out[basket]["full_pct"]
    return {"family": real["family"], "group": real["group"], "seed": real["seed"], **out}


def _dd(r: np.ndarray) -> float:
    eq = np.concatenate([[1.0], np.cumprod(1 + r)])
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / peak).max() * 100)


def summarise(rows: list[dict]) -> dict:
    out = {}
    for key in ("family", "group"):
        for name in sorted({r[key] for r in rows}):
            rs = [r for r in rows if r[key] == name]
            ent = {}
            for b in ("eligible", "universe"):
                d = np.array([r[b]["diff_pct"] for r in rs])
                ent[b] = {"n": len(d), "full_mean_pct": float(np.mean([r[b]["full_pct"] for r in rs])),
                          "timed_mean_pct": float(np.mean([r[b]["timed_pct"] for r in rs])),
                          "diff_mean_pct": float(d.mean()), "diff_se_pct": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                          "full_maxdd_pct": float(np.mean([r[b]["full_maxdd_pct"] for r in rs])),
                          "timed_maxdd_pct": float(np.mean([r[b]["timed_maxdd_pct"] for r in rs])),
                          "mean_exposure": float(np.mean([r[b]["mean_exposure"] for r in rs]))}
            out[f"{key}:{name}"] = ent
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    root = Path(a.runs)
    rows = []
    for f in sorted((root / "runs").glob("*.json")):
        doc = json.loads(f.read_text())
        if not (52600 <= int(doc["real"]["seed"]) <= 52799):
            raise SystemExit(f"{f.name}: not a DEVELOPMENT seed; this script scores development runs only")
        g = root / "gen" / f"{doc['real']['family']}__{doc['real']['seed']}.json.gz"
        if not g.exists():
            continue
        r = score_run(doc, json.loads(gzip.decompress(g.read_bytes())), a.arm)
        if r:
            rows.append(r)
    rep = {"label": "DEVELOPMENT (not evidence)", "arm": a.arm, "one_side_cost": ONE_SIDE_COST, "rows": rows,
           "summary": summarise(rows)}
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: {b: round(v[b]["diff_mean_pct"], 3) for b in v} for k, v in rep["summary"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
