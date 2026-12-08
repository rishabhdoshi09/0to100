"""How independent are the rejected/waited decisions behind the 7 Dec rejection analysis? (review relay, 7 Dec)

Descriptive and read-only. It streams a counterfactual ledger (JSONL) and uses only SETTLED rows whose outcome was
priced by the one rulebook (``eval_spec`` starting ``sim:``; ``counterfactual_R`` present). It then reports:

* the decision units at each level: rows; (symbol, reason, day); (symbol, day); and per-symbol clusters of
  overlapping outcome windows (decisions less than ``H`` business days apart chain into one cluster);
* how many reasons a single (symbol, day) carries, i.e. duplicate same-symbol/day decisions across reasons;
* the mean net R with a 95% CI under several dependence assumptions: naive iid rows; one row per unit; a
  date-clustered bootstrap; a symbol-clustered bootstrap; and a two-way bound (the wider of the two cluster SEs).

It changes no ledger and spends no alpha look.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

H = 10
SEED, DRAWS = 20261208, 2000


def settled(lines: Iterable[str]) -> list[dict]:
    out = []
    for line in lines:
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        R = r.get("counterfactual_R")
        spec = str(r.get("eval_spec") or (r.get("outcome") or {}).get("eval_spec") or "")
        if R is None or not spec.startswith("sim:") or not math.isfinite(float(R)):
            continue
        out.append({"symbol": str(r.get("symbol") or ""), "day": str(r.get("as_of") or "")[:10],
                    "reason": str(r.get("reason_code") or ""), "R": float(R)})
    return out


def clusters(rows: list[dict], h: int = H) -> list[int]:
    """Cluster id per row: same symbol, outcome windows overlapping (< h business days apart) chain together."""
    ids = [0] * len(rows)
    by_sym = defaultdict(list)
    for i, r in enumerate(rows):
        by_sym[r["symbol"]].append(i)
    cid = 0
    for sym, idx in by_sym.items():
        idx.sort(key=lambda i: rows[i]["day"])
        last = None
        for i in idx:
            d = np.datetime64(rows[i]["day"])
            if last is None or np.busday_count(last, d) >= h:
                cid += 1
            ids[i] = cid
            last = d
    return ids


def _ci(x: np.ndarray) -> dict:
    if len(x) < 2:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None}
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return {"n": int(len(x)), "mean": float(x.mean()), "se": se, "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]}


def cluster_boot(values: np.ndarray, groups: list, seed: int = SEED, draws: int = DRAWS) -> dict:
    """Resample whole groups with replacement; mean of all rows in the drawn groups."""
    g = defaultdict(list)
    for v, k in zip(values, groups):
        g[k].append(v)
    keys = list(g)
    sums = np.array([sum(g[k]) for k in keys])
    cnts = np.array([len(g[k]) for k in keys])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        pick = rng.integers(0, len(keys), len(keys))
        means.append(sums[pick].sum() / cnts[pick].sum())
    means = np.array(means)
    return {"groups": len(keys), "mean": float(values.mean()), "se": float(means.std(ddof=1)),
            "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def analyse(rows: list[dict]) -> dict:
    if not rows:
        return {"settled_rows": 0}
    R = np.array([r["R"] for r in rows])
    cid = clusters(rows)

    def first_per(key):
        seen, out = set(), []
        for r in sorted(rows, key=lambda r: (r["day"], r["symbol"], r["reason"])):
            k = key(r)
            if k not in seen:
                seen.add(k)
                out.append(r["R"])
        return np.array(out)

    reasons_per_symday = Counter(len({r["reason"] for r in rows if (r["symbol"], r["day"]) == k})
                                 for k in {(r["symbol"], r["day"]) for r in rows})
    by_cluster = defaultdict(list)
    for r, c in zip(rows, cid):
        by_cluster[c].append(r["R"])
    date_b = cluster_boot(R, [r["day"] for r in rows])
    sym_b = cluster_boot(R, [r["symbol"] for r in rows])
    return {
        "settled_rows": len(rows),
        "units": {"symbol_reason_day": len({(r["symbol"], r["reason"], r["day"]) for r in rows}),
                  "symbol_day": len({(r["symbol"], r["day"]) for r in rows}),
                  "symbol_overlap_clusters": len(set(cid)), "symbols": len({r["symbol"] for r in rows}),
                  "decision_days": len({r["day"] for r in rows})},
        "reasons_per_symbol_day": {str(k): v for k, v in sorted(reasons_per_symday.items())},
        "mean_R": {"naive_rows": _ci(R),
                   "one_per_symbol_reason_day": _ci(first_per(lambda r: (r["symbol"], r["reason"], r["day"]))),
                   "one_per_symbol_day": _ci(first_per(lambda r: (r["symbol"], r["day"]))),
                   "one_per_overlap_cluster": _ci(np.array([np.mean(v) for v in by_cluster.values()])),
                   "date_clustered_bootstrap": date_b, "symbol_clustered_bootstrap": sym_b,
                   "two_way_bound_se": max(date_b["se"], sym_b["se"])},
        "by_reason": {k: {"rows": len(v), **cluster_boot(np.array(v), [r["day"] for r in rows if r["reason"] == k])}
                      for k, v in ((k, [r["R"] for r in rows if r["reason"] == k])
                                   for k in sorted({r["reason"] for r in rows})) if len(v) >= 30},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.ledger, encoding="utf-8") as fh:
        rep = analyse(settled(fh))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep.get(k) for k in ("settled_rows", "units")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
