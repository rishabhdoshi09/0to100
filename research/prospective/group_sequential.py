"""Group-sequential confirmation for repeated, planned looks across a small confirmatory family.

Why (2 Dec studies): monthly re-testing of calibrated p-values gave 13–17% false positives for one stream and
22–30% across a 24-stream family; a betting e-process was valid but had no power at realistic IC sizes
(observations near 0.05 inside a [-1, 1] bound); an O'Brien–Fleming design kept the error at the nominal level
across planned looks and lost almost no power against a single final look (60% vs 62% at IC 0.03).

Design:
- one pre-registered PRIMARY horizon per confirmatory candidate; its statistic is the factor-neutral rank IC on
  NON-OVERLAPPING formations (independent once outcomes are neutralised);
- planned looks at stated numbers of formations; at look k the one-sided t statistic is mapped to z by its own
  t distribution and compared with C·sqrt(n_K / n_k) (O'Brien–Fleming shape);
- C is calibrated by simulating the t statistics at exactly the planned sample sizes (deterministic seed), at
  level alpha / m (Bonferroni over the m confirmatory candidates: valid under any dependence);
- everything else (other horizons, BH q-values, bootstrap intervals) is exploratory and labelled so.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy import stats


@functools.lru_cache(maxsize=64)
def boundary_constant(looks: tuple, alpha: float, reps: int = 30000, seed: int = 20261202) -> float:
    rng = np.random.default_rng(seed)
    N = looks[-1]
    X = rng.normal(0, 1, (reps, N))
    cs = np.cumsum(X, axis=1)
    css = np.cumsum(X ** 2, axis=1)
    Z = []
    for n in looks:
        mean = cs[:, n - 1] / n
        var = (css[:, n - 1] - n * mean ** 2) / (n - 1)
        t = mean / np.sqrt(var / n)
        Z.append(stats.norm.ppf(stats.t.cdf(t, n - 1)))
    Z = np.column_stack(Z)
    scale = np.sqrt(N / np.asarray(looks, dtype=float))
    lo, hi = 0.5, 8.0
    for _ in range(45):
        c = (lo + hi) / 2
        p = float(np.mean(np.any(Z >= c * scale, axis=1)))
        lo, hi = (c, hi) if p > alpha else (lo, c)
    return (lo + hi) / 2


def evaluate(series, looks: tuple, *, alpha: float = 0.05, m: int = 1) -> dict:
    """Apply the design to the formations observed so far. ``looks``: planned cumulative formation counts."""
    x = np.asarray([v for v in series if v is not None and np.isfinite(v)], dtype=float)
    looks = tuple(int(n) for n in looks)
    if any(n < 3 for n in looks) or list(looks) != sorted(set(looks)):
        raise ValueError("planned looks must be increasing and at least 3 formations each")
    c = boundary_constant(looks, alpha / m)
    N = looks[-1]
    done = []
    for k, n in enumerate(looks):
        if len(x) < n:
            break
        xs = x[:n]
        t = float(xs.mean() / (xs.std(ddof=1) / math.sqrt(n))) if xs.std(ddof=1) > 0 else 0.0
        z = float(stats.norm.ppf(stats.t.cdf(t, n - 1)))
        bound = c * math.sqrt(N / n)
        done.append({"look": k + 1, "formations": n, "t": t, "z": z, "boundary_z": bound, "crossed": z >= bound})
        if z >= bound:
            break
    return {"looks_done": done, "planned": list(looks), "alpha": alpha, "m": m, "constant": c,
            "confirmed": bool(done and done[-1]["crossed"]),
            "status": ("CONFIRMED_INFORMATION (not profit)" if done and done[-1]["crossed"]
                       else "CONTINUE" if len(done) < len(looks) else "NOT_CONFIRMED_AT_FINAL_LOOK")}
