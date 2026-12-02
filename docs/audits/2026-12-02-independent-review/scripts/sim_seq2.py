"""Stress the plug-in-sigma sequential bound: heavy tails and volatility regimes, monitored monthly."""
import numpy as np
from research.prospective import diagnostics as D

def series(rng, n, h, kind):
    if kind == "t3":
        e = rng.standard_t(3, n + h) * 0.1 / np.sqrt(3)
    elif kind == "regime":
        sd = np.repeat(rng.choice([0.03, 0.25], size=(n + h) // 120 + 1, p=[0.7, 0.3]), 120)[: n + h]
        e = rng.normal(0, 1, n + h) * sd
    return np.convolve(e, np.ones(h) / h, mode="valid")[:n]

for kind in ("t3", "regime"):
    for h in (5, 20):
        rng = np.random.default_rng(11)
        reps, months, hit, hit_bm = 300, 24, 0, 0
        for _ in range(reps):
            x = series(rng, 21 * months, h, kind)
            hit += any(D.sequential_bound(x[: 21 * m], h)["crossed"] for m in range(1, months + 1))
            hit_bm += any((D.block_means_test(x[: 21 * m], h)["p_one_sided"] or 1) < 0.05 for m in range(1, months + 1))
        print(kind, h, "seq_any_look", hit / reps, "blockmeans_any_look", hit_bm / reps)
