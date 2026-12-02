"""Family-wise view: 5 null candidates x 4 horizons, BH (harness) recomputed at each of 24 monthly looks on the
deployed alternate-block p-values. P(some bh_q < 0.05 at the look) vs P(at ANY look)."""
import numpy as np
from research import harness
from research.prospective import diagnostics as D
rng = np.random.default_rng(8)
H, C, K, reps = (1, 5, 20, 60), 5, 24, 300
any_look = last_look = 0
for _ in range(reps):
    series = {(c, h): np.convolve(rng.normal(0, 0.1 * np.sqrt(h), 21 * K + h), np.ones(h) / h, mode="valid")[: 21 * K]
              for c in range(C) for h in H}
    hit_any = False
    for k in range(1, K + 1):
        ps = [D.block_means_test(x[: 21 * k], h)["p_one_sided"] for (c, h), x in series.items()]
        ps = [p for p in ps if p is not None]
        if ps and (harness.benjamini_hochberg(ps, alpha=0.05)["qvalues"] < 0.05).any():
            hit_any = True
            if k == K: last_look += 1
    any_look += hit_any
print(f"global null, 20 tests: P(any bh_q<0.05 at the final look)={last_look/reps:.3f}; at ANY of 24 looks={any_look/reps:.3f}")
