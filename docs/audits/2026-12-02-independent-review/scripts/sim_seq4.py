"""Deployed usage at a REALISTIC IC scale (power study: sd of a 60-session rank IC ~ 0.10):
overlapping daily IC series with per-formation sd ~ 0.10, re-evaluated at each monthly look."""
import numpy as np
from research.prospective import diagnostics as D
for h in (5, 20, 60):
    for sd_ic in (0.10,):
        rng = np.random.default_rng(5)
        reps, months, hit, hit_final = 400, 24, 0, 0
        for _ in range(reps):
            e = rng.normal(0, sd_ic * np.sqrt(h), 21 * months + h)
            x = np.convolve(e, np.ones(h) / h, mode="valid")[: 21 * months]
            looks = [D.sequential_bound(x[: 21 * m], h)["crossed"] for m in range(1, months + 1)]
            hit += any(looks); hit_final += looks[-1]
        print(f"h={h} ic_sd={x.std():.3f} seq any-look FP={hit/reps:.3f} final-look FP={hit_final/reps:.3f}")
