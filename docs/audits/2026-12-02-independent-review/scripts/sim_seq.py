"""Null calibration of diagnostics.sequential_bound and block_means_test under the DEPLOYED usage:
re-evaluated at every monthly look (21 new daily formations per look) on an overlapping series."""
import sys, numpy as np
from research.prospective import diagnostics as D

def overlapping(rng, n, h, sd=0.1):
    e = rng.normal(0, sd, n + h)
    return np.convolve(e, np.ones(h) / h, mode="valid")[:n]

def run(h, months=24, reps=300, seed=1):
    rng = np.random.default_rng(seed)
    n = 21 * months
    seq_final = seq_any = bm_final = bm_any = 0
    seq_once_known_sigma = 0
    for _ in range(reps):
        x = overlapping(rng, n, h)
        crossed_any = False; p_any = False
        for m in range(1, months + 1):
            xs = x[: 21 * m]
            if D.sequential_bound(xs, h)["crossed"]:
                crossed_any = True
            p = D.block_means_test(xs, h)["p_one_sided"]
            if p is not None and p < 0.05:
                p_any = True
        seq_any += crossed_any; bm_any += p_any
        seq_final += D.sequential_bound(x, h)["crossed"]
        p = D.block_means_test(x, h)["p_one_sided"]; bm_final += (p is not None and p < 0.05)
    return dict(h=h, months=months, reps=reps, seq_final=seq_final/reps, seq_any_look=seq_any/reps,
                bm_final=bm_final/reps, bm_any_look=bm_any/reps)

if __name__ == "__main__":
    for h in (int(a) for a in sys.argv[1:]):
        print(run(h))
