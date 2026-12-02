"""Power of the DEPLOYED inference (alternate block means over daily formations) vs the design the power study
measured (t-test over non-overlapping formations), on the same overlapping IC series."""
import numpy as np
from scipy import stats
from research.prospective import diagnostics as D
rng = np.random.default_rng(9)
for h, years in ((60, 1), (60, 3), (20, 1), (20, 3)):
    N = 252 * years
    sd = 0.10
    # pick mu so that the non-overlapping t-test has power near 0.5 at this N
    mu = 1.8 * sd / np.sqrt(N / h)
    reps, p_nonover, p_alt, none_alt = 1000, 0, 0, 0
    for _ in range(reps):
        e = rng.normal(0, sd * np.sqrt(h), N + h)
        x = mu + np.convolve(e, np.ones(h) / h, mode="valid")[:N]
        s = x[::h]
        t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        p_nonover += t > stats.t.ppf(0.95, len(s) - 1)
        r = D.block_means_test(x, h)
        if r["p_one_sided"] is None:
            none_alt += 1
        else:
            p_alt += r["p_one_sided"] < 0.05
    print(f"h={h} years={years}: power non-overlapping t={p_nonover/reps:.2f}  deployed alternate-block={p_alt/reps:.2f}"
          f"  (no p-value in {none_alt/reps:.0%} of paths; blocks={D.block_means_test(x, h)['blocks']})")
