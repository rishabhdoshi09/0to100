"""Isolate the plug-in sigma: INDEPENDENT N(0,1) block means (block=1), looked at after every block
(the docstring: 'its error stays below alpha however often it is looked at')."""
import numpy as np
from research.prospective import diagnostics as D
rng = np.random.default_rng(3)
reps, N = 2000, 60
hit_plugin = hit_known = 0
first_cross = []
for _ in range(reps):
    x = rng.normal(0, 1, N)
    c = [D.sequential_bound(x[:n], 1)["crossed"] for n in range(2, N + 1)]
    hit_plugin += any(c)
    if any(c): first_cross.append(2 + c.index(True))
    # same boundary with the TRUE sigma = 1
    S = np.cumsum(x); V = np.arange(1, N + 1) * 1.0; rho = 0.05; a = 0.05
    b = np.sqrt((V + rho**2) * (2*np.log(1/a) + np.log((V + rho**2) / rho**2)))
    hit_known += bool(np.any(S > b))
print("plug-in sigma, looked at every block:", hit_plugin / reps, " known sigma:", hit_known / reps)
print("first crossing (n blocks) quantiles:", np.percentile(first_cross, [10, 50, 90]) if first_cross else None)
