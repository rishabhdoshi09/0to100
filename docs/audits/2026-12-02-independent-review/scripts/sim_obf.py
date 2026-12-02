"""(i) Exact O'Brien-Fleming constant for 24 equally spaced looks vs the 1.96 used; (ii) the protocol's rule
'beyond the boundary' applied to the deployed block-means t over monthly looks, null overlapping series."""
import numpy as np
from research.prospective import diagnostics as D
rng = np.random.default_rng(2)
K = 24
Z = np.cumsum(rng.normal(size=(200000, K)), axis=1) / np.sqrt(np.arange(1, K + 1))
stat = np.max(np.abs(Z) * np.sqrt(np.arange(1, K + 1) / K), axis=1)
c = np.quantile(stat, 0.95)
print(f"(i) two-sided 5% OBF constant for K=24 equally spaced looks: {c:.3f} (code uses 1.960); "
      f"FWER of 1.96*sqrt(24/k): {np.mean(stat > 1.96):.3f}")
for h in (5, 20):
    hits, reps = 0, 600
    for _ in range(reps):
        e = rng.normal(0, 0.1 * np.sqrt(h), 21 * K + h); x = np.convolve(e, np.ones(h) / h, mode="valid")[: 21 * K]
        for k in range(1, K + 1):
            r = D.block_means_test(x[: 21 * k], h)
            if r["t"] is not None and r["t"] > D.boundary_z(k):
                hits += 1; break
    print(f"(ii) h={h}: P(block-means t > boundary_z(k) at some look, positive side) = {hits/reps:.3f} "
          f"(target 0.025 one-sided)")
print("boundary_z beyond the plan (unscheduled looks also advance k):", [round(D.boundary_z(k), 3) for k in (24, 30, 36)])
