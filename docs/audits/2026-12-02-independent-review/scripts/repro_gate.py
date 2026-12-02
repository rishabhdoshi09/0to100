"""promotion_gate under the null on OVERLAPPING per-formation series (daily formations, horizon h)."""
import sys, numpy as np
from research.prospective import attribution as A
h, n, reps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(21)
promo = 0
for _ in range(reps):
    e = rng.normal(0, 0.1 * np.sqrt(h), n + h)
    chall = np.convolve(e, np.ones(h) / h, mode="valid")[:n]       # challenger - baseline difference, mean 0
    out = A.promotion_gate({"C": list(chall)}, [0.0] * n, block=h)
    promo += out["C"]["promote"]
print(f"h={h} n={n} ({n/h:.0f} effective): null promotion rate={promo/reps:.3f} (nominal 0.05 one-sided; the gate's own CI is 95% two-sided)")
# the alarm never clears once triggered (net_learner says 'until it recovers')
x = [-0.3] * 6 + [0.05] * 200
print("CUSUM after 6 bad blocks then 200 good ones:", A.cusum_deterioration(x, prior=0.03))
