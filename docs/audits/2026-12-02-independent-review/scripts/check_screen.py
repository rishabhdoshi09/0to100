import numpy as np
from research.prospective import candidate_screen as S
rng = np.random.default_rng(0)
x = np.sort(rng.normal(size=(4000, 739)), axis=1)
print("E[mean z | top 5 of 739] =", x[:, -5:].mean().round(3), " E[z | top quintile] =", x[:, -148:].mean().round(3))
# Speed limit units: annual cost / tracking vol of the BOOK; cost is per slot (per name) fraction == per book fraction
for r in S.run(slots=(10_000.0,)):
    print(f"{r['candidate'][:45]:45s} h={r['horizon']:3d} gross={r['gross_per_formation']:.4f} cost={r['cost_per_formation']:.4f} "
          f"net={r['net_per_formation']:.4f} srcost={r['cost_sr_units']:.3f} {r['verdict']}")
