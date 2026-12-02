"""Reproductions for research/prospective/implementation_shadow.py (synthetic)."""
import numpy as np, pandas as pd
from research.prospective import implementation_shadow as I
NAMES = [f"N{i}" for i in range(20)]
sessions = list(pd.bdate_range("2027-01-04", periods=121))
zero = pd.DataFrame(0.0, index=sessions, columns=NAMES)

# (1) Phantom round trips: a CONSTANT ranking. Any real implementation holds the same 5 names throughout.
R = I.Rankings(sessions, {s: list(NAMES) for s in sessions}, zero, zero.copy())
for v in I.VARIANTS:
    r = I.run(R, v, h=60)
    print(f"(1) constant ranking {v:13s} trades={r['trades']:3d} costs%sleeve={r['costs_pct_of_sleeve']:.5f} turnover/yr={r['turnover_per_year']:.2f}")

# (2) Sell timing: ranking on day t (formed from day-t closes) drops N0; N0 gaps +10% overnight into t+1
#     (close-to-close +10%, open-to-close 0). A sale decided on day t can execute at the t+1 open at the earliest,
#     so the gap belongs to the book; the shadow sells at the day-t close.
t = 30
ranked = {s: list(NAMES) for s in sessions}
for s in sessions[t:]:
    ranked[s] = NAMES[1:] + NAMES[:1]                                  # N0 falls out of the top 10 from day t
ret = zero.copy(); ent = zero.copy()
ret.loc[sessions[t + 1], "N0"] = 0.10                                  # close(t) -> close(t+1): +10%, all overnight
R2 = I.Rankings(sessions, ranked, ret, ent)
b = I.run(R2, "BUFFERED", buffer=10)
print(f"(2) BUFFERED net with a +10% overnight gap on the name sold at day t: {b['sleeve_net_return']:.5f} "
      f"(the gap, 10% of one slot = +0.02 of the sleeve, is never earned)")
