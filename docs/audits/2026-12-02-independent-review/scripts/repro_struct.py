"""structure_shadow: one missing Nifty reference bar (NaN index return) silently truncates every core structure."""
import numpy as np, pandas as pd
from research.prospective import structure_shadow as SS
NAMES = [f"N{i}" for i in range(8)]
sessions = list(pd.bdate_range("2027-01-04", periods=40))
ret = pd.DataFrame(0.001, index=sessions, columns=NAMES)
idx = pd.Series(0.001, index=sessions)
idx.iloc[10] = np.nan                     # inputs_from_roots: a session whose receipt lacks a reference bar
inp = SS.Inputs(sessions, ret, ret.copy(), idx, idx.copy(), {s: NAMES for s in sessions[::1]}, 5)
for k in ("P", "S2", "S0"):
    r = SS.simulate(inp, k)
    print(f"{k}: NAV sessions kept {len(r['nav'])} of {len(sessions) - 1}; last NAV date {r['nav'].index[-1].date()}")
c = SS.compare(inp)
print("S2 metrics sessions:", c["structures"]["S2"]["sessions"], "| XM_S2:", c["structures"]["XM_S2"]["sessions"],
      "| S0:", c["structures"]["S0"]["sessions"], "| P total_return:", round(c["structures"]["P"]["total_return"], 5))
print("float(nan or 0.0) =", float(float('nan') or 0.0))
