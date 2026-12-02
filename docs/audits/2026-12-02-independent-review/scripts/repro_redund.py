"""redundancy.study: persistence lags are mislabelled when `every` does not divide 5 and 20."""
import numpy as np, pandas as pd
from research.prospective import redundancy as RD
rng = np.random.default_rng(0)
idx = pd.bdate_range("2025-01-01", periods=330); cols = [f"INE{i:04d}" for i in range(130)]
ret = pd.DataFrame(rng.normal(0, 0.02, (330, 130)), index=idx, columns=cols)
ret.attrs["eq"] = pd.DataFrame(True, index=idx, columns=cols)
turn = pd.DataFrame(5000.0, index=idx, columns=cols)
for every in (5, 30):
    p = RD.study(ret, turn, every=every)["persistence"].get("STR_reversal_20", {})
    print(f"every={every}: lag_5 {p.get('lag_5')} | lag_20 {p.get('lag_20')}")
