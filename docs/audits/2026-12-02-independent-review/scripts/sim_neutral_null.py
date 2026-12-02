"""Does neutralising outcomes against statistical_sectors (window INCLUDING the formation day) bias the null IC of a
ranking built from the same past returns (20-day reversal)? Factor-structured returns, no signal."""
import numpy as np, pandas as pd
from research.prospective import diagnostics as D
rng = np.random.default_rng(4)
n, T, K, h = 300, 900, 5, 20
load = rng.normal(0, 1, (n, K)); beta = rng.normal(1, 0.3, n)
R = (rng.normal(0, 0.01, T)[:, None] * beta + rng.normal(0, 0.008, (T, K)) @ load.T / np.sqrt(K)
     + rng.normal(0, 0.015, (T, n)))
idx = pd.bdate_range("2023-01-02", periods=T); cols = [f"INE{i:04d}" for i in range(n)]
ret = pd.DataFrame(R, index=idx, columns=cols)
raw, neu = [], []
for t in range(260, T - h, 7):
    s = idx[t]
    rank = (-ret.iloc[t - 19: t + 1].sum()).rank()                   # STR rank from the last 20 sessions incl. day t
    y = ret.iloc[t + 1: t + 1 + h].sum()                              # outcome strictly after the formation
    L = D.statistical_sectors(ret, str(s.date()), k=10)
    X = pd.concat([pd.DataFrame({"beta": pd.Series(beta, index=cols)}), L], axis=1)
    rn = D._neutralise(y, X)
    raw.append(D._spearman(rank, y)); neu.append(D._spearman(rank.reindex(rn.index), rn))
raw, neu = np.array(raw), np.array(neu)
print(f"formations={len(neu)} raw IC mean={raw.mean():+.4f} (sd {raw.std():.3f}) | neutral IC mean={neu.mean():+.4f} (sd {neu.std():.3f}); "
      f"se of neutral mean (overlap-adjusted, ~h/7 overlap) ~ {neu.std()/np.sqrt(len(neu)/(h/7)):.4f}")
