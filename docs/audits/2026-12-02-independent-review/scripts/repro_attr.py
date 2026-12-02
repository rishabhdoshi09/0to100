"""Reproductions for research/prospective/attribution.py (synthetic only)."""
import numpy as np, pandas as pd
from research.prospective import attribution as A

# (a) partial_information is not the partial (Frisch-Waugh) coefficient: attenuated by 1 - R^2(own on exposures)
rng = np.random.default_rng(0)
n = 600
idx = [f"INE{i:05d}" for i in range(n)]
beta = pd.Series(rng.normal(1, 0.3, n), index=idx); vol = pd.Series(rng.lognormal(-3.8, 0.3, n), index=idx)
E = pd.DataFrame({"beta": beta, "vol": vol})
zb = A._z(beta)
infos, fwl = [], []
for rep in range(200):
    own_raw = 0.8 * zb.to_numpy() + 0.6 * rng.normal(0, 1, n)          # a ranking correlated with beta (rho ~ 0.8)
    own = pd.Series(own_raw, index=idx)
    zown = A._z(own).to_numpy()
    y = 0.02 * zown + 0.03 * zb.to_numpy() + rng.normal(0, 0.10, n)     # true partial slope on z(own) = 0.02
    r = A.formation(pd.Series(y, index=idx), 0.0, E, {"X": own}, "X", idx[:5], draws=10)
    infos.append(r["partial_information"])
    Ez = E.apply(A._z).to_numpy(); X = np.column_stack([np.ones(n), Ez, zown])
    fwl.append(np.linalg.lstsq(X, y, rcond=None)[0][-1])
print(f"(a) true partial slope 0.02 | partial_information mean={np.mean(infos):.4f} | FWL/OLS partial={np.mean(fwl):.4f}")

# (b) CUSUM false alarms for a candidate performing EXACTLY at its registered prior
def alarm_rate(prior, sd, n, h=None, reps=2000, seed=1):
    g = np.random.default_rng(seed); hits = 0
    for _ in range(reps):
        if h:                                   # overlapping daily formations: MA(h) noise
            e = g.normal(0, sd * np.sqrt(h), n + h); x = prior + np.convolve(e, np.ones(h) / h, mode="valid")[:n]
        else:
            x = g.normal(prior, sd, n)
        hits += A.cusum_deterioration(list(x), prior)["alarm"]
    return hits / reps
print("(b) in-control CUSUM alarm rate, IC prior 0.03, per-formation sd 0.10:")
print("    24 non-overlapping formations:", alarm_rate(0.03, 0.10, 24))
print("    100 non-overlapping formations:", alarm_rate(0.03, 0.10, 100))
print("    504 daily overlapping formations (h=20):", alarm_rate(0.03, 0.10, 504, h=20, reps=500))
print("    prior 0 (k=0), 100 formations:", alarm_rate(0.0, 0.10, 100))
