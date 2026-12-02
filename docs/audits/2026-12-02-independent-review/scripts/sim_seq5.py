"""Decompose the h=20 sequential-bound failure: plug-in sigma vs adjacent-block dependence."""
import numpy as np
rho, a = 0.05, 0.05
def crossed(bm, sigma):
    S = np.cumsum(bm); V = np.arange(1, len(bm) + 1) * sigma ** 2
    b = np.sqrt((V + rho**2) * (2*np.log(1/a) + np.log((V + rho**2) / rho**2)))
    return bool(np.any(S > b))
h, months, reps = 20, 24, 400
rng = np.random.default_rng(5)
# true sd of an adjacent block mean, from a long run
e = rng.normal(0, 0.1*np.sqrt(h), 200000 + h); xl = np.convolve(e, np.ones(h)/h, mode="valid")
bml = xl[: (len(xl)//h)*h].reshape(-1, h).mean(1)
sig_true = bml.std(); lag1 = np.corrcoef(bml[:-1], bml[1:])[0, 1]
print(f"true block-mean sd={sig_true:.4f} lag-1 corr of adjacent block means={lag1:.3f}")
res = {"plugin_adjacent": 0, "known_sigma_adjacent": 0, "known_sigma_alternate": 0, "plugin_alternate": 0}
for _ in range(reps):
    e = rng.normal(0, 0.1*np.sqrt(h), 21*months + h); x = np.convolve(e, np.ones(h)/h, mode="valid")[:21*months]
    flags = {k: False for k in res}
    for m in range(1, months + 1):
        xs = x[:21*m]; nb = len(xs)//h
        if nb >= 2:
            bm = xs[:nb*h].reshape(nb, h).mean(1)
            flags["plugin_adjacent"] |= crossed(bm, bm.std(ddof=1))
            flags["known_sigma_adjacent"] |= crossed(bm, sig_true)
        alt = np.array([xs[s:s+h].mean() for s in range(0, len(xs)-h+1, 2*h)])
        if len(alt) >= 2:
            flags["plugin_alternate"] |= crossed(alt, alt.std(ddof=1))
            flags["known_sigma_alternate"] |= crossed(alt, sig_true)
    for k in res: res[k] += flags[k]
print({k: v/reps for k, v in res.items()})
