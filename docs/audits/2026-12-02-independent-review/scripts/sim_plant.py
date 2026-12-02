"""Does power_designs.simulate's planted signal produce the stated rank IC? (copy of its planting code)"""
import math, numpy as np
from research.prospective.power_designs import _spearman_rows
rng0 = np.random.default_rng(0)
n = 400
betas = np.clip(rng0.normal(1.0, 0.35, n), 0.2, 2.2)
vols = np.clip(rng0.lognormal(np.log(0.022), 0.3, n), 0.01, 0.06)
def realised(ic, h=60, years=2.0, reps=6, score_persistence_20=0.9, clusters=10, cluster_vol=0.006,
             market_vol=0.010, c=0.5, seed=0):
    rng = np.random.default_rng(seed)
    burn = 252; T = int(252*years) + h + burn
    idio = np.sqrt(np.maximum(vols**2 - (betas*market_vol)**2 - cluster_vol**2*0.5, (0.3*vols)**2))
    phi = score_persistence_20 ** (1/20)
    out_raw, out_oracle, tot_vol = [], [], []
    for _ in range(reps):
        load = rng.normal(0, 1, (n, clusters)); expo = load @ rng.normal(0, 1, clusters)
        expo = (expo - expo.mean())/expo.std(); u = rng.normal(0, 1, n); Z = np.empty((T, n))
        for t in range(T):
            u = phi*u + math.sqrt(1-phi**2)*rng.normal(0, 1, n); Z[t] = c*expo + math.sqrt(1-c*c)*u
        m = rng.normal(0, market_vol, T); f = rng.normal(0, cluster_vol, (T, clusters))
        R = m[:, None]*betas[None, :] + f @ load.T/math.sqrt(clusters) + rng.normal(0, 1, (T, n))*idio[None, :]
        tot_vol.append(np.median(R.std(0)) / np.median(vols))
        disp_h = math.sqrt(h)*float(np.median(vols)); R[1:] += (ic*disp_h/h)*Z[:-1]
        C = np.vstack([np.zeros(n), np.cumsum(R, axis=0)]); fwd = C[h+1:] - C[1:-h]
        Zf = Z[:len(fwd)][burn:]; fwd = fwd[burn:]
        out_raw.append(_spearman_rows(Zf, fwd).mean())
        A = np.column_stack([np.ones(n), betas, load]); P = A @ np.linalg.pinv(A)
        out_oracle.append(_spearman_rows(Zf, fwd - fwd @ P.T).mean())
    return np.mean(out_raw), np.mean(out_oracle), np.mean(tot_vol)
for ic in (0.0, 0.03):
    r, o, tv = realised(ic)
    print(f"stated IC={ic}: realised mean raw rank IC={r:.4f}, oracle-neutral={o:.4f}; simulated/target daily vol={tv:.2f}")
