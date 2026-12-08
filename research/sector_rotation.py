"""H-SR-01: sector-index momentum rotation (docs/research/h_sr_01_preregistration.md)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research import harness
from research.trend_exposure import LAST_DAY

PREREG = Path(__file__).resolve().parents[1] / "docs" / "research" / "h_sr_01_preregistration.md"
SECTORS = ("Nifty Bank", "Nifty IT", "Nifty Auto", "Nifty FMCG", "Nifty Pharma",
           "Nifty Metal", "Nifty Realty", "Nifty Energy", "Nifty Media", "Nifty Infra")
FORMATIONS = (3, 6, 12)
TOP_N = 3
MIN_SECTORS = 6
COST = 0.0030
DEV_END = pd.Timestamp("2016-12-31")
HOLDOUT_START = pd.Timestamp("2017-01-01")
BLOCK_MONTHS = 6.0
N_BOOT = 5000
SEED = 20261207


def prereg_sha() -> str:
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def _month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().to_numpy())


def books(closes: pd.DataFrame, formation: int) -> pd.DataFrame:
    """Daily net returns of the rotation book and the equal-weight sector book (same timing and costs)."""
    closes = closes.sort_index()
    rets = closes.pct_change()
    ends = _month_ends(closes.index)
    first_obs = closes.apply(lambda c: c.first_valid_index())
    pos = {d: i for i, d in enumerate(closes.index)}
    targets = []
    for k, d in enumerate(ends):
        if k < formation:
            continue
        # eligible: 13 months of served history before the decision and a close on both ends of the window
        start = ends[k - formation]
        elig = [c for c in closes.columns
                if first_obs[c] is not None and first_obs[c] <= ends[max(0, k - 13)] and k >= 13
                and np.isfinite(closes.at[d, c]) and np.isfinite(closes.at[start, c])]
        if not elig:
            continue
        eq = pd.Series(1.0 / len(elig), index=elig)
        if len(elig) >= MIN_SECTORS:
            score = closes.loc[d, elig] / closes.loc[start, elig] - 1
            top = score.sort_values(ascending=False, kind="mergesort").index[:TOP_N]
            rot = pd.Series(1.0 / TOP_N, index=top)
        else:
            rot = eq
        targets.append((d, rot, eq))
    out = []
    prev_rot, prev_eq = pd.Series(dtype=float), pd.Series(dtype=float)
    for j, (d, rot, eq) in enumerate(targets):
        i = pos[d]
        if i + 2 >= len(closes.index):
            break
        start_i = i + 2                                          # executed at close t+1, earns from t+2
        end_i = pos[targets[j + 1][0]] + 1 if j + 1 < len(targets) else len(closes.index) - 1
        window = rets.iloc[start_i:end_i + 1]
        for book, w, prev in (("rot", rot, prev_rot), ("eq", eq, prev_eq)):
            turn = float(w.sub(prev, fill_value=0.0).abs().sum())
            r = window[w.index].fillna(0.0)
            growth = (1 + r).cumprod()                           # buy-and-hold drift inside the month
            val = (growth * w).sum(axis=1)
            daily = val / val.shift(1).fillna(1.0) - 1
            daily.iloc[0] -= turn * COST
            out.append(pd.DataFrame({"book": book, "ret": daily}))
        prev_rot, prev_eq = rot, eq
    df = pd.concat(out)
    return df.pivot_table(index=df.index, columns="book", values="ret", aggfunc="sum")


def monthly(daily: pd.DataFrame) -> pd.DataFrame:
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def _stats(x: np.ndarray) -> dict:
    sd = float(np.std(x, ddof=1))
    eq = np.cumprod(1 + x)
    return {"cagr": float(eq[-1] ** (12 / len(x)) - 1), "vol": sd * math.sqrt(12),
            "sharpe": float(np.mean(x) / sd * math.sqrt(12)) if sd > 0 else None,
            "max_drawdown": float(np.max(1 - eq / np.maximum.accumulate(eq)))}


def _test(m: pd.DataFrame, n_boot: int) -> dict:
    x = (m["rot"] - m["eq"]).to_numpy()
    obs = float(np.mean(x))
    rng = np.random.default_rng(SEED)
    draws = np.array([np.mean(x[harness._stationary_bootstrap_indices(len(x), BLOCK_MONTHS, rng)]) for _ in range(n_boot)])
    te = float(np.std(x, ddof=1) * math.sqrt(12))
    return {"months": int(len(x)), "first": str(m.index[0].date()), "last": str(m.index[-1].date()),
            "excess_mean_monthly": obs, "excess_annualised": obs * 12, "tracking_error": te,
            "information_ratio": obs * 12 / te if te > 0 else None, "hit_rate": float(np.mean(x > 0)),
            "p_one_sided": float(np.mean(draws - obs >= obs)),
            "ci90_monthly": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))],
            "rotation": _stats(m["rot"].to_numpy()), "equal_weight": _stats(m["eq"].to_numpy())}


def evaluate(closes: pd.DataFrame, *, n_boot: int = N_BOOT, benchmark: pd.Series | None = None) -> dict:
    if (closes.index > LAST_DAY).any():
        raise ValueError("series reaches the reserve boundary; truncate before evaluating")
    served = [c for c in closes.columns if closes[c].notna().any()]
    if len(served) < MIN_SECTORS:
        return {"hypothesis": "H-SR-01", "status": "BLOCKED", "served": served}
    closes = closes[served]
    variants, p = {}, []
    for F in FORMATIONS:
        m = monthly(books(closes, F))
        dev = m[m.index <= DEV_END]
        if len(dev) < 96:
            variants[F] = {"status": "BLOCKED", "dev_months": int(len(dev))}
            p.append(1.0)
            continue
        variants[F] = {"dev": _test(dev, n_boot), "_m": m}
        p.append(variants[F]["dev"]["p_one_sided"])
    holm = harness.holm_bonferroni(p)
    for i, F in enumerate(FORMATIONS):
        v = variants[F]
        if v.get("status") == "BLOCKED":
            continue
        m = v.pop("_m")
        v["dev"]["holm_p"] = holm["adjusted"][i]
        v["dev_pass"] = bool(holm["adjusted"][i] < 0.05)
        if v["dev_pass"]:
            h = _test(m[m.index >= HOLDOUT_START], n_boot)
            v["holdout"] = h
            v["status"] = "PASS" if h["excess_mean_monthly"] > 0 and h["p_one_sided"] < 0.10 else "FAIL"
        else:
            v["status"] = "FAIL"
        if benchmark is not None:
            b = monthly(benchmark.pct_change().dropna().to_frame("b"))["b"]
            dv = m[m.index <= DEV_END].join(b, how="inner")
            v["dev"]["vs_nifty500"] = {"rotation_minus_nifty500_annualised": float((dv["rot"] - dv["b"]).mean() * 12),
                                      "nifty500": _stats(dv["b"].to_numpy())}
    return {"hypothesis": "H-SR-01", "prereg_sha256": prereg_sha(), "served": served,
            "holm_dev": holm, "variants": {str(k): v for k, v in variants.items()}}
