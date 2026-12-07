"""H-XS-E3-01: point-in-time cross-sectional stock ranking (docs/research/h_xs_e3_01_preregistration.md)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research import harness

PREREG = Path(__file__).resolve().parents[1] / "docs" / "research" / "h_xs_e3_01_preregistration.md"
LAST_DAY = pd.Timestamp("2025-10-31")
HOLD, TOP, BUFFER = 21, 30, 60
COST = 0.0025
DEV = (pd.Timestamp("2018-01-01"), pd.Timestamp("2021-12-31"))
HOLDOUT = (pd.Timestamp("2022-01-01"), pd.Timestamp("2025-09-30"))
SEED, N_BOOT, BLOCK = 20261207, 5000, 3.0
FEATURES = [f"f{i}" for i in range(1, 11)]
MODELS = ("M1", "M2", "M3", "M4")


def prereg_sha() -> str:
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def ca_flags(close: pd.DataFrame) -> pd.DataFrame:
    """Suspected unadjusted corporate action: |move| > 45% not reversed (back within ±20%) in 5 sessions."""
    prev = close.ffill(limit=5).shift(1)
    big = (close / prev - 1).abs() > 0.45
    reversed_ = pd.DataFrame(False, index=close.index, columns=close.columns)
    for k in range(1, 6):
        reversed_ |= ((close.shift(-k) / prev - 1).abs() < 0.20)
    return big & ~reversed_


def features(o, h, c, v) -> dict[str, pd.DataFrame]:
    cf = c.ffill(limit=5)
    ret = c / c.ffill(limit=5).shift(1) - 1
    mkt = ret.mean(axis=1)
    mp = 0.9
    roll = lambda x, w: x.rolling(w, min_periods=int(w * mp))  # noqa: E731
    mean_xy = roll(ret.mul(mkt, axis=0), 252).mean()
    beta = (mean_xy - roll(ret, 252).mean().mul(mkt.rolling(252, min_periods=200).mean(), axis=0)) \
        .div(mkt.rolling(252, min_periods=200).var(ddof=0), axis=0)
    mkt_lvl = (1 + mkt.fillna(0)).cumprod()
    mkt_mom = mkt_lvl.shift(21) / mkt_lvl.shift(252) - 1
    f1 = cf.shift(21) / cf.shift(252) - 1
    tv = c * v
    return {
        "f1": f1, "f2": cf.shift(21) / cf.shift(126) - 1, "f3": -(cf / cf.shift(21) - 1),
        "f4": cf / roll(h, 252).max(), "f5": -roll(ret, 60).std(),
        "f6": f1 - beta.mul(mkt_mom, axis=0), "f7": -np.log(roll(tv, 60).median().clip(lower=1.0)),
        "f8": roll(np.log(o / c.ffill(limit=5).shift(1)), 60).sum(), "f9": roll((ret > 0).astype(float).where(ret.notna()), 126).mean(),
        "f10": cf / cf.shift(63) - 1, "_tv": roll(tv, 60).median(), "_present": c.notna().rolling(60).mean(),
        "_count": c.notna().cumsum(),
    }


def decisions(index: pd.DatetimeIndex) -> list[int]:
    s = pd.Series(np.arange(len(index)), index=index)
    ends = s.groupby(index.to_period("M")).max().to_numpy()
    return [int(i) for i in ends if i + HOLD + 1 < len(index)]


def build_rows(o, h, c, v) -> pd.DataFrame:
    """One row per (decision, eligible stock): ranked features, executable label, flags."""
    F = features(o, h, c, v)
    flag = ca_flags(c)
    flag_any = flag.rolling(252 + HOLD + 2, min_periods=1).max().shift(-(HOLD + 1)).fillna(1.0) > 0
    idx = c.index
    rows = []
    for i in decisions(idx):
        d = idx[i]
        elig = ((F["_count"].iloc[i] >= 260) & (c.iloc[i] >= 20) & (F["_tv"].iloc[i] >= 5e7)
                & (F["_present"].iloc[i] >= 0.9) & ~flag_any.iloc[i])
        names = elig[elig].index
        if len(names) < 100:
            continue
        entry = o.iloc[i + 1][names]
        exit_ = o.iloc[i + 1 + HOLD][names]
        fallback = c.iloc[i + 1:i + 2 + HOLD][names].ffill().iloc[-1]
        exit_flag = exit_.isna() & entry.notna()
        label = (exit_.fillna(fallback) / entry - 1)
        df = pd.DataFrame({k: F[k].iloc[i][names] for k in FEATURES})
        df = df.rank(pct=True) - 0.5
        df = df.fillna(0.0)
        df["ret"] = label
        df["no_entry"] = entry.isna()
        df["exit_fallback"] = exit_flag
        df["date"], df["i"], df["symbol"] = d, i, names
        df["label_rank"] = df["ret"].rank(pct=True) - 0.5
        rows.append(df.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def _fit_predict(model: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    X, y = train[FEATURES].to_numpy(), train["label_rank"].fillna(0).to_numpy()
    if model == "M3":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=10.0).fit(X, y).predict(test[FEATURES].to_numpy())
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=200,
                          colsample_bytree=0.8, subsample=1.0, random_state=SEED, deterministic=True,
                          force_row_wise=True, n_jobs=4, verbose=-1)
    return m.fit(X, y).predict(test[FEATURES].to_numpy())


def scores(rows: pd.DataFrame, model: str) -> pd.Series:
    if model == "M1":
        return rows["f1"]
    if model == "M2":
        return rows[["f1", "f4", "f5", "f6"]].mean(axis=1)
    if model == "SHUFFLED":
        rng = np.random.default_rng(SEED)
        base = rows[["f1", "f4", "f5", "f6"]].mean(axis=1)
        return base.groupby(rows["date"]).transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
    out = pd.Series(np.nan, index=rows.index)
    for year in sorted(rows["date"].dt.year.unique()):
        test = rows["date"].dt.year == year
        if year < DEV[0].year:
            continue
        first_i = rows.loc[test, "i"].min()
        train = rows[(rows["i"] + HOLD + 1) < first_i - HOLD]
        if len(train) < 2000:
            continue
        out[test] = _fit_predict(model, train, rows[test])
    return out


def portfolio(rows: pd.DataFrame, score: pd.Series, cost: float = COST) -> pd.DataFrame:
    out, held = [], set()
    for d, g in rows.assign(score=score).dropna(subset=["score"]).groupby("date", sort=True):
        g = g.sort_values("score", ascending=False, kind="mergesort")
        rank = {s: k + 1 for k, s in enumerate(g["symbol"])}
        keep = [s for s in held if rank.get(s, 10**9) <= BUFFER]
        new = [s for s in g["symbol"] if s not in keep][: TOP - len(keep)]
        book = keep + new
        r = g.set_index("symbol")["ret"]
        noent = g.set_index("symbol")["no_entry"]
        rets = [0.0 if noent[s] else float(r[s]) for s in book]
        changed = len(set(book) ^ held)
        turnover = changed / TOP if held else 1.0
        ew_r = g.loc[~g["no_entry"], "ret"].mean()
        out.append({"date": d, "top": float(np.mean(rets)) - turnover * cost, "ew": float(ew_r) - 0.10 * cost,
                    "turnover": turnover, "n": len(g),
                    "ic": float(g["score"].corr(g["ret"], method="spearman")),
                    "q": g.assign(q=pd.qcut(g["score"].rank(method="first"), 5, labels=False)).groupby("q")["ret"].mean().tolist()})
        held = set(book)
    return pd.DataFrame(out).set_index("date")


def _boot_p(x: np.ndarray) -> float:
    obs = float(np.mean(x))
    rng = np.random.default_rng(SEED)
    draws = np.array([np.mean(x[harness._stationary_bootstrap_indices(len(x), BLOCK, rng)]) for _ in range(N_BOOT)])
    return float(np.mean(draws - obs >= obs))


def summarize(p: pd.DataFrame) -> dict:
    x = (p["top"] - p["ew"]).to_numpy()
    eq_t, eq_e = np.cumprod(1 + p["top"].to_numpy()), np.cumprod(1 + p["ew"].to_numpy())
    yrs = len(p) / 12
    dd = lambda e: float(np.max(1 - e / np.maximum.accumulate(e)))  # noqa: E731
    q = np.array(p["q"].tolist())
    return {"months": int(len(p)), "first": str(p.index[0].date()), "last": str(p.index[-1].date()),
            "excess_monthly": float(x.mean()), "excess_annual": float(x.mean() * 12), "p": _boot_p(x),
            "te_annual": float(x.std(ddof=1) * math.sqrt(12)), "hit": float((x > 0).mean()),
            "ic_mean": float(p["ic"].mean()), "ic_p": _boot_p(p["ic"].to_numpy()),
            "quintile_mean_monthly": [float(v) for v in q.mean(axis=0)] if q.ndim == 2 else None,
            "turnover_monthly": float(p["turnover"].mean()), "names_mean": float(p["n"].mean()),
            "top_cagr": float(eq_t[-1] ** (1 / yrs) - 1), "ew_cagr": float(eq_e[-1] ** (1 / yrs) - 1),
            "top_sharpe": float(p["top"].mean() / p["top"].std() * math.sqrt(12)),
            "ew_sharpe": float(p["ew"].mean() / p["ew"].std() * math.sqrt(12)),
            "top_maxdd": dd(eq_t), "ew_maxdd": dd(eq_e)}


def window(p: pd.DataFrame, w) -> pd.DataFrame:
    return p[(p.index >= w[0]) & (p.index <= w[1])]
