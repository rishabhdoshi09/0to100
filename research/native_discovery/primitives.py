"""Point-in-time primitives for the catalogue's FEASIBLE_NOW mechanisms (P3 screening stage).

Every value at date t uses only rows dated <= t (rolling windows end at t). Inputs are the verified
research panel's return table (ret, gap_ret, intraday with their status) and bar table (volume,
turnover, delivery). A return whose status is not OK is unknown (NaN), never zero.

Each primitive names its catalogue mechanism. Amihud illiquidity is excluded: its mechanism is
IN_TEST (consumed), and the gate would refuse it anyway.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Primitive:
    name: str
    mechanism: str
    description: str
    lookback: int


PRIMITIVES = (
    Primitive("overnight_mean_21", "M-MS-OVERNIGHT", "mean next-open gap return over 21 sessions", 21),
    Primitive("intraday_mean_21", "M-MS-OVERNIGHT", "mean open-to-close return over 21 sessions", 21),
    Primitive("reversal_5", "M-RV-STR", "minus the 5-session log return", 5),
    Primitive("max5_of_21", "M-VOL-MAX", "mean of the 5 largest daily returns in 21 sessions", 21),
    Primitive("volume_shock_50", "M-LIQ-VOLSHOCK", "z-score of log volume against the prior 50 sessions", 51),
    Primitive("delivery_z_60", "M-MS-DELIVERY", "z-score of delivery share against the prior 60 sessions", 61),
    Primitive("same_month_5y", "M-SEA-SAMEMONTH", "mean return of the same calendar month over up to 5 prior years", 253),
)
BY_NAME = {p.name: p for p in PRIMITIVES}


def load_panel(panel_dir, end: str):
    """(returns long frame for factor_eval, wide frames dict) through `end` inclusive."""
    import pyarrow.parquet as pq
    r = pq.read_table(f"{panel_dir}/returns.parquet",
                      columns=["date", "symbol", "ret", "gap_ret", "intraday", "status"]).to_pandas()
    b = pq.read_table(f"{panel_dir}/bars.parquet",
                      columns=["date", "symbol", "volume", "turnover_lacs", "deliv_pct", "ordinary"]).to_pandas()
    r = r[r["date"] <= end]
    b = b[(b["date"] <= end) & b["ordinary"]]
    r = r.merge(b[["date", "symbol"]], on=["date", "symbol"], how="inner")
    ok = r["status"].eq("OK")
    wide = {}
    for col in ("ret", "gap_ret", "intraday"):
        wide[col] = r.assign(v=r[col].where(ok)).pivot(index="date", columns="symbol", values="v").sort_index()
    for col in ("volume", "turnover_lacs", "deliv_pct"):
        wide[col] = b.pivot(index="date", columns="symbol", values=col).reindex(index=wide["ret"].index,
                                                                              columns=wide["ret"].columns)
    return r, wide


def _rolling_topk_mean(x: pd.DataFrame, window: int, k: int, chunk: int = 250) -> pd.DataFrame:
    arr = x.to_numpy(dtype=float)
    T, N = arr.shape
    out = np.full((T, N), np.nan)
    if T < window:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    for c0 in range(0, N, chunk):
        sub = arr[:, c0:c0 + chunk]
        win = np.lib.stride_tricks.sliding_window_view(sub, window, axis=0)   # (T-w+1, n, w)
        filled = np.where(np.isnan(win), -np.inf, win)
        top = np.sort(filled, axis=2)[:, :, -k:]
        valid = np.isfinite(top).all(axis=2) & (np.isfinite(win).sum(axis=2) >= window - 3)
        m = np.where(valid, np.where(np.isfinite(top), top, 0).mean(axis=2), np.nan)
        out[window - 1:, c0:c0 + chunk] = m
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _zscore_prior(x: pd.DataFrame, window: int) -> pd.DataFrame:
    prior = x.shift(1)
    mu = prior.rolling(window, min_periods=int(window * 0.8)).mean()
    sd = prior.rolling(window, min_periods=int(window * 0.8)).std()
    return (x - mu) / sd.where(sd > 0)


def _same_month(ret: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """Mean return of the current calendar month in up to `years` PRIOR years (needs >= 1)."""
    gross = (1 + ret).groupby([ret.index.year, ret.index.month]).prod(min_count=10) - 1
    out = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for (y, m), _ in ret.groupby([ret.index.year, ret.index.month]):
        prior = [gross.loc[(y - k, m)] for k in range(1, years + 1) if (y - k, m) in gross.index]
        if prior:
            rows = (ret.index.year == y) & (ret.index.month == m)
            out.loc[rows] = pd.concat(prior, axis=1).mean(axis=1, skipna=True).to_numpy()
    return out


def compute(name: str, wide: dict) -> pd.DataFrame:
    ret, gap, intra = wide["ret"], wide["gap_ret"], wide["intraday"]
    if name == "overnight_mean_21":
        v = gap.rolling(21, min_periods=15).mean()
    elif name == "intraday_mean_21":
        v = intra.rolling(21, min_periods=15).mean()
    elif name == "reversal_5":
        v = -np.log1p(ret).rolling(5, min_periods=5).sum()
    elif name == "max5_of_21":
        v = _rolling_topk_mean(ret, 21, 5)
    elif name == "volume_shock_50":
        v = _zscore_prior(np.log(wide["volume"].where(wide["volume"] > 0)), 50)
    elif name == "delivery_z_60":
        v = _zscore_prior(wide["deliv_pct"], 60)
    elif name == "same_month_5y":
        v = _same_month(ret)
    else:
        raise KeyError(name)
    return v


def eligible(wide: dict, min_turnover_lacs: float = 100.0) -> pd.DataFrame:
    """Point-in-time eligibility: trailing 20-session median turnover >= ₹1 crore and an OK return today."""
    med = wide["turnover_lacs"].rolling(20, min_periods=15).median()
    ok = (med >= min_turnover_lacs) & wide["ret"].notna()
    s = ok.stack()
    return s[s].reset_index()[["date", "symbol"]]


def to_long(v: pd.DataFrame) -> pd.DataFrame:
    s = v.stack()
    s = s[np.isfinite(s)]
    return s.rename("value").reset_index()
