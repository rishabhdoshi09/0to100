"""H-TOM-01: turn-of-the-month flow effect (docs/research/h_tom_01_preregistration.md)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research import harness
from research.trend_exposure import LAST_DAY

PREREG = Path(__file__).resolve().parents[1] / "docs" / "research" / "h_tom_01_preregistration.md"
COST = 0.0010
DEV_END = pd.Timestamp("2016-12-31")
HOLDOUT_START = pd.Timestamp("2017-01-01")
N_BOOT = 5000
SEED = 20261207


def tom_windows(index: pd.DatetimeIndex) -> pd.Series:
    """Window id per session-return in the TOM window (last session of m + first 3 of m+1), else NaN."""
    period = index.to_period("M")
    s = pd.Series(period, index=index)
    rank_from_end = s.groupby(s).cumcount(ascending=False)
    rank_from_start = s.groupby(s).cumcount()
    wid = pd.Series(None, index=index, dtype=object)
    last = rank_from_end == 0
    wid[last] = [str(p + 1) for p in period[last.to_numpy()]]
    first3 = rank_from_start < 3
    wid[first3] = [str(p) for p in period[first3.to_numpy()]]
    return wid


def _boot_mean_p(x: np.ndarray, block: float, rng) -> float:
    obs = float(np.mean(x))
    draws = np.array([np.mean(x[harness._stationary_bootstrap_indices(len(x), block, rng)]) for _ in range(N_BOOT)])
    return float(np.mean(draws - obs >= obs))


def _window_test(close: pd.Series, full_index: pd.DatetimeIndex | None = None) -> dict:
    """``full_index``: windows are defined on the whole served calendar, so a slice edge never fakes one."""
    r = close.pct_change().dropna()
    wid = tom_windows(full_index if full_index is not None else close.index).reindex(r.index)
    in_tom = wid.notna()
    w = (1 + r[in_tom]).groupby(wid[in_tom]).prod() - 1 - COST
    rng = np.random.default_rng(SEED)
    tom_mean, other_mean = float(r[in_tom].mean()), float(r[~in_tom].mean())
    # bootstrap of the difference of means, resampling sessions in blocks
    x, flag = r.to_numpy(), in_tom.to_numpy()
    obs_d = tom_mean - other_mean
    draws = []
    for _ in range(N_BOOT):
        idx = harness._stationary_bootstrap_indices(len(x), 20.0, rng)
        xs, fs = x[idx], flag[idx]
        draws.append(xs[fs].mean() - xs[~fs].mean() if fs.any() and (~fs).any() else 0.0)
    draws = np.asarray(draws)
    book = pd.Series(np.where(flag, x, 0.0), index=r.index)
    first_of_window = in_tom & (wid != wid.shift(1))
    book[first_of_window] -= COST
    eq = np.cumprod(1 + book.to_numpy())
    hold = np.cumprod(1 + x)
    yrs = len(x) / 250.0
    return {"windows": int(len(w)), "mean_window_net": float(w.mean()),
            "p_window": _boot_mean_p(w.to_numpy(), 3.0, rng),
            "tom_daily_mean": tom_mean, "other_daily_mean": other_mean, "daily_diff": obs_d,
            "p_daily_diff": float(np.mean(draws - obs_d >= obs_d)),
            "tom_book": {"cagr": float(eq[-1] ** (1 / yrs) - 1), "sharpe": float(book.mean() / book.std() * math.sqrt(250)),
                         "max_drawdown": float(np.max(1 - eq / np.maximum.accumulate(eq))), "time_in_market": float(flag.mean())},
            "buy_hold": {"cagr": float(hold[-1] ** (1 / yrs) - 1), "sharpe": float(r.mean() / r.std() * math.sqrt(250)),
                         "max_drawdown": float(np.max(1 - hold / np.maximum.accumulate(hold)))},
            "first": str(r.index[0].date()), "last": str(r.index[-1].date())}


def evaluate(close: pd.Series) -> dict:
    if (close.index > LAST_DAY).any():
        raise ValueError("series reaches the reserve boundary; truncate before evaluating")
    close = close.sort_index()
    dev = _window_test(close[close.index <= DEV_END], close.index)
    rep = {"hypothesis": "H-TOM-01", "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(), "dev": dev}
    dev_pass = dev["mean_window_net"] > 0 and dev["p_window"] < 0.05 and dev["daily_diff"] > 0 and dev["p_daily_diff"] < 0.05
    rep["dev_pass"] = bool(dev_pass)
    if dev_pass:
        # warm start: include the last dev session so the first holdout return is defined
        h = _window_test(close[close.index >= close[close.index < HOLDOUT_START].index[-1]], close.index)
        rep["holdout"] = h
        rep["status"] = "PASS" if h["mean_window_net"] > 0 and h["p_window"] < 0.10 else "FAIL"
    else:
        rep["status"] = "FAIL"
    return rep
