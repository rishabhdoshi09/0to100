"""Point-in-time invariance checks for feature code (look-ahead and history dependence).

A feature known at the close of day d must not change when (1) data AFTER d is
also present, or (2) more history than its declared lookback is supplied.
Violations are the two classic silent leaks: look-ahead (future rows, future
corporate actions, a full-sample normaliser) and startup dependence (a
recursive estimator whose value depends on how much history happened to be
loaded).

Methodology studied 29 Nov 2026: Freqtrade @9f0270e5
``freqtrade/optimize/analysis/lookahead.py`` (re-run on data cut at each signal
time and compare indicators) and ``recursive.py`` (vary the startup history).
Re-implemented for cross-sectional daily panels; no code copied (GPL-3.0).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame, pd.Timestamp], pd.DataFrame]


def compare_frames(a: pd.DataFrame, b: pd.DataFrame, *, rtol: float = 1e-9, atol: float = 1e-12) -> dict:
    """Cell-wise equality of two feature frames (same index meaning); NaN equals NaN.

    Numeric columns compare with tolerance; other columns exactly.  Rows or
    columns present in only one frame are reported, never ignored.
    """
    rows = a.index.union(b.index)
    cols = a.columns.union(b.columns)
    out = {"rows": int(len(rows)), "only_in_first": sorted(map(str, a.index.difference(b.index)))[:20],
           "only_in_second": sorted(map(str, b.index.difference(a.index)))[:20],
           "missing_columns": sorted(map(str, cols.difference(a.columns).union(cols.difference(b.columns)))),
           "mismatches": {}}
    common = a.index.intersection(b.index)
    for c in a.columns.intersection(b.columns):
        x, y = a.loc[common, c], b.loc[common, c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            close = np.isclose(xv, yv, rtol=rtol, atol=atol) | both_nan
        else:
            close = (x.astype(object).where(x.notna(), None).to_numpy()
                     == y.astype(object).where(y.notna(), None).to_numpy())
        bad = ~np.asarray(close, dtype=bool)
        if bad.any():
            idx = common[bad]
            out["mismatches"][str(c)] = {"count": int(bad.sum()),
                                         "examples": [(str(i), _jsonable(a.at[i, c]), _jsonable(b.at[i, c]))
                                                      for i in idx[:5]]}
    out["equal"] = not out["mismatches"] and not out["only_in_first"] and not out["only_in_second"] \
        and not out["missing_columns"]
    return out


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def lookahead_check(feature_fn: FeatureFn, data: pd.DataFrame, as_of_dates, *, date_col: str = "date",
                    **tol) -> dict:
    """Features at each ``as_of`` computed with the full data vs data cut at ``as_of``."""
    d = pd.to_datetime(data[date_col])
    report = {"check": "LOOKAHEAD", "dates": [], "clean": True}
    for as_of in pd.to_datetime(list(as_of_dates)):
        full = feature_fn(data, as_of)
        cut = feature_fn(data[d <= as_of], as_of)
        cmp = compare_frames(full, cut, **tol)
        report["dates"].append({"as_of": str(as_of.date()), **cmp})
        report["clean"] &= cmp["equal"]
    return report


def history_dependence_check(feature_fn: FeatureFn, data: pd.DataFrame, as_of_dates, lookback_sessions: int, *,
                             date_col: str = "date", **tol) -> dict:
    """Features at ``as_of`` with exactly the declared lookback vs with all earlier history.

    ``lookback_sessions`` counts sessions INCLUDING ``as_of``.  A feature that
    changes when older history is added depends on data its specification says
    it does not use (a recursive estimator, a cumulative index, an expanding
    normaliser).
    """
    d = pd.to_datetime(data[date_col])
    sessions = np.array(sorted(d.unique()), dtype="datetime64[ns]")
    report = {"check": "HISTORY_DEPENDENCE", "lookback_sessions": int(lookback_sessions), "dates": [], "clean": True}
    for as_of in pd.to_datetime(list(as_of_dates)):
        upto = sessions[sessions <= np.datetime64(as_of)]
        if len(upto) <= lookback_sessions:
            report["dates"].append({"as_of": str(as_of.date()), "skipped": "NOT_ENOUGH_HISTORY"})
            continue
        start = upto[-lookback_sessions]
        short = feature_fn(data[(d >= start) & (d <= as_of)], as_of)
        long = feature_fn(data[d <= as_of], as_of)
        cmp = compare_frames(long, short, **tol)
        report["dates"].append({"as_of": str(as_of.date()), **cmp})
        report["clean"] &= cmp["equal"]
    return report
