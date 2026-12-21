"""The candidate dataset of the historical replay: every replayed scanner record, its point-in-time features,
its market regime, and its settled outcomes. HISTORICAL SIMULATION material.

Feature values are known at the close of the signal session. Outcomes are attached for training and scoring
only and are never among the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.alpha_lab import evaluate as EV
from research.alpha_lab import features as FT
from research.alpha_lab import panel as P
from research.replay import outcomes as OC

SIGNALS = ("PULLBACK_SUPPORT", "CUP_HANDLE", "MOMENTUM", "POCKET_PIVOT", "PRE_BREAKOUT", "ASC_TRIANGLE", "ACCUMULATION", "VOL_SQUEEZE",
           "NR7_COIL", "FLAT_BASE", "DOUBLE_BOTTOM", "GOLDEN_CROSS", "VCP", "BREAKOUT_RES", "BREAKOUT_52W", "HIGH_TIGHT_FLAG")
STATUS = ("Watch for breakout", "Wait for pullback", "Watch")
SCAN_NUM = ("score", "rsi", "volume_ratio", "reward_risk", "momentum_5d", "change_pct", "pivot_distance_pct", "upside_pct",
            "downside_pct", "breakout_conviction", "desk_score")
SCAN_FLAG = ("above_sma50", "above_sma200", "chase_risk", "desk_eligible")
OWN = ("signal_age", "run_up_5", "run_up_20", "log_turnover")
PANEL = ("mom_12_1", "mom_6_1", "rev_5", "low_vol_60", "high_252", "volume_shock_50", "accum_21", "contraction_5_63",
         "overnight_21", "trend_quality_63", "residual_mom_12_1", "rel_strength_mkt_63")
FEATURES = SCAN_NUM + SCAN_FLAG + OWN + PANEL + tuple(f"sig_{s}" for s in SIGNALS) + tuple(f"st_{i}" for i in range(len(STATUS)))


def cache_path():
    return OC.out_dir().parent / "dataset.parquet"


def outcome_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Labels per arm. A buy-stop that never fills over a complete window earns 0R (a real outcome); a window with a
    missing or non-finite bar is UNKNOWN: its label is NaN and its status MISSING_DATA, never an unfilled zero (22 Dec
    2026; before, ``eff_r.fillna(0)`` turned every such row into a 0R label for the seed and the fill model). Rows built
    before ``window_complete_bars`` existed are marked UNVERIFIED (labels kept, flagged)."""
    if "window_complete_bars" in df.columns:
        complete = df["window_complete_bars"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        df["label_status"] = np.where(complete, "COMPLETE", "MISSING_DATA")
    else:
        complete = np.ones(len(df), dtype=bool)
        df["label_status"] = "UNVERIFIED_WINDOW"
    for arm in ("bs", "no", "cl"):
        filled = (df[f"{arm}_outcome"].notna() & (df[f"{arm}_outcome"] != "NO_FILL")).to_numpy()
        df[f"{arm}_filled"] = np.where(complete, filled.astype(float), np.nan)
        df[f"{arm}_y"] = np.where(complete, df[f"{arm}_eff_r"].fillna(0.0).to_numpy(dtype=float), np.nan)
    return df


def build(force: bool = False) -> pd.DataFrame:
    path = cache_path()
    if path.exists() and not force:
        return pd.read_parquet(path)
    df = OC.load()
    df["log_turnover"] = np.log10((df["avg_vol20"].astype(float) * df["price"].astype(float)).clip(lower=1.0))
    for s in SIGNALS:
        df[f"sig_{s}"] = df["signals"].str.split("|").map(lambda xs, s=s: float(s in xs))
    for i, s in enumerate(STATUS):
        df[f"st_{i}"] = (df["status"] == s).astype(float)
    for c in SCAN_FLAG:
        df[c] = df[c].astype(float)
    frames = P.load()
    d = P.clean(frames)
    d["eligible"] = EV.eligibility(d)
    ctx = P.context()
    sym = P.symbols()["symbol"]
    cols = list(d["close"].columns)
    name_to_cols: dict[str, list[int]] = {}
    for j, k in enumerate(cols):
        name_to_cols.setdefault(str(sym.get(k) or k).upper(), []).append(j)
    idx = d["close"].index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    ti = pos.reindex(pd.to_datetime(df["date"])).to_numpy()
    close = d["close"].to_numpy()
    tj = np.array([next((j for j in reversed(name_to_cols.get(s, [])) if np.isfinite(close[int(t), j])), -1) if t == t else -1
                   for s, t in zip(df["symbol"], ti)])
    ok = (tj >= 0) & np.isfinite(ti)
    for name in PANEL:
        v = np.asarray(FT.BY_NAME[name].compute(d, ctx), dtype=float)
        col = np.full(len(df), np.nan)
        col[ok] = v[ti[ok].astype(int), tj[ok]]
        df[name] = col
    states = FT.market_state(d, ctx)
    up = states["market_uptrend"].reindex(pd.to_datetime(df["date"])).to_numpy()
    calm = states["market_calm"].reindex(pd.to_datetime(df["date"])).to_numpy()
    df["regime"] = np.where(up, "UP", "DOWN") + np.where(calm, "_CALM", "_VOLATILE")
    elig = d["eligible"].to_numpy()
    fwd = (d["open"].shift(-11) / d["open"].shift(-1) - 1).to_numpy()
    with np.errstate(all="ignore"):
        univ = pd.Series(np.nanmean(np.where(elig, fwd, np.nan), axis=1), index=idx)
    df["universe_fwd10"] = univ.reindex(pd.to_datetime(df["date"])).to_numpy()
    breadth = (d["close"] > d["close"].rolling(50, min_periods=40).mean()).where(d["eligible"]).mean(axis=1)
    df["breadth"] = breadth.reindex(pd.to_datetime(df["date"])).to_numpy()
    df["risk_frac"] = (df["entry"] - df["stop"]) / df["entry"]
    outcome_labels(df)
    df = df[df["plan"] & df["complete_window"]].reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def rank_features(df: pd.DataFrame, features=FEATURES) -> np.ndarray:
    """Each feature ranked within its session to [-0.5, 0.5]; a missing value is neutral (0)."""
    out = np.zeros((len(df), len(features)), dtype=np.float32)
    grp = df.groupby("date", sort=False)
    for j, f in enumerate(features):
        r = grp[f].rank(pct=True) - 0.5
        out[:, j] = r.fillna(0.0).to_numpy()
    return out


def production_top(df_day: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """The desk's exploration ordering: eligible plans only, technically ready states first, then the fixed score."""
    g = df_day[df_day["desk_eligible"] > 0]
    ready = g["edge_gated"].astype(bool) | g["verdict"].isin(["BUY", "STRONG BUY"])      # RESEARCH ONLY / ENTER NOW before WATCH
    return g.assign(_ready=ready.astype(int)).sort_values(["_ready", "desk_score", "symbol"], ascending=[False, False, True]).head(k)
