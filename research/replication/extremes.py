"""EXPLORATORY: what distinguished exceptional winners and losers BEFORE their move (matched controls, PIT features).

    PYTHONPATH=. python -m research.replication.extremes --panel <dir> --end <date> --out <json> [--horizon 20]

Events: eligible stock-dates whose next h-session return (next open -> open, factor_eval.forward_returns) is in the
top 1% (WINNER) or bottom 1% (LOSER) of that date's eligible cross-section. Controls: for each event, 5 random
non-extreme names from the same date and the same point-in-time liquidity quintile (seeded). Features are
cross-sectional percentiles known at the event date's close. Per feature: mean percentile of events vs controls,
standardised difference, and AUC (event vs control). Generation era only: any finding becomes a hypothesis to be
tested on a different era. Holdout refused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_eval import forward_returns
from research.native_discovery import primitives as PR

RESERVE = "2025-11-01"
SEED = 20261225
FEATURES = ("max5_of_21", "overnight_mean_21", "intraday_mean_21", "reversal_5", "volume_shock_50", "delivery_z_60")


def _auc(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 30 or len(b) < 30:
        return None
    r = pd.Series(np.concatenate([a, b])).rank().to_numpy()
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def run(panel: str, end: str, h: int) -> dict:
    if end >= RESERVE:
        raise SystemExit("end date inside the protected holdout")
    returns, wide = PR.load_panel(panel, end)
    for k in wide:
        wide[k].index = pd.to_datetime(wide[k].index)
    el = PR.eligible(wide).assign(v=True).pivot(index="date", columns="symbol", values="v")
    el.index = pd.to_datetime(el.index)
    el = el.reindex(index=wide["ret"].index, columns=wide["ret"].columns).fillna(False).astype(bool)
    rk = lambda v: v.where(el).rank(axis=1, pct=True)                         # noqa: E731
    feats = {}
    for f in FEATURES:
        try:
            v = PR.compute(f, wide)
        except Exception:
            continue
        if np.isfinite(v.where(el).to_numpy()).mean() > 0.2:
            feats[f] = rk(v)
    lr = np.log1p(wide["ret"])
    px = lr.cumsum()
    feats["mom_12_1"] = rk(lr.rolling(231, min_periods=200).sum().shift(21))
    feats["mom_1m"] = rk(lr.rolling(21, min_periods=18).sum())
    feats["vol_60"] = rk(wide["ret"].rolling(60, min_periods=50).std())
    feats["dist_52w_high"] = rk(px - px.rolling(252, min_periods=200).max())            # 1 = at the high
    feats["liquidity"] = rk(wide["turnover_lacs"].rolling(20, min_periods=15).median())
    feats["turnover_trend"] = rk(np.log(wide["turnover_lacs"].rolling(5).mean() / wide["turnover_lacs"].rolling(60).mean()))
    fl = forward_returns(returns, h)
    fw = fl.assign(fwd=fl["fwd"].where(fl["fwd_status"].eq("OK"))).pivot(index="date", columns="symbol", values="fwd")
    fw.index = pd.to_datetime(fw.index)
    fw = fw.reindex(index=wide["ret"].index, columns=wide["ret"].columns)
    rng = np.random.default_rng(SEED)
    rows = {"WINNER": [], "LOSER": [], "CONTROL_W": [], "CONTROL_L": []}
    dates = wide["ret"].index[260::5]                                         # every 5th session limits overlap
    for d in dates:
        m = el.loc[d] & fw.loc[d].notna()
        if m.sum() < 100:
            continue
        r = fw.loc[d, m]
        hi, lo = r.quantile(0.99), r.quantile(0.01)
        liq = feats["liquidity"].loc[d, m]
        lq = np.minimum(4, (liq * 5 - 1e-9).astype(int))
        normal = r[(r < hi) & (r > lo)].index
        for kind, ev in (("WINNER", r[r >= hi].index), ("LOSER", r[r <= lo].index)):
            for s in ev:
                rows[kind].append((d, s))
                pool = [x for x in normal if lq.get(x) == lq.get(s)]
                for c in rng.choice(pool, size=min(5, len(pool)), replace=False) if pool else []:
                    rows["CONTROL_W" if kind == "WINNER" else "CONTROL_L"].append((d, c))
    def vals(pairs, f):
        F = feats[f]
        return np.array([F.at[d, s] if s in F.columns else np.nan for d, s in pairs], dtype=float)
    out = {"panel": panel, "end": end, "horizon": h, "evidence": "EXPLORATORY (generation era)",
           "events": {k: len(v) for k, v in rows.items()}, "features": {}}
    for f in feats:
        rec = {}
        for kind, ctrl in (("WINNER", "CONTROL_W"), ("LOSER", "CONTROL_L")):
            a, b = vals(rows[kind], f), vals(rows[ctrl], f)
            sd = np.nanstd(np.concatenate([a, b]))
            rec[kind] = {"event_mean_pct": float(np.nanmean(a)), "control_mean_pct": float(np.nanmean(b)),
                         "std_diff": float((np.nanmean(a) - np.nanmean(b)) / sd) if sd > 0 else None,
                         "auc": _auc(a, b), "coverage": float(np.isfinite(a).mean())}
        out["features"][f] = rec
    win_r = np.array([fw.at[d, s] for d, s in rows["WINNER"]]); los_r = np.array([fw.at[d, s] for d, s in rows["LOSER"]])
    out["event_returns"] = {"winner_mean": float(np.nanmean(win_r)), "loser_mean": float(np.nanmean(los_r))}
    out["ranking_by_auc_distance"] = sorted(
        ((f, k, round(abs((v[k]["auc"] or 0.5) - 0.5), 4)) for f, v in out["features"].items() for k in v), key=lambda x: -x[2])[:12]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, default=20)
    a = ap.parse_args(argv)
    r = run(a.panel, a.end, a.horizon)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
