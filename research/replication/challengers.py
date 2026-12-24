"""EXPLORATORY walk-forward challengers and calibrated conditional outcome distributions.

    PYTHONPATH=. python -m research.replication.challengers --panel <dir> --end <date> --test-years 2016,2017,2018,2019 --out <json>

Question: does a regularised (ridge) or nonlinear (LightGBM) combination of point-in-time features rank better than the
equal-weight replicated composite, out of sample by year? And are the composite's conditional outcome probabilities
calibrated when estimated on past years only?

Design: features known at the close of date t; label = 10-session forward return from the next open
(factor_eval.forward_returns). Training uses dates whose label window ends before the test year starts (purge = h).
Models are fitted on cross-sectional ranks (scale-free across years) to predict the cross-sectional rank of the label.
Hyper-parameters are fixed in advance (no tuning on test years). Windows were already inspected for these primitives,
so results are EXPLORATORY; the holdout (>= 2025-11-01) is refused.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_eval import forward_returns
from research.native_discovery import primitives as PR
from research.native_discovery.economics import COST

H = 10
RESERVE = "2025-11-01"
MIN_TRAIN_ROWS = 50000
FEATURES = ("max5_of_21", "overnight_mean_21", "intraday_mean_21", "reversal_5", "volume_shock_50", "delivery_z_60")
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
                  subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=1,
                  random_state=20261225)


def _rank(df, mask):
    return df.where(mask).rank(axis=1, pct=True)


def build(panel: str, end: str):
    returns, wide = PR.load_panel(panel, end)
    for k in wide:                                   # one session dtype everywhere (panels store timestamps)
        wide[k].index = pd.to_datetime(wide[k].index)
    el = PR.eligible(wide).assign(v=True).pivot(index="date", columns="symbol", values="v")
    el = el.reindex(index=wide["ret"].index, columns=wide["ret"].columns).fillna(False).astype(bool)
    feats = {}
    for f in FEATURES:
        try:
            v = PR.compute(f, wide)
        except Exception:
            continue
        if np.isfinite(v.where(el).to_numpy()).mean() > 0.2:
            feats[f] = _rank(v, el)
    lr = np.log1p(wide["ret"])
    feats["mom_12_1"] = _rank(lr.rolling(231, min_periods=200).sum().shift(21), el)
    feats["vol_252"] = _rank(wide["ret"].rolling(252, min_periods=200).std(), el)
    feats["liquidity"] = _rank(wide["turnover_lacs"].rolling(20, min_periods=15).median(), el)
    comp = (1 - feats["max5_of_21"]) + (1 - feats["overnight_mean_21"]) + feats["reversal_5"]
    feats_comp = _rank(comp / 3.0, el)
    fl = forward_returns(returns, H)
    fw = fl.assign(fwd=fl["fwd"].where(fl["fwd_status"].eq("OK"))).pivot(index="date", columns="symbol", values="fwd")
    fw.index = pd.to_datetime(fw.index)
    fw = fw.reindex(index=wide["ret"].index, columns=wide["ret"].columns)
    return el, feats, feats_comp, fw


def _long(feats, fw, el, dates):
    cols = list(feats)
    parts = []
    for d in dates:
        m = el.loc[d] & fw.loc[d].notna()
        if m.sum() < 50:
            continue
        X = np.column_stack([feats[c].loc[d, m].to_numpy() for c in cols])
        y = fw.loc[d, m].rank(pct=True).to_numpy()
        parts.append(pd.DataFrame(X, columns=cols).assign(y=y, raw=fw.loc[d, m].to_numpy(), date=d,
                                                          symbol=m.index[m].to_numpy()))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _ic_by_date(df, score_col):
    out = []
    for _, g in df.groupby("date"):
        s = g[[score_col, "raw"]].dropna()
        if len(s) >= 30:
            out.append(s[score_col].rank().corr(s["raw"].rank()))
    a = np.array(out)
    return {"n_dates": int(len(a)), "mean_ic": float(a.mean()) if len(a) else None,
            "t_naive": float(a.mean() / (a.std(ddof=1) / math.sqrt(len(a)))) if len(a) > 2 else None}


def _topq(df, score_col, step):
    dates = sorted(df["date"].unique())[::step]
    ex, prev, turn = [], set(), []
    for d in dates:
        g = df[df["date"] == d].dropna(subset=[score_col])
        if len(g) < 50:
            continue
        top = g[g[score_col] >= g[score_col].quantile(0.8)]
        s = set(top["symbol"])
        turn.append(1.0 if not prev else 1 - len(s & prev) / len(s))
        prev = s
        ex.append(float(top["raw"].mean() - g["raw"].mean()))
    ex, turn = np.array(ex), np.array(turn)
    return {"rebalances": int(len(ex)), "excess_gross_per10d": float(ex.mean()) if len(ex) else None,
            "turnover": float(turn.mean()) if len(turn) else None,
            "excess_net_per10d": float((ex - turn * COST).mean()) if len(ex) else None,
            "t_gross": float(ex.mean() / (ex.std(ddof=1) / math.sqrt(len(ex)))) if len(ex) > 2 else None}


def calibration(train, test, score_col):
    """P(outcome) per score quintile estimated on train, Brier/log-loss on test, vs a constant base rate."""
    out = {}
    for name, thr in (("p_gross_positive", 0.0), ("p_net_positive", COST)):
        tr = train.dropna(subset=[score_col]).copy(); te = test.dropna(subset=[score_col]).copy()
        for f in (tr, te):
            f["q"] = np.minimum(5, 1 + (f.groupby("date")[score_col].rank(pct=True) * 5 - 1e-9).astype(int))
            f["hit"] = (f["raw"] > thr).astype(float)
        table = tr.groupby("q")["hit"].agg(["mean", "count"])
        base = float(tr["hit"].mean())
        p = te["q"].map(table["mean"]).fillna(base).clip(1e-4, 1 - 1e-4)
        y = te["hit"]
        brier, brier0 = float(((p - y) ** 2).mean()), float(((base - y) ** 2).mean())
        ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        ll0 = float(-(y * np.log(base) + (1 - y) * np.log(1 - base)).mean())
        rel = te.assign(p=p).groupby("q").agg(pred=("p", "mean"), realised=("hit", "mean"), n=("hit", "size"))
        out[name] = {"train_by_quintile": {str(k): round(v, 4) for k, v in table["mean"].items()}, "base_rate": base,
                     "brier": brier, "brier_base": brier0, "brier_skill": 1 - brier / brier0 if brier0 else None,
                     "log_loss": ll, "log_loss_base": ll0,
                     "reliability": {str(k): {kk: round(float(vv), 4) for kk, vv in r.items()} for k, r in rel.iterrows()}}
    dist = {}
    for q, g in test.dropna(subset=[score_col]).assign(
            q=lambda f: np.minimum(5, 1 + (f.groupby("date")[score_col].rank(pct=True) * 5 - 1e-9).astype(int))).groupby("q"):
        r = g["raw"].to_numpy()
        q05 = np.quantile(r, 0.05)
        dist[str(q)] = {"n": int(len(r)), "mean": float(r.mean()), "median": float(np.median(r)), "q05": float(q05),
                        "expected_shortfall_5": float(r[r <= q05].mean()), "p_gross_pos": float((r > 0).mean()),
                        "p_net_pos": float((r > COST).mean()), "mean_net": float(r.mean() - COST)}
    out["test_distribution_by_quintile"] = dist
    return out


def run(panel, end, test_years):
    if end >= RESERVE:
        raise SystemExit("end date inside the protected holdout")
    from sklearn.linear_model import Ridge
    import lightgbm as lgb
    el, feats, comp, fw = build(panel, end)
    feats_all = dict(feats, composite=comp)
    dates = [d for d in el.index[260:]]
    df = _long(feats_all, fw, el, dates)
    df["year"] = pd.to_datetime(df["date"]).dt.year
    sessions = list(el.index)
    res = {"panel": panel, "end": end, "horizon": H, "features": [c for c in feats], "evidence": "EXPLORATORY",
           "lgb_params": LGB_PARAMS, "years": {}}
    feat_cols = [c for c in feats]
    pooled = []
    for Y in test_years:
        start = pd.Timestamp(f"{Y}-01-01")
        idx = next((i for i, d in enumerate(sessions) if d >= start), None)
        if idx is None:
            continue
        cutoff = sessions[max(0, idx - H - 1)]
        train = df[pd.to_datetime(df["date"]) < cutoff]
        test = df[df["year"] == Y].copy()
        if len(train) < MIN_TRAIN_ROWS or test.empty:
            continue
        Xtr = train[feat_cols].fillna(0.5).to_numpy(); ytr = train["y"].to_numpy()
        ridge = Ridge(alpha=10.0).fit(Xtr, ytr)
        gbm = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xtr, ytr)
        Xte = test[feat_cols].fillna(0.5).to_numpy()
        test["ridge"] = ridge.predict(Xte); test["lgbm"] = gbm.predict(Xte)
        yr = {"train_rows": int(len(train)), "test_rows": int(len(test)),
              "ridge_coef": dict(zip(feat_cols, [round(float(c), 4) for c in ridge.coef_])),
              "lgbm_importance": dict(zip(feat_cols, [int(v) for v in gbm.feature_importances_]))}
        for sc in ("composite", "ridge", "lgbm", "mom_12_1"):
            yr[sc] = {"ic": _ic_by_date(test, sc), "top_quintile": _topq(test, sc, H)}
        yr["calibration_composite"] = calibration(train, test, "composite")
        res["years"][str(Y)] = yr
        pooled.append(test[["date", "symbol", "raw", "composite", "ridge", "lgbm", "mom_12_1"]])
        print(f"year {Y} done", flush=True)
    if pooled:
        P = pd.concat(pooled)
        res["pooled_test"] = {sc: {"ic": _ic_by_date(P, sc), "top_quintile": _topq(P, sc, H)}
                              for sc in ("composite", "ridge", "lgbm", "mom_12_1")}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--test-years", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run(a.panel, a.end, [int(y) for y in a.test_years.split(",")])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
