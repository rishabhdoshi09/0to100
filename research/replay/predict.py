"""Prediction and profitability engine, measured out of sample on the historical replay.

    PYTHONPATH=. python -m research.replay.predict [--policy "stop|X6_stop_2x_and_time"]

For every scanner candidate it predicts, separately: the chance the order fills, the chance of a profit after
costs, the chance of reaching the target before the stop, the expected result in R after costs (0 when the
order never fills), the downside (the 10th percentile of a filled trade), and the holding time.

Validation is a purged walk-forward: each calendar year 2019..2025 is predicted by models fitted only on
sessions that ended at least EMBARGO sessions earlier (the 10-session outcome window plus two), so no training
label overlaps a tested session. Probabilities are calibrated on the last 15% of each training window (again
purged) and scored on the following year: Brier score, log loss and reliability against the base rate.

Models, from simple to complex: base rate, the production desk score, plain 12-1 momentum, ridge / logistic
regression on within-session ranks, a bagged tree ensemble, gradient boosting, and a learning-to-rank model.
The online learners are measured in research.replay.integrated (they learn in date order from settled trades).
A more complex model is adopted only when its top five beat the simpler model's with t >= 2 and in at least
five of the seven years. Any model is USEFUL only if its top five beat an equal-weight book of the same
candidates with t >= 2 AND earn more than zero after costs. Otherwise the transparent exploration ranking
stays and no probability is shown on the desk.
HISTORICAL SIMULATION on a survivorship-limited panel: never forward evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.replay import dataset as DS
from research.replay import diagnosis as D

EMBARGO = 12
YEARS = tuple(range(2019, 2026))
TOP = 5
CTX = ("breadth", "ctx_up", "ctx_calm", "ctx_log_n")
MODELS = ("ridge", "tree_ensemble", "boosting", "ranker")
ORDER = ("equal_weight", "production", "momentum", "ridge", "tree_ensemble", "boosting", "ranker")


def design(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    R = DS.rank_features(df)
    n = df.groupby("date")["symbol"].transform("size").to_numpy(dtype=float)
    ctx = np.column_stack([df["breadth"].fillna(0.5).to_numpy(), df["regime"].str.startswith("UP").to_numpy(dtype=float),
                           df["regime"].str.endswith("CALM").to_numpy(dtype=float), np.log10(np.maximum(n, 1.0))]).astype(np.float32)
    return np.hstack([R, ctx]), list(DS.FEATURES) + list(CTX)


def outcomes(df: pd.DataFrame, policy: str | None) -> dict:
    if not policy:
        filled = df["bs_filled"].to_numpy() > 0
        return {"y": df["bs_y"].to_numpy(dtype=float), "filled": filled, "win": (df["bs_outcome"] == "WIN").to_numpy(),
                "win_label": "target reached before the stop", "duration": (df["bs_exit_off"] - df["bs_fill_off"] + 1).to_numpy(dtype=float),
                "exit_off": df["bs_exit_off"].to_numpy(), "capital": df["bs_capital"].to_numpy(dtype=float)}
    from core.costs import round_trip_cost_pct
    from research.replay import policy_study as PS
    e, x = policy.split("|")
    c = PS.run_cell(df, PS.bars(df), e, x, round_trip_cost_pct("CNC"))
    return {"y": c["y"], "filled": c["take"], "win": c["take"] & (np.nan_to_num(c["gross_r"]) >= 1.0), "win_label": "gain of at least 1R",
            "duration": (c["exit_i"] - c["fill_i"] + 1).astype(float), "exit_off": np.maximum(c["exit_i"], 0), "capital": c["capital"]}


def splits(df: pd.DataFrame):
    sessions = np.sort(df["date"].unique())
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    si = pos.reindex(df["date"]).to_numpy()
    years = pd.DatetimeIndex(sessions).year
    for y in YEARS:
        t = np.where(years == y)[0]
        if not len(t):
            continue
        end = t[0] - EMBARGO                                            # last usable training session index (exclusive)
        if end < 250:
            continue
        cal_start = int(end * 0.85)
        yield y, si < cal_start - EMBARGO, (si >= cal_start) & (si < end), si < end, (si >= t[0]) & (si <= t[-1])


def _iso(p_cal, y_cal):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(p_cal, y_cal)


def fit_binary(X, y, fit, cal, test, rows=None) -> dict:
    """Base rate, logistic and boosting, each calibrated on the purged tail of the training window."""
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    rows = np.ones(len(y), dtype=bool) if rows is None else rows
    f, c, t = fit & rows, cal & rows, test & rows
    out = {"base_rate": np.full(t.sum(), float(y[f | c].mean()))}
    lr = LogisticRegression(C=0.05, max_iter=300).fit(X[f], y[f])
    out["logistic"] = _iso(lr.predict_proba(X[c])[:, 1], y[c]).predict(lr.predict_proba(X[t])[:, 1])
    gb = LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=800, subsample=0.5, subsample_freq=1,
                        colsample_bytree=0.5, reg_lambda=10.0, verbose=-1, n_jobs=8).fit(X[f], y[f])
    out["boosting"] = _iso(gb.predict_proba(X[c])[:, 1], y[c]).predict(gb.predict_proba(X[t])[:, 1])
    return out


def fit_rankers(X, y, date, train, test) -> dict:
    from lightgbm import LGBMRanker, LGBMRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    yc = np.clip(y, -3.0, 6.0)
    d = pd.Series(yc).groupby(date).transform("mean").to_numpy()
    rel = yc - d                                                        # relative to the session's cohort: ranking, not market timing
    out = {}
    out["ridge"] = Ridge(alpha=50.0).fit(X[train][:, :-len(CTX)], rel[train]).predict(X[test][:, :-len(CTX)])
    et = ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=400, max_features=0.33, bootstrap=True, max_samples=0.15,
                             n_jobs=8, random_state=7).fit(X[train], rel[train])
    out["tree_ensemble"] = et.predict(X[test])
    gb = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=1000, subsample=0.5, subsample_freq=1,
                       colsample_bytree=0.5, reg_lambda=10.0, verbose=-1, n_jobs=8).fit(X[train], rel[train])
    out["boosting"] = gb.predict(X[test])
    out["_importance"] = gb.booster_.feature_importance(importance_type="gain")
    tr = np.where(train)[0]
    grade = (pd.Series(y[tr]).groupby(date[tr]).rank(pct=True) * 4.999).astype(int).to_numpy()
    sizes = pd.Series(date[tr]).groupby(date[tr], sort=False).size().to_numpy()
    rk = LGBMRanker(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=1000, subsample=0.5, subsample_freq=1,
                    colsample_bytree=0.5, reg_lambda=10.0, lambdarank_truncation_level=20, verbose=-1, n_jobs=8)
    rk.fit(X[tr], grade, group=sizes)
    out["ranker"] = rk.predict(X[test])
    return out


def _brier(p, y):
    return (p - y) ** 2


def _logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score_binary(preds: dict, y: np.ndarray, date: np.ndarray) -> dict:
    out = {}
    base_b, base_l = _brier(preds["base_rate"], y), _logloss(preds["base_rate"], y)
    for name, p in preds.items():
        b, ll = _brier(p, y), _logloss(p, y)
        gain = D._mean_t(pd.Series(base_b - b).groupby(date).mean())
        row = {"brier": float(b.mean()), "log_loss": float(ll.mean()), "brier_skill": float(1 - b.mean() / base_b.mean()),
               "log_loss_skill": float(1 - ll.mean() / base_l.mean()), "skill_t": gain["t"], "n": int(len(y)), "prevalence": float(y.mean())}
        if name != "base_rate":
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            row["reliability"] = [{"predicted": float(p[q == k].mean()), "observed": float(y[q == k].mean()), "n": int((q == k).sum())}
                                  for k in np.unique(q)]
            row["calibration_gap"] = float(np.mean([abs(r["predicted"] - r["observed"]) for r in row["reliability"]]))
        out[name] = row
    return out


def top_mask(score: np.ndarray, date: np.ndarray, eligible: np.ndarray, k: int = TOP) -> np.ndarray:
    s = pd.Series(np.where(eligible, score, np.nan))
    return (s.groupby(date).rank(ascending=False, method="first") <= k).to_numpy()


def _turnover(mask, date, symbol) -> float:
    prev, out = None, []
    for _, g in pd.DataFrame({"d": date[mask], "s": symbol[mask]}).groupby("d", sort=True):
        cur = set(g["s"])
        if prev is not None and cur:
            out.append(1 - len(cur & prev) / len(cur))
        prev = cur
    return float(np.mean(out)) if out else 0.0


def evaluate_tops(masks: dict, oc: dict, df: pd.DataFrame, test: np.ndarray) -> dict:
    date, symbol, y = df["date"].to_numpy(), df["symbol"].to_numpy(), oc["y"]
    year = pd.DatetimeIndex(date).year
    daily = {name: pd.Series(y[m & test]).groupby(date[m & test]).mean() for name, m in masks.items()}
    days = daily["equal_weight"].index
    out = {}
    for name, s in daily.items():
        s = s.reindex(days).fillna(0.0)
        m = masks[name] & test
        row = dict(D._mean_t(s), fill_rate=float(oc["filled"][m].mean()),
                   vs_equal_weight=D._mean_t(s - daily["equal_weight"]), vs_production=D._mean_t(s - daily["production"].reindex(days).fillna(0.0)),
                   by_year={int(k): float(v) for k, v in s.groupby(pd.DatetimeIndex(days).year).mean().items()},
                   turnover=_turnover(m, date, symbol))
        if name != "equal_weight":
            t = pd.DataFrame({"date": date[m], "symbol": symbol[m], "bs_filled": oc["filled"][m].astype(float), "bs_y": y[m],
                              "bs_exit_off": oc["exit_off"][m], "bs_capital": oc["capital"][m]})
            p = D.portfolio(t)
            held = float(np.nanmean(oc["duration"][m & oc["filled"]])) if (m & oc["filled"]).any() else 0.0
            deployed = p.get("trades_per_year", 0) * p.get("mean_capital_per_trade", 0) * held / 250.0
            row["portfolio"] = {k: p.get(k) for k in ("trades_per_year", "r_per_trade", "rupees_per_year", "max_drawdown_rupees", "profit_factor", "win_rate")}
            row["portfolio"]["return_on_capital_deployed"] = float(p["rupees_per_year"] / deployed) if deployed else None
        out[name] = row
    _ = year
    return out


def _ic(score, y, date) -> dict:
    f = pd.DataFrame({"s": score, "y": y, "d": date})
    ic = f.groupby("d").apply(lambda g: g["s"].rank().corr(g["y"].rank()) if len(g) > 20 and g["s"].nunique() > 1 else np.nan)
    return D._mean_t(ic)


def verdicts(rep: dict) -> dict:
    """What the measurements earn. Nothing here is a matter of taste: every rule is stated and applied to the report."""
    tops, ladder = rep["top_five_r_per_slot"], rep["model_ladder"]
    useful = {}
    for m, v in tops.items():
        if m == "equal_weight":
            continue
        rupees = (v.get("portfolio") or {}).get("rupees_per_year") or 0.0
        useful[m] = {"beats_equal_weight": bool(v["vs_equal_weight"]["t"] >= 2.0), "positive_per_slot": bool(v["mean"] > 0 and v["t"] >= 2.0),
                     "positive_on_the_account": bool(rupees > 0),
                     "useful": bool(v["vs_equal_weight"]["t"] >= 2.0 and v["mean"] > 0 and v["t"] >= 2.0 and rupees > 0)}
    chosen = "ridge" if ladder["ridge_over_production"]["adopted"] else "production"
    for m in ("tree_ensemble", "boosting", "ranker"):
        if chosen == "ridge" and ladder[f"{m}_over_ridge"]["adopted"]:
            chosen = m
    shown = {}
    for k, v in rep["probabilities"].items():
        best = max(("logistic", "boosting"), key=lambda m: v[m]["brier_skill"])
        b = v[best]
        ok = bool(b["brier_skill"] >= 0.02 and b["skill_t"] >= 2.0 and b["calibration_gap"] <= 0.03)
        shown[k] = {"shown": ok, "model": best, "brier_skill": b["brier_skill"], "skill_t": b["skill_t"], "calibration_gap": b["calibration_gap"],
                    "rule": "shown only with Brier skill of at least 2% over the base rate (t >= 2) and a mean calibration gap of at most 3 points"}
    return {"useful_after_costs": useful, "ranking_model_selected": chosen,
            "ranking_improves_on_production": bool(ladder["ridge_over_production"]["adopted"]),
            "any_model_profitable_after_costs": bool(any(u["useful"] for u in useful.values())),
            "probability_shown_on_desk": shown}


def run(policy: str | None = None, out: str | Path | None = None, log=print) -> dict:
    t0 = time.time()
    df = DS.build().reset_index(drop=True)
    oc = outcomes(df, policy)
    X, names = design(df)
    date = df["date"].to_numpy()
    y = oc["y"]
    elig = (df["desk_eligible"] > 0).to_numpy()
    prod = np.zeros(len(df), dtype=bool)
    prod[np.concatenate([DS.production_top(g).index.to_numpy() for _, g in df.groupby("date", sort=True)])] = True
    oos = {m: np.full(len(df), np.nan) for m in MODELS}
    prob = {k: {m: np.full(len(df), np.nan) for m in ("base_rate", "logistic", "boosting")} for k in ("fill", "profit", "win")}
    extra = {"downside_q10": np.full(len(df), np.nan), "duration": np.full(len(df), np.nan)}
    tested = np.zeros(len(df), dtype=bool)
    importance = np.zeros(len(names))
    for year, fit, cal, train, test in splits(df):
        r = fit_rankers(X, y, date, train, test)
        importance += r.pop("_importance")
        for m in MODELS:
            oos[m][test] = r[m]
        b = fit_binary(X, oc["filled"].astype(int), fit, cal, test)
        for m, p in b.items():
            prob["fill"][m][test] = p
        for key, lab in (("profit", (y > 0).astype(int)), ("win", oc["win"].astype(int))):
            b = fit_binary(X, lab, fit, cal, test, rows=oc["filled"])
            for m, p in b.items():
                prob[key][m][test & oc["filled"]] = p
        from lightgbm import LGBMRegressor
        tr = train & oc["filled"]
        kw = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=1000, subsample=0.5, subsample_freq=1,
                  colsample_bytree=0.5, verbose=-1, n_jobs=8)
        extra["downside_q10"][test] = LGBMRegressor(objective="quantile", alpha=0.1, **kw).fit(X[tr], y[tr]).predict(X[test])
        extra["duration"][test] = LGBMRegressor(**kw).fit(X[tr], oc["duration"][tr]).predict(X[test])
        tested |= test
        log(json.dumps({"year": year, "train_rows": int(train.sum()), "test_rows": int(test.sum()), "seconds": round(time.time() - t0, 1)}))
    T = tested
    scores = {"production": np.where(prod, 1.0, 0.0), "momentum": df["mom_12_1"].fillna(-9).to_numpy(), **oos}
    masks = {"equal_weight": elig.copy(), "production": prod}
    masks.update({m: top_mask(scores[m], date, elig) for m in ("momentum",) + MODELS})
    tops = evaluate_tops(masks, oc, df, T)
    anyc = {m: top_mask(scores[m], date, np.ones(len(df), dtype=bool)) for m in ("momentum",) + MODELS}
    tops_all = {m: D._mean_t(pd.Series(y[anyc[m] & T]).groupby(date[anyc[m] & T]).mean()) for m in anyc}
    rng = np.random.default_rng(11)
    ei = np.where(elig & T)[0]
    grp = pd.Series(ei).groupby(date[ei])
    rand = []
    for _ in range(200):
        pick = grp.apply(lambda s: rng.choice(s.to_numpy(), size=min(TOP, len(s)), replace=False))
        rand.append(float(np.mean([y[p].mean() for p in pick])))
    ic = {m: _ic(scores[m][T], y[T], date[T]) for m in ("momentum",) + MODELS}
    ic["production_desk_score"] = _ic(df["desk_score"].to_numpy()[T], y[T], date[T])
    binary = {"fill": score_binary({m: p[T] for m, p in prob["fill"].items()}, oc["filled"][T].astype(float), date[T])}
    F = T & oc["filled"]
    binary["profit"] = score_binary({m: p[F] for m, p in prob["profit"].items()}, (y[F] > 0).astype(float), date[F])
    binary["win"] = score_binary({m: p[F] for m, p in prob["win"].items()}, oc["win"][F].astype(float), date[F])
    cover = float((y[F] < extra["downside_q10"][F]).mean())
    dur_mae = float(np.abs(extra["duration"][F] - oc["duration"][F]).mean())
    dur_base = float(np.abs(oc["duration"][F] - np.nanmean(oc["duration"][F])).mean())

    def beats(a: str, b: str) -> dict:
        da = pd.Series(y[masks[a] & T]).groupby(date[masks[a] & T]).mean()
        db = pd.Series(y[masks[b] & T]).groupby(date[masks[b] & T]).mean()
        diff = (da - db.reindex(da.index).fillna(0.0))
        st = D._mean_t(diff)
        yrs = diff.groupby(pd.DatetimeIndex(diff.index).year).mean()
        return dict(st, years_ahead=int((yrs > 0).sum()), years=int(len(yrs)), adopted=bool(st["t"] >= 2.0 and (yrs > 0).sum() >= 5))
    ladder = {"ridge_over_production": beats("ridge", "production"), "tree_ensemble_over_ridge": beats("tree_ensemble", "ridge"),
              "boosting_over_ridge": beats("boosting", "ridge"), "ranker_over_ridge": beats("ranker", "ridge")}
    order = np.argsort(-importance)[:15]
    rep = {"schema": "prediction-report/1", "evidence_class": "HISTORICAL SIMULATION · purged walk-forward · survivorship-limited panel · NOT FORWARD EVIDENCE",
           "run_utc": datetime.now(timezone.utc).isoformat(), "policy": policy or "production (buy-stop, plan exits)",
           "win_label": oc["win_label"], "years": list(YEARS), "embargo_sessions": EMBARGO, "tested_rows": int(T.sum()),
           "tested_sessions": int(pd.Series(date[T]).nunique()), "features": len(names),
           "top_five_r_per_slot": tops, "top_five_any_candidate": tops_all,
           "random_five": {"draws": 200, "mean": float(np.mean(rand)), "p05": float(np.percentile(rand, 5)), "p95": float(np.percentile(rand, 95))},
           "rank_ic": ic, "probabilities": binary,
           "downside": {"target_coverage": 0.10, "observed_share_below_predicted_q10": cover},
           "holding_time": {"model_mae_sessions": dur_mae, "base_rate_mae_sessions": dur_base},
           "model_ladder": ladder,
           "most_informative_features": [{"feature": names[i], "share_of_gain": float(importance[i] / importance.sum())} for i in order],
           "seconds": round(time.time() - t0, 1)}
    rep.update(verdicts(rep))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
        keep = pd.DataFrame({"date": date[T], "symbol": df["symbol"].to_numpy()[T], **{f"score_{m}": oos[m][T] for m in MODELS},
                             **{f"p_{k}": prob[k]["boosting"][T] for k in prob}, "downside_q10": extra["downside_q10"][T],
                             "duration": extra["duration"][T]})
        keep.to_parquet(Path(out).with_suffix(".oos.parquet"), index=False)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="")
    a = ap.parse_args()
    tag = "" if not a.policy else "_" + a.policy.replace("|", "_")
    r = run(a.policy or None, out=str(DS.cache_path().parent / f"prediction_report{tag}.json"))
    print(json.dumps({k: r[k] for k in ("policy", "tested_rows", "tested_sessions", "ranking_model_selected", "ranking_improves_on_production",
                                        "any_model_profitable_after_costs", "probability_shown_on_desk", "seconds")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
