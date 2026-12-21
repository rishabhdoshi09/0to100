"""Build the adaptive lane's warm start and the fill-probability model from the historical replay.

    PYTHONPATH=. python scripts/build_adaptive_seed.py

Writes, next to the service:
  product/adaptive/seed_state.json   the learners after every replayed session, fed in date order with the live
                                     feature set (sufficient statistics only: no price, no symbol)
  product/adaptive/fill_model.json   a logistic model of "the buy-stop fills within ten sessions", calibrated,
                                     with its own purged walk-forward score
  product/adaptive/lead_ALR-L1.json  the frozen forward test of the one lead this release found (written once)

HISTORICAL SIMULATION on admissible history up to October 2025. The reserved holdout is not read.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.adaptive import features as FX  # noqa: E402
from product.adaptive import service as SV  # noqa: E402
from product.adaptive.ranker import AdaptiveRanker, Config  # noqa: E402
from research.replay import dataset as DS  # noqa: E402
from research.replay import diagnosis as D  # noqa: E402
from research.replay import predict as PR  # noqa: E402

EVIDENCE = "HISTORICAL SIMULATION · survivorship-limited panel · admissible history to October 2025 · NOT FORWARD EVIDENCE"


def _round(o, nd=6):
    if isinstance(o, float):
        return float(f"{o:.{nd}g}")
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    return o


def _slot_r(picked: np.ndarray) -> float:
    """R per slot over slots with a known outcome (an unknown outcome is left out, never counted as 0R)."""
    known = np.isfinite(picked)
    slots = SV.TOP - int((~known).sum())
    return float(picked[known].sum() / slots) if slots > 0 else float("nan")


def seed(df: pd.DataFrame, X: np.ndarray, bench: np.ndarray) -> tuple[dict, dict]:
    dates = df["date"].to_numpy()
    sessions = np.unique(dates)
    a = np.searchsorted(dates, sessions, side="left")
    b = np.searchsorted(dates, sessions, side="right")
    y = df["bs_y"].to_numpy(dtype=float)
    regime = df["regime"].to_numpy()
    ranker = AdaptiveRanker(list(FX.LIVE_FEATURES), Config(horizon=SV.HORIZON))
    queue: deque = deque()
    top = {"benchmark": [], "adaptive": []}
    for t in range(len(sessions)):
        while queue and queue[0] + SV.HORIZON + 1 <= t:
            d = queue.popleft()
            ranker.feedback(str(sessions[d])[:10], y[a[d]:b[d]], now=str(sessions[t])[:10])
        out = ranker.decide(str(sessions[t])[:10], [], X[a[t]:b[t]], bench[a[t]:b[t]], regime=str(regime[a[t]]))
        queue.append(t)
        top["adaptive"].append(_slot_r(y[a[t] + np.asarray(out["order"][:SV.TOP])]))
        top["benchmark"].append(_slot_r(y[a[t] + np.argsort(-bench[a[t]:b[t]], kind="mergesort")[:SV.TOP]]))
    m0 = int(np.searchsorted(sessions, np.datetime64("2018-01-01")))
    days = pd.DatetimeIndex(sessions[m0:])
    s = {k: pd.Series(v[m0:], index=days) for k, v in top.items()}
    measured = {"window": ["2018-01-01", str(sessions[-1])[:10]], "sessions": len(days),
                "benchmark": D._mean_t(s["benchmark"]), "adaptive": D._mean_t(s["adaptive"]),
                "adaptive_minus_benchmark": D._mean_t(s["adaptive"] - s["benchmark"]),
                "by_year": {int(k): float(v) for k, v in (s["adaptive"] - s["benchmark"]).groupby(days.year).mean().items()}}
    state = ranker.to_state()
    state["pending"] = {}
    state["journal"] = state["journal"][-30:]
    out = {"schema": "adaptive-seed/1", "built_utc": datetime.now(timezone.utc).isoformat(), "evidence_class": EVIDENCE,
           "window": [str(sessions[0])[:10], str(sessions[-1])[:10]], "sessions": int(len(sessions)), "cohorts_learned": ranker.cohorts,
           "replay_with_live_features": measured, "ranker": _round(state),
           "label_integrity": ("COMPLETE_WINDOWS_ONLY" if "label_status" in df and set(df["label_status"]) <= {"COMPLETE", "MISSING_DATA"}
                               else "UNVERIFIED_WINDOW"),
           "unknown_labels_excluded": int((df["label_status"] == "MISSING_DATA").sum()) if "label_status" in df else None}
    return out, measured


def fill_model(df: pd.DataFrame, X: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    keep = np.isfinite(df["bs_filled"].to_numpy(dtype=float))       # unknown windows are not fill labels
    df, X = df[keep].reset_index(drop=True), X[keep]
    y = (df["bs_filled"].to_numpy() > 0).astype(int)
    date = df["date"].to_numpy()
    oos = np.full(len(df), np.nan)
    base = np.full(len(df), np.nan)
    for year, fit, cal, train, test in PR.splits(df):
        lr = LogisticRegression(C=0.05, max_iter=400).fit(X[fit], y[fit])
        oos[test] = PR._iso(lr.predict_proba(X[cal])[:, 1], y[cal]).predict(lr.predict_proba(X[test])[:, 1])
        base[test] = y[fit | cal].mean()
    T = np.isfinite(oos)
    sc = PR.score_binary({"base_rate": base[T], "logistic": oos[T]}, y[T].astype(float), date[T])["logistic"]
    sessions = np.sort(np.unique(date))
    pos = pd.Series(np.arange(len(sessions)), index=sessions).reindex(date).to_numpy()
    cut = int(len(sessions) * 0.85)
    fit, cal = pos < cut - PR.EMBARGO, pos >= cut
    lr = LogisticRegression(C=0.05, max_iter=400).fit(X[fit], y[fit])
    iso = PR._iso(lr.predict_proba(X[cal])[:, 1], y[cal])
    return {"schema": "fill-model/1", "built_utc": datetime.now(timezone.utc).isoformat(), "evidence_class": EVIDENCE,
            "target": "the buy-stop at the plan's trigger fills within ten sessions", "features": list(FX.LIVE_FEATURES),
            "window": [str(sessions[0])[:10], str(sessions[-1])[:10]], "base_rate": float(y.mean()),
            "coef": [float(v) for v in lr.coef_[0]], "intercept": float(lr.intercept_[0]),
            "calibration": {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]},
            "walk_forward": {"years": list(PR.YEARS), "embargo_sessions": PR.EMBARGO, "rows": int(T.sum()),
                             **{k: sc[k] for k in ("brier", "brier_skill", "log_loss_skill", "skill_t", "calibration_gap", "prevalence")},
                             "reliability": sc["reliability"]}}


def lead() -> dict:
    spec = {"id": "ALR-L1", "name": "Momentum-ranked scanner candidates with a wide stop", "registered_utc": datetime.now(timezone.utc).isoformat(),
            "lane": "SHADOW", "status": "LEAD · NOT PROVEN",
            "population": "the exploration-eligible candidates of each evening's scan, as frozen by product.adaptive.service",
            "rule": {"selection": "the five candidates with the highest 12-1 momentum (close 21 sessions ago over close 252 sessions ago); ties by symbol",
                     "entry": "buy-stop at the plan's trigger from the next session", "stop": "1.5 times the plan's stop distance below the trigger",
                     "breakeven_move": "none", "target": "the plan's target", "time_limit_sessions": 10,
                     "costs": "delivery round trip (core.costs)", "sizing": "0.5% of capital at risk, at most 10% of capital in a name"},
            "found_on": {"evidence_class": EVIDENCE, "source": "research.replay.predict --policy 'stop|X5_stop_1.5x'",
                         "mean_r_per_slot": 0.0340, "t": 2.87, "sessions": 1682, "years_positive": "5 of 7 (2019 and 2025 negative)",
                         "account_rupees_per_year": 272205, "profit_factor": 1.12,
                         "caveats": ["chosen after 40 entry/exit cells and 12 ranking-by-policy combinations were examined",
                                     "the exit policy was selected on 2018-2021, which overlaps the scored years 2019-2021",
                                     "survivorship-limited price panel; history already used by earlier studies"]},
            "test": {"statistic": "mean result in R per slot per session after costs (an unfilled slot earns 0), serial-correlation-robust t",
                     "hypothesis": "one-sided: the mean is greater than zero",
                     "checkpoints": [{"sessions": 60, "t_min": 2.80}, {"sessions": 120, "t_min": 1.98}],
                     "verdict_rule": "PASSED at the first checkpoint whose bar is met; FAILED if the last bar is missed. No verdict between checkpoints.",
                     "promotion": "VALIDATED only if it passes, also beats the equal-weight cohort (paired t >= 2) and its simulated account result is positive"}}
    spec["sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return spec


def main() -> int:
    df = DS.build()
    df = df[df["desk_eligible"] > 0].sort_values(["date", "symbol"]).reset_index(drop=True)
    X = DS.rank_features(df, FX.LIVE_FEATURES).astype(float)
    ready = (df["edge_gated"].astype(bool) | df["verdict"].isin(["BUY", "STRONG BUY"])).to_numpy(dtype=float)
    bench = ready * 1000.0 + df["desk_score"].to_numpy(dtype=float)
    s, measured = seed(df, X, bench)
    SV.SEED.write_text(json.dumps(s, separators=(",", ":")))
    fm = fill_model(df, X)
    SV.FILL_MODEL.write_text(json.dumps(fm, indent=1))
    if not SV.LEAD.exists():
        SV.LEAD.write_text(json.dumps(lead(), indent=1))
    print(json.dumps({"seed_bytes": SV.SEED.stat().st_size, "cohorts": s["cohorts_learned"], "state": s["ranker"]["state"],
                      "champion": s["ranker"]["champion"], "replay_with_live_features": measured,
                      "fill_walk_forward": {k: v for k, v in fm["walk_forward"].items() if k != "reliability"}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
