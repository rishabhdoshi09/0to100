"""Acceptance criteria for the learning machinery, on synthetic fixtures with KNOWN truth (engineering only).

| Criterion | Measured as |
| --- | --- |
| Finds a planted signal | ridge's walk-forward IC CI excludes zero for every seed (signal IC ~0.15) |
| Rarely claims a null | at most 2 of 20 null seeds produce a "signal_detected" (nominal one-sided 2.5%) |
| Never looks ahead | perturbing outcomes after a test formation leaves its predictions unchanged |
| Honest uncertainty | split-conformal coverage within 0.10 of the 0.8 target; bootstrap rank spread > 0 |
| Labels | non-prospective results are ENGINEERING_ONLY, never evidence |
| Feature discipline | unregistered or unpermitted features refused; as-observed values invisible before observation |
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from data import upstox_client as U
from research.learning import evaluation as E
from research.learning import features as F
from research.learning import models as M
from research.learning.synthetic import make_formations

RIDGE = M.ModelSpec("ridge", "ridge", tuple(f"f{j}" for j in range(5)), (("alpha", 10.0),))
RULE = M.ModelSpec("rule_f1", "rank_average", ("f1",))
HGB = M.ModelSpec("hgb", "hgb", tuple(f"f{j}" for j in range(5)), (("max_iter", 30),))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_planted_signal_is_detected(seed):
    fs = make_formations(n_formations=36, n_names=200, signal=0.02, noise=0.02, seed=seed)
    out = E.walk_forward(fs, [RIDGE, RULE], data_kind="SYNTHETIC", n_boot=400, seed=seed)
    assert out["models"]["ridge"]["signal_detected"] and out["models"]["ridge"]["mean_ic"] > 0.1
    assert not out["evidence"] and out["models"]["ridge"]["label"].startswith("ENGINEERING_ONLY")


def test_a_null_is_rarely_claimed():
    claims = 0
    for seed in range(20):
        fs = make_formations(n_formations=30, n_names=150, signal=0.0, seed=100 + seed)
        out = E.walk_forward(fs, [RIDGE], data_kind="SYNTHETIC", n_boot=300, seed=seed)
        claims += out["models"]["ridge"]["signal_detected"]
    assert claims <= 2


def test_no_look_ahead_in_walk_forward():
    fs = make_formations(n_formations=24, n_names=120, signal=0.02, seed=7)
    base = E.walk_forward(fs, [RIDGE], data_kind="SYNTHETIC", n_boot=200)["models"]["ridge"]["per_formation"]
    k = 20
    shocked = [f if i <= k else M.Formation(f.session, f.window_end, f.X, f.y * -5 + 1) for i, f in enumerate(fs)]
    after = E.walk_forward(shocked, [RIDGE], data_kind="SYNTHETIC", n_boot=200)["models"]["ridge"]["per_formation"]
    upto = [r for r in base if r["session"] <= fs[k].session]
    assert upto and upto == [r for r in after if r["session"] <= fs[k].session]


def test_uncertainty_is_honest():
    fs = make_formations(n_formations=40, n_names=200, signal=0.02, seed=11)
    out = E.walk_forward(fs, [RIDGE], data_kind="SYNTHETIC", n_boot=200, coverage=0.8)
    assert abs(out["models"]["ridge"]["mean_conformal_coverage"] - 0.8) <= 0.10
    ens = M.bootstrap_ensemble(RIDGE, fs[:20], fs[30].X, n=10)
    assert (ens["rank_sd"] > 0).mean() > 0.9 and ens["mean_rank"].corr(fs[30].X["f0"]) > 0.5


def test_pbo_and_a_second_model_family_run():
    fs = make_formations(n_formations=40, n_names=150, signal=0.02, seed=5)
    out = E.walk_forward(fs, [RIDGE, RULE, HGB], data_kind="SYNTHETIC", n_boot=200, min_train=8)
    assert 0.0 <= out["pbo"] <= 1.0 and out["models"]["hgb"]["formations"] > 0
    with pytest.raises(ValueError):
        E.walk_forward(fs, [RIDGE], data_kind="BACKTEST_I_LIKE")


def test_feature_registry_refuses_unregistered_and_unpermitted(monkeypatch):
    with pytest.raises(KeyError):
        F.require(["my_new_idea"])
    monkeypatch.setitem(F.REGISTRY, "nse_delivery", {"family": "price", "source": "nse_web", "availability": "FREEZE",
                                                     "transform": "cs_rank"})
    with pytest.raises(PermissionError):
        F.require(["nse_delivery"])
    rows = [{"isin": f"I{i}", "eligible": True, "features": {"ret_5": float(i) if i else None}} for i in range(5)]
    m = F.matrix(rows, ["ret_5"])
    # P1 information states: an unknown is not the centre (0.0); it is NaN with an explicit indicator
    assert np.isnan(m.loc["I0", "ret_5"]) and m.loc["I0", "ret_5__known"] == 0.0
    assert m.loc["I4", "ret_5"] > m.loc["I1", "ret_5"]


def test_as_observed_fundamentals_are_invisible_before_observation(tmp_path):
    from research.sources import upstox_fundamentals as SF
    ist = timezone(timedelta(hours=5, minutes=30))
    t1, t2 = datetime(2026, 12, 1, 18, tzinfo=ist), datetime(2026, 12, 8, 18, tzinfo=ist)
    st = SF.SnapshotStore(tmp_path / "f")
    q = lambda periods: {"income_statement": [{"category": "revenue",
                                              "history": [{"period": p, "value": v} for p, v in periods]}]}
    sid = SF.series_id("INE1", "income-statement", {"time_period": "quarterly", "fs": "true"})
    st.put(sid, "INE1", "income-statement", {"time_period": "quarterly", "fs": "true"},
           q([("Jun 2026", 100.0), ("Sep 2026", 110.0)]), {}, t1)
    st.put(sid, "INE1", "income-statement", {"time_period": "quarterly", "fs": "true"},
           q([("Sep 2026", 110.0), ("Dec 2026", 132.0)]), {}, t2)
    before = F.fundamental_features(tmp_path / "f", ["INE1"], t2 - timedelta(hours=1))
    after = F.fundamental_features(tmp_path / "f", ["INE1"], t2 + timedelta(days=1))
    assert before.loc["INE1", "rev_qoq"] == pytest.approx(0.10) and before.loc["INE1", "results_seen_5d"] == 0.0
    assert after.loc["INE1", "rev_qoq"] == pytest.approx(0.20) and after.loc["INE1", "results_seen_5d"] == 1.0


def test_model_identity_changes_with_any_parameter():
    assert RIDGE.sha256() != M.ModelSpec("ridge", "ridge", RIDGE.features, (("alpha", 11.0),)).sha256()


def test_f04_score_uses_full_freeze_before_outcome_join(monkeypatch):
    fs = make_formations(n_formations=4, n_names=12, missing=0, horizon_days=1)
    f = fs[-1]
    X = f.X.rename(index=lambda name: f"TEST_{name}")
    y = f.y.set_axis(X.index).copy()
    y.iloc[0] = np.nan
    fs[-1] = M.Formation(f.session, f.window_end, X, y)
    seen = []
    original = M.Fitted.score

    def score(self, frame):
        if len(frame) and str(frame.index[0]).startswith("TEST_"):
            seen.append(len(frame))
        return original(self, frame)

    monkeypatch.setattr(M.Fitted, "score", score)
    E.walk_forward(fs, [RIDGE], data_kind="SYNTHETIC", min_train=2, calibration=1, n_boot=10)
    assert seen and set(seen) == {12}


def test_f05_caller_label_cannot_certify_synthetic_inputs():
    fs = make_formations(n_formations=6, n_names=20, missing=0)
    try:
        out = E.walk_forward(fs, [RIDGE], data_kind="PROSPECTIVE", min_train=2, calibration=1, n_boot=10)
    except (ValueError, KeyError, PermissionError):
        return
    assert out["evidence"] is False



def test_first_snapshot_is_never_a_new_results_event(tmp_path):
    from research.sources import upstox_fundamentals as SF
    ist = timezone(timedelta(hours=5, minutes=30))
    t1 = datetime(2026, 12, 1, 18, tzinfo=ist)
    st = SF.SnapshotStore(tmp_path / "f")
    q = {"income_statement": [{"category": "revenue", "history": [{"period": "Jun 2026", "value": 100.0},
                                                                   {"period": "Sep 2026", "value": 110.0}]}]}
    sid = SF.series_id("INE1", "income-statement", {"time_period": "quarterly", "fs": "true"})
    st.put(sid, "INE1", "income-statement", {"time_period": "quarterly", "fs": "true"}, q, {}, t1)
    ff = F.fundamental_features(tmp_path / "f", ["INE1"], t1 + timedelta(days=1))
    assert ff.loc["INE1", "results_seen_5d"] == 0.0           # cold start: an old quarter is not a new event
