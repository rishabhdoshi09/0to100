"""P1: information state is a first-class value, never imputed as neutral (audit addendum 3).

OBSERVED | UNKNOWN | STALE | UNRELIABLE | NOT_YET_AVAILABLE. Acceptance:
- each state changes the decision path (required ⇒ refuse; optional ⇒ explicit indicator);
- cs_rank / matrix() no longer place an unknown at the centre or at 0.0;
- no fixed penalty: a fitted model learns what an absence means;
- missingness is reported per feature and per cohort.
"""
import numpy as np
import pandas as pd
import pytest

from research.learning import features as F
from research.learning import models as M


def _rows(values, **extra):
    out = []
    for i, v in enumerate(values):
        r = {"isin": f"I{i}", "eligible": True, "features": {"ret_5": v, "ret_20": float(i)}}
        for k, per_row in extra.items():
            if per_row[i] is not None:
                r[k] = per_row[i]
        out.append(r)
    return out


def test_cs_rank_keeps_unknown_unknown():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 2.0]}, index=list("wxyz"))
    r = F.cs_rank(df)
    assert np.isnan(r.loc["x", "a"])                       # not the centre (0.0)
    assert r.loc["y", "a"] > r.loc["z", "a"] > r.loc["w", "a"]


def test_optional_unknown_is_nan_with_an_explicit_indicator():
    m = F.matrix(_rows([None, 1.0, 2.0, 3.0, 4.0]), ["ret_5", "ret_20"])
    assert np.isnan(m.loc["I0", "ret_5"]) and m.loc["I0", "ret_5__known"] == 0.0
    assert m.loc["I1", "ret_5__known"] == 1.0 and m.loc["I4", "ret_5"] > m.loc["I1", "ret_5"]
    assert m.attrs["states"].loc["I0", "ret_5"] == F.UNKNOWN
    assert "I0" in m.index                                   # optional: the row stays


def test_required_unknown_refuses_the_row():
    m = F.matrix(_rows([None, 1.0, 2.0, 3.0]), ["ret_5", "ret_20"], required=["ret_5"])
    assert "I0" not in m.index and m.attrs["refused"] == {"I0": [("ret_5", F.UNKNOWN)]}
    assert "ret_5__known" not in m.columns                  # a required feature needs no indicator
    with pytest.raises(F.MissingRequired):
        F.matrix(_rows([None, None]), ["ret_5"], required=["ret_5"])


def test_stale_value_is_not_used_and_its_age_is_recorded(monkeypatch):
    monkeypatch.setitem(F.REGISTRY, "ret_5", dict(F.REGISTRY["ret_5"], max_age_days=3))
    rows = _rows([5.0, 1.0, 2.0, 3.0], feature_age_days=[{"ret_5": 9}, None, None, None])
    m = F.matrix(rows, ["ret_5", "ret_20"])
    assert np.isnan(m.loc["I0", "ret_5"]) and m.loc["I0", "ret_5__known"] == 0.0
    assert m.attrs["states"].loc["I0", "ret_5"] == F.STALE
    assert "age 9d > 3d" in m.attrs["notes"]["I0"]["ret_5"]
    with_req = F.matrix(rows, ["ret_5", "ret_20"], required=["ret_5"])
    assert with_req.attrs["refused"]["I0"] == [("ret_5", F.STALE)]


def test_unreliable_value_is_not_used_and_the_conflict_is_recorded():
    rows = _rows([50.0, 1.0, 2.0, 3.0], feature_states=[{"ret_5": F.UNRELIABLE}, None, None, None],
                 feature_notes=[{"ret_5": "upstox 50 vs bhavcopy 1.2"}, None, None, None])
    m = F.matrix(rows, ["ret_5", "ret_20"])
    assert np.isnan(m.loc["I0", "ret_5"]) and m.attrs["notes"]["I0"]["ret_5"] == "upstox 50 vs bhavcopy 1.2"
    assert m.loc["I3", "ret_5"] == m["ret_5"].max()          # 50.0 did not enter the ranking


def test_not_yet_available_is_never_back_filled():
    # a value that exists in the record but was not published by the decision time is not used
    rows = _rows([9.0, 1.0, 2.0, 3.0], feature_states=[{"ret_5": F.NOT_YET_AVAILABLE}, None, None, None])
    m = F.matrix(rows, ["ret_5", "ret_20"])
    assert np.isnan(m.loc["I0", "ret_5"]) and m.attrs["states"].loc["I0", "ret_5"] == F.NOT_YET_AVAILABLE


def test_unknown_states_are_validated():
    with pytest.raises(ValueError):
        F.value_state(1.0, state="MAYBE")
    assert F.value_state(float("nan"), state=F.OBSERVED) == F.UNKNOWN      # a NaN is never observed


def test_missingness_is_reported_per_feature_and_per_cohort():
    rows = _rows([None, 1.0, None, 3.0], feature_states=[None, None, {"ret_5": F.NOT_YET_AVAILABLE}, None])
    m = F.matrix(rows, ["ret_5", "ret_20"])
    over = m.attrs["missingness"]["overall"]["ret_5"]
    assert over[F.UNKNOWN] == 1 and over[F.NOT_YET_AVAILABLE] == 1 and over["missing_rate"] == 0.5
    rep = F.missingness(m.attrs["states"], cohorts={"I0": "small", "I1": "small", "I2": "large", "I3": "large"})
    assert rep["by_cohort"]["small"]["ret_5"]["missing_rate"] == 0.5
    assert rep["by_cohort"]["large"]["ret_5"][F.NOT_YET_AVAILABLE] == 1


def test_indicators_are_registered_features():
    assert F.require(["ret_5__known"]) == ["ret_5__known"]
    with pytest.raises(KeyError):
        F.require(["nope__known"])


# ── models: no silent fill, no fixed penalty ───────────────────────────────────────────────────

def _formations(n=30, names=80, seed=1, missing_effect=0.02):
    """Absent names earn +missing_effect; observed names earn by their feature. A neutral fill
    would hide that; the indicator lets the model learn it."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        x = pd.Series(rng.normal(size=names), index=[f"N{i}" for i in range(names)])
        miss = rng.random(names) < 0.3
        y = 0.01 * x.rank(pct=True) + rng.normal(scale=0.002, size=names)
        y[miss] = missing_effect + rng.normal(scale=0.002, size=miss.sum())
        rows = [{"isin": n_, "eligible": True,
                 "features": {"ret_5": (None if mi else float(v)), "ret_20": float(rng.normal())}}
                for n_, v, mi in zip(x.index, x.values, miss)]
        X = F.matrix(rows, ["ret_5", "ret_20"])
        out.append(M.Formation(session=f"2025-01-{k + 1:02d}", window_end=f"2025-02-{k + 1:02d}", X=X,
                               y=pd.Series(y.values, index=x.index)))
    return out


def test_ridge_refuses_unknowns_it_does_not_model():
    spec = M.ModelSpec("r", "ridge", ("ret_5", "ret_20"))
    with pytest.raises(ValueError, match="indicator"):
        M.fit(spec, _formations(n=3))


def test_ridge_learns_what_an_absence_means_instead_of_a_fixed_penalty():
    spec = M.ModelSpec("r", "ridge", ("ret_5", "ret_5__known", "ret_20"), (("alpha", 1.0),))
    up = M.fit(spec, _formations(missing_effect=0.03))
    down = M.fit(spec, _formations(missing_effect=-0.03))
    k = list(spec.features).index("ret_5__known")
    # absent names did BETTER in one world and WORSE in the other: the learned coefficient follows
    assert up.coef[k] < 0 < down.coef[k]                   # known=1 is worse when absence pays


def test_rank_average_uses_only_observed_features():
    spec = M.ModelSpec("a", "rank_average", ("ret_5", "ret_20"))
    X = pd.DataFrame({"ret_5": [np.nan, 0.4], "ret_20": [0.2, 0.2]}, index=["A", "B"])
    s = M.fit(spec, []).score(X)
    assert s["A"] == pytest.approx(0.2) and s["B"] == pytest.approx(0.3)
    none = M.fit(spec, []).score(pd.DataFrame({"ret_5": [np.nan], "ret_20": [np.nan]}, index=["C"]))
    assert np.isnan(none["C"])                              # nothing observed: no score at all


def test_gradient_boosting_takes_unknowns_natively():
    pytest.importorskip("sklearn")
    spec = M.ModelSpec("h", "hgb", ("ret_5", "ret_20"), (("min_leaf", 20),))
    fitted = M.fit(spec, _formations(n=12))
    s = fitted.score(_formations(n=1, seed=9)[0].X)
    assert s.notna().all()
