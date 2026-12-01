"""Spec v4 (R2c information-diffusion momentum): distinctness enforced at registration, closure identity,
v3 untouched. The returns window is injected; the live-store path is smoke-tested separately."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research.prospective import shadow_research as v3
from research.prospective import shadow_research_v4 as V
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze, _outcome

N = 40


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(V, "code_sha256", lambda: "e" * 64)


def _window(mode: str, seed: int = 0):
    """231 sessions x 40 names. 'independent': ID unrelated to momentum; 'same': continuous = past winners."""
    rng = np.random.default_rng(seed)
    cols = [f"INE{i:03d}A01011" for i in range(N)]
    w = pd.DataFrame(rng.normal(0, 0.02, (231, N)), columns=cols)
    for j, c in enumerate(cols):
        if mode == "same":                     # the fixture's momentum is mom_12_1 = j: make high j continuous
            w[c] = np.abs(w[c]) * (1 if rng.random() < 0.5 + 0.5 * j / N else -1)
            w.loc[: int(231 * j / N), c] = np.abs(w.loc[: int(231 * j / N), c])
    return w


def test_information_discreteness_matches_its_definition():
    w = pd.DataFrame({"A": [0.01] * 9 + [-0.01], "B": [0.05] + [-0.001] * 9, "C": [np.nan] * 10})
    ID = V.information_discreteness(w, min_returns=5)
    assert ID["A"] == pytest.approx(1 * (0.1 - 0.9))            # winner, mostly up days: continuous (negative)
    assert ID["B"] == pytest.approx(np.sign((1.05) * (0.999 ** 9) - 1) * (0.9 - 0.1))
    assert "C" not in ID.index


def test_registers_only_when_distinct_and_records_the_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "returns_window", lambda root, s, isins: _window("independent"))
    c = _collector(tmp_path)
    _freeze(c, "2026-12-02")
    rep = V.run(c, tmp_path / "v4", now=EVENING("2026-12-02"))
    assert rep["written"] == ["2026-12-02"] and rep["statuses"]["2026-12-02"]["R2c_information_diffusion"] == "PREDICTED"
    spec = json.loads((tmp_path / "v4" / "SPEC.json").read_text())
    assert spec["registration_distinctness"]["rank_corr_with_r2"] <= 0.9 and spec["spec_sha256"] == V.spec_sha256()
    assert "research/prospective/shadow_research_v4.py" in spec["code_closure"]
    assert V.run(c, tmp_path / "v4", now=EVENING("2026-12-02"))["already"] == ["2026-12-02"]


def test_a_candidate_that_duplicates_r2_is_refused_and_nothing_is_written(tmp_path, monkeypatch):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-02")
    # make -ID rank exactly like momentum: then R2c = rank(mom) + rank(mom), i.e. R2 itself
    feats_mom = pd.Series({f"INE{i:03d}A01011": float(i) for i in range(N)})
    monkeypatch.setattr(V, "information_discreteness", lambda w, k: -feats_mom)
    # as in the live data (median momentum about 0), the R2 formula equals momentum
    monkeypatch.setattr(V, "r2_formula", lambda feats: feats["mom_12_1"])
    monkeypatch.setattr(V, "returns_window", lambda root, s, isins: _window("independent"))
    with pytest.raises(ValueError, match="not distinct"):
        V.run(c, tmp_path / "v4", now=EVENING("2026-12-02"))
    assert not (tmp_path / "v4" / "SPEC.json").exists() and not (tmp_path / "v4" / "predictions").exists()


def test_too_little_window_history_predicts_nothing_and_cannot_register(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "returns_window", lambda root, s, isins: _window("independent").iloc[:150])
    c = _collector(tmp_path)
    _freeze(c, "2026-12-02")
    with pytest.raises(ValueError, match="registration needs"):
        V.run(c, tmp_path / "v4", now=EVENING("2026-12-02"))


def test_v4_never_touches_v3_and_has_its_own_spec():
    assert V.SPEC["schema"] != v3.SPEC["schema"] and V.spec_sha256() != v3.spec_sha256()
    assert set(V.SPEC["candidates"]).isdisjoint(v3.SPEC["candidates"])
    assert V.SPEC["candidates"]["R2c_information_diffusion"]["horizon"] == 60


def test_evaluate_runs_on_admissible_formations(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "returns_window", lambda root, s, isins: _window("independent"))
    c = _collector(tmp_path)
    sessions = [str(d.date()) for d in pd.bdate_range("2026-12-02", periods=200)]
    starts = sessions[0:180:61]
    for d in starts:
        _freeze(c, d)
        V.run(c, tmp_path / "v4", now=EVENING(d))
    for k, d in enumerate(starts):
        i = sessions.index(d)
        _outcome(c, d, 60, sessions[i + 1:i + 61], {f"INE{j:03d}A01011": (j - 20) / 1000 for j in range(N)})
    ev = V.evaluate(c, tmp_path / "v4")["candidates"]["R2c_information_diffusion"]
    assert len(ev["formations"]) == len(starts) and ev["status"] == "COLLECTING"
    assert set(ev["vs_baselines"]) == {"B1_mom_12_1", "R2_formula"}
