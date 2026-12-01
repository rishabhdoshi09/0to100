"""Shadow decision sheet: research-only, no invented expectations, costs always, downside as a statistic."""
from __future__ import annotations

import json

import pytest

from research.prospective import decision_sheet as DS
from research.prospective import shadow_research as R
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "code_sha256", lambda root=None: "c" * 64)
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    freeze = json.loads((c / "freezes" / "2026-12-01.json").read_text())
    pred = json.loads((tmp_path / "ledger" / "predictions" / "2026-12-01.json").read_text())
    return c, tmp_path / "ledger", freeze, pred


def _diag(lower, n_eff=30):
    return {"candidates": {"R2_residual_momentum": {"horizons": {"60": {"rank_ic": {
        "mean": 0.03, "ci_lower": lower, "ci_upper": 0.05, "n_eff_formations": n_eff}}}}}}


def test_uncalibrated_candidates_show_no_expected_return(world):
    c, ledger, freeze, pred = world
    s = DS.build(freeze, pred, R.SPEC)
    r2 = s["candidates"]["R2_residual_momentum"]
    assert s["label"].startswith("RESEARCH-ONLY") and len(r2["selected"]) == R.SPEC["top_k"]
    for x in r2["selected"]:
        assert str(x["expected_gross"]).startswith("NOT ESTIMATED") and x["expected_net"] == "NOT ESTIMATED"
        assert x["expected_cost_round_trip"] == pytest.approx(0.00456)
        assert str(x["forecast_uncertainty"]).startswith("UNMEASURED")
        assert x["downside_statistic"]["value"] is not None and "not a forecast" in x["downside_statistic"]["what"]
        assert x["holding_period_sessions"] == 60 and "top 5" in x["reason"]
    assert r2["registered_prior_per_formation_UNCALIBRATED"] == [-0.01, 0.009, 0.025]
    assert len(r2["not_selected_next"]) == 5
    assert s["candidates"]["R1_value_profitability"]["status"] == "FEATURES_UNAVAILABLE"
    assert "nothing imputed" in s["candidates"]["R1_value_profitability"]["reason"]


def test_only_calibrated_evidence_produces_an_expectation(world):
    c, ledger, freeze, pred = world
    weak = DS.build(freeze, pred, R.SPEC, diagnostics=_diag(lower=-0.01))
    assert str(weak["candidates"]["R2_residual_momentum"]["selected"][0]["expected_gross"]).startswith("NOT")
    thin = DS.build(freeze, pred, R.SPEC, diagnostics=_diag(lower=0.01, n_eff=10))
    assert str(thin["candidates"]["R2_residual_momentum"]["selected"][0]["expected_gross"]).startswith("NOT")
    ok = DS.build(freeze, pred, R.SPEC, diagnostics=_diag(lower=0.01))
    x = ok["candidates"]["R2_residual_momentum"]["selected"][0]
    assert isinstance(x["expected_gross"], float) and x["expected_net"] == pytest.approx(x["expected_gross"] - 0.00456)
    lo, hi = x["forecast_uncertainty"]["gross_range"]
    assert lo < x["expected_gross"] < hi and "fundamental law" in x["forecast_uncertainty"]["basis"]


def test_markdown_and_files(world, tmp_path):
    c, ledger, freeze, pred = world
    md = DS.write(c, ledger, tmp_path / "sheets", "2026-12-01")
    text = md.read_text()
    assert DS.LABEL in text and "NOT ESTIMATED" in text and "| 1 |" in text
    assert json.loads((tmp_path / "sheets" / "2026-12-01.json").read_text())["schema"] == DS.SCHEMA
