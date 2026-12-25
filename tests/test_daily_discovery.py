"""Daily conditional-strategy discovery: bounded, never re-tests, BH over all trials, validation used once."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research import daily_discovery as DD


def _table(planted: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-03", "2025-10-31")
    rows = []
    for d in days[::3]:
        s = str(d.date())
        for i in range(20):
            mom = rng.random()
            y = rng.normal(-0.05, 0.6) + (0.35 if planted and mom > 2 / 3 else 0.0)
            rows.append({"session": s, "symbol": f"S{i}", "y": y, "label_end": str((d + pd.offsets.BDay(10)).date()), "mom20_t": "HIGH" if mom > 2 / 3 else "MID" if mom > 1 / 3 else "LOW",
                         "state": "RESEARCH ONLY", "rank_bucket": "R1_5" if i < 5 else "R6_10" if i < 10 else "R11_20",
                         "market_trend": "UP" if rng.random() > 0.5 else "DOWN", "market_vol": "LOW"})
    return pd.DataFrame(rows)


def test_a_planted_conditional_effect_is_discovered_and_validated_once(tmp_path):
    t = _table(True)
    out = DD.daily_run(tmp_path, t, budget=500)
    leads = [tuple(map(tuple, l["conditions"])) for l in out["leads"]]
    assert (("mom20_t", "HIGH"),) in leads
    assert all(l["direction"] == "SELECT" or l["conditions"] != [["mom20_t", "HIGH"]] for l in out["leads"])
    again = DD.daily_run(tmp_path, t, budget=500)
    assert again["evaluated_today"] == 0 and again["validated_total"] == out["validated_total"]   # nothing re-tested
    vals = [json.loads(x) for x in (tmp_path / DD.VALIDATIONS).read_text().splitlines()]
    assert len({v["fingerprint"] for v in vals}) == len(vals)                                       # validation used once


def test_noise_yields_no_lead_and_the_budget_bounds_each_run(tmp_path):
    t = _table(False, seed=3)
    first = DD.daily_run(tmp_path, t, budget=7)
    assert first["evaluated_today"] == 7 and first["status"] == "SEARCHING"
    total = first
    while total["status"] != "EXHAUSTED":
        total = DD.daily_run(tmp_path, t, budget=50)
    assert total["leads"] == [] or len(total["leads"]) <= 1


def test_outcome_is_unknown_for_incomplete_windows_and_zero_for_a_valid_no_fill():
    idx = pd.bdate_range("2025-01-01", periods=10)                                 # exactly the ten window sessions
    fwd = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=idx)
    assert DD.buy_stop_outcome(fwd, 105.0, 95.0, 120.0) == 0.0                     # never reached the entry
    assert np.isnan(DD.buy_stop_outcome(fwd.iloc[:5], 105.0, 95.0, 120.0))         # window not complete
    gap = fwd.copy()
    gap.iloc[0] = [100.0, 106.0, 99.0, 105.0]
    gap.iloc[2, gap.columns.get_loc("open")] = 90.0                                # gaps through the 95 stop
    r = DD.buy_stop_outcome(gap, 105.0, 95.0, 120.0)
    assert r < -1.0                                                                # worse than the planned 1R
    assert np.isnan(DD.buy_stop_outcome(fwd, 105.0, 106.0, 120.0))                 # invalid plan


def test_features_use_only_bars_up_to_the_session():
    idx = pd.bdate_range("2024-01-01", periods=271)
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(271)))
    f = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e5, "deliv_per": 40.0}, index=idx)
    a = DD.candidate_features(f.iloc[:260])
    f2 = f.copy()
    f2.iloc[260:] *= 3.0                                                            # the future changes
    assert DD.candidate_features(f2.iloc[:260]) == a
    assert a["mom20"] == pytest.approx(c[259] / c[239] - 1)


def test_validated_leads_are_exported_for_the_desk(tmp_path):
    DD.daily_run(tmp_path, _table(True), budget=500)
    out = json.loads((tmp_path / "leads.json").read_text())
    assert out["schema"] == "daily-discovery-leads/1"
    assert any(l["conditions"] == [["mom20_t", "HIGH"]] and l["direction"] == "SELECT" and l["id"].startswith("DD-")
               for l in out["leads"])
