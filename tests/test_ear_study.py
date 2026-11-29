"""H-EAR-01 runner mechanics on synthetic worlds with a planted (or absent) drift.

No real outcomes are read. These tests validate that the frozen runner can
find an effect that exists, does not manufacture one that does not, uses only
strictly earlier reference EARs, and refuses to run without authorization.
"""
import json

import numpy as np
import pandas as pd
import pytest

from research.events import ear_study as ear

N_SYM, N_DAYS = 300, 720


def world(theta, seed=7, pre_event=False):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    syms = [f"S{i:03d}" for i in range(N_SYM)]
    r = rng.normal(0.0003, 0.01, size=(N_DAYS, N_SYM))
    events = []
    for j in range(N_SYM):
        k = int(rng.integers(5, 60))
        while k + 60 < N_DAYS:
            a = rng.normal(0, 0.04)
            r[k, j] += a / 2
            r[k + 1, j] += a / 2
            span = range(k - 50, k - 1) if pre_event else range(k + 2, k + 52)
            for t in span:
                if 0 <= t < N_DAYS:
                    r[t, j] += theta * a / 50
            events.append({"isin": f"INE{j:03d}A01011", "trading_symbol": syms[j], "day0": dates[k],
                           "release_bucket": "AFTER_CLOSE"})
            k += int(rng.integers(58, 68))
    long = pd.DataFrame(r, index=dates, columns=syms).stack().rename("ret").reset_index()
    long.columns = ["date", "symbol", "ret"]
    long["intraday"] = long["ret"]
    long["status"] = "OK"
    bars = long[["date", "symbol"]].assign(turnover_lacs=5000.0, ordinary=True, series="EQ")
    return long, bars, pd.DataFrame(events)


def _authorize(tmp_path):
    (tmp_path / "authorization.json").write_text(json.dumps({"protocol_sha256": ear.protocol_sha256()}))


def test_refuses_without_matching_authorization(tmp_path):
    rets, bars, events = world(0.0)
    with pytest.raises(PermissionError, match="not authorized"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)
    (tmp_path / "authorization.json").write_text(json.dumps({"protocol_sha256": "0" * 64}))
    with pytest.raises(PermissionError, match="not authorized"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)


def test_planted_drift_is_found_and_the_look_is_spent_once(tmp_path):
    rets, bars, events = world(theta=1.0)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["base"]["mean_monthly_net_excess"] > 0 and res["base"]["one_sided_lower"] > 0
    assert res["selected_minus_all_events_gross"] > 0
    assert res["bottom_quintile_gross_excess"] < 0
    with pytest.raises(PermissionError, match="already spent"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)


def test_no_drift_is_not_advanced(tmp_path):
    rets, bars, events = world(theta=0.0)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"
    assert res["base"]["mean_monthly_net_excess"] < 0.003


def test_pre_event_drift_cannot_leak_into_the_post_event_portfolio(tmp_path):
    rets, bars, events = world(theta=1.0, pre_event=True)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"


def test_reference_threshold_uses_only_strictly_earlier_measurements():
    # 600 zero EARs over closes 0..149, then two large EARs on close 200 (window [-50, 200) holds all 600)
    ears = pd.DataFrame({"ear": np.r_[np.zeros(600), [9.0, 9.0]], "k_measured": np.r_[np.arange(600) // 4, [200, 200]]})
    out = ear.select(ears)
    tail = out[out["k_measured"] == 200]
    assert (tail["threshold"] == 0.0).all()    # the two same-close 9.0s never enter their own reference


def test_turnover_cost_is_charged_on_entry_and_exit():
    dates = pd.bdate_range("2021-01-01", periods=30)
    syms = [f"S{i}" for i in range(12)]
    R = pd.DataFrame(0.0, index=dates, columns=syms)
    S = pd.DataFrame("OK", index=dates, columns=syms)
    pos = pd.DataFrame({"symbol": syms, "k_entry": [5] * 12, "Index_id": range(12)})
    d = ear.simulate(pos, R, R, S, pd.Series(0.0, index=dates), 10, 0.0016)
    assert d["cost"].iloc[5] == pytest.approx(0.0016)       # buy 100%
    assert d["cost"].iloc[15] == pytest.approx(0.0016)      # sell 100% into the basket fallback
    assert d["cost"].iloc[6:15].sum() == pytest.approx(0.0)  # zero returns: no drift rebalancing
