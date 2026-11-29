"""H-EAR-01 runner mechanics on synthetic worlds with a planted (or absent) drift.

No real outcomes are read. These tests validate that the frozen runner can
find an effect that exists, does not manufacture one that does not, uses only
strictly earlier reference EARs, times trades correctly, and refuses to run
without authorization, on reserved data, or twice.
"""
import json

import numpy as np
import pandas as pd
import pytest

from research.events import ear_study as ear

N_SYM, N_DAYS = 200, 1650   # ~69 evaluated months after the 250-session burn-in (QT-09)


def world(theta, seed=7, pre_event=False):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=N_DAYS)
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
    long["gap_ret"] = 0.0           # all movement intraday: ret == intraday
    long["intraday"] = long["ret"]
    long["status"] = "OK"
    bars = long[["date", "symbol"]].assign(turnover_lacs=5000.0, ordinary=True, series="EQ")
    bars["isin"] = "INE" + bars["symbol"].str[1:] + "A01011"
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


def test_reserved_period_input_is_refused_even_when_authorized(tmp_path):
    rets, bars, events = world(0.0)
    shift = pd.Timestamp("2025-12-31") - rets["date"].max()          # QT-02 counterexample
    rets = rets.assign(date=rets["date"] + shift)
    bars = bars.assign(date=bars["date"] + shift)
    _authorize(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events.assign(day0=events["day0"] + shift))
    assert not (tmp_path / "claim.lock").exists()                     # nothing was spent


def test_planted_drift_advances_and_the_look_is_spent_once(tmp_path):
    rets, bars, events = world(theta=1.0)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["base"]["months"] >= 48 and res["base"]["mean_positions"] >= 20
    assert res["verdict"] == "ADVANCE_TO_PROSPECTIVE_CONFIRMATION", res["criteria"]
    assert res["bottom_quintile_gross_excess"] < 0
    with pytest.raises(PermissionError, match="already claimed or spent"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)


def test_null_world_reaches_the_sample_gate_and_is_not_advanced(tmp_path):
    rets, bars, events = world(theta=0.0)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["base"]["months"] >= 48 and res["base"]["mean_positions"] >= 20
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"


def test_pre_event_drift_cannot_leak_into_the_post_event_portfolio(tmp_path):
    rets, bars, events = world(theta=1.0, pre_event=True)
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["base"]["months"] >= 48
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"


def test_two_runners_can_spend_only_one_look(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, BrokenBarrierError

    rets, bars, events = world(0.0)
    _authorize(tmp_path)
    rendezvous, eligibility = Barrier(2), ear.eligibility            # QT-08 counterexample

    def pause_after_admission(*args):
        try:
            rendezvous.wait(timeout=3)
        except BrokenBarrierError:
            pass
        return eligibility(*args)

    def attempt():
        try:
            ear.run(tmp_path, returns=rets, bars=bars, events=events)
        except PermissionError:
            return False
        return True

    monkeypatch.setattr(ear, "eligibility", pause_after_admission)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(results) == 1


def test_reference_threshold_uses_only_strictly_earlier_measurements():
    # 600 zero EARs over closes 0..149, then two large EARs on close 200 (window [-50, 200) holds all 600)
    ears = pd.DataFrame({"ear": np.r_[np.zeros(600), [9.0, 9.0]], "k_measured": np.r_[np.arange(600) // 4, [200, 200]]})
    out = ear.select(ears)
    tail = out[out["k_measured"] == 200]
    assert (tail["threshold"] == 0.0).all()    # the two same-close 9.0s never enter their own reference


def _frames(n_days, syms, value=0.0):
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    return dates, pd.DataFrame(value, index=dates, columns=syms), pd.DataFrame("OK", index=dates, columns=syms)


def test_opening_buys_cannot_dilute_an_overnight_loss():
    syms = [f"S{i}" for i in range(20)]                               # QT-06 counterexample
    days, zero, status = _frames(3, syms)
    gap = zero.copy()
    gap.loc[days[1], syms[:10]] = -0.10
    pos = pd.DataFrame({"symbol": syms, "k_entry": [0] * 10 + [1] * 10, "Index_id": range(20)})
    d = ear.simulate(pos, gap, zero, status, pd.Series([0.0, -0.10, 0.0], index=days), 2, 0.0)
    assert d.loc[days[1], "gross"] == pytest.approx(-0.10)


def test_turnover_is_charged_on_entry_and_on_the_scheduled_exit_close():
    syms = [f"S{i}" for i in range(12)]
    days, zero, status = _frames(30, syms)
    pos = pd.DataFrame({"symbol": syms, "k_entry": [5] * 12, "Index_id": range(12)})
    d = ear.simulate(pos, zero, zero, status, pd.Series(0.0, index=days), 10, 0.0016)
    assert d["cost"].iloc[5] == pytest.approx(0.0016)        # buy 100% at the open
    assert d["cost"].iloc[14] == pytest.approx(0.0016)       # sell 100% at the last close
    assert d["cost"].drop(days[[5, 14]]).sum() == pytest.approx(0.0)
    one, zero1, status1 = _frames(1, syms[:10])
    pos1 = pd.DataFrame({"symbol": syms[:10], "k_entry": 0, "Index_id": range(10)})
    d1 = ear.simulate(pos1, zero1, zero1, status1, pd.Series(0.0, index=one), 1, 0.0016)
    assert d1["cost"].sum() == pytest.approx(0.0032)          # final close pays its liquidation


def test_market_wide_missing_session_does_not_freeze_positions():
    syms = [f"S{i}" for i in range(12)]
    days, intra, status = _frames(30, syms, 0.01)
    gap = intra * 0.0
    gap.iloc[10] = np.nan
    status.iloc[10] = "NONADJACENT_SESSION"                   # e.g. the 2022-08-08 gap
    pos = pd.DataFrame({"symbol": syms, "k_entry": [5] * 12, "Index_id": range(12)})
    d = ear.simulate(pos, gap, intra, status, pd.Series(0.01, index=days), 15, 0.0)
    assert np.allclose(d["gross"].iloc[6:20], 0.01)            # kept earning through and after the gap


def test_exit_unavailable_sensitivity_applies_only_on_the_exit_day():
    syms = [f"S{i}" for i in range(12)]
    days, zero, status = _frames(30, syms)
    status = status.astype(object)
    zero.loc[days[14]:, "S0"] = np.nan
    status.loc[days[14]:, "S0"] = np.nan                        # S0 delists before its exit day
    pos = pd.DataFrame({"symbol": syms, "k_entry": [5] * 12, "Index_id": range(12)})
    d = ear.simulate(pos, zero, zero, status, pd.Series(0.0, index=days), 10, 0.0, exit_missing_value=-0.30)
    assert d["gross"].iloc[14] == pytest.approx(-0.30 / 12)
    assert d["gross"].drop(days[14]).abs().sum() == pytest.approx(0.0)
