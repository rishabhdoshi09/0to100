"""H-EAR-01 runner mechanics on synthetic worlds with a planted (or absent) drift.

No real outcomes are read. These tests validate that the frozen runner finds an
effect that exists, does not manufacture one that does not, uses only strictly
earlier reference EARs, accounts value correctly (gaps, dividends, locked
holdings, fees), and refuses to run without authorization, on reserved data,
or twice. Counterexamples from both independent reviews are included verbatim
in intent (QT-02/06/08/09, EAR-10..17).
"""
import json

import numpy as np
import pandas as pd
import pytest

from research.events import ear_study as ear

N_SYM, N_DAYS = 200, 1650   # ~69 evaluated months after the 250-session burn-in (QT-09)


def _long(r, dates, syms):
    """Coherent bars and returns from a daily return matrix (no gaps, no actions)."""
    close = 100 * np.cumprod(1 + r, axis=0)
    opn = np.vstack([np.full((1, r.shape[1]), 100.0), close[:-1]])
    df = pd.DataFrame({"date": np.repeat(dates, len(syms)), "symbol": np.tile(syms, len(dates)),
                       "ret": r.ravel(), "open": opn.ravel(), "close": close.ravel()})
    df["gap_ret"] = 0.0
    df["intraday"] = df["close"] / df["open"] - 1
    df["status"], df["factor"], df["dividend"] = "OK", 1.0, 0.0
    bars = df[["date", "symbol", "open", "close"]].assign(turnover_lacs=5000.0, ordinary=True, series="EQ")
    bars["isin"] = "INE" + bars["symbol"].str[1:] + "A01011"
    return df.drop(columns=["open", "close"]), bars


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
    rets, bars = _long(r, dates, syms)
    return rets, bars, pd.DataFrame(events)


def _authorize(tmp_path):
    (tmp_path / "authorization.json").write_text(json.dumps({"protocol_sha256": ear.protocol_sha256()}))


# ------------------------------------------------------------------ run-level --
def test_refuses_without_matching_authorization(tmp_path):
    rets, bars, events = world(0.0)
    with pytest.raises(PermissionError, match="not authorized"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)
    (tmp_path / "authorization.json").write_text(json.dumps({"protocol_sha256": "0" * 64}))
    with pytest.raises(PermissionError, match="not authorized"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)


def test_reserved_period_input_is_refused_even_when_authorized(tmp_path):
    rets, bars, events = world(0.0)
    shift = pd.Timestamp("2025-12-31") - rets["date"].max()          # QT-02
    _authorize(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        ear.run(tmp_path, returns=rets.assign(date=rets["date"] + shift),
                bars=bars.assign(date=bars["date"] + shift), events=events.assign(day0=events["day0"] + shift))
    assert not (tmp_path / "claim.lock").exists()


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
    rendezvous, eligibility = Barrier(2), ear.eligibility            # QT-08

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
    ears = pd.DataFrame({"ear": np.r_[np.zeros(600), [9.0, 9.0]], "k_measured": np.r_[np.arange(600) // 4, [200, 200]]})
    out = ear.select(ears)
    assert (out[out["k_measured"] == 200]["threshold"] == 0.0).all()


def _review_panel():
    """EAR-10/11/14 fixture: 500 reference events, one candidate S0500 reacting +10%."""
    sessions = pd.bdate_range("2023-01-02", periods=310)
    symbols = [f"S{i:04d}" for i in range(501)]
    r = np.zeros((len(sessions), len(symbols)))
    r[250, 500] = 0.10
    rets, bars = _long(r, sessions, symbols)
    bars["isin"] = "INE" + bars["symbol"].str[1:] + "A0101"
    events = pd.DataFrame({"isin": [f"INE{i:04d}A0101" for i in range(501)], "trading_symbol": symbols,
                           "day0": [sessions[248]] * 500 + [sessions[250]], "release_bucket": "PRE_OPEN"})
    return sessions, rets, bars, events


def test_missing_entry_session_does_not_roll_forward(tmp_path):
    sessions, rets, bars, events = _review_panel()                      # EAR-10
    missing, resume = sessions[[252, 253]]
    rets = rets.loc[rets["date"].ne(missing)].copy()
    bars = bars.loc[bars["date"].ne(missing)]
    rets.loc[rets["date"].eq(resume), ["ret", "gap_ret"]] = np.nan
    rets.loc[rets["date"].eq(resume), "status"] = ear.MARKET_GAP
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["selected_entered"] == 0
    assert res["selected_entry_status"] == {"ENTRY_SESSION_MISSING": 1}


def test_valid_open_with_missing_close_is_still_an_entry(tmp_path):
    sessions, rets, bars, events = _review_panel()                      # EAR-10
    entry = rets["date"].eq(sessions[252]) & rets["symbol"].eq("S0500")
    rets.loc[entry, ["ret", "gap_ret", "intraday"]] = np.nan
    rets.loc[entry, "status"] = "INVALID_PRICE"
    bars.loc[bars["date"].eq(sessions[252]) & bars["symbol"].eq("S0500"), "close"] = np.nan
    _authorize(tmp_path)
    assert ear.run(tmp_path, returns=rets, bars=bars, events=events)["selected_entered"] == 1


@pytest.mark.parametrize("switch_at", [251, 252])
def test_reused_ticker_cannot_supply_reaction_or_entry(tmp_path, switch_at):
    sessions, rets, bars, events = _review_panel()                      # EAR-11
    bars.loc[bars["symbol"].eq("S0500") & bars["date"].ge(sessions[switch_at]), "isin"] = "INE9999A0101"
    _authorize(tmp_path)
    assert ear.run(tmp_path, returns=rets, bars=bars, events=events)["selected_entered"] == 0


def test_all_measured_comparator_includes_events_without_threshold(tmp_path):
    sessions, rets, bars, events = _review_panel()                      # EAR-14
    drop = rets["date"].eq(sessions[260]) & rets["symbol"].ne("S0500")
    rets.loc[drop, ["ret", "intraday"]] = -0.10
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["all_events_entered"] == 501 and res["selected_minus_all_events_gross"] > 0


# -------------------------------------------------------------- simulator ----
def _frames(n_days, syms, value=0.0):
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    return dates, pd.DataFrame(value, index=dates, columns=syms), pd.DataFrame("OK", index=dates, columns=syms)


def _pos(syms, entries, exits):
    return pd.DataFrame({"symbol": syms, "k_entry": entries, "k_exit": exits, "Index_id": range(len(syms))})


def test_opening_buys_cannot_dilute_an_overnight_loss():
    syms = [f"S{i}" for i in range(20)]                                 # QT-06
    days, zero, status = _frames(3, syms)
    gap = zero.copy()
    gap.loc[days[1], syms[:10]] = -0.10
    d = ear.simulate(_pos(syms, [0] * 10 + [1] * 10, [1] * 10 + [2] * 10), gap, zero, zero, status,
                     pd.Series([0.0, -0.10, 0.0], index=days), 0.0)
    assert d.loc[days[1], "net"] == pytest.approx(-0.10)


def test_fees_on_executed_notional_at_open_and_close():
    syms = [f"S{i}" for i in range(12)]                                 # QT-06 / EAR-15
    days, zero, status = _frames(30, syms)
    d = ear.simulate(_pos(syms, [5] * 12, [14] * 12), zero, zero, zero, status, pd.Series(0.0, index=days), 0.0016)
    assert d["cost"].iloc[5] == pytest.approx(0.0016 / 1.0016)   # buys funded net of their own fee (EAR-21)
    assert d["cost"].iloc[14] == pytest.approx(0.0016)       # sale of the full book at the exit close
    one, z1, s1 = _frames(2, ["A"])
    intra = z1.copy()
    intra.iloc[1, 0] = 0.10
    d1 = ear.simulate(_pos(["A"], [0], [1]), z1, intra, z1, s1, pd.Series(0.0, index=one), 0.0016)
    assert d1.loc[one[1], "net"] == pytest.approx(1.10 * (1 - 0.0016) - 1)


def test_dividend_day_matches_an_identical_basket():
    days, zero, status = _frames(2, ["A"])                              # EAR-12
    pg, intra, dy = zero.copy(), zero.copy(), zero.copy()
    pg.iloc[1, 0], intra.iloc[1, 0], dy.iloc[1, 0] = -0.20, 0.25, 0.20   # 100 -> open 80 (+20 cash) -> 100
    d = ear.simulate(_pos(["A"], [0], [1]), pg, intra, dy, status, pd.Series([0.0, 0.20], index=days), 0.0)
    assert d.loc[days[1], "net"] == pytest.approx(0.20)


@pytest.mark.parametrize("unavailable", [np.nan, "UNRESOLVED_ACTION"])
def test_open_rebalance_cannot_sell_an_untradeable_holding(unavailable):
    days, zero, status = _frames(4, ["A", "B", "C"])                    # EAR-13
    status = status.astype(object)
    pg, intra = zero.copy(), zero.copy()
    pg.loc[days[1], "A"] = intra.loc[days[1], "A"] = np.nan
    status.loc[days[1], "A"] = unavailable
    intra.loc[days[1], "C"] = 0.10
    d = ear.simulate(_pos(["A", "B", "C"], [0, 0, 1], [2, 2, 3]), pg, intra, zero, status,
                     pd.Series(0.0, index=days), 0.0)
    assert d.loc[days[1], "net"] == pytest.approx(0.025)


def test_missing_exit_haircut_applies_after_a_prior_freeze():
    days, zero, status = _frames(3, ["A"])                              # EAR-16
    status = status.astype(object)
    pg, intra = zero.copy(), zero.copy()
    pg.iloc[1:, 0] = np.nan
    intra.iloc[2, 0] = np.nan
    status.iloc[1, 0], status.iloc[2, 0] = "UNRESOLVED_ACTION", np.nan
    d = ear.simulate(_pos(["A"], [0], [2]), pg, intra, zero, status, pd.Series(0.0, index=days), 0.0,
                     exit_missing_value=-0.30)
    assert d.loc[days[2], "net"] == pytest.approx(-0.30)


def test_full_sensitivity_writeoff_is_a_loss_not_a_crash():
    days, zero, status = _frames(3, ["A"])                              # EAR-17
    status = status.astype(object)
    pg = zero.copy()
    pg.iloc[1, 0] = np.nan
    status.iloc[1, 0] = "UNRESOLVED_ACTION"
    d = ear.simulate(_pos(["A"], [0], [2]), pg, zero, zero, status, pd.Series(0.0, index=days), 0.0,
                     unresolved_value=-1.0)
    assert d.loc[days[1], "net"] == pytest.approx(-1.0)


def test_market_wide_missing_session_does_not_freeze_positions():
    syms = [f"S{i}" for i in range(12)]
    days, intra, status = _frames(30, syms, 0.01)
    pg = intra * 0.0
    pg.iloc[10] = np.nan
    status.iloc[10] = "NONADJACENT_SESSION"
    d = ear.simulate(_pos(syms, [5] * 12, [19] * 12), pg, intra, intra * 0.0, status,
                     pd.Series(0.01, index=days), 0.0)
    assert np.allclose(d["net"].iloc[6:20], 0.01)


def test_exit_unavailable_sensitivity_applies_only_on_the_exit_day():
    syms = [f"S{i}" for i in range(12)]
    days, zero, status = _frames(30, syms)
    status = status.astype(object)
    zero.loc[days[14]:, "S0"] = np.nan
    status.loc[days[14]:, "S0"] = np.nan
    d = ear.simulate(_pos(syms, [5] * 12, [14] * 12), zero, zero, zero * 0.0, status, pd.Series(0.0, index=days),
                     0.0, exit_missing_value=-0.30)
    assert d["net"].iloc[14] == pytest.approx(-0.30 / 12)
    assert d["net"].drop(days[14]).abs().sum() == pytest.approx(0.0)


def test_preflight_runs_every_input_check_without_claiming_or_computing_outcomes(tmp_path):
    rets, bars, events = world(0.0)
    out = ear.preflight(rets, bars, events)
    assert out["leg_reconciliation"] == "OK" and out["protocol_sha256"] == ear.protocol_sha256()
    assert not any(tmp_path.iterdir())
    bad = rets.copy()
    bad.loc[bad.index[5000], "ret"] += 0.01                 # a return that its legs cannot explain
    with pytest.raises(ValueError, match="reconcile"):
        ear.preflight(bad, bars, events)


# ------------------------------------------- final narrow review (EAR-18..22) --
def test_missing_exit_session_keeps_its_scheduled_date(tmp_path):
    days, rets, bars, events = _review_panel()                          # EAR-18
    missing, resume = days[[301, 302]]
    rets = rets.loc[rets["date"].ne(missing)].copy()
    bars = bars.loc[bars["date"].ne(missing)]
    rets.loc[rets["date"].eq(resume), ["ret", "gap_ret"]] = np.nan
    rets.loc[rets["date"].eq(resume), "status"] = ear.MARKET_GAP
    _authorize(tmp_path)
    res = ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert res["selected_entered"] == 1
    assert res["exit_unavailable_minus_30pct"] < res["base"]["mean_monthly_net_excess"]


def test_same_issuer_resumption_marks_through_a_missing_bar(tmp_path, monkeypatch):
    days, rets, bars, events = _review_panel()                          # EAR-19
    missing, resume = days[[260, 261]]
    rets = rets.loc[~(rets["symbol"].eq("S0500") & rets["date"].eq(missing))].copy()
    bars = bars.loc[~(bars["symbol"].eq("S0500") & bars["date"].eq(missing))].copy()
    rets.loc[rets["symbol"].eq("S0500") & rets["date"].eq(resume), ["ret", "gap_ret"]] = 0.10
    bars.loc[bars["symbol"].eq("S0500") & bars["date"].ge(resume), ["open", "close"]] *= 1.10
    simulate, seen = ear.simulate, []

    def capture(positions, *args, **kwargs):
        daily = simulate(positions, *args, **kwargs)
        if positions["symbol"].tolist() == ["S0500"] and args[-1] == 0.0:
            seen.append(daily.loc[resume, "net"])
        return daily

    monkeypatch.setattr(ear, "simulate", capture)
    _authorize(tmp_path)
    ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert seen and seen[0] == pytest.approx(0.10)


def test_basket_intraday_fallback_requires_a_market_gap():
    days = pd.bdate_range("2023-01-02", periods=62)                      # EAR-20
    changes = np.zeros((len(days), 1))
    changes[-1, 0] = 0.10
    rets, bars = _long(changes, days, ["S001"])
    last = rets["date"].eq(days[-1])
    rets.loc[last, ["ret", "gap_ret"]] = np.nan
    rets.loc[last, "status"] = "UNRESOLVED_ACTION"
    R, G, I, S, _, _, T, _, _, _, eq, PG, DY, opened, closed, _, gap_day = ear._prepare(rets, bars)
    basket, _, gap, _ = ear.basket_returns(R, ear.eligibility(R, eq, T), G, I, gap_day)
    daily = ear.simulate(_pos(["S001"], [60], [61]), PG, I, DY, S, basket, 0.0,
                         basket_gap=gap, open_ok=opened, close_ok=closed)
    assert daily["net"].iloc[-1] == 0.0
    assert pd.isna(basket.iloc[-1])


def test_close_rebalance_charges_fees_on_the_funded_purchase():
    days, zero, status = _frames(3, ["A", "B"])                         # EAR-21
    c = 0.0016
    daily = ear.simulate(_pos(["A", "B"], [0, 0], [2, 1]), zero, zero, zero, status, pd.Series(0.0, index=days), c)
    purchase = 0.5 * (1 - c) / (1 + c)
    expected_fee = c * (0.5 + purchase)
    assert daily.loc[days[1], "cost"] == pytest.approx(expected_fee)
    assert daily.loc[days[1], "net"] == pytest.approx(-expected_fee)


def test_short_panel_is_rejected_before_claim(tmp_path):
    days = pd.bdate_range("2023-01-02", periods=250)                     # EAR-22
    rets, bars = _long(np.zeros((len(days), 1)), days, ["S001"])
    events = pd.DataFrame([{"isin": bars["isin"].iloc[0], "trading_symbol": "S001",
                            "day0": days[100], "release_bucket": "PRE_OPEN"}])
    _authorize(tmp_path)
    with pytest.raises(ValueError, match="burn-in"):
        ear.run(tmp_path, returns=rets, bars=bars, events=events)
    assert not (tmp_path / "claim.lock").exists()
