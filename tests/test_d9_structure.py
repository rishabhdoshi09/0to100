"""D9 structure re-run model (synthetic, network-free)."""
import numpy as np
import pandas as pd
import pytest

from research import d9_structure as D


def _ret(values, n=None):
    v = list(values) if n is None else [values] * n
    return pd.Series(v, index=pd.bdate_range("2020-01-01", periods=len(v)), dtype=float)


def test_flat_market_and_free_trading_keeps_the_sleeve_whole():
    nav, inv, costs = D.sleeve_nav(_ret(0.0, 200), 100_000, 5, rt_cost=0.0)
    assert nav.iloc[-1] == pytest.approx(100_000) and costs == 0
    assert inv.max() == pytest.approx(50_000)                    # 5 slots x Rs10k, the rest idle


def test_fixed_rupee_caps_bank_the_gains_as_cash():
    """QT-C5-10: after a rise, slots are reset to Rs10k, not to a share of the grown equity."""
    nav, inv, _ = D.sleeve_nav(_ret(0.01, 121), 100_000, 5, reset_every=60, rt_cost=0.0)
    assert inv.iloc[60] == pytest.approx(50_000) and inv.iloc[120] == pytest.approx(50_000)
    assert inv.iloc[59] == pytest.approx(50_000 * 1.01 ** 59)
    assert (inv / nav).iloc[120] < (inv / nav).iloc[0]          # the invested share falls as profits pile up


def test_costs_are_half_the_round_trip_per_side():
    nav, _, costs = D.sleeve_nav(_ret(0.0, 121), 100_000, 5, reset_every=60, rt_cost=0.01)
    # entry: buy 50k (0.5%); resets at 60 and 120: sell + buy
    expected = 50_000 * 0.005
    for _ in range(2):
        held = 50_000
        expected += held * 0.005 + 50_000 * 0.005
    assert costs == pytest.approx(expected, rel=1e-9)
    assert nav.iloc[-1] == pytest.approx(100_000 - costs)


def test_losses_shrink_the_slots_when_the_sleeve_cannot_refill_them():
    r = _ret([0.0] + [-0.01] * 60)
    nav, inv, _ = D.sleeve_nav(r, 50_000, 5, reset_every=60, rt_cost=0.0)
    assert inv.iloc[60] == pytest.approx(nav.iloc[60])          # every rupee re-deployed, slots below Rs10k
    assert inv.iloc[60] < 50_000


def test_fill_share_scales_deployment():
    _, inv, _ = D.sleeve_nav(_ret(0.0, 10), 100_000, 5, rt_cost=0.0, fill=0.8)
    assert inv.iloc[0] == pytest.approx(40_000)
    with pytest.raises(ValueError):
        D.sleeve_nav(_ret(0.0, 10), 100_000, 5, fill=0.0)


def _legs(n=505, ew=0.0004, mkt=0.0004):
    idx = pd.bdate_range("2015-01-01", periods=n)
    return {"n50": pd.Series(mkt, index=idx), "n500": pd.Series(mkt, index=idx), "sleeve": pd.Series(ew, index=idx)}


def test_core_only_structure_tracks_the_proxy_up_to_costs():
    legs = _legs()
    s4 = D.structure(legs, "S4 Nifty 50 core Rs100k, no active (limit change)", dy=0.0, reset_every=60,
                     rt_cost=0.0, fill=1.0)
    # Nifty 50 TD 0.21% vs proxy TD 0.72% and a 14 bp entry: a small positive gap, no structural drag
    assert -0.3 < s4["cagr_diff_pp"] < 0.6
    assert s4["mean_invested_share"] == pytest.approx(1.0, abs=1e-6)


def test_approved_structure_trails_a_rising_market_by_construction():
    legs = _legs(mkt=0.0006, ew=0.0006)
    s0 = D.structure(legs, "S0 approved: 5 active x Rs10k, rest cash", dy=0.012, reset_every=60,
                     rt_cost=0.00456, fill=1.0)
    assert s0["cagr_diff_pp"] < -5 and s0["mean_invested_share"] <= 0.5 + 1e-9
    assert s0["share_of_years_behind"] == 1.0


def test_window_legs_use_only_sessions_every_series_has():
    idx = pd.bdate_range("2015-01-01", periods=10)
    a = pd.Series(np.arange(1, 11, dtype=float), index=idx)
    b = a.drop(idx[3])
    legs, info = D.window_legs({"n50": a, "n500": a, "sleeve": b}, "2015-01-01", "2015-12-31")
    assert info["sessions"] == 9 and info["dropped_sessions"] == 1
    assert legs["sleeve"].iloc[0] == 0.0


def test_a_window_without_common_sessions_is_refused_not_crashed():
    idx = pd.bdate_range("2015-01-01", periods=10)
    a = pd.Series(np.arange(1, 11, dtype=float), index=idx)
    late = pd.Series([1.0, 2.0], index=pd.bdate_range("2024-12-17", periods=2))
    with pytest.raises(ValueError, match="no common sessions"):
        D.window_legs({"n50": a, "n500": a, "sleeve": late}, "2015-01-01", "2019-09-30")


def test_run_reports_every_structure_and_every_sensitivity_row():
    idx = pd.bdate_range("2015-01-01", "2016-06-30")
    c = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
    out = D.run({"n50": c, "n500": c, "sleeve": c}, {"W": ("2015-01-01", "2016-06-30")})
    w = out["windows"]["W"]
    assert set(w["primary"]) == set(D.STRUCTURES)
    assert len(w["sensitivity"]) == sum(len(v) for v in D.SENSITIVITY.values())
    assert all(set(row) == set(D.STRUCTURES) for row in w["sensitivity"].values())


def test_rebased_slots_track_equity_and_keep_half_the_account_invested():
    nav, inv, _ = D.sleeve_nav(_ret(0.01, 121), 100_000, 5, reset_every=60, rt_cost=0.0, slot_share=0.10)
    assert (inv / nav).iloc[120] == pytest.approx(0.5)            # re-based at the reset: 5 x 10% of equity
    assert inv.iloc[120] > 50_000


def test_breakeven_alpha_closes_the_gap_and_is_none_without_a_sleeve():
    legs = _legs(mkt=0.0004, ew=0.0004)
    p = dict(dy=0.0, reset_every=60, rt_cost=0.00456, fill=1.0)
    name = "S2 Nifty 500 core Rs50k + 5 active (limit change)"
    a = D.breakeven_alpha(legs, name, **p)
    assert a > 0
    shifted = {**legs, "sleeve": legs["sleeve"] + a / 100 / 252}
    assert D.structure(shifted, name, **p)["cagr_diff_pp"] == pytest.approx(0.0, abs=1e-3)
    assert D.breakeven_alpha(legs, "S4 Nifty 50 core Rs100k, no active (limit change)", **p) is None


def test_entry_costs_are_inside_the_cagr():
    """Erratum 1 (review 1 Dec): flat market, 252 sessions, no resets. The account loses exactly the entry
    cost, so S0 trails the proxy by its TD plus that cost; it used to equal the proxy's TD."""
    idx = pd.bdate_range("2021-01-01", periods=253)
    flat = pd.Series(0.0, index=idx)
    legs = {"n50": flat, "n500": flat, "sleeve": flat}
    s0 = next(k for k in D.STRUCTURES if k.startswith("S0"))
    out = D.structure(legs, s0, dy=0.0, reset_every=10_000, rt_cost=0.00456, fill=1.0)
    entry = 5 * 10_000 * 0.00456 / 2
    expected = 100 * ((D.al.ACCOUNT - entry) / D.al.ACCOUNT - 1) - 100 * ((1 - D.PROXY_TD / 252.0) ** 252 - 1)
    assert abs(out["cagr_diff_pp"] - expected) < 1e-9


def test_a_sleeve_never_spends_more_than_its_cash():
    """Erratum 1 (review 1 Dec): when cash / n binds, the purchase cost used to drive cash below zero."""
    r = pd.Series(0.0, index=pd.RangeIndex(5))
    nav, inv, costs = D.sleeve_nav(r, 50_000, 5, reset_every=60, rt_cost=0.00456)
    assert (nav - inv).min() >= -1e-9
    assert abs(nav.iloc[0] + costs - 50_000) < 1e-9


def test_breakeven_outside_its_bracket_is_none_not_a_bound():
    """Review 1 Dec: a gap already >= 0 at alpha = -50%/yr used to return ~-50 silently, and an unreachable
    one wrote non-standard JSON Infinity."""
    idx = pd.bdate_range("2021-01-01", periods=253)
    up = pd.Series(0.05, index=idx)                      # the sleeve proxy runs far ahead of the benchmark
    flat = pd.Series(0.0, index=idx)
    s0 = next(k for k in D.STRUCTURES if k.startswith("S0"))
    assert D.breakeven_alpha({"n50": flat, "n500": flat, "sleeve": up}, s0, **D.PRIMARY) is None
