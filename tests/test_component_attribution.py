"""research.component_attribution (PR-2026-12-26-COMPONENTS): every arm replaces ONE component; costs identical.

Synthetic fixtures only (no panel, no runtime, no network).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from research import component_attribution as CA
from research.auto_research.costs import india_cash_costs


def _bars(rows):
    """rows: [(open, high, low, close), ...] -> the settle() mapping."""
    return {k: [float(r[i]) for r in rows] for i, k in enumerate(("open", "high", "low", "close"))}


def _flat(n, px=100.0, spread=0.5):
    return [(px, px + spread, px - spread, px)] * n


ORDER = CA.Order(t=0, symbol="AAA", entry=101.0, stop=97.0, target=109.0, close=100.0, atr=2.0)


# ── economics: one cost function for every arm ─────────────────────────────────────────────────────────────────

def test_economics_risk_sizing_and_costs_exact():
    e = CA.economics(101.0, 105.0, 97.0, capital=1_00_00_000.0)
    qty = math.floor(min(1_00_00_000 * 0.01 / 4.0, 1_00_00_000 * 0.10 / 101.0))
    assert e["qty"] == qty
    cost = india_cash_costs(101.0, 105.0, qty) + qty * (101.0 + 105.0) * 5.0 / 1e4
    assert e["cost"] == pytest.approx(cost)
    assert e["net"] == pytest.approx(qty * 4.0 - cost)
    assert e["net_r"] == pytest.approx((qty * 4.0 - cost) / (qty * 4.0))


def test_economics_equal_notional_and_cost_multiplier_change_only_their_part():
    base = CA.economics(101.0, 105.0, 97.0)
    eq = CA.economics(101.0, 105.0, 97.0, sizing="EQUAL_NOTIONAL")
    assert eq["qty"] == math.floor(1_00_00_000 * 0.10 / 101.0)
    z = CA.economics(101.0, 105.0, 97.0, cost_mult=0.0)
    two = CA.economics(101.0, 105.0, 97.0, cost_mult=2.0)
    assert z["qty"] == base["qty"] == two["qty"] and z["gross"] == base["gross"] == two["gross"]
    assert z["cost"] == 0.0 and two["cost"] == pytest.approx(2 * base["cost"])


def test_economics_zero_size_is_not_placed():
    assert CA.economics(50_000.0, 51_000.0, 49_000.0, capital=1_000.0) is None
    assert CA.economics(100.0, 101.0, 100.0) is None          # no risk


# ── each arm changes only its component ─────────────────────────────────────────────────────────────────────────

def _target_path():
    # validity session trades through the entry, then the target is hit on marked session 3
    return _bars([(100.5, 101.5, 100.0, 101.2), (101.3, 102.0, 100.8, 101.8), (102.0, 104.0, 101.5, 103.5),
                  (103.6, 109.5, 103.0, 109.0)] + _flat(20, 105.0))


def test_b0_uses_production_contract_at_zero_cost():
    assert CA.BASE.cost_round_trip_pct == 0.0 and CA.BASE.slippage_pct_per_side == 0.0
    for f in ("entry_valid_sessions", "max_entry_pct", "gap_past_target", "hold_origin", "max_hold_sessions",
              "exits_on_fill_session", "stop_before_target", "gap_aware_exits", "breakeven_trigger_pct"):
        assert getattr(CA.BASE, f) == getattr(CA.PAPER_PRODUCTION_EOD, f)
    r = CA.evaluate("B0", ORDER, _target_path())
    assert r["status"] == "TARGET" and r["outcome"].fill_price == 101.0 and r["outcome"].exit_price == 109.0


def test_sizing_and_cost_arms_share_b0_outcome():
    b = CA.evaluate("B0", ORDER, _target_path())
    for arm in ("SIZE_EQUAL_NOTIONAL", "COST_ZERO", "COST_2X", "REGIME_FILTER_ON"):
        r = CA.evaluate(arm, ORDER, _target_path())
        assert (r["status"], r["outcome"].fill_price, r["outcome"].exit_price) == \
               (b["status"], b["outcome"].fill_price, b["outcome"].exit_price)
    z, two = CA.evaluate("COST_ZERO", ORDER, _target_path()), CA.evaluate("COST_2X", ORDER, _target_path())
    assert z["econ"]["net"] - b["econ"]["net"] == pytest.approx(b["econ"]["cost"])
    assert b["econ"]["net"] - two["econ"]["net"] == pytest.approx(b["econ"]["cost"])
    # the name cap binds for stops tighter than 10% of price, so equal notional differs only for wide stops
    assert CA.evaluate("SIZE_EQUAL_NOTIONAL", ORDER, _target_path())["econ"]["qty"] == b["econ"]["qty"]
    wide = CA.Order(**{**ORDER.__dict__, "stop": 85.0})
    bw, ew = CA.evaluate("B0", wide, _target_path()), CA.evaluate("SIZE_EQUAL_NOTIONAL", wide, _target_path())
    assert bw["econ"]["qty"] == math.floor(1_00_000 / 16.0) and ew["econ"]["qty"] == math.floor(10_00_000 / 101.0)
    assert ew["outcome"] == bw["outcome"]


def test_timing_next_open_fills_at_open_with_same_absolute_exits():
    b = CA.evaluate("B0", ORDER, _target_path())
    t = CA.evaluate("TIMING_NEXT_OPEN", ORDER, _target_path())
    assert t["outcome"].fill_price == 100.5 and t["status"] == "TARGET"
    assert t["outcome"].exit_price == b["outcome"].exit_price == 109.0
    # an open outside (stop, target) places nothing
    gap = _bars([(96.0, 97.0, 95.0, 96.5)] + _flat(25, 96.0))
    assert CA.evaluate("TIMING_NEXT_OPEN", ORDER, gap)["status"] == "NOT_PLACED"


def test_execution_ideal_removes_only_the_gap_premium():
    gap_up = _bars([(103.0, 104.0, 102.5, 103.5)] + _flat(25, 104.0))   # opens 2% above the entry
    b = CA.evaluate("B0", ORDER, gap_up)
    i = CA.evaluate("EXECUTION_IDEAL", ORDER, gap_up)
    assert b["status"] == "GAPPED_PAST_MAX_ENTRY" and not b["filled"]
    assert i["filled"] and i["outcome"].fill_price == ORDER.entry
    # on a path without gaps the idealised fill equals the contract fill
    bb, ii = CA.evaluate("B0", ORDER, _target_path()), CA.evaluate("EXECUTION_IDEAL", ORDER, _target_path())
    assert (bb["status"], bb["outcome"].fill_price, bb["outcome"].exit_price) == \
           (ii["status"], ii["outcome"].fill_price, ii["outcome"].exit_price)
    assert ii["econ"]["cost"] == pytest.approx(bb["econ"]["cost"])


def test_execution_ideal_exits_at_level_not_gap():
    path = _bars([(100.5, 101.5, 100.0, 101.0), (95.0, 96.0, 94.0, 95.5)] + _flat(25, 95.0))   # gaps through stop
    b, i = CA.evaluate("B0", ORDER, path), CA.evaluate("EXECUTION_IDEAL", ORDER, path)
    assert b["status"] == i["status"] == "STOP"
    assert b["outcome"].exit_price == 95.0 and i["outcome"].exit_price == 97.0


def test_atr_stop_changes_only_the_stop():
    wide_atr = CA.Order(**{**ORDER.__dict__, "atr": 8.0})
    out, s = CA.settle_arm("STOP_ATR_1.5", wide_atr, _target_path())
    assert s == pytest.approx(101.0 - 1.5 * 8.0)
    b = CA.evaluate("B0", wide_atr, _target_path())
    r = CA.evaluate("STOP_ATR_1.5", wide_atr, _target_path())
    assert r["outcome"].fill_price == b["outcome"].fill_price and r["outcome"].exit_price == b["outcome"].exit_price
    assert r["econ"]["qty"] != b["econ"]["qty"]                      # risk-based size on the new stop
    assert CA.evaluate("STOP_ATR_1.0", CA.Order(**{**ORDER.__dict__, "atr": float("nan")}), _target_path())[
        "status"] == "NOT_PLACED"


def test_time_exit_ignores_stop_target_trail_and_keeps_the_entry():
    path = _target_path()
    for n in (5, 10, 20):
        b = CA.evaluate("B0", ORDER, path)
        r = CA.evaluate(f"EXIT_TIME_{n}", ORDER, path)
        assert r["status"] == "TIME" and r["outcome"].fill_price == b["outcome"].fill_price
        assert r["outcome"].exit_price == path["close"][n]               # fill session 0 is not marked
        assert r["outcome"].holding_sessions == n + 1
        assert r["econ"]["qty"] == b["econ"]["qty"]                      # same risk budget (plan stop)
    crash = _bars([(100.5, 101.5, 100.0, 101.0)] + [(90.0, 91.0, 89.0, 90.0)] * 25)
    assert CA.evaluate("EXIT_TIME_5", ORDER, crash)["outcome"].exit_price == 90.0
    assert CA.evaluate("B0", ORDER, crash)["status"] == "STOP"


def test_relative_plan_keeps_geometry():
    e, s, t = CA.relative_plan(ORDER, 250.0)
    assert (e / 250.0, s / 250.0, t / 250.0) == pytest.approx((1.01, 0.97, 1.09))


# ── panel plumbing ─────────────────────────────────────────────────────────────────────────────────────────────

def test_holdout_is_refused():
    with pytest.raises(SystemExit):
        CA.load_panel("/nonexistent", "2025-01-01", "2025-11-01")


def test_adjust_multiplier_back_adjusts_before_ex_date():
    m = CA.adjust_multiplier(["2020-01-01", "2020-01-02", "2020-01-03"], [("2020-01-03", 2.0)])
    assert m.tolist() == [2.0, 2.0, 1.0]


def _panel(T=300, N=8, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, size=(T, N)), axis=0)
    op = close * (1 + rng.normal(0, 0.003, size=(T, N)))
    hi = np.maximum(op, close) * 1.01
    lo = np.minimum(op, close) * 0.99
    import pandas as pd
    dates = np.array(pd.bdate_range("2015-01-01", periods=T).strftime("%Y-%m-%d"))
    return CA.Panel(dates, np.array([f"N{j}" for j in range(N)]), op, hi, lo, close, close.copy(),
                    np.full((T, N), 1e6), np.full((T, N), 40.0), np.full((T, N), 500.0),
                    np.zeros((T, N), dtype=bool), {}, {})


def _stub_analyze(P):
    class R:
        pass

    def analyze(sym, df):
        if sym not in ("N1", "N4"):
            return None
        c = float(df["close"].iloc[-1])
        r = R()
        r.signals, r.entry, r.stop, r.target, r.score = ["X"], c * 1.002, c * 0.96, c * 1.08, 50.0
        return r
    return analyze


def test_window_identities_on_synthetic_panel(tmp_path):
    P = _panel()
    elig = CA.eligibility(P)
    grid = CA.decision_grid(P)
    assert grid and all(t % CA.GRID_STEP == 0 and t + CA.MAX_NEED < len(P.dates) for t in grid)
    det = CA.detect(P, elig, grid, tmp_path / "d.jsonl", analyze=_stub_analyze(P), log=lambda m: None)
    again = CA.detect(P, elig, grid, tmp_path / "d.jsonl", analyze=lambda *a: 1 / 0, log=lambda m: None)
    assert again == det                                             # resumed from the cache, no rescan
    res = CA.run_window(P, det, elig, n_seeds=5)
    per = res["per_session"]
    b0_cost = {t: 0.0 for t in per["B0"]}
    for t, r in res["rows"]["B0"]:
        if r["econ"]:
            b0_cost[t] += r["econ"]["cost"]
    for t in per["B0"]:
        assert per["COST_ZERO"][t] == pytest.approx(per["B0"][t] + b0_cost[t])
        assert per["COST_2X"][t] == pytest.approx(per["B0"][t] - b0_cost[t])
        if not res["risk_off"][t]:
            assert per["REGIME_FILTER_ON"][t] == pytest.approx(per["B0"][t])
        else:
            assert per["REGIME_FILTER_ON"][t] == 0.0
    rep = CA.analyse(res, P.dates)
    assert set(rep["contrasts"]) == set(CA.FAMILY)
    assert rep["arms"]["B0"]["viability"]["verdict"] == "UNDERPOWERED"
    assert rep["select_random"]["seeds"] == 5


def test_selection_control_is_the_universe_average_of_the_same_plan():
    P = _panel()
    elig = CA.eligibility(P)
    t = CA.decision_grid(P)[0]
    j = 1
    o = CA.Order(t=t, symbol="N1", entry=P.close[t, j] * 1.002, stop=P.close[t, j] * 0.96,
                 target=P.close[t, j] * 1.08, close=P.close[t, j], atr=1.0)
    rows = CA._universe_rows(P, elig, t, o, CA.CAPITAL)
    assert len(rows) == int(elig[t].sum())
    own = [r for r in rows if r["outcome"] is not None and r["outcome"].status in CA.LABEL_STATUSES]
    assert len(own) == len(rows)


def test_holm_and_decision_rule():
    adj = CA.holm({"a": 0.01, "b": 0.04, "c": None})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] is None

    def window(means, p):
        return {"primary": {"contrasts": {a: {"mean": means.get(a, -0.001), "p_two_sided": p.get(a, 0.9),
                                              "status": "OK"} for a in CA.FAMILY},
                            "arms": {"B0": {"viability": {"verdict": "NOT_VIABLE"}},
                                     **{a: {"viability": {"verdict": "NOT_VIABLE"}} for a in CA.FAMILY}}}}
    exp = window({"EXIT_TIME_10": 0.002, "COST": 0}, {})
    conf = window({"EXIT_TIME_10": 0.003}, {"EXIT_TIME_10": 1e-6})
    d = CA.decide(exp, conf)
    assert d["single_best_intervention"] == "EXIT_TIME_10"
    assert d["contrasts"]["EXIT_TIME_10"]["verdict"] == "CONFIRMED"
    flipped = CA.decide(window({"EXIT_TIME_10": -0.002}, {}), conf)
    assert flipped["single_best_intervention"] is None
    assert flipped["contrasts"]["EXIT_TIME_10"]["verdict"] == "NOT_CONFIRMED"
