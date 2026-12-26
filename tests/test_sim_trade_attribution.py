"""research.synth_lab.sim_trade_attribution (PR-2026-12-26-SIM-LOSS-ATTRIBUTION). Synthetic, small, network-free."""
import json
import math

import numpy as np
import pytest

from research.synth_lab import market as M
from research.synth_lab import sim_trade_attribution as A


def _sc(name="t_plain", **kw):
    return M.Scenario(name, **kw)


@pytest.mark.parametrize("sc", [
    _sc("t_plain"),
    _sc("t_reversal", signal=((0, 1.0), (5, -1.0)), events=(("crash", 4, -0.06),)),
    _sc("t_events", events=(("gaps", 0, 0.03), ("illiquid", 2, 0.02), ("pump", 3, 0.45), ("slide", 1, -0.02),
                            ("vol", 2, 3.0), ("fakeout", 0, 0.06))),
])
def test_latent_rederivation_reproduces_market_closes_exactly(sc):
    lat = A.latent(sc, 7, names=12, sessions=15, check=True)          # raises if any close differs
    mk = M.make(sc, 7, names=12, sessions=15)
    assert np.allclose(lat["score"], [mk.truth["score"][s] for s in lat["symbols"]], atol=0, rtol=0)
    assert all(lat["strength"][i] == mk.strength(i) for i in range(mk.first_eval, len(mk.days)))
    parts = lat["market_part"] + lat["signal_part"] + lat["idio_part"]
    assert np.allclose(parts, lat["r"], atol=1e-15)
    C = lat["close"]
    assert np.allclose(np.log(C[1:] / C[:-1]), lat["r"][1:], atol=1e-12)


def _bars(mk, s):
    f = mk.frames[s]
    return tuple(f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))


def _book_trade(plan, O, H, L, C, i_sig, symbol="SYN000"):
    """The pipeline's own execution of one order: buy-stop next session, PaperBook marked from the fill session on."""
    from research.auto_research.costs import india_cash_costs
    from research.auto_research.paper_book import PaperBook
    entry, stop, target = plan
    f = i_sig + 1
    if H[f] < entry:
        return None, None
    raw = max(O[f], entry)
    if not (stop < raw < target):
        return None, None
    book = PaperBook(A.CAPITAL, slippage_bps=3.0, cost_model=india_cash_costs, max_positions=20)
    pos = book.open_position("EXPLORATION", symbol, raw, stop, target, f"d{f:04d}", 10, risk_pct_of_capital=A.RISK_PCT)
    assert pos is not None
    for i in range(f, len(C)):
        out = book.mark({symbol: (O[i], H[i], L[i], C[i])}, f"d{i:04d}")
        if out:
            return out[0], {"raw_fill": raw, "plan": list(plan), "signal_session": f"d{i_sig:04d}"}
    return None, {"open": True}


def _plans(mk, s, i_sig):
    O, H, L, C = _bars(mk, s)
    c = C[i_sig]
    return [(c * 1.004, c * 0.97, c * 1.06), (c * 1.0, c * 0.985, c * 1.03), (c * 1.01, c * 0.95, c * 1.12)]


def test_engine_baseline_equals_paperbook_and_identity_is_exact():
    sc = _sc("t_engine", market_vol=0.012)
    mk = M.make(sc, 11, names=8, sessions=40)
    lat = A.latent(sc, 11, names=8, sessions=40)
    idx = {f"d{i:04d}": i for i in range(len(mk.days))}
    close = {s: _bars(mk, s)[3] for s in mk.frames}
    compared = 0
    for s in sorted(mk.frames):
        O, H, L, C = _bars(mk, s)
        for i_sig in range(mk.first_eval, mk.first_eval + 25, 3):
            for plan in _plans(mk, s, i_sig):
                trade, op = _book_trade(plan, O, H, L, C, i_sig, s)
                eng = A.simulate(plan, O, H, L, C, i_sig)
                if trade is None:
                    assert not eng["filled"] or eng.get("open_at_end")
                    continue
                compared += 1
                assert eng["filled"] and not eng["open_at_end"]
                assert f"d{eng['exit_i']:04d}" == trade.exit_date and eng["status"] == trade.exit_reason
                assert abs(eng["R"] - trade.realized_R) < 1e-9 and abs(eng["pnl"] - trade.pnl) < 1e-6
                d = A.decompose(trade.as_dict(), op, lat, idx, close)
                assert abs(d["identity_residual"]) < 1e-9 and abs(d["postfill_residual"]) < 1e-9
                assert set(d["components_postfill"]) == set(A.COMPONENTS_POSTFILL)
                assert set(d["components"]) == set(A.COMPONENTS)
    assert compared >= 30


def test_arm_semantics_on_a_handmade_path():
    # session 0 = signal; 1 = fill session; prices chosen by hand
    O = np.array([100, 101.0, 103, 104, 105, 106])
    H = np.array([100, 103.0, 104, 105, 106, 107])
    L = np.array([99, 100.5, 102, 103, 104, 105])
    C = np.array([100, 102.5, 103.5, 104.5, 105.5, 106.5])
    plan = (102.0, 98.0, 110.0)
    base = A.simulate(plan, O, H, L, C, 0)
    assert base["raw_fill"] == 102.0 and base["open_at_end"] and base["status"] == "OPEN_AT_END"
    nxt = A.simulate(plan, O, H, L, C, 0, {"entry": "nextopen"})
    assert nxt["raw_fill"] == 101.0
    lim = A.simulate(plan, O, H, L, C, 0, {"entry": "limit"})
    assert lim["raw_fill"] == 101.0                                     # min(open, entry): low 100.5 <= 102
    lim2 = A.simulate((100.0, 98.0, 110.0), O, H, L, C, 0, {"entry": "limit"})
    assert not lim2["filled"] and lim2["status"] == "NOT_TRIGGERED"     # low 100.5 > 100
    ideal = A.simulate((100.8, 98.0, 110.0), O, H, L, C, 0, {"ideal": True})
    assert ideal["fill"] == 100.8                                       # at the trigger, no gap, no slippage
    t3 = A.simulate(plan, O, H, L, C, 0, {"exit": "time3"})
    assert t3["status"] == "MAX_HOLD" and t3["exit_i"] == 3 and t3["exit_raw"] == C[3]
    z = A.simulate(plan, O, H, L, C, 0, {"exit": "time3", "cost_mult": 0.0})
    assert z["cost"] == 0.0 and abs(z["pnl"] - (C[3] - 102.0) * z["qty"]) < 1e-6
    two = A.simulate(plan, O, H, L, C, 0, {"exit": "time3", "cost_mult": 2.0})
    assert two["pnl"] < t3["pnl"] < z["pnl"]
    atr = A.atr14(H, L, C, 0 + 3)
    s15 = A.simulate(plan, O, H, L, C, 0, {"stop": 1.5}, atr=atr)
    assert abs(s15["stop"] - (102.0 - 1.5 * atr)) < 1e-12
    assert A.simulate(plan, O, H, L, C, 5)["status"] == "NO_BARS"


def test_atr_uses_only_bars_up_to_the_signal_session():
    H = np.array([10, 11, 12, 13, 99.0])
    L = np.array([9, 10, 11, 12, 1.0])
    C = np.array([9.5, 10.5, 11.5, 12.5, 50.0])
    assert A.atr14(H, L, C, 3) == A.atr14(np.r_[H[:4], 0], np.r_[L[:4], 0], np.r_[C[:4], 0], 3)


def test_loss_label_costs_only_when_market_side_is_not_negative():
    comp = dict.fromkeys(A.COMPONENTS, 0.0)
    assert A.loss_label({**comp, "costs": -0.03, "slippage": -0.01, "market": 0.2}) == "costs"
    assert A.loss_label({**comp, "costs": -0.03, "market": -0.5, "idiosyncratic": -0.2}) == "market"


def test_cluster_stats_known_values():
    st = A.cluster_stats({1: 1.0, 2: 2.0, 3: 3.0})
    assert st["n_seeds"] == 3 and st["mean"] == 2.0 and abs(st["se"] - 1 / math.sqrt(3)) < 1e-12
    assert st["t95"][0] < 2.0 < st["t95"][1] and st["boot95"][0] <= 2.0 <= st["boot95"][1]
    assert A.cluster_stats({1: 5.0})["se"] is None
    assert A.cluster_stats({1: float("nan")})["n_seeds"] == 0


def test_check_registered_flags_any_difference():
    res = [{"scenario": "a", "seed": 1, "faults_injected": False, "paper_pnl_pct": 1.0, "unrealized_pnl_pct": 0.0,
            "costs_pct": 0.1, "entries": 3, "closed_trades": 2, "closed_r": [0.5, -0.1]}]
    reg = {"per_run": [{k: res[0][k] for k in ("scenario", "seed", "faults_injected", "paper_pnl_pct", "unrealized_pnl_pct",
                                                "costs_pct", "entries", "closed_trades")}],
           "scenarios": {"a": {"closed_trades": 2, "mean_r": 0.2}}}
    assert A.check_registered(res, reg)["all_reproduced"]
    reg["per_run"][0]["entries"] = 4
    assert not A.check_registered(res, reg)["all_reproduced"]


def test_seed_ranges_parse_and_new_seeds_are_disjoint_from_the_registered_ones():
    assert A._seeds("1,2,3") == [1, 2, 3]
    new = A._seeds("7301-7320")
    assert len(new) == 20 and not set(new) & ({1, 2, 3} | set(range(1000, 1010)) | set(range(2000, 2005)) | {3001}
                                              | set(range(4100, 4110)))


def test_trade_log_leaves_the_baseline_result_byte_identical():
    """Instrumentation on vs off: one tiny faulty run (torn state + duplicate delivery inside), same seed."""
    from research.synth_lab import sim_month as SM
    from research.synth_lab.pipeline import run_one
    sc = SM.month_scenarios()[0]
    off = run_one((sc, 1, True, 5, SM.FAULTS_MONTH))
    on = run_one((sc, 1, True, 5, SM.FAULTS_MONTH, {"trade_log": True}))
    tl = on.pop("trade_log")
    assert "trade_log" not in off
    assert json.dumps(off, sort_keys=True, default=str) == json.dumps(on, sort_keys=True, default=str)
    assert set(tl) >= {"orders", "lanes", "opened", "closed", "open_at_end", "last_session"}
    assert len(tl["opened"]) == on["entries"] and len(tl["closed"]) == on["closed_trades"]
    filled = [o for o in tl["orders"] if o["fate"] == "FILLED"]
    assert len(filled) == on["entries"]
