"""research.synth_lab.selection_factorial (PR-2026-12-26-SELECTION-FACTORIAL). Synthetic, small, network-free."""
import numpy as np
import pytest

from research.synth_lab import selection_factorial as F


def test_seventeen_cells_vary_one_thing_at_a_time():
    cs = F.cells()
    assert len(cs) == 17 and len({c.name for c in cs}) == 17
    fam = {c.family for c in cs}
    assert fam == {f"S{i}" for i in range(1, 8)}
    assert all(c.signal_bp == 0 for c in cs if c.family in ("S1", "S7"))
    assert {c.signal_bp for c in cs if c.family == "S2"} == set(F.LEVELS)
    assert all(c.crash is None for c in cs if c.family != "S5")
    assert all(c.constant_signal for c in cs if c.family != "S6")


def test_market_is_deterministic_and_factor_structure_holds():
    c = F.CELLS["S4_signal_no_market_L150"]
    a, b = F.make(c, 3, names=20), F.make(c, 3, names=20)
    assert np.array_equal(a["C"], b["C"])
    assert np.all(a["truth"]["m"] == 0.0)                              # S4: no market move at all
    assert not np.array_equal(F.make(c, 4, names=20)["C"], a["C"])
    n = F.make(F.CELLS["S7_noise"], 3, names=20)
    assert n["truth"]["k"] == 0 and np.all(n["truth"]["s"] == 0)
    rv = F.make(F.CELLS["S6_reversal_no_crash_L60"], 3, names=20)["truth"]["s"]
    assert rv[F.WARM + 19] == 1.0 and rv[F.WARM + 20] == -1.0 and rv[0] == 1.0
    cr = F.make(F.CELLS["S5_crash_no_reversal_L60"], 3, names=20)["truth"]
    assert cr["m"][F.WARM + 20] == -0.06 and np.all(cr["s"][F.WARM:] == 1.0)
    for X in (a, n):
        assert np.all(X["L"] <= np.minimum(X["O"], X["C"]) + 1e-9) and np.all(X["H"] >= np.maximum(X["O"], X["C"]) - 1e-9)


def test_strong_signal_is_visible_in_prices_and_absent_without_it():
    """Over the warm-up the planted score explains the 250-session drift when the signal is strong, not when it is off."""
    s = F.make(F.CELLS["S4_signal_no_market_L150"], 5)
    n = F.make(F.CELLS["S7_noise"], 5)
    mom = lambda X: np.log(X["C"][F.WARM - 1] / X["C"][F.WARM - 251])     # noqa: E731
    assert F.spearman(s["truth"]["z"], mom(s)) > 0.6
    assert abs(F.spearman(n["truth"]["z"], mom(n))) < 0.4


def test_spearman():
    assert F.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert F.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(F.spearman([1, 2], [1, 2]))
    assert np.isnan(F.spearman([1, 1, 1], [1, 2, 3]))


def test_simple_trade_prices_costs_and_horizon():
    mk = F.make(F.CELLS["S7_noise"], 1, names=8)
    i = F.WARM + 2
    t = F.simple_trade(mk, 0, i, h=5)
    gross = mk["C"][i + 5, 0] / mk["O"][i + 1, 0] - 1
    assert t["gross"] == pytest.approx(gross)
    assert t["ret"] < gross                                             # costs and slippage always subtract
    z = F.simple_trade(mk, 0, i, h=5, cost_mult=0.0)
    assert z["ret"] == pytest.approx(gross, abs=1e-6)
    assert F.simple_trade(mk, 0, mk["C"].shape[0] - 3, h=5) is None    # no invented bars


def test_participation_rules_use_no_future_bars_except_hindsight():
    mk = F.make(F.CELLS["S1_drift_nosignal"], 2, names=12)
    C = mk["C"]
    for t in range(F.WARM, F.WARM + 20):
        future = C.copy()
        future[t + 1:] *= np.linspace(0.5, 2.0, future[t + 1:].shape[0])[:, None]
        for rule in ("always", "trend20", "breadth50"):
            assert F.decide(rule, C, t) == F.decide(rule, future, t)
    p = F.participation(mk, 30)
    assert p["hindsight"] >= p["always"] - 1e-9 and set(p) == {"always", "trend20", "breadth50", "hindsight"}


def test_classification_and_verdict_rules():
    assert F.classify({"mean": -0.1, "t95": [-0.3, 0.1]}) == "ECONOMICALLY_IMPOSSIBLE"
    assert F.classify({"mean": 0.1, "t95": [-0.1, 0.3]}) == "MARGINAL"
    assert F.classify({"mean": 0.2, "t95": [0.05, 0.35]}) == "POSSIBLE"

    def run(cell, seed, ic, sel, orc):
        return {"cell": cell, "seed": seed, "m": {"ic_bs": ic, "selection_simple_pct": sel, "simple_oracle_univ_ret_pct": orc,
                                                    "oracle_set_minus_ew_simple_pct": orc, "simple_qt_ret_pct": sel}}
    good = [run(c, s, 0.2 + 0.01 * s, 0.3 + 0.01 * s, 1.0 + 0.01 * s) for c in
            ("S2_flat_predictable_L60", "S2_flat_predictable_L150", "S3_falling_outperformers_L60",
             "S3_falling_outperformers_L150", "S4_signal_no_market_L60", "S4_signal_no_market_L150",
             "S5_crash_no_reversal_L60", "S5_crash_no_reversal_L150") for s in range(4)]
    null = [run(c, s, (-1) ** s * 0.01, (-1) ** s * 0.02, 0.0) for c in ("S1_drift_nosignal", "S7_noise") for s in range(4)]
    agg = F.aggregate(good + null)
    assert agg["verdict"] == "GENUINE_SELECTION_ALPHA" and not agg["false_positive_cells"]
    assert agg["cells"]["S7_noise"]["selection_verdict"] == "CORRECTLY_NULL"
    fp = [run("S7_noise", s, 0.2 + 0.01 * s, 0.0, 0.0) for s in range(4)]
    agg2 = F.aggregate(good + fp + [r for r in null if r["cell"] == "S1_drift_nosignal"])
    assert agg2["verdict"] == "PARTIAL" and agg2["false_positive_cells"] == ["S7_noise"]
    weak = [run(r["cell"], r["seed"], -0.01, -0.02, r["m"]["simple_oracle_univ_ret_pct"]) for r in good]
    assert F.aggregate(weak + null)["verdict"] == "NONE"


def test_production_ranking_smoke():
    """Two sessions of the real scanner -> adaptive service -> lane path on a controlled market."""
    res = F.rank_run(F.CELLS["S2_flat_predictable_L150"], 61001, sessions=2)
    assert res["sessions"] == 2 and len(res["lanes"]) == 2
    for ln in res["lanes"]:
        assert set(ln["picks"]) <= set(ln["order"]) and len(ln["picks"]) <= 5
        assert all(s in ln["order"] for s in ln["candidates"])
