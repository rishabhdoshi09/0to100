"""Alpha Discovery Release: the research laboratory, the adaptive learner, the strategy monitor and the replay studies."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from product.adaptive.monitor import RETIRED, REDUCE, SUSPEND, TRUST, MonitorConfig, StrategyMonitor
from product.adaptive.ranker import ROLLED_BACK, SAFETY_STOP, AdaptiveRanker, Config, evidence, graded
from research.alpha_lab import evaluate as EV
from research.synth_lab import streams as ST


# ------------------------------------------------------------------ alpha lab --
def _panel(T=420, N=160, seed=3, planted=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=T)
    sig = rng.standard_normal((T, N))
    ret = 0.02 * rng.standard_normal((T, N))
    ret[1:] += planted * sig[:-1]                       # the signal at t pays from the open of t+1 (= the close of t)
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    opens = np.vstack([close[:1], close[:-1]])          # each open is the previous close
    f = lambda a: pd.DataFrame(a, index=idx)            # noqa: E731
    d = {"open": f(opens), "close": f(close), "ret": f(ret), "turnover": f(np.full((T, N), 1e9)), "ca": f(np.zeros((T, N), dtype=bool))}
    d["eligible"] = EV.eligibility(d)
    return d, sig


def test_lab_finds_a_planted_signal_and_not_a_random_one():
    d, sig = _panel(planted=0.004)
    lab = EV.Lab(d, start="2020-02-01", end="2020-08-07", k=10, cost=0.003)
    hit = lab.evaluate(sig, 1)
    assert hit["status"] == "OK" and hit["t"] > 3 and hit["net_excess_annual"] > 0
    d0, sig0 = _panel(planted=0.0)
    miss = EV.Lab(d0, start="2020-02-01", end="2020-08-07", k=10, cost=0.003).evaluate(sig0, 1)
    assert miss["t"] < 2 and miss["net_excess_annual"] < 0                 # a random book only pays costs
    assert miss["gross_excess_per_period"] > miss["net_excess_per_period"]


def test_lab_never_scores_a_session_whose_exit_is_after_the_window():
    d, sig = _panel()
    lab = EV.Lab(d, start="2020-02-01", end="2020-03-31", k=10)
    days = lab.days(5)
    assert d["close"].index[days.max() + 1 + 5] <= pd.Timestamp("2020-03-31")
    assert d["close"].index[days.min()] >= pd.Timestamp("2020-02-01")


def test_multiple_testing_tools():
    assert EV.benjamini_hochberg([0.001, 0.04, 0.03, 0.5], q=0.10) == [True, True, True, False]
    assert EV.benjamini_hochberg([0.2, 0.3, 0.9], q=0.10) == [False, False, False]
    few = EV.deflated_sharpe(0.15, 250, 0.0, 3.0, [0.0, 0.05, 0.1])
    many = EV.deflated_sharpe(0.15, 250, 0.0, 3.0, list(np.linspace(-0.2, 0.2, 400)))
    assert many["deflated_sharpe_probability"] < few["deflated_sharpe_probability"]
    r = EV.xrank(np.array([[3.0, 1.0, 2.0, np.nan]]), np.array([[True, True, True, True]]))
    assert r[0, :3].tolist() == [1.0, 0.0, 0.5] and np.isnan(r[0, 3])


# ------------------------------------------------------------- adaptive ranker --
def test_graded_rollback_needs_days_confidence_and_a_meaningful_shortfall():
    cfg = Config()
    rng = np.random.default_rng(1)
    assert graded(list(-0.3 + 0.05 * rng.standard_normal(40)), cfg)[0] == ROLLED_BACK
    assert graded(list(-0.3 + 0.05 * rng.standard_normal(15)), cfg)[0] == "REDUCE"          # too few independent days
    assert graded(list(-0.04 + 0.01 * rng.standard_normal(60)), cfg)[0] == "REDUCE"         # conclusive but not meaningful
    assert graded([1.0, -1.1] * 30, cfg)[0] == "REDUCE"                                      # losing, not conclusively
    assert graded(list(0.1 + 0.05 * rng.standard_normal(40)), cfg)[0] == "TRUST"
    assert graded([-1.0] * 5, cfg)[0] == "TRUST"                                             # nothing on five days
    ev = evidence([0.1, -0.2, 0.3, 0.0, 0.1, -0.1], 10)
    assert ev["lower"] < ev["mean"] < ev["upper"]


def _feed(ranker, sc, seed, upto=None):
    from collections import deque
    q = deque()
    outs = []
    for t, X, y, label, signal, bench in ST.generate(sc, seed):
        if upto is not None and t >= upto:
            break
        while q and q[0][0] + sc.horizon + 1 <= t:
            d, yd = q.popleft()
            ranker.feedback(str(d), yd, now=str(t))
        outs.append((t, X, y, bench, ranker.decide(str(t), [], X, bench, regime=label)))
        q.append((t, y))
    return outs


def test_cold_start_is_the_benchmark_and_learning_then_beats_it_on_a_planted_signal():
    sc = ST.Scenario("planted", [ST.Segment(260, 0, 0.25, "A")], bench_error=3.0)
    r = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
    outs = _feed(r, sc, 5)
    t0, X0, _, b0, o0 = outs[0]
    assert o0["state"] == "COLD_START" and o0["influence"] == 0.0
    assert o0["order"][:5].tolist() == np.argsort(-b0, kind="mergesort")[:5].tolist()
    s = r.summary(120)
    assert s["cohorts_learned"] > 200 and s["ic"]["adaptive"] > s["ic"]["benchmark"] + 0.05
    assert r.state in ("TRUST", "REDUCE")


def test_safety_stops_hand_control_to_the_benchmark_at_once():
    sc = ST.Scenario("planted", [ST.Segment(120, 0, 0.25, "A")])
    for ctx, expect in (({"data_integrity_failed": True}, "data-integrity"), ({"risk_limit_breach": "open risk above 5%"}, "risk-limit")):
        r = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
        _feed(r, sc, 2)
        assert r.state == "TRUST"
        X = np.random.default_rng(0).standard_normal((40, sc.dim))
        bench = np.arange(40.0)
        out = r.decide("fault", [], X, bench, context=ctx)
        assert r.state == SAFETY_STOP and expect in r.stop_reason and out["influence"] == 0.0
        assert out["order"][:5].tolist() == [39, 38, 37, 36, 35]
    r = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
    _feed(r, sc, 2)
    X = np.full((40, sc.dim), np.nan)
    X[:, 0] = 1.0
    assert r.decide("nan", [], X, np.arange(40.0))["influence"] == 0.0 and r.state == SAFETY_STOP


def test_a_reversal_is_detected_and_the_champion_is_replaced():
    sc = ST.Scenario("rev", [ST.Segment(250, 0, 0.3, "A"), ST.Segment(250, 1, 0.3, "B")], kind="reversal")
    r = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
    _feed(r, sc, 9)
    actions = [e["action"] for e in r.journal]
    breaks = [int(b) for b in r.breaks]
    assert any(250 <= b <= 330 for b in breaks), breaks
    assert "RELEARN" in actions and "REPLACE" in actions
    assert r.summary(100)["ic"]["final"] > 0.05                      # it ranks the reversed market correctly again


def test_state_round_trip_keeps_learning_and_decisions():
    sc = ST.Scenario("planted", [ST.Segment(150, 0, 0.25, "A")])
    r = AdaptiveRanker([f"x{i}" for i in range(sc.dim)], Config(horizon=sc.horizon))
    _feed(r, sc, 4)
    twin = AdaptiveRanker.from_state(json.loads(json.dumps(r.to_state())))
    X = np.random.default_rng(8).standard_normal((50, sc.dim))
    bench = np.random.default_rng(9).standard_normal(50)
    a, b = r.decide("x", [], X, bench), twin.decide("x", [], X, bench)
    assert a["order"].tolist() == b["order"].tolist() and a["state"] == b["state"] and twin.cohorts == r.cohorts
    assert sorted(twin.pending) == sorted(r.pending)


# ------------------------------------------------------------ strategy monitor --
def test_monitor_suspends_on_conclusive_losses_then_restores_on_fresh_shadow_days():
    m = StrategyMonitor(MonitorConfig())
    rng = np.random.default_rng(0)
    for i in range(45):
        m.feedback({"BREAKOUT": (-0.2 + 0.05 * rng.standard_normal(), 6), "QUIET": (0.05 + 0.05 * rng.standard_normal(), 6)}, now=f"d{i}")
    assert m.state("BREAKOUT") == SUSPEND and m.state("QUIET") == TRUST
    assert m.blocked(["BREAKOUT"]) and not m.blocked(["BREAKOUT", "QUIET"]) and not m.blocked([]) and not m.blocked(["NEW"])
    assert m.weight("BREAKOUT") == 0.0
    for i in range(45):
        m.feedback({"BREAKOUT": (0.1 + 0.05 * rng.standard_normal(), 6)}, now=f"e{i}")
    assert m.state("BREAKOUT") == TRUST
    actions = [e["action"] for e in m.journal if e["strategy"] == "BREAKOUT"]
    assert "SUSPEND" in actions and actions[-1] == "RESTORE"
    assert all(e["why"] for e in m.journal)


def test_monitor_reduces_before_it_suspends_and_retires_what_stays_broken():
    m = StrategyMonitor(MonitorConfig())
    rng = np.random.default_rng(1)
    for i in range(25):
        m.feedback({"S": (-0.05 + 0.6 * rng.standard_normal(), 4)}, now=f"d{i}")
    assert m.state("S") in (REDUCE, TRUST)
    for i in range(200):
        m.feedback({"S": (-0.3 + 0.05 * rng.standard_normal(), 4)}, now=f"f{i}")
    assert m.state("S") == RETIRED
    twin = StrategyMonitor.from_state(json.loads(json.dumps(m.to_state())))
    assert twin.state("S") == RETIRED and twin.summary()["counts"][RETIRED] == 1
    for i in range(70):
        twin.feedback({"S": (0.3 + 0.05 * rng.standard_normal(), 4)}, now=f"g{i}")
    assert twin.state("S") == RETIRED                                 # the losing shadow days after retirement still weigh
    for i in range(70):
        twin.feedback({"S": (0.3 + 0.05 * rng.standard_normal(), 4)}, now=f"h{i}")
    assert twin.state("S") == TRUST                                   # relearned on fresh winning shadow days


def test_monitor_ignores_days_without_signals():
    m = StrategyMonitor(MonitorConfig(min_signals=3))
    for i in range(60):
        m.feedback({"S": (-1.0, 1)}, now=f"d{i}")
    assert m.state("S") == TRUST and "S" not in m.book


# ---------------------------------------------------------------- synthetic lab --
def test_synthetic_streams_are_reproducible_and_carry_the_planted_correlation():
    sc = ST.library()["sudden_reversal"]
    a = [(t, float(y.sum())) for t, _, y, *_ in ST.generate(sc, 7)]
    b = [(t, float(y.sum())) for t, _, y, *_ in ST.generate(sc, 7)]
    c = [(t, float(y.sum())) for t, _, y, *_ in ST.generate(sc, 8)]
    assert a == b and a != c and sc.breaks() == [300] and len(a) == sc.sessions
    strong = ST.Scenario("s", [ST.Segment(200, 0, 0.5, "A")], n=200)
    ics = [np.corrcoef(sig, y)[0, 1] for _, _, y, _, sig, _ in ST.generate(strong, 1)]
    assert 0.4 < float(np.mean(ics)) < 0.6
    assert set(ST.library()) & set(ST.unseen()) == set()


# ---------------------------------------------------------------- policy study --
def test_vectorised_simulator_reproduces_the_production_rulebook_bar_for_bar():
    from core.evaluation_spec import simulate_trade
    from research.replay.policy_study import simulate
    rng = np.random.default_rng(42)
    n, nb = 3000, 10
    base = 100 * np.exp(np.cumsum(0.03 * rng.standard_normal((n, nb)), axis=1))
    O = base * (1 + 0.01 * rng.standard_normal((n, nb)))
    C = base * (1 + 0.01 * rng.standard_normal((n, nb)))
    H = np.maximum(O, C) * (1 + np.abs(0.01 * rng.standard_normal((n, nb))))
    L = np.minimum(O, C) * (1 - np.abs(0.01 * rng.standard_normal((n, nb))))
    for X in (O, H, L, C):
        X[rng.random((n, nb)) < 0.02] = np.nan                       # bars that cannot be traded
    entry = 100 * (1 + 0.02 * rng.random(n))
    stop = entry * (1 - 0.02 - 0.06 * rng.random(n))
    target = entry * (1 + 0.03 + 0.1 * rng.random(n))
    entry[:5] = -1.0                                                  # malformed plans never trade
    sim = simulate(entry, stop, target, O, H, L, C)
    for i in range(n):
        ref = simulate_trade(entry[i], stop[i], target[i], H[i], L[i], C[i], opens=O[i])
        assert bool(sim["filled"][i]) == bool(ref.filled), i
        if ref.filled:
            assert sim["fill"][i] == pytest.approx(ref.fill_price, abs=1e-12)
            assert sim["exit"][i] == pytest.approx(ref.exit_price, abs=1e-12)
            assert sim["fill_i"][i] == ref.entry_offset and sim["exit_i"][i] == ref.exit_offset


def test_limit_entry_rests_one_session_and_gets_no_target_credit_inside_the_fill_bar():
    from research.replay.policy_study import simulate
    O = np.array([[101.0, 100.0], [101.0, 100.0], [99.0, 100.0]])
    H = np.array([[120.0, 101.0], [102.0, 120.0], [120.0, 101.0]])
    L = np.array([[99.5, 99.0], [100.5, 95.0], [98.5, 99.0]])
    C = np.array([[100.0, 100.0], [101.0, 100.0], [100.0, 100.0]])
    limit = np.array([100.0, 100.0, 100.0])
    stop, target = np.array([95.0] * 3), np.array([110.0] * 3)
    s = simulate(limit, stop, target, O, H, L, C, be_pct=None, limit=limit, horizon=2)
    assert s["filled"].tolist() == [True, False, True]               # the second never traded down to the limit on day one
    assert s["fill"][0] == 100.0 and s["exit"][0] == 100.0            # filled inside the bar: its 120 high earns nothing
    assert s["fill"][2] == 99.0 and s["exit"][2] == 110.0             # filled at the open: the whole bar counts


def test_settle_sizes_by_risk_caps_the_name_and_charges_costs():
    from research.replay.policy_study import settle
    sim = {"filled": np.array([True, True, False]), "fill": np.array([100.0, 100.0, np.nan]), "exit": np.array([110.0, 101.0, np.nan]),
           "fill_i": np.array([0, 0, -1]), "exit_i": np.array([3, 3, -1])}
    out = settle(sim, np.array([95.0, 99.9, 90.0]), 0.3)
    assert out["y"][0] == pytest.approx((10_000 * 10 - 10_000 * 100 * 0.003) / 50_000)       # capped at Rs 10 lakh in the name
    assert out["capital"][1] == pytest.approx(1_000_000.0) and out["y"][2] == 0.0
    assert settle(sim, np.array([95.0, 99.9, 90.0]), 0.3, min_risk=0.005)["take"].tolist() == [True, False, False]


# ------------------------------------------------------------- prediction engine --
def test_walk_forward_is_purged_and_calibration_sits_inside_training():
    from research.replay import predict as PR
    days = pd.bdate_range("2017-02-01", "2025-10-16")
    df = pd.DataFrame({"date": np.repeat(days, 2), "symbol": ["A", "B"] * len(days)})
    sessions = pd.DatetimeIndex(df["date"].unique()).sort_values()
    seen = 0
    for year, fit, cal, train, test in PR.splits(df):
        seen += 1
        first_test = df["date"][test].min()
        gap = int(sessions.searchsorted(first_test) - sessions.searchsorted(df["date"][train].max()))
        assert gap > PR.EMBARGO and not (train & test).any()
        assert not (fit & cal).any() and (fit | cal)[train].sum() <= train.sum() and not ((fit | cal) & ~train).any()
        assert int(sessions.searchsorted(df["date"][cal].min()) - sessions.searchsorted(df["date"][fit].max())) > PR.EMBARGO
        assert set(pd.DatetimeIndex(df["date"][test]).year) == {year}
    assert seen == len(PR.YEARS)


def test_top_mask_takes_five_eligible_names_a_session():
    from research.replay.predict import top_mask
    date = np.repeat(np.arange(3), 20)
    score = np.tile(np.arange(20.0), 3)
    elig = np.ones(60, dtype=bool)
    elig[15:20] = False
    m = top_mask(score, date, elig)
    assert m.sum() == 15 and m[10:15].all() and not m[15:20].any() and m[35:40].all()


def test_verdicts_show_a_probability_only_when_it_is_earned():
    from research.replay.predict import verdicts
    top = lambda mean, t, vs, rupees: {"mean": mean, "t": t, "vs_equal_weight": {"t": vs}, "portfolio": {"rupees_per_year": rupees}}  # noqa: E731
    lad = {"adopted": False}
    rep = {"top_five_r_per_slot": {"equal_weight": top(0, 0, 0, 0), "production": top(-0.02, -1.7, 0.3, -1e6), "ridge": top(0.03, 2.5, 4.0, -1e5),
                                   "boosting": top(0.05, 3.0, 4.0, 2e5)},
           "model_ladder": {"ridge_over_production": {"adopted": True}, "tree_ensemble_over_ridge": lad, "boosting_over_ridge": lad, "ranker_over_ridge": lad},
           "probabilities": {"fill": {"logistic": {"brier_skill": 0.3, "skill_t": 30, "calibration_gap": 0.01}, "boosting": {"brier_skill": 0.33, "skill_t": 36, "calibration_gap": 0.01}},
                             "profit": {"logistic": {"brier_skill": -0.005, "skill_t": -2, "calibration_gap": 0.03}, "boosting": {"brier_skill": -0.01, "skill_t": -2, "calibration_gap": 0.04}}}}
    v = verdicts(rep)
    assert v["ranking_model_selected"] == "ridge" and v["probability_shown_on_desk"]["fill"]["shown"] is True
    assert v["probability_shown_on_desk"]["profit"]["shown"] is False
    assert v["useful_after_costs"]["ridge"]["useful"] is False        # positive per slot but not on the capacity-limited account
    assert v["useful_after_costs"]["boosting"]["useful"] is True and v["any_model_profitable_after_costs"] is True


# ------------------------------------------------------------------- diagnosis --
def _replay_frame(days=90, n=30, seed=0):
    from research.replay import dataset as DS
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=days)
    rows = []
    for d in idx:
        for j in range(n):
            entry = 100.0
            stop = 100.0 - rng.uniform(3, 8)
            filled = rng.random() < 0.7
            r = rng.normal(-0.02, 1.0)
            row = {"date": d, "symbol": f"S{j:02d}", "entry": entry, "stop": stop, "target": 112.0, "risk_frac": (entry - stop) / entry,
                   "fwd10": rng.normal(0.008, 0.05), "universe_fwd10": 0.007, "desk_eligible": 1.0, "desk_score": rng.uniform(20, 90),
                   "edge_gated": bool(rng.random() < 0.4), "verdict": "WATCH", "regime": "UP_CALM" if d.month % 2 else "DOWN_VOLATILE",
                   "breadth": 0.5, "signal_age": int(rng.integers(1, 20)), "run_up_5": rng.normal(0.02, 0.05), "gap_next": 0.003,
                   "bs_filled": float(filled), "bs_r": r if filled else np.nan, "bs_net_r": r - 0.05 if filled else np.nan,
                   "bs_eff_r": r - 0.05 if filled else np.nan, "bs_y": r - 0.05 if filled else 0.0, "bs_outcome": "LOSS" if filled and r < 0 else "WIN" if filled else "NO_FILL",
                   "bs_fill_off": 0 if filled else -1, "bs_exit_off": int(rng.integers(1, 9)) if filled else -1, "bs_capital": 800_000.0 if filled else np.nan,
                   "no_filled": 1.0, "no_r": r, "no_y": r - 0.05, "no_eff_r": r - 0.05, "no_fill": 100.5, "cl_filled": 1.0, "cl_y": r, "cl_eff_r": r, "cl_fill": 99.5,
                   "mfe_r": abs(r) + 0.5, "mae_r": -abs(r) - 0.2, "fill_vs_close": 0.02, "hold_to_horizon_r": r + 0.03}
            for s in DS.SIGNALS:
                row[f"sig_{s}"] = float(rng.random() < 0.2)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["risk_frac_no"] = (df["no_fill"] - df["stop"]) / df["no_fill"]
    df["risk_frac_cl"] = (df["cl_fill"] - df["stop"]) / df["cl_fill"]
    df["risk_ok_no"] = True
    return df


def test_waterfall_steps_add_up_to_the_lane_result_and_caps_bind():
    from research.replay import dataset as DS
    from research.replay import diagnosis as D
    df = _replay_frame()
    top = pd.concat([DS.production_top(g) for _, g in df.groupby("date", sort=True)], ignore_index=True)
    assert len(top) == 90 * 5 and top.groupby("date")["_ready"].apply(lambda s: s.is_monotonic_decreasing).all()
    wf = D.waterfall(df, top)
    assert sum(v["mean"] for v in wf["effects_r_per_slot"].values()) == pytest.approx(wf["total_r_per_slot"], abs=1e-9)
    pf = D.portfolio(top)
    assert pf["trades"] + pf["skipped_by_caps"]["trades"] == int(top["bs_filled"].sum())
    assert pf["skipped_by_caps"]["book_full"]["trades"] + pf["skipped_by_caps"]["name_already_open"]["trades"] == pf["skipped_by_caps"]["trades"]
    one = D.portfolio(top, max_open_risk_slots=1)
    assert one["trades"] < pf["trades"]


# ------------------------------------------------------------ integrated replay --
def test_integrated_pass_learns_in_date_order_and_recovers_from_injected_failures(monkeypatch):
    from research.replay import dataset as DS
    from research.replay import integrated as IR
    df = _replay_frame(days=140, n=40, seed=4)
    for f in IR.FEATURES:
        if f not in df:
            df[f] = np.random.default_rng(abs(hash(f)) % 2**32).standard_normal(len(df))
    days = sorted(df["date"].unique())
    monkeypatch.setattr(IR, "FAULTS", {str(days[60])[:10]: "process_crash", str(days[75])[:10]: "data_integrity_failure",
                                       str(days[90])[:10]: "outcomes_delayed_15_sessions", str(days[110])[:10]: "storage_outage_3_sessions"})
    X = DS.rank_features(df, IR.FEATURES)
    bench = df["desk_score"].to_numpy(dtype=float)
    clean = IR.run_pass(df, X, bench, faults=False)
    faulty = IR.run_pass(df, X, bench, faults=True)
    assert len(clean["picks"]["adaptive"]) == 140 and all(len(p) == 5 for p in clean["picks"]["benchmark"])
    assert clean["states"][0] == "COLD_START" and clean["ranker"]["cohorts_learned"] == 140 - 11
    by = {f["fault"]: f for f in faulty["faults"]}
    assert by["process_crash"]["same_top_five_as_uninterrupted"] is True and by["process_crash"]["cohorts_learned_kept"] > 0
    assert "SAFETY_STOP" in by["data_integrity_failure"]["handled"]
    assert by["storage_outage_3_sessions"]["sessions_replayed"] == 3
    assert by["storage_outage_3_sessions"]["pending_cohorts_after"] == by["storage_outage_3_sessions"]["pending_cohorts_before"]
    assert by["storage_outage_3_sessions"]["cohorts_learned"] == 113 - 11   # no settled cohort was lost with the stale checkpoint
    assert faulty["ranker"]["cohorts_learned"] == 140 - 11              # late outcomes were still all delivered, in order
    assert len(faulty["monitor"]["strategies"]) == len(clean["monitor"]["strategies"])
    assert any(e["action"] == "SAFETY_STOP" for e in faulty["events"])
