"""Participation governor invariants (PR-2026-12-26-PARTICIPATION-GOVERNOR). Network-free, synthetic data only."""
from __future__ import annotations

import ast
import inspect
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from product import participation as P
from product import trade_contract as TC


# -- synthetic helpers -----------------------------------------------------------------------------------------------
def make_frames(mkt: np.ndarray, *, names: int = 30, seed: int = 7, idio: float = 0.012, drift: np.ndarray | None = None):
    """Daily bars for ``names`` names: beta 1 x market + idiosyncratic noise (+ optional per-name drift)."""
    rng = np.random.default_rng(seed)
    T = len(mkt)
    days = pd.bdate_range("2031-01-01", periods=T)
    r = mkt[:, None] + idio * rng.standard_normal((T, names))
    if drift is not None:
        r = r + drift[:, None] if drift.ndim == 1 else r + drift
    close = 100.0 * np.exp(np.cumsum(r, axis=0))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(0.002 * rng.standard_normal((T, names)))
    high = np.maximum(open_, close) * (1 + np.abs(0.006 * rng.standard_normal((T, names))))
    low = np.minimum(open_, close) * (1 - np.abs(0.006 * rng.standard_normal((T, names))))
    vol = 1e5 * np.exp(0.3 * rng.standard_normal((T, names))) * (1 + 15 * np.abs(r))
    frames = {}
    for j in range(names):
        frames[f"N{j:02d}"] = pd.DataFrame({"open": open_[:, j], "high": high[:, j], "low": low[:, j],
                                            "close": close[:, j], "volume": vol[:, j]}, index=days)
    return frames, [str(d.date()) for d in days]


def plans_for(cut: dict, k: int = 5):
    """A simple momentum buy-stop baseline: top-k 20-day movers, entry 0.2% above the high, 1.5-range stop, 2R."""
    mom = sorted(cut, key=lambda s: -(cut[s]["close"].iloc[-1] / cut[s]["close"].iloc[-21]))[:k]
    out = []
    for s in mom:
        f = cut[s]
        rng_ = float((f["high"] - f["low"]).iloc[-14:].mean())
        e = float(f["high"].iloc[-1]) * 1.002
        st = e - 1.5 * rng_
        out.append({"symbol": s, "entry": e, "stop": st, "target": e + 2 * (e - st)})
    return out


def drive(frames, days, start: int, n: int, cfg=None, plans=plans_for):
    g = P.Governor(cfg)
    out = []
    for i in range(start, start + n):
        cut = {s: f.iloc[: i + 1] for s, f in frames.items()}
        out.append(g.observe(days[i], plans(cut), list(cut), lambda s, cut=cut: cut[s]))
    return g, out


# -- hard rule: a relative verdict never authorises --------------------------------------------------------------------
RELATIVE = ("TRUST", "REDUCE", "COLD_START", "SAFETY_STOP", "ROLLBACK", None, "", "anything")


def _decision(state, gate):
    return {"state": state, "multiplier": P.EXPOSURE[state], "gate": {"verdict": gate}}


def test_trust_never_authorises_by_itself():
    assert P.authorise(None, "TRUST") is False
    assert P.authorise({}, "TRUST") is False
    for gate in (P.PASS, P.INCONCLUSIVE, P.INSUFFICIENT, P.WEAK, P.FAIL):
        assert P.authorise(_decision(P.ABSTAIN, gate), "TRUST") is False
    for state in P.STATES:
        assert P.authorise(_decision(state, P.FAIL), "TRUST") is False
    # the relative verdict never changes the answer, for any decision
    for state in P.STATES:
        for gate in (P.PASS, P.INCONCLUSIVE, P.INSUFFICIENT, P.WEAK, P.FAIL):
            answers = {P.authorise(_decision(state, gate), v) for v in RELATIVE}
            assert len(answers) == 1


def test_unknown_gate_or_state_is_not_permission():
    assert P.authorise({"state": "NORMAL", "multiplier": 1.0, "gate": {}}) is False
    assert P.authorise({"state": "BOLD", "multiplier": 1.0, "gate": {"verdict": P.PASS}}) is False


# -- absolute gate -----------------------------------------------------------------------------------------------------
def test_insufficient_evidence_is_never_positive():
    assert P.absolute_gate([])["verdict"] == P.INSUFFICIENT
    great = [(a, 2.0) for a in range(11)]                       # 11 winning trades: below the minimum
    assert P.absolute_gate(great)["verdict"] == P.INSUFFICIENT
    one_day = [(3, 1.5)] * 40                                   # 40 trades, one session: one cluster
    g = P.absolute_gate(one_day)
    assert g["verdict"] == P.INSUFFICIENT and g["n_eff"] == pytest.approx(1.0)
    assert P.GATE_CAP[P.INSUFFICIENT] != P.NORMAL and P.GATE_CAP[P.INCONCLUSIVE] != P.NORMAL


def test_gate_verdicts():
    rng = np.random.default_rng(1)
    good = [(a, float(x)) for a in range(30) for x in 0.6 + 0.5 * rng.standard_normal(2)]
    assert P.absolute_gate(good)["verdict"] == P.PASS
    bad = [(a, float(x)) for a in range(30) for x in -0.6 + 0.5 * rng.standard_normal(2)]
    assert P.absolute_gate(bad)["verdict"] == P.FAIL
    weak = [(a, (-0.05 if a % 2 else 0.0) + 0.9 * (1 if a % 3 == 0 else -1) * 0.4) for a in range(30) for _ in range(2)]
    g = P.absolute_gate(weak)
    assert g["mean_r"] <= 0 and g["verdict"] in (P.WEAK, P.FAIL)
    noisy = [(a, float(x)) for a in range(14) for x in 0.05 + 1.0 * rng.standard_normal(1)]
    assert P.absolute_gate(noisy)["verdict"] in (P.INCONCLUSIVE, P.WEAK, P.FAIL)
    gaps = [(a, 0.6) for a in range(20)] + [(a, -3.0) for a in range(20, 26)]   # wins but gap losses beyond the stop
    assert P.absolute_gate(gaps)["verdict"] == P.FAIL


def test_gate_decay_and_deterioration():
    # old sessions were good, recent ones are bad: the decay weighting and the trend test keep it from PASS
    rows = [(a, 0.8) for a in range(20, 60) for _ in range(2)] + [(a, -0.6) for a in range(0, 20) for _ in range(2)]
    g = P.absolute_gate(rows)
    assert g["verdict"] != P.PASS
    assert g["trend_t"] is not None and g["trend_t"] < 0


# -- state machine: hysteresis, dwell, recovery -------------------------------------------------------------------------
def _bare(state=P.REDUCED, cfg=None):
    g = P.Governor(cfg)
    g.st["state"] = state
    return g


def test_downgrade_is_immediate_upgrade_needs_dwell_and_confirmation():
    g = _bare(P.REDUCED)
    gate = {"verdict": P.PASS}
    s, why = g._transition(P.REDUCED, P.ABSTAIN, P.ABSTAIN, gate, "2031-01-01")
    assert s == P.ABSTAIN and why.startswith("R1")
    g = _bare(P.REDUCED)
    seq = []
    for i in range(10):
        s, _ = g._transition(g.state, P.NORMAL, P.NORMAL, gate, f"2031-02-{i + 1:02d}")
        seq.append(s)
    first_up = seq.index(P.NORMAL)
    assert first_up + 1 >= g.cfg.min_dwell_sessions and first_up + 1 >= g.cfg.upgrade_confirm_sessions


def test_upgrades_are_one_step():
    g = _bare(P.ABSTAIN)
    g.st["low_since"] = "2031-01-01"
    g.st["plans"] = [{"session": "2031-01-02", "symbol": f"X{i}", "plan": [10, 9, 12], "status": P.DETERMINED,
                      "r": 1.0, "filled": True, "age": 3, } for i in range(6)]
    for j, p in enumerate(g.st["plans"]):
        p["session"] = f"2031-01-0{2 + j % 3}"
    states = []
    for i in range(12):
        s, _ = g._transition(g.state, P.NORMAL, P.NORMAL, {"verdict": P.PASS}, f"2031-03-{i + 1:02d}")
        states.append(s)
    jumps = [P.LEVEL[b] - P.LEVEL[a] for a, b in zip([P.ABSTAIN] + states[:-1], states)]
    assert max(jumps) == 1


def test_flapping_targets_switch_rarely():
    g = _bare(P.REDUCED)
    gate = {"verdict": P.PASS}
    switches, prev = 0, g.state
    for i in range(60):
        tgt = P.NORMAL if i % 2 == 0 else P.DEFENSIVE
        up = P.NORMAL if i % 2 == 0 else P.DEFENSIVE
        s, _ = g._transition(g.state, tgt, up, gate, f"2031-04-{i % 28 + 1:02d}")
        switches += s != prev
        prev = s
    # alternating targets every session: confirmation (2 consecutive) is never met, so it never climbs back
    assert switches <= 2


def test_recovery_requires_shadow_evidence_not_time():
    g = _bare(P.DEFENSIVE)
    g.st["low_since"] = "2031-01-01"
    for i in range(30):                                       # 30 sessions of perfect targets, no shadow evidence
        s, why = g._transition(g.state, P.NORMAL, P.NORMAL, {"verdict": P.PASS}, f"2031-05-{i % 28 + 1:02d}")
        assert s == P.DEFENSIVE
    assert why.startswith("R3")
    # negative shadow evidence: still no recovery
    g.st["plans"] = [{"session": f"2031-01-0{2 + i % 3}", "symbol": f"S{i}", "plan": [10, 9, 12], "status": P.OPEN,
                      "r": -0.4, "filled": True, "age": 2} for i in range(8)]
    s, why = g._transition(g.state, P.NORMAL, P.NORMAL, {"verdict": P.PASS}, "2031-06-01")
    assert s == P.DEFENSIVE and why.startswith("R3")
    # positive shadow evidence over enough sessions: recovers one step
    for p in g.st["plans"]:
        p["r"] = 0.5
    s, why = g._transition(g.state, P.NORMAL, P.NORMAL, {"verdict": P.PASS}, "2031-06-02")
    assert s == P.REDUCED and why.startswith("R2 upgrade")


def test_gate_fail_blocks_upgrade_even_with_evidence():
    g = _bare(P.DEFENSIVE)
    g.st["low_since"] = "2031-01-01"
    g.st["plans"] = [{"session": f"2031-01-0{2 + i % 3}", "symbol": f"S{i}", "plan": [10, 9, 12], "status": P.OPEN,
                      "r": 0.5, "filled": True, "age": 2} for i in range(8)]
    for i in range(10):
        s, why = g._transition(g.state, P.NORMAL, P.NORMAL, {"verdict": P.FAIL}, f"2031-07-{i + 1:02d}")
    assert s == P.DEFENSIVE and "FAIL" in why


# -- no access to truth; determinism -----------------------------------------------------------------------------------
def test_governor_never_receives_or_imports_simulator_truth():
    params = list(inspect.signature(P.Governor.observe).parameters)
    assert params == ["self", "session", "plans", "universe", "history"]
    g = P.Governor()
    with pytest.raises(TypeError):
        g.observe("2031-01-01", [], [], lambda s: None, regime="month_random")      # noqa
    src = Path(P.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("research")
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("research") for a in node.names)
    for word in ("planted", "latent", "truth[", "scenario", "strength("):
        assert word not in src.split('"""', 2)[2], word                                # outside the docstring


def test_deterministic_and_idempotent():
    rng = np.random.default_rng(3)
    frames, days = make_frames(0.0005 + 0.008 * rng.standard_normal(200))
    g1, d1 = drive(frames, days, 170, 20)
    g2, d2 = drive(frames, days, 170, 20)
    assert json.dumps(g1.snapshot(), sort_keys=True) == json.dumps(g2.snapshot(), sort_keys=True)
    cut = {s: f.iloc[: 190] for s, f in frames.items()}
    again = g1.observe(days[189], plans_for(cut), list(cut), lambda s: cut[s])
    assert again["reason"] == "ALREADY_OBSERVED"
    assert json.dumps(g1.snapshot(), sort_keys=True) == json.dumps(g2.snapshot(), sort_keys=True)
    with pytest.raises(ValueError):
        g1.observe(days[100], [], list(cut), lambda s: cut[s])


def test_state_round_trip_and_parameter_identity():
    rng = np.random.default_rng(4)
    frames, days = make_frames(0.008 * rng.standard_normal(190))
    g, _ = drive(frames, days, 170, 8)
    snap = g.snapshot()
    g2 = P.Governor(None, snap)
    assert g2.state == g.state
    with pytest.raises(ValueError):
        P.Governor(P.GovernorConfig(min_dwell_sessions=5), snap)       # another parameter set never reuses a state


def test_fresh_governor_cannot_reach_normal_without_matured_evidence():
    rng = np.random.default_rng(5)
    frames, days = make_frames(0.003 + 0.006 * rng.standard_normal(200))      # a strongly rising, healthy tape

    def no_fill(cut):                                                          # plans that can never fill
        return [{"symbol": s, "entry": float(cut[s]["high"].iloc[-1]) * 3, "stop": float(cut[s]["close"].iloc[-1]),
                 "target": float(cut[s]["high"].iloc[-1]) * 4} for s in list(cut)[:5]]
    g, out = drive(frames, days, 160, 40, plans=no_fill)
    assert all(d["gate"]["verdict"] == P.INSUFFICIENT for d in out)
    # NORMAL without gate evidence only where the OBSERVED market evidence alone is strong; otherwise at most REDUCED
    for d in out:
        if d["state"] == P.NORMAL:
            assert d["market_score"] >= g.cfg.unknown_gate_normal_score
    neutral = replace(P.GovernorConfig(), unknown_gate_normal_score=99)          # market evidence never enough
    _g, out2 = drive(frames, days, 160, 40, cfg=neutral, plans=no_fill)
    assert all(P.LEVEL[d["state"]] <= P.LEVEL[P.REDUCED] for d in out2)
    assert P.gate_cap(P.INSUFFICIENT, 1, P.GovernorConfig()) == P.REDUCED


def test_broken_history_is_not_permission():
    g = P.Governor()

    def broken(_s):
        raise OSError("price store unreachable")
    d = g.observe("2031-06-01", [{"symbol": "A", "entry": 10, "stop": 9, "target": 12}], ["A", "B"], broken)
    assert d["state"] in (P.REDUCED, P.DEFENSIVE, P.ABSTAIN) and d["multiplier"] <= 0.5
    assert d["gate"]["verdict"] == P.INSUFFICIENT


# -- shadow settlement under the executable contract --------------------------------------------------------------------
def _bars(rows):
    return {k: [r[i] for r in rows] for i, k in enumerate(("open", "high", "low", "close"))}


def test_early_stop_is_identical_to_full_settlement():
    c = TC.PAPER_PRODUCTION_EOD
    plan = (100.0, 95.0, 110.0)
    rows = [(99.9, 100.2, 99.5, 100.1), (100.0, 100.5, 94.0, 94.5)] + [(94.5, 95.0, 94.0, 94.5)] * 12
    status, o = P.settle_shadow(c, plan, _bars(rows[:3]), 3)
    full = TC.settle(c, plan, _bars(rows))
    assert status == P.DETERMINED and o.status == TC.STOP
    assert o.r == pytest.approx(full.r) and o.contract_id == c.contract_id


def test_open_position_is_marked_not_settled():
    c = TC.PAPER_PRODUCTION_EOD
    plan = (100.0, 95.0, 110.0)
    rows = [(99.9, 100.05, 99.5, 100.0), (100.0, 101.0, 99.8, 101.0), (101, 102, 100.5, 102)]
    status, o = P.settle_shadow(c, plan, _bars(rows), 3)
    assert status == P.OPEN and o.filled and o.status == TC.TIME
    assert o.r == pytest.approx(((102 - o.fill_price) - o.fill_price * c.cost_round_trip_pct / 100) / (o.fill_price - 95))


def test_no_fill_is_determined_zero_and_never_counts_as_trade():
    c = TC.PAPER_PRODUCTION_EOD
    status, o = P.settle_shadow(c, (100.0, 95.0, 110.0), _bars([(98, 99, 97, 98.5), (98, 99, 97, 98)]), 2)
    assert status == P.DETERMINED and not o.filled and o.r == 0.0


def test_full_contract_matures():
    c = TC.PAPER_PRODUCTION_EOD
    rows = [(99.9, 100.05, 99.5, 100.0)] + [(100.0, 100.4, 99.6, 100.0)] * 12
    status, o = P.settle_shadow(c, (100.0, 95.0, 110.0), _bars(rows), len(rows))
    assert status == P.MATURED and o.status == TC.TIME


# -- change detection: calibration and synthetic regime streams --------------------------------------------------------
def test_declared_calibration_reproduces():
    got = P.calibrate(paths=1500, horizon=1500)
    for name, decl in P.DETECTOR_CALIBRATION.items():
        assert got[name]["arl0_mean"] == pytest.approx(decl["arl0_mean"], rel=0.15), name


def test_outcome_cusum_detects_a_downward_shift():
    c = P.GovernorConfig()
    rng = np.random.default_rng(11)
    s, alarms_in, t_alarm = 0.0, 0, None
    for x in 0.3 + rng.standard_normal(300):                     # in control (profitable) stream
        s = P.cusum_down(s, x, mu0=c.outcome_in_control_r, sd=1.0, k=c.outcome_cusum_k)
        if s > c.outcome_cusum_h:
            alarms_in, s = alarms_in + 1, 0.0
    assert alarms_in <= 1
    s = 0.0
    for t, x in enumerate(-0.5 + rng.standard_normal(300)):      # losing stream (the reversal month's -0.47R)
        s = P.cusum_down(s, x, mu0=c.outcome_in_control_r, sd=1.0, k=c.outcome_cusum_k)
        if s > c.outcome_cusum_h:
            t_alarm = t
            break
    assert t_alarm is not None and t_alarm < 60


def test_crash_triggers_variance_alarm_and_downgrade():
    rng = np.random.default_rng(12)
    mkt = 0.0005 + 0.008 * rng.standard_normal(210)
    mkt[185] = -0.07                                             # a crash session
    mkt[186:200] *= 2.2
    frames, days = make_frames(mkt)
    g, out = drive(frames, days, 175, 20)
    crash = 185 - 175
    assert "market_var_up" in out[crash]["detectors"]["alarms"]
    assert P.LEVEL[out[crash]["state"]] <= P.LEVEL[P.DEFENSIVE]
    # (false alarms on calm sessions are governed by the declared ARL0, tested in test_declared_calibration_reproduces)


def test_losing_regime_ends_below_normal_and_profitable_regime_is_not_abstained():
    rng = np.random.default_rng(13)
    T = 240
    mkt_bad = 0.0003 + 0.008 * rng.standard_normal(T)
    mkt_bad[180:] += -0.004                                      # a persistent sell-off after session 180
    frames, days = make_frames(mkt_bad, seed=21)
    _g, bad = drive(frames, days, 170, 60)
    assert P.LEVEL[bad[-1]["state"]] <= P.LEVEL[P.DEFENSIVE]
    mkt_good = 0.002 + 0.007 * rng.standard_normal(T)
    frames, days = make_frames(mkt_good, seed=22)
    _g, good = drive(frames, days, 170, 60)
    assert sum(d["multiplier"] > 0 for d in good) >= 0.75 * len(good)
    assert any(d["state"] == P.NORMAL for d in good)
    mean = lambda xs: sum(d["multiplier"] for d in xs) / len(xs)            # noqa: E731
    assert mean(good) > mean(bad[10:]) + 0.2


# -- production integration (opt-in) -----------------------------------------------------------------------------------
def test_flag_off_means_production_unchanged(monkeypatch, tmp_path):
    monkeypatch.delenv(P.FLAG, raising=False)
    assert P.enabled() is False
    assert P.risk_multiplier("2031-01-01", base=tmp_path) == 1.0
    assert P.on_scan({"provenance": {"market_session_date": "2031-01-01"}}, base=tmp_path) == {"enabled": False}
    from product import paper_autopilot as AP
    assert AP._participation_multiplier("2031-01-01") == 1.0
    card = {"exploration_risk_pct": 0.5}
    assert AP._risk_pct_for(card) == 0.5 and AP._risk_pct_for({}) == AP.DEFAULT_RISK_PCT


def test_flag_on_multiplier_from_saved_decision(monkeypatch, tmp_path):
    monkeypatch.setenv(P.FLAG, "1")
    assert P.risk_multiplier("2031-01-05", base=tmp_path) == P.EXPOSURE[P.REDUCED]       # nothing saved: not full
    g = P.Governor()
    g.st["timeline"].append(_decision(P.NORMAL, P.PASS) | {"session": "2031-01-02"})
    P.save(g, tmp_path)
    assert P.risk_multiplier("2031-01-05", base=tmp_path) == 1.0
    assert P.risk_multiplier("2031-01-20", base=tmp_path) == P.EXPOSURE[P.REDUCED]       # stale: at most REDUCED
    g.st["timeline"].append(_decision(P.ABSTAIN, P.FAIL) | {"session": "2031-01-03"})
    P.save(g, tmp_path)
    assert P.risk_multiplier("2031-01-05", base=tmp_path) == 0.0
    assert P.risk_multiplier("2031-01-20", base=tmp_path) == 0.0


def test_autopilot_multiplier_only_scales_down():
    from product import paper_autopilot as AP
    tok = AP._PARTICIPATION_MULTIPLIER.set(0.25)
    try:
        assert AP._risk_pct_for({}) == pytest.approx(AP.DEFAULT_RISK_PCT * 0.25)
        assert AP._risk_pct_for({"exploration_risk_pct": 0.5}) == pytest.approx(0.125)
    finally:
        AP._PARTICIPATION_MULTIPLIER.reset(tok)
    tok = AP._PARTICIPATION_MULTIPLIER.set(3.0)
    try:
        assert AP._risk_pct_for({}) == AP.DEFAULT_RISK_PCT
    finally:
        AP._PARTICIPATION_MULTIPLIER.reset(tok)
    from product.restriction_taxonomy import EXPERIMENTAL_ASSUMPTION, classify
    assert classify(AP.PARTICIPATION_ABSTAIN) == EXPERIMENTAL_ASSUMPTION


def test_ablation_config_and_identity():
    c = P.GovernorConfig()
    for fam in P.FAMILIES:
        a = c.ablate(fam)
        assert not a.on(fam) and a.config_hash != c.config_hash
    with pytest.raises(ValueError):
        P.GovernorConfig(disabled=("vibes",))
    v = P.market_votes({"breadth_above50": 0.9, "trend_z": 3.0}, {}, c.ablate("breadth"))
    assert v["breadth"] == 0 and v["trend"] == 1


# -- acceptance-harness adapter ----------------------------------------------------------------------------------------
def _obs(frames, days, i, prev=None):
    from types import MappingProxyType
    from research.synth_lab.participation_eval import Observation, OrderView
    cut = {s: f.iloc[max(0, i - 299): i + 1] for s, f in frames.items()}
    bars = MappingProxyType({s: f[["open", "high", "low", "close", "volume"]].to_numpy() for s, f in cut.items()})
    orders = tuple(OrderView(p["symbol"], p["entry"], p["stop"], p["target"]) for p in plans_for(cut))
    recs = tuple({"symbol": p.symbol, "entry": p.entry, "stop": p.stop, "target": p.target} for p in orders)
    return Observation(session_index=i, session=days[i], symbols=tuple(sorted(cut)),
                       columns=("open", "high", "low", "close", "volume"), dates=tuple(days[max(0, i - 299): i + 1]),
                       bars=bars, scan_records=recs, proposed_orders=orders, learner_state="TRUST", own_trades=(),
                       shadow_outcomes=(), equity=(), open_positions=0, open_risk_pct=0.0, previous=prev)


@pytest.mark.parametrize("cls", ["GovernorPolicy", "GovernorEligible", "Without_outcomes"])
def test_harness_adapter_valid_deterministic_idempotent_and_audited(cls):
    from research.synth_lab import participation_governor_policy as GP
    from research.synth_lab.participation_eval import RunInfo, audit_policy_source, validate
    rng = np.random.default_rng(8)
    frames, days = make_frames(0.0005 + 0.008 * rng.standard_normal(200))
    runs = []
    for _ in range(2):
        pol = getattr(GP, cls)()
        pol.reset(RunInfo(tuple(sorted(frames)), 1e7, 0.5, 8, "PAPER_PRODUCTION_EOD"))
        ds = []
        for i in range(175, 190):
            o = _obs(frames, days, i)
            d = pol.decide(o)
            assert validate(d) == [] and d.probability is None
            assert pol.decide(o) == d                                       # repeated observation: same answer
            ds.append(d)
        runs.append(ds)
    assert runs[0] == runs[1]
    assert audit_policy_source(f"research.synth_lab.participation_governor_policy:{cls}") == []
