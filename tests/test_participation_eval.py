"""PR-2026-12-26-PARTICIPATION-ACCEPTANCE harness (synthetic, small, network-free)."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from research.synth_lab import market as M
from research.synth_lab import participation_eval as PE
from research.synth_lab import participation_scenarios as PS

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/preregistration_participation_acceptance_2026-12-26.md"


# ------------------------------------------------------------------------------------------------------------ fixtures
def _market(family="predictable", seed=52600, sessions=30):
    real = PS.realise(PS.BY_NAME[family], seed, sessions=sessions)
    return real, PS.build(real)


def _fake_gen(mk, n, *, k=4):
    """Past-only order source (stands in for the production scanner in fast tests)."""
    C, H = PE._matrix(mk, "close"), PE._matrix(mk, "high")
    names = sorted(mk.frames)
    sessions = []
    for e in range(n):
        i = mk.first_eval + e
        ret = C[i] / C[i - 20] - 1.0
        order = np.argsort(-ret, kind="mergesort")[:10]
        plans = [[names[j], float(H[i, j] * 1.001), float(C[i, j] * 0.95), float(H[i, j] * 1.001 * 1.10)] for j in order]
        sessions.append({"e": e, "session": str(mk.days[i].date()), "fault": None,
                         "records": [{"symbol": p[0], "entry": p[1], "stop": p[2], "target": p[3]} for p in plans],
                         "plans": plans, "orders": plans[:k], "state": "COLD_START"})
    return {"sessions": sessions, "violations": [], "shadow": PE.shadow_outcomes(mk, sessions)}


class Half:
    def decide(self, obs):
        return PE.Decision("REDUCED", 0.5)


class Invalid:
    def decide(self, obs):
        return PE.Decision("NORMAL", 0.3)


class Boom:
    def decide(self, obs):
        raise RuntimeError("bad")


class TriesIO:
    def decide(self, obs):
        open("/etc/hosts").read()
        return PE.Decision("NORMAL", 1.0)


class Counter:
    """Not idempotent: changes its answer on every call."""
    def __init__(self):
        self.n = 0

    def decide(self, obs):
        self.n += 1
        return PE.Decision("NORMAL", 1.0) if self.n % 2 else PE.Decision("REDUCED", 0.5)


class Recorder:
    def __init__(self):
        self.seen = []

    def decide(self, obs):
        self.seen.append(obs)
        return PE.Decision("NORMAL", 1.0)


# ------------------------------------------------------------------------------------------------------------ scenarios
@pytest.mark.parametrize("name,seed", [("bull", 1), ("crash", 2), ("fake_breakouts", 3)])
def test_make_ext_is_identical_to_make_for_constant_schedules(name, seed):
    a = M.make(name, seed, sessions=25)
    b = PS.make_ext(M.SCENARIOS[name], seed, sessions=25)
    for s in a.frames:
        assert a.frames[s].equals(b.frames[s])
    assert a.truth == b.truth


def test_piecewise_drift_changes_only_after_the_switch():
    real = PS.realise(PS.BY_NAME["regime_sequence"], 52600)
    mk = PS.build(real)
    assert len(mk.days) == M.WARM + real["sessions"] + PS.TAIL
    flat = M.make(PS.scenario(real), 52600, sessions=real["sessions"] + PS.TAIL)
    s = "SYN000"
    assert mk.frames[s]["close"].iloc[: M.WARM].equals(flat.frames[s]["close"].iloc[: M.WARM])
    assert not mk.frames[s]["close"].iloc[-5:].equals(flat.frames[s]["close"].iloc[-5:])


def test_existing_scenarios_untouched():
    assert len(M.SCENARIOS) == 17 and M.STREAMS["bull"] == 488310
    assert not any(n.startswith(PS.PREFIX) for n in M.SCENARIOS)


def test_jitter_is_deterministic_in_range_and_varies_by_seed():
    f = PS.BY_NAME["sudden_reversal"]
    a, b = PS.realise(f, 52600), PS.realise(f, 52600)
    assert a == b
    cps = {PS.realise(f, s)["regimes"][1][0] for s in range(52600, 52640)}
    assert min(cps) >= 40 and max(cps) <= 80 and len(cps) > 5
    for fam in PS.FAMILIES:
        r = PS.realise(fam, 52901)
        starts = [x[0] for x in r["regimes"]]
        assert starts[0] == 0 and starts == sorted(starts)


def test_truth_classes_and_change_points():
    real = PS.realise(PS.BY_NAME["regime_sequence"], 52600)
    cls = PE.truth_classes(PS.strength_path(real))
    cps = PE.change_points(cls)
    assert [k for _, k in cps] == ["onset", "recovery"]          # sideways (NONE) then reversal (ADVERSE) is one no-edge spell
    assert cps[0][0] == real["regimes"][1][0] and cps[1][0] == real["regimes"][3][0]
    rw = PE.truth_classes(PS.strength_path(PS.realise(PS.BY_NAME["random_walk"], 52600)))
    assert PE.change_points(rw) == [(0, "onset")]
    assert PE.truth_classes([0.35])[0] == "WEAK"


# ------------------------------------------------------------------------------------------------------------ seeds
USED = set(range(0, 130)) | set(range(1000, 1010)) | set(range(2000, 2005)) | {3001} | set(range(4100, 4110))


def test_seed_sets_are_disjoint_from_each_other_and_from_used_seeds():
    d, v, s = set(PE.DEV_SEEDS), set(PE.VALIDATION_SEEDS), set(PE.VALIDATION_SPARE)
    assert len(d) == 200 and len(v) == 10 and len(s) == 50
    assert not (d & v) and not (d & s) and not (v & s)
    assert not ((d | v | s) & USED)


def test_reserved_hash_is_the_registered_one():
    assert PE.RESERVED_SHA256 in PREREG.read_text()
    assert PE.RESERVED_SHA256 == "0f408002dc86de92df1dcb1fadb0f3de43faced5a184742690eae6e21cf74c7d"


def test_reserved_set_refused_without_flag_and_on_hash_mismatch(tmp_path):
    with pytest.raises(SystemExit):
        PE.main(["run", "--set", "confirmation", "--out", str(tmp_path / "o")])
    fake = tmp_path / "spec.json"
    fake.write_text(json.dumps({"seeds": [1], "families": []}))
    with pytest.raises(SystemExit):
        PE.load_spec(str(fake), PE.RESERVED_SHA256)
    ok = PE.load_spec(str(fake), hashlib.sha256(fake.read_bytes()).hexdigest())
    assert ok["seeds"] == [1]


def test_set_membership_is_enforced():
    with pytest.raises(SystemExit):
        PE.realisations("development", seeds=[52900])
    with pytest.raises(SystemExit):
        PE.realisations("validation", seeds=[52600])
    reals = PE.realisations("validation", families=["predictable"])
    assert [r["seed"] for r in reals] == list(PE.VALIDATION_SEEDS)


# ------------------------------------------------------------------------------------------------------------ replay
def test_always_normal_reproduces_baseline_exactly():
    real, mk = _market()
    g = _fake_gen(mk, 30)
    base = PE.replay(mk, g, "baseline", n_sessions=30)
    an = PE.replay(mk, g, "policy", n_sessions=30, factory=PE.AlwaysNormal)
    assert base["entries"] > 0
    assert an["trades"] == base["trades"] and an["equity"] == base["equity"] and not an["violations"]


def test_never_trade_takes_nothing_and_fails_participation():
    real, mk = _market()
    g = _fake_gen(mk, 30)
    base = PE.replay(mk, g, "baseline", n_sessions=30)
    nt = PE.replay(mk, g, "policy", n_sessions=30, factory=PE.NeverTrade)
    assert nt["entries"] == 0 and nt["trades"] == [] and set(nt["equity"]) == {10_000_000.0}
    strength = PS.strength_path(real)
    rows = [{"real": real, "arms": {"baseline": {"metrics": PE.arm_metrics(base, strength, g["shadow"])},
                                    "never_trade": {"metrics": PE.arm_metrics(nt, strength, g["shadow"])}}}]
    assert PE.rule_c(rows, "never_trade")["pass"] is False
    assert PE.self_checks(rows)["never_trade_fails_participation"]["ok"]


def test_half_exposure_takes_half_the_risk():
    real, mk = _market()
    g = _fake_gen(mk, 30)
    base = PE.replay(mk, g, "baseline", n_sessions=30)
    half = PE.replay(mk, g, "policy", n_sessions=30, factory=Half)
    assert half["entries"] > 0 and not half["violations"]
    b = {t[2] + t[0]: abs(t[5]) for t in base["trades"]}
    h = {t[2] + t[0]: abs(t[5]) for t in half["trades"]}
    common = [k for k in b if k in h and b[k] > 0]
    assert common and all(h[k] < 0.7 * b[k] for k in common)


@pytest.mark.parametrize("cls,needle", [(Invalid, "invalid decision"), (Boom, "policy raised"), (TriesIO, "I/O")])
def test_bad_policies_are_engineering_violations_and_executed_as_abstain(cls, needle):
    real, mk = _market()
    g = _fake_gen(mk, 20)
    r = PE.replay(mk, g, "policy", n_sessions=20, factory=cls)
    assert r["entries"] == 0
    assert any(needle in v for v in r["violations"])
    assert open(__file__).read(1)                                    # tripwire restored after decide()


def test_policy_view_faults():
    real, mk = _market()
    g = _fake_gen(mk, 20)
    faults = {5: "duplicate_delivery", 7: "stale_prices", 9: "missed_policy_session"}
    r = PE.replay(mk, g, "policy", n_sessions=20, factory=Counter, policy_faults=faults)
    assert any("not idempotent" in v for v in r["violations"])
    ok = PE.replay(mk, g, "policy", n_sessions=20, factory=PE.AlwaysNormal, policy_faults=faults)
    assert not ok["violations"] and {f["fault"] for f in ok["faults"]} == set(faults.values())
    rec = Recorder()
    PE.replay(mk, g, "policy", n_sessions=20, factory=lambda: rec, policy_faults=faults)
    assert [o.session_index for o in rec.seen].count(9) == 0          # missed session: not called
    assert [o.session_index for o in rec.seen].count(5) == 2          # duplicate delivery: called twice
    o7 = next(o for o in rec.seen if o.session_index == 7)
    assert np.array_equal(o7.bars["SYN000"][-1], o7.bars["SYN000"][-2])


def test_comparators_run_without_violations():
    real, mk = _market()
    g = _fake_gen(mk, 30)
    base = PE.replay(mk, g, "baseline", n_sessions=30)
    for arm in ("momentum", "random"):
        r = PE.replay(mk, g, arm, n_sessions=30, draw=0)
        assert not r["violations"] and len(r["equity"]) == 30
    r0, r1 = (PE.replay(mk, g, "random", n_sessions=30, draw=k) for k in (0, 1))
    assert r0["trades"] != r1["trades"]
    assert PE.replay(mk, g, "random", n_sessions=30, draw=1)["trades"] == r1["trades"]
    p = PE.passive_arm(mk, 30, base["equity"])
    assert 0.0 <= p["k"] <= 1.0 and len(p["equity"]) == 30
    c = PE.cash_arm(30)
    m = PE.arm_metrics(c, PS.strength_path(real), g["shadow"])
    assert m["return_pct"] == 0.0 and m["sharpe_daily"] == 0.0


def test_metrics_cover_the_registered_list():
    real, mk = _market("disappearing_signal", 52601, sessions=60)
    g = _fake_gen(mk, 60)
    rec = PE.replay(mk, g, "policy", n_sessions=60, factory=Half)
    m = PE.arm_metrics(rec, PS.strength_path(real), g["shadow"], [s["state"] for s in g["sessions"]])
    for k in ("return_pct", "max_dd_pct", "cvar5_daily_pct", "worst_21_pct", "sharpe_daily", "exposure", "utilisation",
              "expectancy_r", "expectancy_pct", "pnl_by_truth_pct", "noedge_pnl_pct", "false_alarm_rate",
              "false_confidence_full", "opportunities_captured", "detection", "recovery", "violations",
              "learner_trust_in_noedge"):
        assert k in m, k
    assert m["detection"] and m["detection"][0]["delay"] == 0           # always de-risked (0.5) -> detected at once
    assert m["false_alarm_rate"] == 1.0 and m["false_confidence_full"] == 0.0


# ------------------------------------------------------------------------------------------------------------ leakage
FORBIDDEN = ("strength", "regime", "truth", "scenario", "seed", "score", "family", "signal_bp", "drift")


def test_interface_fields_expose_no_truth():
    for cls in (PE.Observation, PE.RunInfo, PE.ShadowOutcome, PE.TradeView, PE.OrderView, PE.Decision):
        for f in dataclasses.fields(cls):
            assert not any(w in f.name.lower() for w in FORBIDDEN), (cls.__name__, f.name)


def _walk(x, seen=None):
    seen = seen if seen is not None else set()
    if id(x) in seen:
        return
    seen.add(id(x))
    yield x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            yield from _walk(getattr(x, f.name), seen)
    elif isinstance(x, (dict,)) or hasattr(x, "items"):
        for k, v in x.items():
            yield from _walk(k, seen)
            yield from _walk(v, seen)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v, seen)


def test_observation_holds_no_simulator_objects_and_is_read_only():
    real, mk = _market()
    g = _fake_gen(mk, 12)
    rec = Recorder()
    info = {}

    class R(Recorder):
        def reset(self, i):
            info["i"] = i
    pol = R()
    PE.replay(mk, g, "policy", n_sessions=12, factory=lambda: pol)
    import pandas as pd
    for obs in pol.seen:
        for x in _walk(obs):
            assert not isinstance(x, (M.Market, M.Scenario, pd.DataFrame)), type(x)
            if isinstance(x, str):
                assert PS.PREFIX not in x and "predictable" not in x
        with pytest.raises((ValueError, TypeError)):
            obs.bars["SYN000"][0, 0] = 1.0
        with pytest.raises(TypeError):
            obs.bars["SYN000x"] = None                                   # mapping proxy
    assert not any(w in f.name for f in dataclasses.fields(info["i"]) for w in FORBIDDEN)
    assert pol.seen[-1].bars["SYN000"].shape == (PE.WINDOW, 5)
    assert pol.seen[-1].dates[-1] == pol.seen[-1].session


def test_observations_do_not_depend_on_future_bars():
    real, mk = _market(sessions=30)
    k = 15
    mk2 = copy.deepcopy(mk)
    mk2.__dict__.pop("_pe_cache", None)
    cut = mk.first_eval + k + 1
    for s, f in mk2.frames.items():
        for c in ("open", "high", "low", "close"):
            f.loc[cut:, c] = f.loc[cut:, c] * (1.3 if int(s[3:]) % 2 else 0.7)
    obs = {}
    for name, m in (("a", mk), ("b", mk2)):
        g = _fake_gen(m, 30)
        pol = Recorder()
        PE.replay(m, g, "policy", n_sessions=30, factory=lambda: pol)
        obs[name] = pol.seen
    assert obs["a"][k + 5].bars["SYN001"][-1, 3] != obs["b"][k + 5].bars["SYN001"][-1, 3]     # the edit took
    for e in range(k + 1):
        a, b = obs["a"][e], obs["b"][e]
        assert a.shadow_outcomes == b.shadow_outcomes and a.own_trades == b.own_trades and a.equity == b.equity
        assert all(np.array_equal(a.bars[s], b.bars[s]) for s in a.symbols)
        assert a.proposed_orders == b.proposed_orders
    assert any(o.shadow_outcomes for o in obs["a"][:k + 1])           # outcomes were revealed at all
    for o in obs["a"]:
        assert all(s.revealed_index <= o.session_index for s in o.shadow_outcomes)


def test_source_audit(tmp_path):
    pkg = tmp_path / "pol"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "clean.py").write_text("import math\nfrom research.synth_lab.participation_eval import Decision\n"
                                  "class P:\n    def decide(self, obs):\n        return Decision('NORMAL', 1.0)\n")
    (pkg / "cheat.py").write_text("from research.synth_lab import market\nclass P:\n    pass\n")
    (pkg / "frames.py").write_text("import sys\nclass P:\n    def decide(self, obs):\n        return sys._getframe(1).f_locals\n")
    (pkg / "io_.py").write_text("class P:\n    def decide(self, obs):\n        return open('x').read()\n")
    (pkg / "indirect.py").write_text("from pol.cheat import P\n")
    assert PE.audit_policy_source("pol.clean:P", root=tmp_path) == []
    for m in ("cheat", "frames", "io_", "indirect"):
        assert PE.audit_policy_source(f"pol.{m}:P", root=tmp_path), m
    assert PE.audit_policy_source(PE.BUILTIN["always_normal"]) == []


# ------------------------------------------------------------------------------------------------------------ stats/rules
def test_statistics():
    assert PE.signflip_p([1.0] * 10) == pytest.approx(1 / 1024)
    assert PE.signflip_p([-1.0] * 6) == 1.0
    assert PE.holm({"a": 0.01, "b": 0.02, "c": 0.04}) == pytest.approx({"a": 0.03, "b": 0.04, "c": 0.04})
    lb = PE.boot_lb([1.0, 2.0, 3.0, 4.0])
    assert 1.0 <= lb <= 2.5


def _row(group, fam, seed, base, ch, jitter=None):
    return {"real": {"group": group, "family": fam, "seed": seed, "sessions": PS.BY_NAME.get(fam, {}).get("sessions", 150)},
            "jitter_u": jitter, "arms": {"baseline": {"metrics": base, "violations": []}, "ch": {"metrics": ch, "violations": []}}}


def _mm(ret, L, entries=50, expo=1.0, sharpe=0.1, dd=2.0):
    return {"return_pct": ret, "noedge_pnl_pct": L, "entries": entries, "mean_exposure_edge": expo, "sharpe_daily": sharpe,
            "max_dd_pct": dd, "entries_by_truth": {"EDGE": entries}}


def test_rule_b_rewards_loss_reduction_and_rule_c_punishes_not_trading():
    rows = []
    for g, fams in (("NO_EDGE", ("random_walk", "prolonged_sideways", "false_breakouts")), ("EDGE_LOSS", ("disappearing_signal",)),
                    ("REVERSAL", ("sudden_reversal", "regime_sequence"))):
        for fam in fams:
            for s in PE.VALIDATION_SEEDS:
                rows.append(_row(g, fam, s, _mm(-2.0, -2.0), _mm(-0.5 - 0.01 * (s % 3), -0.5 - 0.01 * (s % 3)), jitter=(s % 2) * 0.9))
    assert PE.rule_b(rows, "ch")["pass"]
    g_ = PE.rule_g(rows + [_row("STRESS", "crash", s, _mm(1.0, 0.0), _mm(1.0, 0.0)) for s in PE.VALIDATION_SEEDS], "ch")
    assert g_["i_leave_one_family_out"]["pass"] and g_["iii_timing"]["pass"] and g_["iv_stress"]["pass"]
    assert g_["ii_family_share"]["pass"]
    pred = [_row("PREDICTABLE", "predictable", s, _mm(5.0, 0.0, 50), _mm(0.0, 0.0, 0, 0.0)) for s in PE.VALIDATION_SEEDS]
    assert not PE.rule_c(pred, "ch")["pass"] and not PE.rule_a(pred, "ch")["pass"]
    one_family = [r if r["real"]["family"] == "random_walk" else
                  {**r, "arms": {**r["arms"], "ch": r["arms"]["baseline"]}} for r in rows]
    assert not PE.rule_g(one_family, "ch")["ii_family_share"]["pass"]


# ------------------------------------------------------------------------------------------------------------ production
def test_baseline_replay_reproduces_pipeline_run_one_with_faults(tmp_path, monkeypatch):
    """The harness's baseline is the production pipeline: same closed trades as pipeline.run_one (faults included)."""
    import warnings
    warnings.simplefilter("ignore")
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "rt"))
    from data import egress_guard
    egress_guard.install()
    from research.synth_lab import pipeline as P
    sched = {2: "torn_state_file", 4: "duplicate_delivery", 5: "hollow_scan", 7: "missed_session",
             8: "corrupt_bar_at_mark", 9: "process_restart", 10: "stale_scan_replayed"}
    n = 12
    ref = P.run_one(("bull", 1, True, n, sched))
    mk = M.make("bull", 1, sessions=n)
    g = PE.production_orders(mk, n, sched)
    g["shadow"] = PE.shadow_outcomes(mk, g["sessions"])
    rec = PE.replay(mk, g, "baseline", n_sessions=n)
    assert ref["entries"] > 0
    assert [round(t[4], 4) for t in rec["trades"]] == ref["closed_r"]
    assert rec["entries"] == ref["entries"]
    assert not rec["violations"] and not ref["violations"]
    assert round(100.0 * sum(t[5] for t in rec["trades"]) / P.CAPITAL, 3) == ref["paper_pnl_pct"]
    an = PE.replay(mk, g, "policy", n_sessions=n, factory=PE.AlwaysNormal)
    assert an["trades"] == rec["trades"]
