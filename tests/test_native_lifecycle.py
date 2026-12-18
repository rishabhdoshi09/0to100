"""The autonomous research lifecycle: discovery -> confirmation -> learning -> forward registration -> decay ->
replacement, one restart-safe step at a time. Network-free, synthetic panels (FIXTURE), isolated stores."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.native_discovery import catalogue as CAT
from research.native_discovery import fdr as FDR
from research.native_discovery import lifecycle as LC
from research.native_discovery import lifecycle_demo as DEMO
from research.native_discovery.learning import Learner

T0 = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    return tmp_path


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    return DEMO.synthetic_panel(tmp_path_factory.mktemp("fixture"))


def _run(root, panel, steps, **kw):
    out, t = [], T0
    for _ in range(steps):
        r = LC.step(root, panel, now=t, budget=1, n_boot=40, existing_forward=kw.get("existing", {}),
                    ingest_ledger=False)
        out.append(r)
        t += timedelta(hours=1)
        if (r.get("heavy") or {}).get("kind") == "IDLE":
            break
    return out


def test_learner_keeps_old_state_files_and_learns_confirmations_once(tmp_path):
    pri = CAT.priors(CAT.load())
    mech = next(m for m, p in pri.items() if p["class"] == "SEARCHABLE")
    (tmp_path / "m.json").write_text(json.dumps({mech: {"prior_a": 1.0, "prior_b": 1.0, "successes": 2,
                                                       "failures": 1, "trials": []}}))   # a pre-15-Dec file
    L = Learner(tmp_path / "m.json", pri)
    assert L.state[mech].confirm_mean == 0.5
    v0 = L.value_of_information(mech, 1.0)
    L.record_confirmation(mech, "h1", False)
    L.record_confirmation(mech, "h1", False)                  # idempotent
    assert L.state[mech].confirm_failures == 1 and L.state[mech].confirm_mean == pytest.approx(1 / 3)
    assert L.value_of_information(mech, 1.0) < v0


def test_confirmation_stream_schedule_is_front_loaded_and_valid():
    s = FDR.LordState(alpha=0.05, schedule="short")
    assert s.level() == pytest.approx(0.0125)                 # gamma_1 = 1/2 times W0 = 0.025
    assert sum(FDR.gamma(t, "short") for t in range(1, 100000)) == pytest.approx(1.0, abs=1e-4)
    assert all(FDR.gamma(t, "short") >= FDR.gamma(t + 1, "short") for t in range(1, 500))
    assert FDR.LordState().schedule == "log"                   # the discovery stream is unchanged


def test_the_lifecycle_discovers_confirms_learns_and_reselects_on_its_own(stores, panel):
    root = stores / "life"
    steps = _run(root, panel, 14)
    kinds = [((s.get("heavy") or {}).get("kind")) for s in steps]
    assert "DISCOVERY_CYCLE" in kinds and "CONFIRMATION_RESULT" in kinds and kinds[-1] == "IDLE"
    res = {a["preregistration"]: a for a in LC.actions(root) if a["kind"] == "CONFIRMATION_RESULT"}
    by_prim = {pid.split("-")[3]: a for pid, a in res.items()}
    assert by_prim["reversal_5"]["confirmed"] is True             # planted in development AND validation
    assert by_prim["intraday_mean_21"]["confirmed"] is False      # planted in development only
    assert all(a["consistent"] for a in res.values())             # the frozen rule == LORD++ decision
    # every preregistration was written, with its level, BEFORE its look; levels come from the stream
    pre = [a for a in LC.actions(root) if a["kind"] == "PREREGISTERED"]
    lvls = [a["alpha"] for a in pre]
    assert lvls[0] == pytest.approx(0.0125)
    for a in pre:
        doc = json.loads((root / "preregs" / f"{a['preregistration']}.json").read_text())
        assert doc["decision_rule"]["alpha"] == a["alpha"] and doc["frozen_before_any_validation_data_was_read"]
    L = Learner(root / "mechanisms.json", CAT.priors(CAT.load()))
    assert L.state["M-RV-STR"].confirm_mean == pytest.approx(2 / 3)
    assert L.state["M-MS-OVERNIGHT"].confirm_mean == pytest.approx(1 / 3)
    lanes = sorted(p.stem for p in (root / "forward" / "lanes").glob("*.json"))
    assert len(lanes) == 1 and lanes[0].startswith("L-reversal_5-")
    # the sibling of the unconfirmed mechanism was not looked at on the same window
    assert any(a["kind"] == "CONFIRM_DEFERRED_NOT_DISTINCT" and a["primitive"] == "overnight_mean_21"
               for a in LC.actions(root))
    # restart safety: running again repeats nothing
    n = len(LC.actions(root))
    again = LC.step(root, panel, now=T0 + timedelta(hours=40), budget=1, n_boot=40, existing_forward={}, ingest_ledger=False)
    assert again["learned"] == [] and again["forward"] == [] and again["heavy"]["kind"] == "IDLE"
    assert len(LC.actions(root)) == n + 1


def test_light_only_learns_but_never_runs_heavy_work(stores, panel):
    out = LC.step(stores / "life", panel, heavy=False, now=T0, existing_forward={}, ingest_ledger=False)
    assert out["heavy"]["kind"] == "HEAVY_DEFERRED"
    assert REG.list_experiments() == []


def test_an_interrupted_confirmation_resumes_with_disclosure_then_is_abandoned(stores, panel, monkeypatch):
    root = stores / "life"
    _run(root, panel, 1)                                          # discovery finds a lead
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise KeyboardInterrupt("power cut")
    with pytest.raises(KeyboardInterrupt):
        LC.step(root, panel, now=T0 + timedelta(hours=1), n_boot=40, existing_forward={}, _evaluate=boom, ingest_ledger=False)
    running = [c for c in LC.confirmations() if c["status"] == "RUNNING"]
    assert len(running) == 1 and running[0]["result"] is None
    for i in range(LC.MAX_RESUMES):
        with pytest.raises(KeyboardInterrupt):
            LC.step(root, panel, now=T0 + timedelta(hours=2 + i), n_boot=40, existing_forward={}, _evaluate=boom, ingest_ledger=False)
    resumed = [a for a in LC.actions(root) if a["kind"] == "RESUMED"]
    assert len(resumed) == LC.MAX_RESUMES and "interrupted before any statistic" in resumed[0]["note"]
    out = LC.step(root, panel, now=T0 + timedelta(hours=9), n_boot=40, existing_forward={}, _evaluate=boom, ingest_ledger=False)
    assert out["heavy"]["kind"] == "ABANDONED_INTERRUPTED"
    assert calls["n"] == 1 + LC.MAX_RESUMES                       # never a fourth attempt


def test_a_gate_refusal_is_recorded_once_and_never_retried(stores, panel, monkeypatch):
    from research.knowledge_ledger import gate as G
    root = stores / "life"
    _run(root, panel, 1)
    monkeypatch.setattr(G, "check", lambda p, recs=None: G.Decision(False, G.CONSUMED_PERIOD, ["consumed (test)"]))
    LC.step(root, panel, now=T0 + timedelta(hours=1), n_boot=40, existing_forward={}, ingest_ledger=False)
    LC.step(root, panel, now=T0 + timedelta(hours=2), n_boot=40, existing_forward={}, ingest_ledger=False)
    refused = [a for a in LC.actions(root) if a["kind"] == "CONFIRM_REFUSED"]
    assert len({a["primitive"] for a in refused}) == len(refused) >= 1
    assert not (root / "preregs").exists() or not list((root / "preregs").glob("*.json"))


def test_a_primitive_already_forward_tested_gets_a_linked_lane_not_a_duplicate(stores, panel):
    """MAX's case on the host: v5 already forward-tests the primitive, so no auto lane; but a write-once LINKED
    lane carries the confirmed effect, the signed scale and the exact confirmed belief to the decay monitor."""
    root = stores / "life"
    _run(root, panel, 14, existing={"reversal_5": "v5:N4_reversal_long"})
    lanes_dir = root / "forward" / "lanes"
    assert not lanes_dir.exists() or list(lanes_dir.glob("*.json")) == []
    linked = [json.loads(p.read_text()) for p in (root / "forward" / "linked").glob("*.json")]
    assert len(linked) == 1 and linked[0]["linked"] == {"ledger": "v5", "lane": "N4_reversal_long"}
    L = linked[0]
    assert L["sign"] == 1 and L["confirmed_rank_ic"] > 0 and L["window_ic_scale"] > 0
    assert SM.get_belief(SM.belief_id(L["belief"]["statement"], L["belief"]["signal"]))["status"] == SM.ACTIVE
    assert [a["kind"] for a in LC.actions(root) if a.get("lane_id") == L["lane_id"]] == ["FORWARD_LINKED"]


def test_decay_marks_the_belief_and_nominates_another_family_first(stores, panel):
    root = stores / "life"
    _run(root, panel, 14)
    lane = next((root / "forward" / "lanes").glob("*.json"))
    lid = lane.stem
    obs = root / "forward" / "observations"
    obs.mkdir(parents=True, exist_ok=True)
    (obs / f"{lid}.jsonl").write_text("".join(json.dumps({"session": f"2027-01-{d:02d}", "rank_ic": -0.25}) + "\n"
                                              for d in range(1, 20)))
    out = LC.step(root, panel, now=T0 + timedelta(days=30), n_boot=40, existing_forward={}, ingest_ledger=False)
    dec = [a for a in out["decay"] if a["kind"] == "DECAYED"]
    assert len(dec) == 1 and dec[0]["lane_id"] == lid
    nom = json.loads((root / "nominations" / f"{lid}.json").read_text())
    pri = CAT.priors(CAT.load())
    assert pri[nom["mechanism"]]["family"] != pri["M-RV-STR"]["family"]
    b = json.loads(lane.read_text())["belief"]                               # the belief confirm.py wrote
    belief = SM.get_belief(SM.belief_id(b["statement"], b["signal"]))
    assert belief and belief["drift_status"] == "DECAYING"                    # that belief: kept, never deleted
    assert belief["hypothesis_id"] == json.loads(lane.read_text())["confirmed_by"]
    out2 = LC.step(root, panel, now=T0 + timedelta(days=31), n_boot=40, existing_forward={}, ingest_ledger=False)
    assert [a for a in out2["decay"] if a["kind"] == "DECAYED"] == []          # once


def test_every_step_ingests_the_results_ledger_so_consumed_windows_refuse(stores, panel):
    """15 Dec, real host: the research registry predated six Gauntlet looks, so the gate called a confirmation of
    reversal_5 on its consumed 2024-08..2025-10 window FRESH. Every step now ingests the results ledger first."""
    from research.knowledge_ledger import gate as G
    from research.native_discovery import primitives as PR
    root = stores / "life"
    assert G.check(LC._proposal(PR.BY_NAME["reversal_5"], panel)).allowed        # empty registry: unaware
    r = LC.step(root, panel, heavy=False, now=T0, existing_forward={})            # ingest_ledger defaults to True
    assert r["ledger"]["records"] >= 6 and not r["ledger"]["conflicts"]
    after = G.check(LC._proposal(PR.BY_NAME["reversal_5"], panel))
    assert after.allowed is False and after.code == G.CONSUMED_PERIOD
    assert any("OD-REVERSAL-20" in x for x in after.reasons)
    for name in ("delivery_z_60", "overnight_mean_21"):
        assert G.check(LC._proposal(PR.BY_NAME[name], panel)).code == G.CONSUMED_PERIOD


def _lane_file(root, lid, *, sign, ic, scale=0.115, linked=None):
    d = root / "forward" / ("linked" if linked else "lanes")
    d.mkdir(parents=True, exist_ok=True)
    lane = {"lane_id": lid, "primitive": "max5_of_21", "expr": None, "mechanism": "M-VOL-MAX", "sign": sign,
            "confirmed_rank_ic": ic, "window_ic_scale": scale, "confirmed_by": "h-test",
            "belief": {"statement": f"{lid} statement", "signal": f"{lid}:confirmed"}}
    if linked:
        lane["linked"] = linked
    (d / f"{lid}.json").write_text(json.dumps(lane))


def test_decay_compares_signed_observations_for_an_avoid_finding(stores):
    """MAX-like (sign -1, confirmed IC -0.061): v5 and the auto ledger measure the SIGNED score, so a persisting
    effect is a POSITIVE forward IC. Before 16 Dec the monitor compared it with the raw -0.061 and would have
    declared a persisting AVOID finding decayed."""
    root = stores / "life"
    pri = CAT.priors(CAT.load())
    P = LC.Paths(root)
    _lane_file(root, "L-persist", sign=-1, ic=-0.061)
    _lane_file(root, "L-gone", sign=-1, ic=-0.061)
    obs = root / "forward" / "observations"
    obs.mkdir(parents=True)
    (obs / "L-persist.jsonl").write_text("".join(json.dumps({"session": f"2027-02-{d:02d}", "rank_ic": 0.06}) + "\n"
                                                 for d in range(1, 25)))
    (obs / "L-gone.jsonl").write_text("".join(json.dumps({"session": f"2027-02-{d:02d}", "rank_ic": -0.06}) + "\n"
                                              for d in range(1, 25)))
    out = LC.check_decay(P, Learner(P.mechanisms, pri), pri, T0)
    assert [a["lane_id"] for a in out] == ["L-gone"]


def test_a_linked_v5_lane_feeds_decay_and_replacement(stores, panel):
    root = stores / "life"
    _run(root, panel, 14, existing={"reversal_5": "v5:N4_reversal_long"})
    lid = next((root / "forward" / "linked").glob("*.json")).stem
    seen = []

    def persisting(P, linked):
        seen.append(linked)
        return [{"session": f"2027-01-{d:02d}", "rank_ic": 0.25} for d in range(1, 15)]
    r = LC.step(root, panel, heavy=False, now=T0 + timedelta(days=20), existing_forward={}, ingest_ledger=False,
                decay_provider=persisting)
    assert r["decay"] == [] and seen == [{"ledger": "v5", "lane": "N4_reversal_long"}]

    def deteriorating(P, linked):
        return [{"session": f"2027-02-{d:02d}", "rank_ic": -0.2} for d in range(1, 15)]
    r = LC.step(root, panel, heavy=False, now=T0 + timedelta(days=40), existing_forward={}, ingest_ledger=False,
                decay_provider=deteriorating)
    dec = [a for a in r["decay"] if a["kind"] == "DECAYED"]
    assert len(dec) == 1 and dec[0]["lane_id"] == lid and dec[0]["lane_kind"] == "linked"
    lane = json.loads((root / "forward" / "linked" / f"{lid}.json").read_text())
    assert SM.get_belief(SM.belief_id(lane["belief"]["statement"], lane["belief"]["signal"]))["drift_status"] == \
        "DECAYING"
    nom = json.loads((root / "nominations" / f"{lid}.json").read_text())
    pri = CAT.priors(CAT.load())
    assert pri[nom["mechanism"]]["family"] != pri["M-RV-STR"]["family"]
    # the replacement is the first thing the next heavy step investigates
    first = LC.candidates(LC.Paths(root), Learner(root / "mechanisms.json", pri))[0]
    assert first["name"] == nom["nominee"] and first["nominated_by"] == lid


def test_linked_observations_run_the_ledgers_own_evaluate(stores, tmp_path):
    """The provider runs the frozen ledger's `evaluate` as a subprocess and reads its signed per-formation ICs;
    a broken or absent ledger yields no observation, never an invented one."""
    pkg = tmp_path / "fakecode"
    pkg.mkdir()
    (pkg / "fakeledger.py").write_text(
        "import json, sys\n"
        "assert sys.argv[1] == 'evaluate'\n"
        "print(json.dumps({'lanes': {'N1_max_avoid': {'formations': [\n"
        "    {'session': '2026-12-15', 'window': ['2026-12-16', '2026-12-29'], 'rank_ic': 0.07},\n"
        "    {'session': '2026-12-30', 'window': ['2026-12-31', '2027-01-13'], 'rank_ic': None}]}}}))\n")
    (pkg / "broken.py").write_text("raise SystemExit(3)\n")
    root = stores / "life"
    root.mkdir()
    import sys as _s
    cfg = {"v5": {"code": str(pkg), "root": str(tmp_path), "collector": str(tmp_path), "module": "fakeledger",
                  "python": _s.executable},
           "bad": {"code": str(pkg), "root": str(tmp_path), "collector": str(tmp_path), "module": "broken",
                   "python": _s.executable}}
    (root / "linked_roots.json").write_text(json.dumps(cfg))
    P = LC.Paths(root)
    got = LC.linked_observations(P, {"ledger": "v5", "lane": "N1_max_avoid"})
    assert got == [{"session": "2026-12-15", "window_end": "2026-12-29", "rank_ic": 0.07},
                   {"session": "2026-12-30", "window_end": "2027-01-13", "rank_ic": None}]
    assert LC.linked_observations(P, {"ledger": "bad", "lane": "N1_max_avoid"}) == []
    assert LC.linked_observations(P, {"ledger": "absent", "lane": "x"}) == []


# ------------------------------------------------------------------ expression-search leads (16 Dec) --
def _search_lead(expr: str, ic: float, p: float = 1e-6, panel_name: str = "panel-FIXTURE") -> str:
    """A search winner exactly as engine.run_search records it (part A select, part B tested once, PROMISING)."""
    from research.knowledge_ledger import gate as G
    from research.native_discovery import engine as ENG
    from research.native_discovery import search as SR
    e = SR.parse(expr)
    prop = G.Proposal(signature=f"expr:{e.key()}:h10", stage=G.DISCOVERY, dataset_id=panel_name,
                      start=SR.B_START, end=ENG.DEV_END, definition_hash=SR.definition_hash(e))
    hid = REG.register_hypothesis(f"Native search · {e}", {"fdr_rejected": {"==": 1}},
                                  {"stage": "DISCOVERY", "programme": ENG.SEARCH_PROGRAMME, "expr": str(e),
                                   "gate": prop.as_dict()}, description="test search winner",
                                  code_hash=SR.definition_hash(e))
    REG.start_discovery(hid)
    REG.record_discovery_result(hid, {"status": "PROMISING", "promotion_eligible": False, "p_two_sided": p,
                                      "rank_ic_mean": ic})
    return hid


def test_search_parser_is_the_exact_inverse_and_refuses_anything_else():
    import random
    from research.native_discovery import search as SR
    rng = random.Random(3)
    for _ in range(500):
        e = SR.mutate(SR.random_expr(rng, 2), rng)
        assert SR.parse(str(e)) == e
    for bad in ("ts_mean(ret, 7)", "foo(ret)", "sub(ret)", "ratio(ret, gap_ret, 5)", "ts_std(ret)", "ret)"):
        with pytest.raises(ValueError):
            SR.parse(bad)


def test_an_expression_too_close_to_a_looked_idea_is_deferred_and_a_distinct_one_is_confirmed_in_the_stream(
        stores, panel):
    root = stores / "life"
    _run(root, panel, 14)                                       # reversal_5 confirmed; LORD++ stream at 2 tests
    lord_before = FDR.load(root / "confirm_lord.json").tests
    _search_lead("ts_mean(ret, 5)", ic=-0.1)                    # ~ -reversal_5: too close to a looked idea
    _search_lead("ts_std(logvol, 21)", ic=0.05)                 # volume volatility: max |rho| 0.05
    LC.step(root, panel, now=T0 + timedelta(days=3), n_boot=40, existing_forward={}, ingest_ledger=False)
    acts = LC.actions(root)
    dfr = [a for a in acts if a["kind"] == "CONFIRM_DEFERRED_NOT_DISTINCT" and a.get("idea") == "ts_mean(ret, 5)"]
    assert dfr and "reversal_5" in dfr[0]["too_close_to"]
    pre = [a for a in acts if a["kind"] == "PREREGISTERED" and a.get("idea") == "ts_std(logvol, 21)"]
    assert len(pre) == 1 and pre[0]["lord_test"] == lord_before + 1          # the SAME confirmation stream
    doc = json.loads((root / "preregs" / f"{pre[0]['preregistration']}.json").read_text())
    assert doc["definition"]["expr"] == "ts_std(logvol, 21)" and doc["mechanism"] == LC.XGP
    assert "research/native_discovery/search.py" in doc["definition"]["code_sha256"]
    assert all(abs(r) < LC.RELATED_RHO for r in doc["relations"]["primitives"].values() if r is not None)
    res = [a for a in acts if a["kind"] == "CONFIRMATION_RESULT" and a["preregistration"] == doc["id"]]
    assert len(res) == 1 and res[0]["consistent"] is True
    L = Learner(root / "mechanisms.json", CAT.priors(CAT.load()))       # the verdict teaches the X-GP family
    assert [t[0] for t in L.state[LC.XGP].confirm_trials] == [res[0]["hypothesis_id"]]


def test_an_expression_related_to_a_consumed_mechanism_is_refused_by_the_gate(stores, panel):
    """No look at reversal on this window yet, so ts_mean(ret, 5) is not a near-duplicate; but at |rho| >= 0.3 it is
    a VARIANT of M-RV-STR, whose validation window the real results ledger records as consumed."""
    root = stores / "life"
    _search_lead("ts_mean(ret, 5)", ic=-0.1)
    LC.step(root, panel, now=T0, n_boot=40, existing_forward={})            # ingests the real ledger
    ref = [a for a in LC.actions(root) if a["kind"] == "CONFIRM_REFUSED" and a.get("idea") == "ts_mean(ret, 5)"]
    assert len(ref) == 1 and ref[0]["code"] == "CONSUMED_PERIOD"
    assert "mechanism:M-RV-STR" in ref[0]["related"] and "discovery:reversal_20_liquid_v1" in ref[0]["related"]
    assert not (root / "preregs").exists() or not list((root / "preregs").glob("*.json"))


def test_an_unparseable_expression_lead_is_refused_before_anything_is_written(stores, panel):
    root = stores / "life"
    hid = _search_lead("ts_std(logvol, 21)", ic=0.05)
    import sqlite3
    with sqlite3.connect(REG._DB_PATH) as c:                    # a corrupted registry text
        w = json.loads(c.execute("select data_window from experiments where hypothesis_id=?", (hid,)).fetchone()[0])
        w["expr"] = "ts_std(logvol, 22)"
        c.execute("update experiments set data_window=? where hypothesis_id=?", (json.dumps(w), hid))
    LC.step(root, panel, now=T0, n_boot=40, existing_forward={}, ingest_ledger=False)
    ref = [a for a in LC.actions(root) if a["kind"] == "CONFIRM_REFUSED"]
    assert ref and ref[0]["code"] == "UNPARSEABLE"
    assert not (root / "preregs").exists() or not list((root / "preregs").glob("*.json"))


def test_learning_beats_a_fixed_baseline_modestly_and_records_its_failures():
    """The real selection rule vs the same priors never updated, on identical simulated worlds (FIXTURE). Pinned
    16 Dec: a modest, significant gain in true confirmations per budget, no extra false confirmations, failures
    counted; and the honest negative: learning does not reach the first true finding sooner."""
    r = DEMO.efficiency_study(worlds=600, seed=0)
    d = r["adaptive_minus_fixed"]
    assert d["true_confirmed_per_budget"][1] > 0                      # lower 95% bound above zero
    assert d["false_confirmed_per_budget"][2] < 0.02                  # no meaningful increase in false findings
    assert r["policies"]["adaptive"]["failed_confirmations"] > 2       # negative evidence is produced and counted
    assert r["adaptive_minus_random"]["true_confirmed_per_budget"][1] > 1.0
    assert r["policies"]["adaptive"]["cost_to_first_true"] >= r["policies"]["fixed"]["cost_to_first_true"] - 0.5


# ---- registered historical confirmation sources (18 Dec 2026) ---------------------------------------------
def _hist(root, panel, **kw):
    # a separate, earlier panel that discovery never used (the discovery cycle consumed the fixture panel's
    # development years, so a window there is correctly refused by the gate)
    hp = root.parent / "histpanel"
    if not hp.exists():
        hp.mkdir(parents=True)
        DEMO.synthetic_panel(hp, start="2019-01-01", end="2021-12-31")
    hp = next(p for p in [hp] + list(hp.iterdir()) if (p / "returns.parquet").exists())
    src = {"name": "hist-2021", "panel": str(hp), "first": "2019-07-01", "last": "2021-06-30",
           "reserve": "2021-07-01", **kw}
    root.mkdir(parents=True, exist_ok=True)
    (root / "confirm_sources.json").write_text(json.dumps([src]))
    return src


def test_a_lead_refused_on_validation_is_confirmed_on_a_registered_historical_source(stores, panel, monkeypatch):
    from research.knowledge_ledger import gate as G
    root = stores / "life"
    _run(root, panel, 1)                                               # discovery: leads exist
    real = G.check
    monkeypatch.setattr(G, "check", lambda p, recs=None: (G.Decision(False, G.CONSUMED_PERIOD, ["validation consumed (test)"])
                                                          if p.end == LC.VALIDATION[1] else real(p, recs)))
    LC.step(root, panel, now=T0 + timedelta(hours=1), n_boot=40, existing_forward={}, ingest_ledger=False)
    refused = [a for a in LC.actions(root) if a["kind"] == "CONFIRM_REFUSED"]
    assert refused and all(a["source"] == "validation" for a in refused)
    assert not list((root / "preregs").glob("*.json")) if (root / "preregs").exists() else True
    src = _hist(root, panel)
    out = LC.step(root, panel, now=T0 + timedelta(hours=2), n_boot=40, existing_forward={}, ingest_ledger=False)
    pre_acts = [a for a in LC.actions(root) if a["kind"] == "PREREGISTERED"]
    assert pre_acts and pre_acts[-1]["source"] == "hist-2021"
    pre = json.loads((root / "preregs" / f"{pre_acts[-1]['preregistration']}.json").read_text())
    assert pre["sample"]["last_outcome_on_or_before"] == src["last"] and pre["sample"]["reserve_boundary"] == src["reserve"]
    assert pre["decision_rule"]["alpha"] <= 0.025                     # a LORD++ level, never more than half the target
    c = next(c for c in LC.confirmations() if c["preregistration"] == pre["id"])
    assert (c["window"]["gate"]["start"], c["window"]["gate"]["end"]) == (src["first"], src["last"])
    assert (out.get("heavy") or {}).get("kind") == "CONFIRMATION_RESULT"


def test_a_source_past_the_reserved_holdout_or_named_validation_is_refused(stores, panel):
    root = stores / "life"
    _hist(root, panel, last="2025-12-31", reserve="2026-01-01")
    with pytest.raises(ValueError):
        LC.sources(LC.Paths(root), panel)
    _hist(root, panel, name="validation")
    with pytest.raises(ValueError):
        LC.sources(LC.Paths(root), panel)


def test_an_old_refusal_without_a_source_counts_as_the_validation_window(stores, panel):
    root = stores / "life"
    root.mkdir(parents=True)
    (root / "actions.jsonl").write_text(json.dumps({"at": T0.isoformat(), "kind": "CONFIRM_REFUSED",
                                                    "primitive": "reversal_5", "schema": LC.SCHEMA}) + "\n")
    P = LC.Paths(root)
    assert LC._refused_everywhere(P, ["validation"]) == {"reversal_5"}
    assert LC._refused_everywhere(P, ["validation", "hist-2021"]) == set()
