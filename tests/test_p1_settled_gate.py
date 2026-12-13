"""P1 acceptance gap 2: the settled-hypothesis gate knows dataset identity, consumed periods,
genuinely fresh evidence and material differences, and is enforced where hypotheses are
generated and where experiments are registered (13 Dec 2026)."""
import json

import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.autonomy import hypotheses as HYP
from research.knowledge_ledger import gate as G
from research.knowledge_ledger import ingest as ING
from research.strategy_studio.spec import StrategySpec


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    ING.ingest()
    return tmp_path


@pytest.fixture()
def empty(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    return tmp_path


def _spec(sid="STR-B", rules=("require:breakout_pivot",), hold=10, **th):
    thresholds = {"entry_timing": "close"}
    thresholds.update(th)
    return StrategySpec(strategy_id=sid, name=sid, version=1, hypothesis="t", family="rule_combo",
                        entry_rules=tuple(rules), stop_rules=("structural_stop",),
                        exit_rules=("target_2r",), thresholds=thresholds, max_holding_days=hold)


def P(sig, start, end, stage=G.CONFIRMATORY, **kw):
    kw.setdefault("dataset_id", "nse_bhavcopy_desk")
    return G.Proposal(signature=sig, stage=stage, start=start, end=end, **kw)


# ── consumed periods and genuinely fresh evidence ────────────────────────────────────────────

def test_a_settled_idea_is_refused_on_the_data_that_settled_it(ledger):
    d = G.check(P("selection:scanner_setups_v1", "2021-01-01", "2021-12-31"))
    assert not d.allowed and d.code == G.SETTLED_ON_THIS_DATA
    assert "SETUPS-SELECTION-17" in d.related_records


def test_a_settled_idea_may_be_replicated_on_fresh_data(ledger):
    d = G.check(P("selection:scanner_setups_v1", "2027-01-01", "2027-12-31"))
    assert d.allowed and d.code == G.REPLICATION_ON_FRESH_DATA


def test_another_vendors_prices_for_the_same_sessions_are_not_fresh(ledger):
    d = G.check(P("selection:scanner_setups_v1", "2021-01-01", "2021-12-31",
                  dataset_id="upstox_panel_2016_2025"))
    assert not d.allowed and d.code == G.SETTLED_ON_THIS_DATA


def test_a_different_market_lineage_is_fresh(ledger):
    d = G.check(P("selection:scanner_setups_v1", "2021-01-01", "2021-12-31",
                  lineage="US_EQ_MARKET", dataset_id="crsp"))
    assert d.allowed and d.code == G.FRESH


def test_unknown_bounds_consume_the_whole_lineage(ledger):
    # H-INS-01's window is "per protocol" (no recorded dates): conservative, any period is consumed
    d = G.check(P("event:insider_purchases_v1", "2008-01-01", "2009-12-31"))
    assert not d.allowed and d.code == G.SETTLED_ON_THIS_DATA


def test_documented_bounds_leave_other_periods_fresh(ledger):
    # the 12-1 prereg consumed 2021-08-28..2025-11-30 only: forward data after the holdout is fresh
    assert not G.check(P("portfolio:mom_12_1_prereg_2026_11", "2023-01-01", "2023-12-31")).allowed
    fwd = G.check(P("portfolio:mom_12_1_prereg_2026_11", "2026-12-01", "2027-11-30"))
    assert fwd.allowed and fwd.code == G.REPLICATION_ON_FRESH_DATA


def test_inconclusive_spent_looks_and_exploratory_leads_consume_their_data(ledger):
    assert G.check(P("event:results_response_drift_v1", "2020-01-01", "2020-12-31")).code \
        == G.SETTLED_ON_THIS_DATA
    lead = G.check(P("lead:rs_percentile_setup_pool", "2021-01-01", "2021-12-31"))
    assert not lead.allowed and lead.code == G.CONSUMED_PERIOD       # a lead is not its own proof


def test_blocked_records_do_not_consume(ledger):
    assert G.check(P("event:bonus_split_drift", "2027-01-01", "2027-06-30")).allowed


# ── material differences ─────────────────────────────────────────────────────────────────────

def test_a_material_variant_may_be_explored_but_not_confirmed_on_consumed_data(ledger):
    spec = _spec()
    assert G.spec_related(spec) == ("continuation:post_breakout",)
    dev = G.check(G.spec_proposal(spec, split="development"))
    assert dev.allowed and dev.code == G.MATERIAL_VARIANT and dev.disclosures
    val = G.check(G.spec_proposal(spec, split="validation"))
    assert not val.allowed and val.code == G.CONSUMED_PERIOD


def test_same_signature_with_a_different_definition_is_a_variant_not_the_same_idea(empty):
    a, b = _spec("A", hold=10), _spec("B", hold=20)          # same mechanism, different rules
    assert G.spec_signature(a) == G.spec_signature(b) and a.config_hash() != b.config_hash()
    pa = G.spec_proposal(a, split="validation", snapshot_id="snap")
    REG.register_hypothesis("Validation · A", {"n_trades": {">=": 30}},
                            {"stage": "CONFIRMATORY", "gate": pa.as_dict()})
    # the same definition again on the same window: settled (reserved by its registration)
    assert G.check(pa).code in (G.CONSUMED_PERIOD, G.SETTLED_ON_THIS_DATA)
    # a material variant: exploring the development data is fine …
    assert G.check(G.spec_proposal(b, split="development")).allowed
    # … but a second confirmatory look on the window the idea already used is not
    vb = G.check(G.spec_proposal(b, split="validation", snapshot_id="snap"))
    assert not vb.allowed and vb.code == G.CONSUMED_PERIOD


def test_a_different_mechanism_is_fresh(empty):
    d = G.check(G.spec_proposal(_spec("V", rules=("require:volume_dryup",)), split="validation",
                                snapshot_id="snap"))
    assert d.allowed and d.code == G.FRESH


# ── the reserved holdout and disclosed exposure ──────────────────────────────────────────────

def test_the_reserved_holdout_needs_an_owner_decision(ledger):
    d = G.check(P("lead:something_new", "2026-01-01", "2026-03-31"))
    assert not d.allowed and d.code == G.HOLDOUT_PROTECTED
    ok = G.check(P("lead:something_new", "2026-01-01", "2026-03-31", holdout_approval="owner-2026-12-xx"))
    assert ok.allowed
    assert any("EXPOSURE-HOLDOUT-2025-11" in x for x in ok.disclosures)   # exposure is disclosed


def test_a_confirmatory_look_needs_identity(ledger):
    d = G.check(G.Proposal(signature="lead:x", stage=G.CONFIRMATORY, start=None, end=None))
    assert not d.allowed and d.code == G.MISSING_IDENTITY


# ── enforcement at the registration boundary (research/registry.py) ──────────────────────────

def test_registry_refuses_a_settled_registration_and_writes_nothing(ledger):
    before = len(REG.list_experiments())
    gate = P("selection:scanner_setups_v1", "2021-01-01", "2021-12-31").as_dict()
    with pytest.raises(G.SettledHypothesis) as exc:
        REG.register_hypothesis("setups again", {"n": {">=": 1}}, {"stage": "CONFIRMATORY", "gate": gate})
    assert exc.value.decision.code == G.SETTLED_ON_THIS_DATA
    assert len(REG.list_experiments()) == before


def test_registry_refuses_a_confirmatory_registration_without_identity(empty):
    with pytest.raises(G.SettledHypothesis) as exc:
        REG.register_hypothesis("bare", {"n": {">=": 1}}, {"stage": "CONFIRMATORY"})
    assert exc.value.decision.code == G.MISSING_IDENTITY
    with pytest.raises(ValueError):                         # SettledHypothesis is a ValueError
        REG.register_hypothesis("holdout", {"n": {">=": 1}},
                                {"stage": "DISCOVERY", "gate": P("lead:y", "2026-01-01", "2026-02-01",
                                                                 stage=G.DISCOVERY).as_dict()})


def test_registry_accepts_fresh_work_and_stays_idempotent(ledger):
    w = {"stage": "CONFIRMATORY",
         "gate": P("selection:scanner_setups_v1", "2027-01-01", "2027-12-31").as_dict()}
    hid = REG.register_hypothesis("setups replication 2027", {"n": {">=": 30}}, w)
    assert REG.register_hypothesis("setups replication 2027", {"n": {">=": 30}}, w) == hid
    # a different definition of a second look at the SAME fresh window is now refused
    w2 = dict(w, note="second look")
    with pytest.raises(G.SettledHypothesis):
        REG.register_hypothesis("setups replication 2027 bis", {"n": {">=": 30}}, w2)


def test_unstructured_discovery_registrations_are_unchanged(empty):
    hid = REG.register_hypothesis("idea", {"dsr": {"gte": 0.95}}, {"w": 1})
    assert REG.get_experiment(hid)["status"] == "REGISTERED"


# ── enforcement at the generation boundary (research/autonomy/hypotheses.py) ──────────────────

def _gap(spec):
    return HYP.EvidenceGap("negative_forward_expectancy", spec.strategy_id,
                           "forward expectancy negative", 0.8, 0.9, True, 0.2)


def test_generator_refuses_a_confirmatory_test_of_a_variant_on_consumed_data(ledger):
    parent = _spec()
    proposal, why = HYP.propose_hypothesis(parent, _gap(parent), {"max_holding_days": 5},
                                           memory=HYP.ResearchMemory(backend=None),
                                           gate_split="validation")
    assert proposal is None and why.startswith("settled: CONSUMED_PERIOD")


def test_generator_allows_fresh_ideas_and_records_the_gate_decision(empty):
    parent = _spec("STR-V", rules=("require:volume_dryup",))
    proposal, child = HYP.propose_hypothesis(parent, _gap(parent), {"max_holding_days": 5},
                                             memory=HYP.ResearchMemory(backend=None),
                                             gate_split="validation")
    assert proposal is not None and proposal.gate_decision["code"] == G.FRESH
    assert child.config_hash() != parent.config_hash()


def test_research_pipeline_stops_at_the_gate(ledger, tmp_path):
    from research.autonomy import research_loop as RL
    from research.auto_research.paper_book import PaperBook
    from research.intelligence.registry import StrategyRegistry
    from research.intelligence.runtime.runtime_state import RuntimeState
    parent = _spec()

    class Brain:
        strategy_registry = StrategyRegistry().build([parent])
        runtime_state = RuntimeState(tmp_path / "rs.json")
        intel_book = PaperBook()
        evaluate_fn = None

    ran = []
    out = RL.execute_pipeline(Brain(), gap=_gap(parent), parent=parent, session_date="2026-12-13",
                              memory=HYP.ResearchMemory(backend=None),
                              experiment_runner=lambda child: ran.append(child))
    assert out["decision"] == "SETTLED" and ran == []          # nothing was run


def test_production_evaluator_is_gated_too(ledger):
    from research.auto_research import providers as Pv

    class NoData:
        snapshot_id = "x"
    rep = Pv.backtest_evaluator(_spec(), "validation", provider=NoData())
    assert rep.invalid_data                                    # refused before any computation
    assert not [r for r in REG.list_experiments() if "Validation" in r["name"]]
