"""P0 acceptance gap 4: evidence from the retired family adapters (semantics epoch 0) cannot reach
allocation, readiness or promotion through any remaining consumer (13 Dec 2026).

Consumers audited (docs/research/p0_p1_acceptance_gaps_2026-12-13.md):
- RuntimeState.allocation_pct → AB.decide(current_risk=…)  ⇒ epoch guard resets it on load/get;
- RuntimeState card/allocation links and forward lifecycle   ⇒ reset; restrictive facts kept;
- PaperBook closed trades → Evidence Card forward returns     ⇒ only same-epoch, same-hash trades;
- PaperBook per-strategy stats → calibration / diagnostics    ⇒ spec-scoped (current epoch);
- PaperAutonomy.trade_day                                     ⇒ refuses unverified signals.
"""
import json

from research.auto_research.paper_book import ClosedTrade, PaperBook
from research.intelligence.runtime import autonomous_loop as LOOP
from research.intelligence.runtime.runtime_state import RuntimeState
from research.strategy_studio import semantics as SEM
from research.strategy_studio.spec import StrategySpec


def _spec(sid="STR-0001", rules=("require:breakout_pivot",)):
    return StrategySpec(strategy_id=sid, name=sid, version=1, hypothesis="t", family="rule_combo",
                        entry_rules=tuple(rules), stop_rules=("structural_stop",),
                        exit_rules=("target_2r",), thresholds={"entry_timing": "next_bar_open"},
                        max_holding_days=10)


def _legacy_state_file(tmp_path, **over):
    st = {"strategy_id": "STR-0001", "family": "breakout", "lifecycle": "APPROVED_FOR_PAPER",
          "allocation_pct": 0.5, "risk_budget_pct": 0.5, "latest_card_id": "card-legacy",
          "latest_allocation_id": "alloc-legacy", "consecutive_failures": 2,
          "pause_reason": "owner pause", "retire_reason": "", "cooldown_until": "2026-12-20",
          "unsupported_runtime": True, "data_warning": True, "last_cycle_id": "c-old"}
    st.update(over)
    p = tmp_path / "runtime_state.json"
    p.write_text(json.dumps({"strategies": {st["strategy_id"]: st}, "completed_cycles": ["c-old"],
                             "last_completed_cycle": "c-old"}))
    return p


def test_legacy_state_loses_allocation_links_and_forward_stage_but_keeps_restrictions(tmp_path):
    rs = RuntimeState(_legacy_state_file(tmp_path))
    assert rs.load_error == ""
    assert rs.epoch_resets == ["STR-0001"]
    st = rs.strategies["STR-0001"]
    assert st.allocation_pct == 0.0 and st.risk_budget_pct == 0.0
    assert st.latest_card_id == "" and st.latest_allocation_id == ""
    assert st.lifecycle == "PAPER_EVALUATION"                    # forward stage not carried over
    assert st.unsupported_runtime is False and st.data_warning is False   # re-derived next cycle
    # restrictive facts survive the epoch change
    assert st.pause_reason == "owner pause" and st.cooldown_until == "2026-12-20"
    assert st.consecutive_failures == 2
    assert st.semantics_version == SEM.SEMANTICS_VERSION
    assert f"v0→v{SEM.SEMANTICS_VERSION}" in st.legacy_reset and "allocation=0.5" in st.legacy_reset
    assert rs.completed_cycles == {"c-old"}                     # idempotency records untouched


def test_a_retired_legacy_strategy_stays_retired(tmp_path):
    rs = RuntimeState(_legacy_state_file(tmp_path, lifecycle="RETIRED", retire_reason="owner retire"))
    st = rs.strategies["STR-0001"]
    assert st.lifecycle == "RETIRED" and st.retire_reason == "owner retire"


def test_epoch_guard_is_idempotent_across_save_and_reload(tmp_path):
    p = _legacy_state_file(tmp_path)
    rs = RuntimeState(p)
    note = rs.strategies["STR-0001"].legacy_reset
    rs.save()
    again = RuntimeState(p)
    assert again.epoch_resets == []
    assert again.strategies["STR-0001"].legacy_reset == note
    # a current-epoch allocation earned after the reset is kept on reload
    again.get("STR-0001").allocation_pct = 0.25
    again.save()
    assert RuntimeState(p).get("STR-0001").allocation_pct == 0.25


def test_new_state_is_born_in_the_current_epoch():
    rs = RuntimeState()
    st = rs.get("STR-NEW", "rule_combo")
    assert st.semantics_version == SEM.SEMANTICS_VERSION and st.legacy_reset == ""


def test_allocation_brain_sees_zero_current_risk_for_a_legacy_strategy(tmp_path):
    rs = RuntimeState(_legacy_state_file(tmp_path))
    current_risk = {sid: rs.get(sid).allocation_pct for sid in ("STR-0001",)}   # the loop's read
    assert current_risk == {"STR-0001": 0.0}


def _trade(sid, R, *, semantics_version=0, strategy_hash=""):
    return ClosedTrade(sid, "AAA", 100, 100 + 10 * R, 90, 10, "2026-08-01", "2026-08-05", "TARGET",
                       R, 100.0 * R, semantics_version=semantics_version, strategy_hash=strategy_hash)


def test_forward_evidence_counts_only_same_epoch_same_rules_trades():
    spec = _spec()
    other = _spec(rules=("require:pullback_to_ema",))
    book = PaperBook(capital=100_000)
    book.closed = [
        _trade(spec.strategy_id, 3.0),                                              # legacy adapter
        _trade(spec.strategy_id, 2.0, semantics_version=SEM.SEMANTICS_VERSION,
               strategy_hash=other.config_hash()),                                  # earlier rule set
        _trade(spec.strategy_id, -0.5, semantics_version=SEM.SEMANTICS_VERSION,
               strategy_hash=spec.config_hash()),                                   # this spec, now
    ]
    assert [t.realized_R for t in book.strategy_trades(spec.strategy_id, spec)] == [-0.5]
    assert book.r_stats(spec.strategy_id, spec=spec)["n"] == 1
    assert book.stats(spec.strategy_id, spec=spec)["expectancy_R"] == -0.5
    assert book.stats(spec.strategy_id)["n_trades"] == 3                     # unscoped view unchanged
    assert [t for t in book.closed if LOOP._same_epoch(t, spec)] == [book.closed[2]]


def test_evidence_card_ignores_legacy_forward_trades(monkeypatch):
    """_run_brain1 builds the card from current-epoch trades only (legacy +3R winners ignored)."""
    spec = _spec()
    book = PaperBook(capital=100_000)
    book.closed = [_trade(spec.strategy_id, 3.0) for _ in range(40)]
    seen = {}

    def fake_card(sdef, **kw):
        seen.update(kw)
        raise StopIteration

    monkeypatch.setattr(LOOP.EB, "build_card", fake_card)

    class Ctx:
        strategies = [spec]
        data_snapshot_id = "snap"
        as_of_date = "2026-12-14"
        dataset_tier = ""

    class Store:
        def append(self, rec):
            return True

    try:
        LOOP._run_brain1(Ctx(), Store(), book, None, {}, {})
    except StopIteration:
        pass
    assert seen["forward_returns"] == [] and seen["out_of_sample_trades"] == 0


def test_closed_trade_carries_the_positions_epoch():
    spec = _spec()
    book = PaperBook(capital=100_000)
    pos = book.open_position(spec.strategy_id, "AAA", 100, 95, 110, "2026-12-01", 10,
                             semantics_version=SEM.SEMANTICS_VERSION,
                             strategy_hash=spec.config_hash())
    assert pos is not None
    book.mark({"AAA": (100, 112, 99, 111)}, "2026-12-02")
    assert book.closed and book.closed[-1].semantics_version == SEM.SEMANTICS_VERSION
    assert book.closed[-1].strategy_hash == spec.config_hash()
    assert book.r_stats(spec.strategy_id, spec=spec)["n"] == 1


def test_old_book_records_load_as_epoch_zero():
    book = PaperBook(capital=100_000)
    book.open_position("STR-0001", "AAA", 100, 95, 110, "2026-12-01", 10)
    book.mark({"AAA": (100, 112, 99, 111)}, "2026-12-02")
    raw = book.closed[-1].as_dict()
    raw.pop("semantics_version"); raw.pop("strategy_hash")
    t = ClosedTrade(**raw)                                     # a pre-P0 record still loads …
    assert t.semantics_version == 0 and t.strategy_hash == ""  # … as legacy evidence
