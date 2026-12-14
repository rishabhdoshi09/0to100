"""P0 acceptance: one canonical strategy semantics from discovery to paper (13 Dec 2026).

Synthetic, deterministic panels only. Covers the blueprint's P0 fixtures:
- materially different strategies on the same panel produce different signals;
- a family label no longer selects behaviour (same rules, different family ⇒ same signals);
- a rule that never fires produces zero signals;
- unsupported rules, unavailable data, unsupported orders, stale history and hash mismatches refuse;
- point-in-time: future bars never change an earlier decision;
- the retired adapters are reproduced exactly by their explicit legacy rules;
- the defective evaluator and scanner hook fail closed; discovery samples real rule combinations.
"""
import dataclasses

import pytest

from research.intelligence import strategy_runtime as RT
from research.strategy_studio import discovery as DISC
from research.strategy_studio import semantics as SEM
from research.strategy_studio.spec import StrategySpec


def _spec(sid="S", rules=("require:breakout_pivot",), stop=("structural_stop",), exit_=("target_2r",),
          family="rule_combo", **thresholds):
    th = {"entry_timing": "next_bar_open"}
    th.update(thresholds)
    return StrategySpec(strategy_id=sid, name=sid, version=1, hypothesis="test", family=family,
                        entry_rules=tuple(rules), stop_rules=tuple(stop), exit_rules=tuple(exit_),
                        thresholds=th, max_holding_days=10)


def _flat_then_breakout(n=60, breakout_at=40, volume=True):
    bars = []
    for i in range(n):
        c = 100.0 + (0.2 * (i % 3))                       # flat base, tiny noise
        o, h, l = c - 0.1, c + 0.5, c - 0.5
        if i == breakout_at:
            o, h, l, c = 100.5, 112.0, 100.0, 111.0      # breaks the prior 20-bar pivot
        bars.append(RT.Bar(f"2026-01-{i + 1:03d}", o, h, l, c, 1e6 if volume else None))
    return bars


def _uptrend_with_pullback(n=80, dip_at=70):
    """Steady uptrend; one bar dips to the 20-EMA and closes back up (a pullback, not a breakout)."""
    bars = []
    for i in range(n):
        c = 100.0 * (1.004 ** i)
        o, h, l = c * 0.998, c * 1.003, c * 0.997
        if i == dip_at:
            o, l, c, h = c * 0.95, c * 0.94, c * 0.985, c * 0.99
        bars.append(RT.Bar(f"2026-02-{i + 1:03d}", o, h, l, c, 1e6))
    return bars


def _declining(n=60):
    return [RT.Bar(f"2026-03-{i + 1:03d}", 100 - i * 0.5 + 0.2, 100 - i * 0.5 + 0.4,
                   100 - i * 0.5 - 0.4, 100 - i * 0.5, 1e6) for i in range(n)]


# ── identity and difference ───────────────────────────────────────────────────────────────────

def test_materially_different_specs_produce_different_signals_on_the_same_panel():
    panel = {"BRK": _flat_then_breakout(), "PUL": _uptrend_with_pullback()}
    breakout = _spec("A", rules=("require:breakout_pivot",))
    pullback = _spec("B", rules=("require:pullback_to_ema",), stop=("pullback_low",))
    a = {(s["symbol"], s["date"]) for sym, h in panel.items() for s in RT.entries_for(breakout, sym, h)}
    b = {(s["symbol"], s["date"]) for sym, h in panel.items() for s in RT.entries_for(pullback, sym, h)}
    assert a and b and a != b
    assert ("BRK", "2026-01-041") in a and ("BRK", "2026-01-041") not in b


def test_family_label_no_longer_selects_behaviour():
    hist = _flat_then_breakout()
    as_breakout = _spec("A", family="breakout")
    as_pullback_label = dataclasses.replace(as_breakout, family="pullback")
    sa = [(s["date"], s["entry"], s["stop"], s["target"]) for s in RT.entries_for(as_breakout, "X", hist)]
    sb = [(s["date"], s["entry"], s["stop"], s["target"]) for s in RT.entries_for(as_pullback_label, "X", hist)]
    assert sa and sa == sb


def test_rule_that_never_fires_produces_zero_signals():
    assert RT.entries_for(_spec("Z", rules=("require:breakout_pivot",)), "D", _declining()) == []


def test_signal_carries_spec_hash_and_semantics_version():
    spec = _spec("H")
    sig = RT.entries_for(spec, "X", _flat_then_breakout())[0]
    assert sig["strategy_hash"] == spec.config_hash()
    assert sig["semantics_version"] == SEM.SEMANTICS_VERSION
    assert sig["strategy_id"] == "H" and sig["entry_timing"] == "next_bar_open"


# ── refusals ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rules,code", [
    (("require:support_resistance",), SEM.UNSUPPORTED_RULE),
    (("require:no_such_block",), SEM.UNSUPPORTED_RULE),
    (("buy_when:breakout_pivot",), SEM.UNSUPPORTED_RULE),
    (("require:delivery_pct",), SEM.UNAVAILABLE_DATA),
    (("require:profitability",), SEM.UNAVAILABLE_DATA),
    (("require:sector_strength",), SEM.UNAVAILABLE_DATA),
    ((), SEM.NO_ENTRY_RULES),
])
def test_unexecutable_rules_refuse_with_a_reason(rules, code):
    spec = _spec("R", rules=rules)
    ok, why = RT.is_executable(spec)
    assert not ok and code in why
    with pytest.raises(RT.UnsupportedStrategy) as exc:
        RT.entries_for(spec, "X", _flat_then_breakout())
    assert exc.value.code == code


def test_volume_rule_refuses_when_volume_is_absent_and_runs_when_present():
    spec = _spec("V", rules=("require:breakout_pivot", "require:rel_volume"))
    with pytest.raises(RT.UnsupportedStrategy) as exc:
        RT.entries_for(spec, "X", _flat_then_breakout(volume=False))
    assert exc.value.code == SEM.UNAVAILABLE_DATA
    RT.entries_for(spec, "X", _flat_then_breakout(volume=True))      # executes (no refusal)


def test_unsupported_order_type_refuses():
    spec = _spec("O", entry_timing="limit_midday")
    with pytest.raises(RT.UnsupportedStrategy) as exc:
        RT.entries_for(spec, "X", _flat_then_breakout())
    assert exc.value.code == SEM.UNSUPPORTED_ORDER


def test_unsupported_stop_and_exit_refuse():
    for kw in ({"stop": ("trailing_magic",)}, {"exit_": ("moonshot",)}):
        ok, why = RT.is_executable(_spec("E", **kw))
        assert not ok and SEM.UNSUPPORTED_RULE in why


def test_stale_history_refuses():
    hist = _flat_then_breakout()
    SEM.require_current(hist, hist[-1].date)                       # current: fine
    with pytest.raises(SEM.RuleRefused) as exc:
        SEM.require_current(hist[:-1], hist[-1].date)
    assert exc.value.code == SEM.STALE_HISTORY


def test_signal_from_another_spec_or_version_is_refused():
    a, b = _spec("A"), _spec("A", rules=("require:breakout_pivot", "require:gap_up"))
    sig = RT.entries_for(a, "X", _flat_then_breakout())[0]
    RT.verify_signal(a, sig)
    with pytest.raises(RT.UnsupportedStrategy) as exc:
        RT.verify_signal(b, sig)                                    # same id, different rules
    assert exc.value.code == SEM.HASH_MISMATCH
    with pytest.raises(RT.UnsupportedStrategy):
        RT.verify_signal(a, dict(sig, semantics_version=SEM.SEMANTICS_VERSION + 1))


# ── point in time ─────────────────────────────────────────────────────────────────────────────

def test_future_bars_never_change_an_earlier_decision():
    spec = _spec("P")
    base = _flat_then_breakout(n=41)                                # ends on the breakout bar
    fut = _flat_then_breakout(n=60)
    fut[45] = RT.Bar(fut[45].date, 50, 51, 1, 2, 1e6)              # a wild future bar
    s1 = SEM.evaluate_single(spec, base, 40, symbol="X")
    s2 = SEM.evaluate_single(spec, fut, 40, symbol="X")
    assert s1 is not None and s1 == s2


# ── legacy adapters reproduced exactly by explicit rules ──────────────────────────────────────

def test_legacy_breakout_rules_reproduce_the_retired_adapter():
    bars = [RT.Bar(f"d{i}", 100, 101, 99, 100) for i in range(25)]
    bars.append(RT.Bar("d25", 100, 112, 100, 111))
    spec = dataclasses.replace(_spec("L"), family="breakout", **SEM.legacy_family_rules("breakout"))
    sigs = RT.entries_for(spec, "AAA", bars)
    assert len(sigs) == 1 and sigs[0]["date"] == "d25"
    # retired adapter: entry = close, stop = base low, target = close + 2 * (close - base low)
    assert (sigs[0]["entry"], sigs[0]["stop"], sigs[0]["target"]) == (111, 99, 111 + 2 * (111 - 99))


def test_cross_sectional_ranks_by_its_key_and_respects_top_n_and_universe():
    def series(growth, n=130, missing_last=False):
        out = [RT.Bar(f"x{i:03d}", 100 * growth ** i, 100 * growth ** i * 1.01,
                      100 * growth ** i * 0.99, 100 * growth ** i, 1e6) for i in range(n)]
        return out[:-1] if missing_last else out
    uni = {"FAST": series(1.010), "MID": series(1.005), "SLOW": series(1.001),
           "GONE": series(1.020, missing_last=True)}               # not trading on the decision date
    spec = _spec("XS", rules=("require:universe_member",), stop=("atr_stop",), exit_=("atr_target",),
                 family="cross_sectional_momentum", rank_by="ret_126", top_n=2)
    sigs = RT.signals(spec, "x129", uni)
    assert [s["symbol"] for s in sigs] == ["FAST", "MID"]          # ranked, top 2, GONE excluded


def test_cross_sectional_without_a_rank_key_refuses():
    spec = _spec("XS", rules=("require:trend_above_50dma",), family="cross_sectional_momentum",
                 rank_by="no_such_key")
    assert not RT.is_executable(spec)[0]


# ── defective paths fail closed ───────────────────────────────────────────────────────────────

def test_backtest_evaluator_no_longer_returns_one_backtest_for_every_spec(monkeypatch):
    from research.auto_research import providers as P
    import research.momentum_breakout.runner as R
    monkeypatch.setattr(R, "run_evidence", lambda *a, **k: pytest.fail("EXP-006 must not run"))
    for spec in (_spec("A"), _spec("B", rules=("require:pullback_to_ema",))):
        rep = P.backtest_evaluator(spec, "train")
        assert rep.invalid_data and rep.n_trades == 0 and rep.verdict == "INCONCLUSIVE"


def test_scanner_hook_no_longer_trades_scanner_results_under_a_strategy_name(monkeypatch):
    from research.auto_research import providers as P
    from scan import auto_scan
    monkeypatch.setattr(auto_scan, "get_results",
                        lambda: ([{"symbol": "AAA", "entry": 10, "stop": 9, "target": 12}], 1, "t", "ok"),
                        raising=False)

    monkeypatch.setattr(P, "research_provider", lambda: None)     # no pinned research snapshot

    class PS:
        spec = _spec("PS")
    assert P.signals_for(PS(), "2026-12-11") == []


def test_discovery_samples_rule_combinations_not_prefixes():
    from research.strategy_studio import grammar as G
    cands = DISC.generate(DISC.DiscoveryBudget(seed=7, max_search_attempts=88))

    def blocks(c):
        return [r.split(":", 1)[1] for r in c.entry_rules]

    def family_order(c):            # the PIT-available blocks generate() chooses from, in order
        return [b for b in G.FAMILY_BLOCKS[c.family] if G.is_pit_available(b)]

    non_prefix = [c for c in cands if blocks(c) != family_order(c)[:len(blocks(c))]]
    assert non_prefix, "every candidate was a prefix of its family's block list"


def test_registry_disables_a_spec_whose_rules_cannot_execute():
    from research.intelligence import registry as REG
    reg = REG.StrategyRegistry().build([_spec("OK", family="breakout"),
                                        _spec("NO", rules=("require:sector_strength",), family="breakout")])
    d = {k: v.as_dict() for k, v in reg.by_id.items()}
    assert d["OK"]["runtime_supported"] is True
    assert d["NO"]["runtime_supported"] is False
    assert any("rules not executable" in r for r in d["NO"]["disabled_reasons"])
