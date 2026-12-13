"""P0 acceptance gap 1: the canonical research → verification → paper path (13 Dec 2026).

Synthetic, deterministic point-in-time panel (labelled synthetic, never market evidence). Covers:
- the evaluator runs the spec's OWN rules on a REGISTERED split; different rules ⇒ different trades;
- unknown splits and the reserved holdout are refused; nothing is read past a split's end;
- the independent verifier passes a clean run and catches altered, invented, dropped, out-of-split
  and foreign evidence;
- the production evaluator gates, pre-registers (once), evaluates and verifies a validation look;
- signals_for executes the spec on the exact session and refuses a stale snapshot;
- the discovery loop screens on development, validates survivors, never touches the holdout.
"""
import dataclasses
import json
import math
from datetime import date, timedelta

import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.auto_research import canonical_evaluator as CE
from research.auto_research import evidence_verifier as VER
from research.auto_research import providers as P
from research.intelligence import strategy_runtime as RT
from research.strategy_studio import semantics as SEM
from research.strategy_studio.spec import StrategySpec


def _spec(sid, rules=("require:breakout_pivot",), stop=("structural_stop",), exit_=("target_2r",),
          hold=5, **th):
    thresholds = {"entry_timing": "close"}
    thresholds.update(th)
    return StrategySpec(strategy_id=sid, name=sid, version=1, hypothesis="t", family="rule_combo",
                        entry_rules=tuple(rules), stop_rules=tuple(stop), exit_rules=tuple(exit_),
                        thresholds=thresholds, max_holding_days=hold)


def _sessions(start="2024-01-01", end="2025-12-31"):
    d, out = date.fromisoformat(start), []
    while d <= date.fromisoformat(end):
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _series(days, phase, period=37):
    """Deterministic waves: flat bases, then a breakout, then a pullback — both rules fire."""
    bars, price = [], 100.0 + phase
    for k, d in enumerate(days):
        x = (k + phase) % period
        if x < 22:
            drift = 0.02 * math.sin(k + phase)
        elif x == 22:
            drift = 4.0                                   # breakout above the 20-bar pivot
        elif x < 30:
            drift = 0.6
        else:
            drift = -0.9                                  # pullback toward the 20 EMA
        o = price
        price = max(5.0, price + drift)
        hi, lo = max(o, price) * 1.004, min(o, price) * 0.996
        bars.append(RT.Bar(d, round(o, 4), round(hi, 4), round(lo, 4), round(price, 4), 1e6))
    return bars


class Panel:
    is_synthetic = True

    def __init__(self, n_symbols=6, end="2025-12-31", latest=None):
        days = _sessions(end=end)
        self.hist = {f"S{i}": _series(days, phase=5 * i) for i in range(n_symbols)}
        self.snapshot_id = "synthetic-panel-v1"
        self._latest = latest or days[-1]

    def symbols(self):
        return sorted(self.hist)

    def bars(self, symbol, through, adjustment="raw"):
        return [b for b in self.hist.get(symbol, []) if b.date <= through]

    def benchmark(self, through, name=None):
        return []

    def universe(self, on_date):
        return sorted(s for s, h in self.hist.items() if any(b.date == on_date for b in h))

    def latest_available_date(self):
        return self._latest


BREAKOUT = _spec("STR-BRK")
PULLBACK = _spec("STR-PUL", rules=("require:pullback_to_ema",), stop=("pullback_low",))


@pytest.fixture(scope="module")
def panel():
    return Panel()


@pytest.fixture(scope="module")
def dev_breakout(panel):
    return CE.evaluate(BREAKOUT, "development", panel)


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    monkeypatch.setattr(P, "_archive", lambda *a, **k: None)
    return tmp_path


# ── the evaluator executes the spec's own rules on a registered split ────────────────────────

def test_different_rules_give_different_evidence_on_the_same_panel(panel, dev_breakout):
    pul = CE.evaluate(PULLBACK, "development", panel)
    assert not dev_breakout.refusal and not pul.refusal
    assert dev_breakout.report.n_trades > 0 and pul.report.n_trades > 0
    brk_days = {(t["symbol"], t["signal_date"]) for t in dev_breakout.trades}
    pul_days = {(t["symbol"], t["signal_date"]) for t in pul.trades}
    assert brk_days != pul_days
    assert all(t["strategy_hash"] == BREAKOUT.config_hash() for t in dev_breakout.trades)
    assert all(s["semantics_version"] == SEM.SEMANTICS_VERSION for s in dev_breakout.signals)
    assert dev_breakout.report.is_synthetic is True                 # never market evidence


@pytest.mark.parametrize("split,code", [("train", CE.UNKNOWN_SPLIT), ("holdout", CE.UNKNOWN_SPLIT),
                                        ("untouched_test", CE.HOLDOUT_PROTECTED)])
def test_unknown_splits_and_the_holdout_are_refused(panel, split, code):
    ev = CE.evaluate(BREAKOUT, split, panel)
    assert ev.refusal.startswith(code) and ev.report.invalid_data and ev.report.n_trades == 0


def test_no_signal_or_exit_reads_past_the_split_end(panel, dev_breakout):
    val = CE.evaluate(BREAKOUT, "validation", panel)
    for ev, (lo, hi) in ((dev_breakout, ("0000", "2024-10-31")), (val, ("2024-11-01", "2025-10-31"))):
        assert ev.trades
        for t in ev.trades:
            assert lo <= t["signal_date"] < t["exit_date"] <= hi
        assert all(s["date"] <= hi for s in ev.signals)
        assert all(t["exit_date"] < CE.HOLDOUT_START for t in ev.trades)


def test_bars_after_the_split_cannot_change_its_evidence(panel, dev_breakout):
    wild = Panel()
    for sym, bars in wild.hist.items():
        wild.hist[sym] = [b if b.date <= "2024-10-31" else RT.Bar(b.date, 1, 500, 0.5, 2, 9e9)
                          for b in bars]
    again = CE.evaluate(BREAKOUT, "development", wild)
    assert again.ledger_hash() == dev_breakout.ledger_hash()


def test_unexecutable_spec_is_refused_with_its_reason(panel):
    ev = CE.evaluate(_spec("NO", rules=("require:delivery_pct",)), "development", panel)
    assert ev.refusal.startswith(CE.NOT_EXECUTABLE) and ev.report.invalid_data


# ── independent verification ──────────────────────────────────────────────────────────────────

def test_verifier_accepts_a_clean_evaluation(panel, dev_breakout):
    v = VER.verify(BREAKOUT, dev_breakout, panel)
    assert v.ok, v.mismatches[:5]
    assert v.checked_sessions == len(dev_breakout.sessions) and v.checked_trades > 0


def _copy(ev):
    return dataclasses.replace(ev, report=dataclasses.replace(ev.report),
                               signals=[dict(s) for s in ev.signals],
                               trades=[dict(t) for t in ev.trades], sessions=list(ev.sessions))


def _mismatch(panel, ev, needle, spec=BREAKOUT):
    v = VER.verify(spec, ev, panel)
    assert not v.ok
    assert any(needle in m for m in v.mismatches), v.mismatches[:5]


def test_verifier_detects_an_altered_signal(panel, dev_breakout):
    bad = _copy(dev_breakout)
    bad.signals[0]["entry"] = float(bad.signals[0]["entry"]) * 1.05
    _mismatch(panel, bad, "entry")


def test_verifier_detects_an_invented_signal(panel, dev_breakout):
    bad = _copy(dev_breakout)
    logged = {(s["date"], s["symbol"]) for s in bad.signals}
    quiet = next(d for d in bad.sessions if (d, "S0") not in logged)    # the spec did not fire
    bad.signals.append(dict(bad.signals[0], symbol="S0", date=quiet, status="REFUSED", reason="x"))
    _mismatch(panel, bad, "ledger has 1, replay has 0")


def test_verifier_detects_a_dropped_losing_trade(panel, dev_breakout):
    bad = _copy(dev_breakout)
    loser = min(bad.trades, key=lambda t: t["net_R"])
    key = (loser["signal_date"], loser["symbol"])
    bad.trades = [t for t in bad.trades if (t["signal_date"], t["symbol"]) != key]
    bad.signals = [s for s in bad.signals if (s["date"], s["symbol"]) != key]
    _mismatch(panel, bad, "ledger has 0, replay has 1")


def test_verifier_detects_tampered_results(panel, dev_breakout):
    bad = _copy(dev_breakout)
    bad.report.net_expectancy_R += 0.5
    _mismatch(panel, bad, "report net_expectancy_R")
    bad2 = _copy(dev_breakout)
    bad2.trades[0]["exit_price"] = float(bad2.trades[0]["exit_price"]) * 3
    _mismatch(panel, bad2, "exit_price")


def test_verifier_detects_holdout_and_foreign_evidence(panel, dev_breakout):
    bad = _copy(dev_breakout)
    bad.trades[0]["exit_date"] = "2025-11-03"
    _mismatch(panel, bad, "inside the protected holdout")
    _mismatch(panel, dev_breakout, "another spec", spec=PULLBACK)
    bad3 = _copy(dev_breakout)
    bad3.splits_hash = "0" * 16
    _mismatch(panel, bad3, "unregistered split")


# ── production evaluator: gate → pre-register → evaluate → verify ───────────────────────────────

def test_production_evaluator_produces_verified_per_spec_evidence(stores, panel):
    rep = P.backtest_evaluator(BREAKOUT, "development", provider=panel)
    assert not rep.invalid_data and rep.n_trades > 0 and rep.is_synthetic
    other = P.backtest_evaluator(PULLBACK, "development", provider=panel)
    assert (other.n_trades, other.net_expectancy_R) != (rep.n_trades, rep.net_expectancy_R)
    assert REG.list_experiments() == []                   # development screening is not a look


def test_validation_look_is_preregistered_verified_and_spent_once(stores, panel):
    rep = P.backtest_evaluator(BREAKOUT, "validation", provider=panel)
    assert not rep.invalid_data
    rows = REG.list_experiments()
    assert len(rows) == 1
    window = json.loads(rows[0]["data_window"])
    assert window["stage"] == "CONFIRMATORY" and window["gate"]["definition_hash"] == BREAKOUT.config_hash()
    result = json.loads(rows[0]["result"])
    assert result["verified"] == 1 and result["provenance"]["split"] == "validation"
    assert rows[0]["status"] in ("PROMOTED", "REJECTED")
    again = P.backtest_evaluator(BREAKOUT, "validation", provider=panel)
    assert again.invalid_data                              # the look is spent


def test_unverified_evaluation_is_not_evidence(stores, panel, monkeypatch):
    monkeypatch.setattr(VER, "verify", lambda *a, **k: VER.VerificationReport(ok=False, mismatches=["x"]))
    rep = P.backtest_evaluator(BREAKOUT, "validation", provider=panel)
    assert rep.invalid_data and rep.verdict == "INCONCLUSIVE"
    row = REG.list_experiments()[0]
    assert json.loads(row["result"])["verified"] == 0 and row["status"] == "REJECTED"


def test_production_evaluator_refuses_the_holdout_and_no_data(stores, panel, monkeypatch):
    assert P.backtest_evaluator(BREAKOUT, "untouched_test", provider=panel).invalid_data
    monkeypatch.setattr(P, "research_provider", lambda: None)
    assert P.backtest_evaluator(BREAKOUT, "development").invalid_data
    assert REG.list_experiments() == []


# ── paper entries: canonical, exact-session, verified ──────────────────────────────────────────

class _PS:
    def __init__(self, spec):
        self.spec = spec


def test_signals_for_runs_the_specs_rules_on_the_exact_session(panel, dev_breakout):
    day = dev_breakout.trades[0]["signal_date"]
    live = Panel(end=day, latest=day)
    got = P.signals_for(_PS(BREAKOUT), day, provider=live)
    assert got and all(s["date"] == day and s["strategy_hash"] == BREAKOUT.config_hash() for s in got)
    expected = RT.signals(BREAKOUT, day, {s: live.bars(s, day) for s in live.universe(day)})
    assert got == expected
    for sig in got:
        RT.verify_signal(BREAKOUT, sig)


def test_signals_for_refuses_a_stale_snapshot_and_unexecutable_rules(panel, dev_breakout):
    day = dev_breakout.trades[0]["signal_date"]
    stale = Panel(end=day, latest="2024-01-05")
    assert P.signals_for(_PS(BREAKOUT), day, provider=stale) == []
    live = Panel(end=day, latest=day)
    assert P.signals_for(_PS(_spec("NO", rules=("require:fundamentals",))), day, provider=live) == []


# ── discovery loop: development → validation, never the holdout ────────────────────────────────

def test_discovery_loop_never_evaluates_the_untouched_test(tmp_path):
    from research.auto_research.loop import run_cycle
    from research.auto_research.thread import ResearchThread
    from research.strategy_studio import discovery as DISC
    seen = []

    def evaluator(spec, split):
        seen.append(split)
        return DISC.EvidenceReport(n_trades=120, n_symbols=40, gross_expectancy_R=0.3,
                                   net_expectancy_R=0.2, cost_drag_R=0.1, p_value=0.01,
                                   max_drawdown=0.1, is_synthetic=True, verdict="PASS")

    run_cycle(1, ResearchThread(), dataset_status={"color": "green", "can_run": True},
              evaluate_fn=evaluator, max_candidates=4)
    assert seen and "untouched_test" not in seen
    assert set(seen) <= {"development", "validation"} and "validation" in seen
