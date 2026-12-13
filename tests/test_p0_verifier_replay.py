"""P0 final acceptance: the independent verifier REPLAYS an evaluation and catches forged evidence.

Every forgery below is made internally consistent - the ledger's own arithmetic and the report are
recomputed after tampering - so it can only be caught by an independent reconstruction of the eligible
sessions, the signals, the book (sizing, refusals, exits), the transaction costs and the metrics.
Synthetic panel (labelled synthetic), deterministic.
"""
import dataclasses

import pytest

from research.auto_research import canonical_evaluator as CE
from research.auto_research import evidence_verifier as VER
from research.auto_research.costs import india_cash_costs
from research.intelligence import strategy_runtime as RT
from tests.test_p0_canonical_path import BREAKOUT, Panel, _sessions


def _volatile_series(days, phase, period=31):
    """Flat base, a breakout, then a path that depends on the symbol: a straight run to the target,
    a gap down through the stop, a slow fade into the stop, or a rise that arms the breakeven trail
    and then falls back to it. Every exit rule of the book is exercised."""
    bars, price = [], 100.0 + 3 * phase
    path = phase % 4
    for k, d in enumerate(days):
        x = (k + 7 * phase) % period
        o = price
        gap = False
        if x < 22:
            price += 0.03 * ((k * 7 + phase) % 5 - 2)
        elif x == 22:
            price += 5.0                                          # breakout above the 20-bar pivot
        elif path == 0:
            price += 3.0                                          # runs to the 2R target
        elif path == 1 and x == 24:
            o = price * 0.80; price = o * 0.99; gap = True        # gap through the stop
        elif path == 2:
            price -= 1.4                                          # fades into the stop
        elif path == 3:
            price += 1.6 if x < 26 else -2.2                      # arms the trail, then falls back
        hi = max(o, price) * 1.003
        lo = min(o, price) * 0.997
        if gap:
            hi = o * 1.001
        bars.append(RT.Bar(d, round(o, 4), round(hi, 4), round(lo, 4), round(price, 4), 1e6))
    return bars


class VolatilePanel(Panel):
    def __init__(self, n_symbols=8):
        days = _sessions(end="2024-12-31")
        self.hist = {f"V{i}": _volatile_series(days, i) for i in range(n_symbols)}
        self.snapshot_id = "synthetic-volatile-v1"
        self._latest = days[-1]


@pytest.fixture(scope="module")
def panel():
    return Panel()


@pytest.fixture(scope="module")
def clean(panel):
    return CE.evaluate(BREAKOUT, "development", panel)


def _copy(ev):
    return dataclasses.replace(ev, report=dataclasses.replace(ev.report),
                               signals=[dict(s) for s in ev.signals],
                               trades=[dict(t) for t in ev.trades], sessions=list(ev.sessions))


def _consistent_report(ev):
    """What a careful forger does: make the report agree with the forged ledger."""
    ev.report = CE._summarise(ev.trades, len(ev.sessions), ev.report.max_drawdown, ev.report.is_synthetic)
    return ev


def _reprice(t, exit_fill, *, cost=None):
    """Recompute a trade's economics exactly as the ledger would, for a forged exit or cost."""
    r_unit = t["entry_price"] - t["stop"]
    t["exit_price"] = round(exit_fill, 6)
    t["cost"] = india_cash_costs(t["entry_price"], exit_fill, t["qty"]) if cost is None else cost
    t["pnl"] = round((exit_fill - t["entry_price"]) * t["qty"] - t["cost"], 6)
    t["net_R"] = round(t["pnl"] / (t["qty"] * r_unit), 6)
    t["gross_R"] = round((exit_fill - t["entry_price"]) / r_unit, 6)
    return t


def _caught(panel, ev, needle):
    v = VER.verify(BREAKOUT, ev, panel)
    assert not v.ok, "forgery passed verification"
    assert any(needle in m for m in v.mismatches), v.mismatches[:6]
    return v


# ── the clean run is reproduced exactly, including its portfolio refusals ─────────────────────────

def test_clean_evaluation_is_reproduced_exactly(panel, clean):
    v = VER.verify(BREAKOUT, clean, panel)
    assert v.ok, v.mismatches[:6]
    assert v.replayed_trades == len(clean.trades) > 0
    assert v.checked_sessions == len(clean.sessions)


def test_the_panel_exercises_portfolio_refusals(clean):
    reasons = {s.get("reason") for s in clean.signals if s["status"] == "REFUSED"}
    assert reasons, "the fixture must produce book refusals so the replay checks them"


# ── adversarial: omitted losing sessions ──────────────────────────────────────────────────────────

def test_omitted_losing_sessions_are_caught(panel, clean):
    bad = _copy(clean)
    losing_days = {t["signal_date"] for t in bad.trades if t["net_R"] < 0}
    assert losing_days
    drop = sorted(losing_days)[:3]
    bad.sessions = [d for d in bad.sessions if d not in drop]
    bad.signals = [s for s in bad.signals if s["date"] not in drop]
    bad.trades = [t for t in bad.trades if t["signal_date"] not in drop]
    _consistent_report(bad)
    assert bad.report.net_expectancy_R > clean.report.net_expectancy_R      # the forgery flatters
    _caught(panel, bad, "session universe differs")


# ── adversarial: falsified exits ──────────────────────────────────────────────────────────────────

def test_falsified_exit_is_caught(panel, clean):
    bad = _copy(clean)
    loser = next(t for t in bad.trades if t["net_R"] < 0)
    sig = next(s for s in bad.signals if (s["date"], s["symbol"]) == (loser["signal_date"], loser["symbol"]))
    loser["exit_reason"] = "TARGET"                                       # "it hit the target instead"
    _reprice(loser, float(sig["target"]) * (1 - CE.EXECUTION["slippage_bps"] / 1e4))
    _consistent_report(bad)
    _caught(panel, bad, "exit_reason")


def test_falsified_exit_date_is_caught(panel, clean):
    bad = _copy(clean)
    t = next(t for t in bad.trades if t["exit_reason"] == "MAX_HOLD")
    t["exit_date"] = bad.sessions[bad.sessions.index(t["signal_date"]) + 2] if t["signal_date"] in bad.sessions else t["exit_date"]
    _caught(panel, bad, "exit_date")


# ── adversarial: understated costs ────────────────────────────────────────────────────────────────

def test_understated_costs_are_caught(panel, clean):
    bad = _copy(clean)
    for t in bad.trades:
        _reprice(t, t["exit_price"], cost=round(t["cost"] * 0.5, 2))         # half the friction
    _consistent_report(bad)
    assert bad.report.cost_drag_R < clean.report.cost_drag_R
    _caught(panel, bad, "cost")


def test_a_dropped_dp_charge_alone_is_caught(panel, clean):
    bad = _copy(clean)
    t = bad.trades[0]
    _reprice(t, t["exit_price"], cost=round(t["cost"] - 15.34, 2))          # DP omitted on one trade
    _consistent_report(bad)
    _caught(panel, bad, "cost")


# ── adversarial: duplicate trades ─────────────────────────────────────────────────────────────────

def test_duplicate_trades_are_caught(panel, clean):
    bad = _copy(clean)
    winner = max(bad.trades, key=lambda t: t["net_R"])
    sig = next(s for s in bad.signals if (s["date"], s["symbol"]) == (winner["signal_date"], winner["symbol"]))
    bad.trades.append(dict(winner))
    bad.signals.append(dict(sig))
    _consistent_report(bad)
    _caught(panel, bad, "ledger has 2, replay has 1")


# ── adversarial: portfolio refusals and sizing ────────────────────────────────────────────────────

def test_hidden_refusal_is_caught(panel, clean):
    """A REFUSED signal reported as TAKEN with a winning trade the book could never have opened."""
    bad = _copy(clean)
    s = next(s for s in bad.signals if s["status"] == "REFUSED")
    s["status"] = "TAKEN"; s.pop("reason", None)
    _caught(panel, bad, "status")


def test_inflated_position_size_is_caught(panel, clean):
    bad = _copy(clean)
    t = max(bad.trades, key=lambda t: t["net_R"])
    t["qty"] = t["qty"] * 3
    _reprice(t, t["exit_price"])
    _caught(panel, bad, "qty")


def test_unregistered_execution_configuration_is_refused(panel, clean):
    bad = _copy(clean)
    bad.execution = dict(bad.execution, slippage_bps=0.0)
    _caught(panel, bad, "unregistered execution configuration")


def test_doctored_metrics_are_caught(panel, clean):
    for field, value in (("p_value", 0.001), ("max_drawdown", 0.0), ("verdict", "PASS"), ("max_symbol_share", 0.01)):
        bad = _copy(clean)
        setattr(bad.report, field, value)
        if getattr(clean.report, field) == value:
            continue
        _caught(panel, bad, f"report {field}")


# ── every exit rule of the book is reproduced by the independent replay ──────────────────────────

def test_replay_reproduces_every_exit_type():
    panel = VolatilePanel()
    ev = CE.evaluate(BREAKOUT, "development", panel)
    reasons = {t["exit_reason"] for t in ev.trades}
    assert {"TARGET", "STOP", "MAX_HOLD"} <= reasons, reasons
    assert reasons & {"GAP_STOP", "GAP_TARGET"}, reasons
    assert reasons & {"BREAKEVEN_STOP", "GAP_BREAKEVEN"}, reasons
    v = VER.verify(BREAKOUT, ev, panel)
    assert v.ok, v.mismatches[:6]


def test_falsified_stop_on_the_volatile_panel_is_caught():
    panel = VolatilePanel()
    ev = CE.evaluate(BREAKOUT, "development", panel)
    bad = _copy(ev)
    t = next(t for t in bad.trades if t["exit_reason"] in ("STOP", "GAP_STOP"))
    sig = next(s for s in bad.signals if (s["date"], s["symbol"]) == (t["signal_date"], t["symbol"]))
    t["exit_reason"] = "TARGET"
    _reprice(t, float(sig["target"]) * (1 - CE.EXECUTION["slippage_bps"] / 1e4))
    _consistent_report(bad)
    _caught(panel, bad, "exit_reason")


# ── capacity: neutral order and one entry per session (research == paper) ─────────────────────────

def test_single_name_signals_come_in_a_neutral_reproducible_order(panel):
    from research.strategy_studio import semantics as SEM
    import dataclasses as dc
    day = next(d for d in CE.evaluate(BREAKOUT, "development", panel).sessions
               if len(SEM.evaluate_universe(BREAKOUT, d, {s: panel.bars(s, d) for s in panel.symbols()})) >= 2)
    uni = {s: panel.bars(s, day) for s in panel.symbols()}
    a = [x["symbol"] for x in SEM.evaluate_universe(BREAKOUT, day, uni)]
    assert a == [x["symbol"] for x in SEM.evaluate_universe(BREAKOUT, day, uni)]            # reproducible
    keys = [SEM.neutral_order_key(BREAKOUT.config_hash(), day, s) for s in a]
    assert keys == sorted(keys)                                                            # the declared rule
    other = dc.replace(BREAKOUT, strategy_id="STR-OTHER", max_holding_days=6)              # other rules
    b = [x["symbol"] for x in SEM.evaluate_universe(other, day, uni)]
    assert sorted(a) == sorted(b)                                                          # same symbols fire


def test_at_most_one_new_entry_per_session(clean):
    taken = {}
    for s in clean.signals:
        if s["status"] == "TAKEN":
            taken[s["date"]] = taken.get(s["date"], 0) + 1
    assert taken and max(taken.values()) == 1
    assert any(s.get("reason") == CE.PER_SESSION_REFUSAL for s in clean.signals)


def test_a_second_same_day_entry_is_caught(panel, clean):
    bad = _copy(clean)
    s = next(s for s in bad.signals if s.get("reason") == CE.PER_SESSION_REFUSAL)
    s["status"] = "TAKEN"; s.pop("reason")
    _caught(panel, bad, "status")
