"""Release defaults for index F&O paper trading: index only, shared exploration cap, executable quotes, futures."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from product import fo_futures_paper as fut
from product import fo_paper_runtime as rt

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 21, 10, 30, tzinfo=IST)
CONTRACT = {"tradingsymbol": "NIFTY26DECFUT", "lot_size": 75, "expiry": "2026-12-31", "instrument_token": 1}


def _quote(bid=25000.0, ask=25002.0, volume=5_000_000):
    return {"volume": volume, "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]}}


def _open(tmp_path, **kw):
    args = dict(underlying="NIFTY", contract=CONTRACT, quote=_quote(), side="LONG", spot_entry=24990.0,
                spot_stop=24890.0, spot_target=25190.0, capital=1e7, other_open_risk=0.0, now=NOW,
                margin_per_lot=250_000.0, path=tmp_path / "fut.json")
    args.update(kw)
    return fut.open_position(**args)


def test_stock_fno_is_analysis_only_by_default(monkeypatch):
    monkeypatch.delenv("QT_FNO_PAPER_UNDERLYINGS", raising=False)
    assert rt.fno_paper_underlying_allowed("NIFTY") and rt.fno_paper_underlying_allowed("banknifty")
    assert not rt.fno_paper_underlying_allowed("RELIANCE")
    monkeypatch.setenv("QT_FNO_PAPER_UNDERLYINGS", "*")
    assert rt.fno_paper_underlying_allowed("RELIANCE")


def test_fno_entries_draw_on_the_shared_exploration_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.delenv("QT_FNO_SHARED_EXPLORATION_CAP", raising=False)
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "2")
    from product.paper_autopilot import _exploration_taken, _record_exploration
    assert _record_exploration("2026-12-21", "TCS")                      # an equity exploration trade
    assert rt._reserve_exploration_slot("2026-12-21", "FNO:NIFTY")
    assert not rt._reserve_exploration_slot("2026-12-21", "FNO:BANKNIFTY")      # the cap is shared, not 2 each
    assert _exploration_taken("2026-12-21") == ["TCS", "FNO:NIFTY"]


@pytest.mark.parametrize("quote,reason", [
    (None, "NO_EXECUTABLE_QUOTE"),
    ({"volume": 9e9, "depth": {"buy": [], "sell": []}}, "NO_EXECUTABLE_QUOTE"),
    (_quote(bid=25000.0, ask=25100.0), "SPREAD_TOO_WIDE"),
    (_quote(volume=100), "ILLIQUID_CONTRACT"),
])
def test_a_future_without_a_usable_quote_or_liquidity_is_refused(tmp_path, quote, reason):
    assert _open(tmp_path, quote=quote) == (None, reason)


def test_futures_sizing_obeys_risk_margin_notional_and_cash_limits(tmp_path):
    pos, reason = _open(tmp_path)
    assert reason == "" and pos["entry_price"] == 25002.0 and pos["side"] == "LONG"       # a long fills at the ask
    assert pos["lots"] == 1 and pos["binding_limit"] == "NOTIONAL_25PCT_PER_UNDERLYING"   # 2 lots would be 37.5%
    assert pos["notional"] <= 1e7 * 0.25 and pos["margin"] == 250_000.0 <= 1e7 * 0.10
    assert pos["margin_basis"] == fut.MARGIN_BROKER and pos["lane"] == "EXPLORATION"
    # planned risk = stop distance plus the gap allowance (0.5% of entry), and stays within 1%
    assert pos["gap_allowance_rupees"] == round(25002.0 * 0.005 * 75, 2)
    assert pos["risk_rupees"] == round(pos["stop_risk_rupees"] + pos["gap_allowance_rupees"], 2) <= 1e7 * 0.01
    assert _open(tmp_path) == (None, "UNDERLYING_ALREADY_OPEN")                           # duplicate prevention
    assert _open(tmp_path / "b", other_open_risk=1e7 * 0.05)[1] == "LIMIT_OPEN_RISK_5PCT"
    assert _open(tmp_path / "c", underlying="RELIANCE")[1] == "UNDERLYING_NOT_INDEX"
    assert _open(tmp_path / "d", contract={**CONTRACT, "expiry": "2026-12-21"})[1] == "EXPIRY_DAY_NO_NEW_ENTRY"
    assert _open(tmp_path / "e", spot_stop=25100.0)[1] == "INVALID_TRADE_PLAN"
    assert _open(tmp_path / "f", margin_per_lot=1_100_000.0)[1] == "LIMIT_MARGIN_10PCT_PER_UNDERLYING"
    assert _open(tmp_path / "g", other_fno_notional=4_000_000.0)[1] == "LIMIT_GROSS_FNO_NOTIONAL_50PCT"
    assert _open(tmp_path / "h", available_cash=200_000.0)[1] == "LIMIT_AVAILABLE_CASH"
    assert _open(tmp_path / "i", contract={**CONTRACT, "lot_size": 150})[1] == "LIMIT_NOTIONAL_25PCT_PER_UNDERLYING"


def test_gross_notional_and_cash_count_the_futures_already_open(tmp_path):
    assert _open(tmp_path)[1] == ""                                                       # NIFTY: 18.75 lakh notional
    bank = {"tradingsymbol": "BANKNIFTY26DECFUT", "lot_size": 30, "expiry": "2026-12-31"}
    kw = dict(underlying="BANKNIFTY", contract=bank, quote=_quote(55000.0, 55005.0), spot_entry=55000.0,
              spot_stop=54700.0, spot_target=55600.0)
    assert _open(tmp_path, **kw, other_fno_notional=1_600_000.0)[1] == "LIMIT_GROSS_FNO_NOTIONAL_50PCT"
    assert _open(tmp_path, **kw, available_cash=400_000.0)[1] == "LIMIT_AVAILABLE_CASH"   # 2.5 lakh margin already in use
    pos, reason = _open(tmp_path, **kw)
    assert reason == "" and pos["lots"] == 1
    assert fut.exposure(tmp_path / "fut.json")["notional"] == 25002.0 * 75 + 55005.0 * 30


def test_unverified_margin_is_a_shadow_simulation_with_no_capital(tmp_path):
    path = tmp_path / "fut.json"
    pos, reason = _open(tmp_path, margin_per_lot=None)
    assert reason == "" and pos["lane"] == "SHADOW" and pos["margin_basis"] == fut.MARGIN_ASSUMED
    assert pos["evidence_lane"] == "SHADOW_SIMULATION_MARGIN_UNVERIFIED"
    assert pos["margin"] == round(25002.0 * 75 * 0.13, 2)
    book = fut.load_book(path)
    assert book["open"] == [] and len(book["shadow_open"]) == 1
    assert fut.open_risk_rows(path) == [] and fut.exposure(path)["margin"] == 0.0         # commits nothing
    closed = fut.manage({"NIFTY26DECFUT": _quote(bid=pos["target_price"] + 1, ask=pos["target_price"] + 2)}, now=NOW, path=path)
    assert closed[0]["exit_reason"] == "TARGET" and closed[0]["lane"] == "SHADOW"
    book = fut.load_book(path)
    assert book["closed"] == [] and len(book["shadow_closed"]) == 1                       # never mixed with paper


def test_mark_to_market_gap_through_stop_and_margin_increase(tmp_path):
    path = tmp_path / "fut.json"
    pos, _ = _open(tmp_path)
    q = {"NIFTY26DECFUT": _quote(bid=24950.0, ask=24952.0)}
    assert fut.manage(q, now=NOW, path=path, margin_fn=lambda p: 300_000.0, capital=1e7) == []
    live = fut.load_book(path)["open"][0]
    assert live["mtm_pnl"] == round((24950.0 - 25002.0) * 75, 2) and live["margin_current"] == 300_000.0
    assert fut.exposure(path) == {"notional": pos["notional"], "margin": 300_000.0, "mtm_loss": 3900.0}
    assert fut.manage(q, now=NOW, path=path, margin_fn=lambda p: None, capital=1e7) == []          # unverified: flagged, held
    assert fut.load_book(path)["open"][0]["margin_status"] == "UNVERIFIED"
    closed = fut.manage(q, now=NOW, path=path, margin_fn=lambda p: 1_200_000.0, capital=1e7)       # margin past the 10% cap
    assert closed[0]["exit_reason"] == "MARGIN_INCREASE_SQUARE_OFF"
    pos2, _ = _open(tmp_path / "gap")
    gap = fut.manage({"NIFTY26DECFUT": _quote(bid=24600.0, ask=24602.0)}, now=NOW, path=tmp_path / "gap" / "fut.json")
    assert gap[0]["exit_reason"] == "STOP" and gap[0]["gapped_through_stop"] is True and gap[0]["exit_price"] == 24600.0
    assert gap[0]["net_pnl"] < -pos2["stop_risk_rupees"]                                           # booked at the gap price


class _Client:
    def __init__(self, total):
        self.total, self.calls = total, []

    def order_margins(self, orders):
        self.calls.append(orders)
        if self.total is None:
            raise RuntimeError("no session")
        return [{"total": self.total * orders[0]["quantity"] / 75}]


def test_broker_margin_reads_the_calculator_and_fails_closed():
    client = _Client(250_000.0)
    assert fut.broker_margin(client, "NIFTY26DECFUT", "SHORT", 75) == 250_000.0
    assert client.calls[0][0] == {"exchange": "NFO", "tradingsymbol": "NIFTY26DECFUT", "transaction_type": "SELL",
                                  "variety": "regular", "product": "NRML", "order_type": "MARKET", "quantity": 75}
    assert fut.broker_margin(_Client(None), "NIFTY26DECFUT", "LONG", 75) is None
    assert fut.broker_margin(_Client(0.0), "NIFTY26DECFUT", "LONG", 75) is None
    assert fut.broker_margin(object(), "NIFTY26DECFUT", "LONG", 75) is None


def test_admissible_writes_nothing(tmp_path):
    args = dict(underlying="NIFTY", contract=CONTRACT, quote=_quote(), side="LONG", spot_entry=24990.0, spot_stop=24890.0,
                spot_target=25190.0, capital=1e7, other_open_risk=0.0, now=NOW, margin_per_lot=250_000.0,
                path=tmp_path / "fut.json")
    assert fut.admissible(**args) == (True, "") and not (tmp_path / "fut.json").exists()
    assert fut.admissible(**{**args, "available_cash": 1.0}) == (False, "LIMIT_AVAILABLE_CASH")


def test_futures_exit_at_the_executable_side_with_charges_and_no_invented_price(tmp_path):
    path = tmp_path / "fut.json"
    pos, _ = _open(tmp_path)
    assert fut.manage({}, now=NOW, path=path) == [] and len(fut.load_book(path)["open"]) == 1     # no quote: hold
    closed = fut.manage({"NIFTY26DECFUT": _quote(bid=pos["stop_price"] - 1, ask=pos["stop_price"] + 0.5)}, now=NOW, path=path)
    assert len(closed) == 1 and closed[0]["exit_reason"] == "STOP" and closed[0]["exit_price"] == pos["stop_price"] - 1
    assert closed[0]["costs"] > 0 and closed[0]["net_pnl"] == round(closed[0]["gross_pnl"] - closed[0]["costs"], 2)
    assert closed[0]["net_pnl"] < 0 and closed[0]["realized_R"] < -1.0
    book = fut.load_book(path)
    assert book["open"] == [] and len(book["closed"]) == 1
    assert fut.open_risk_rows(path) == []


def test_short_future_and_expiry_square_off(tmp_path):
    path = tmp_path / "fut.json"
    pos, reason = _open(tmp_path, side="SHORT", spot_stop=25090.0, spot_target=24790.0)
    assert reason == "" and pos["entry_price"] == 25000.0 and pos["stop_price"] > pos["entry_price"]   # a short fills at the bid
    expiry = datetime(2026, 12, 31, 15, 20, tzinfo=IST)
    closed = fut.manage({"NIFTY26DECFUT": _quote(bid=24950.0, ask=24951.0)}, now=expiry, eod_exit=True, path=path)
    assert closed[0]["exit_reason"] == "EXPIRY_SQUARE_OFF" and closed[0]["exit_price"] == 24951.0 and closed[0]["gross_pnl"] > 0


def test_futures_costs_schedule():
    cost = fut.futures_costs(1_875_000.0, 1_880_000.0)
    assert 500 < cost < 700                 # brokerage 40, STT 376, exchange ~65, stamp 37.5, GST ~19
    with pytest.raises(ValueError):
        (lambda p: (p.write_text("[]"), fut.load_book(p)))(__import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "x.json")


def _cycle(tmp_path, monkeypatch, client, cap="8"):
    import data.nfo_market as nm
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.delenv("QT_FNO_SHARED_EXPLORATION_CAP", raising=False)
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", cap)
    monkeypatch.setattr(nm, "read_nfo_instruments", lambda c: [CONTRACT])
    monkeypatch.setattr(nm, "nearest_future", lambda inst, und, as_of: CONTRACT if und == "NIFTY" else None)
    monkeypatch.setattr(nm, "read_nfo_quotes", lambda syms, c: {s: _quote() for s in syms})
    directional = {"candidates": [
        {"symbol": "NIFTY", "decision": "WATCH", "selected_contract": {"eligible": False},
         "setup": {"direction": "LONG", "underlying_trade_plan": {"entry": 24990.0, "stop": 24890.0, "target": 25190.0}}},
        {"symbol": "RELIANCE", "decision": "WATCH", "setup": {"direction": "LONG"}},          # stock: never a future
    ]}
    return fut.run_cycle(directional, client=client, now=NOW, allow_new_entries=True, capital=1e7,
                         path=tmp_path / "fut.json")


def test_cycle_opens_a_paper_future_on_verified_margin_and_uses_one_exploration_slot(tmp_path, monkeypatch):
    from product.paper_autopilot import _exploration_taken
    out = _cycle(tmp_path, monkeypatch, _Client(250_000.0))
    assert [p["underlying"] for p in out["opened"]] == ["NIFTY"] and out["shadow_opened"] == []
    assert out["opened"][0]["margin_basis"] == fut.MARGIN_BROKER and out["live_execution_allowed"] is False
    assert _exploration_taken("2026-12-21") == ["FUT:NIFTY"]
    again = _cycle(tmp_path, monkeypatch, _Client(250_000.0))                    # same day, same underlying
    assert again["opened"] == [] and again["skipped"] == [{"symbol": "NIFTY", "reason": "UNDERLYING_ALREADY_OPEN"}]
    assert _exploration_taken("2026-12-21") == ["FUT:NIFTY"]


def test_cycle_without_a_verified_margin_only_simulates_and_spends_no_slot(tmp_path, monkeypatch):
    from product.paper_autopilot import _exploration_taken
    out = _cycle(tmp_path, monkeypatch, _Client(None))
    assert out["opened"] == [] and [p["lane"] for p in out["shadow_opened"]] == ["SHADOW"]
    assert _exploration_taken("2026-12-21") == [] and fut.open_risk_rows(tmp_path / "fut.json") == []


def test_cycle_refused_by_a_limit_or_the_cap_spends_nothing(tmp_path, monkeypatch):
    from product.paper_autopilot import _exploration_taken
    out = _cycle(tmp_path, monkeypatch, _Client(1_100_000.0))                    # margin above 10% of capital
    assert out["opened"] == [] and out["skipped"] == [{"symbol": "NIFTY", "reason": "LIMIT_MARGIN_10PCT_PER_UNDERLYING"}]
    assert _exploration_taken("2026-12-21") == []
    out = _cycle(tmp_path, monkeypatch, _Client(250_000.0), cap="0")
    assert out["skipped"] == [{"symbol": "NIFTY", "reason": "EXPLORATION_DAILY_CAP_REACHED"}] and out["opened"] == []
