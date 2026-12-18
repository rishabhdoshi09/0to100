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
                path=tmp_path / "fut.json")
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


def test_futures_sizing_obeys_one_percent_risk_the_open_risk_ceiling_and_the_margin_cap(tmp_path):
    pos, reason = _open(tmp_path)
    assert reason == "" and pos["entry_price"] == 25002.0 and pos["side"] == "LONG"       # a long fills at the ask
    assert pos["risk_rupees"] <= 1e7 * 0.01 and pos["margin"] <= 1e7 * 0.10
    assert pos["quantity"] == pos["lots"] * 75 and "ESTIMATE" in pos["margin_basis"] and pos["lane"] == "EXPLORATION"
    assert _open(tmp_path) == (None, "UNDERLYING_ALREADY_OPEN")                           # duplicate prevention
    assert _open(tmp_path / "b", other_open_risk=1e7 * 0.05)[1] == "RISK_LIMIT_ONE_LOT_TOO_LARGE"
    assert _open(tmp_path / "c", underlying="RELIANCE")[1] == "UNDERLYING_NOT_INDEX"
    assert _open(tmp_path / "d", contract={**CONTRACT, "expiry": "2026-12-21"})[1] == "EXPIRY_DAY_NO_NEW_ENTRY"
    assert _open(tmp_path / "e", spot_stop=25100.0)[1] == "INVALID_TRADE_PLAN"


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
