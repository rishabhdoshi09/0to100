"""Never fund new paper risk using an unknown notional. Keep exit paths usable."""
from datetime import timedelta

import pytest

from product import book_risk as br, fo_futures_paper as futures
from product.fo_paper_store import FoPaperStore
from product.fo_paper_runtime import run_fo_paper_cycle
from tests.test_fo_premium_daily_supervision_failclosed import candidate, Quotes
from tests.test_fno_index_paper_policy import _open, _quote, NOW


def allowed(**kw):
    args = dict(underlying="NIFTY", level=25000, lot_size=75, capital=1e7)
    return br.option_lots_allowed(**{**args, **kw})


@pytest.mark.parametrize("bad", [None, 0, -1, False, True, float("nan"), float("inf"), "oops"])
def test_bad_metadata_has_no_capacity(bad):
    row = dict(underlying="BANKNIFTY", quantity=30, strike=bad)
    deny = (0, "FNO_NOTIONAL_UNKNOWN")
    assert allowed(option_positions=[row]) == deny
    assert allowed(option_positions=[dict(row, strike=50000, quantity=bad)]) == deny
    assert allowed(futures_positions=[dict(underlying="NIFTY", notional=bad)]) == deny
    assert allowed(level=bad) == deny
    assert allowed(capital=bad) == deny
    assert allowed(lot_size=bad) == deny


def test_missing_legacy_metadata_blocks_then_recovers():
    p = {"quantity": 30, "underlying": "BANKNIFTY"}
    assert allowed(option_positions=[p]) == (0, "FNO_NOTIONAL_UNKNOWN")
    view = br.fno_greeks([p], capital=1e7)
    assert view["positions"][0]["underlying_notional"] is None
    assert "underlying_notional_pct" not in view["book"]
    p["entry_underlying_spot"] = 50000
    assert allowed(option_positions=[p]) == (1, "")
    assert allowed(option_positions=[dict(p, underlying=" ")])[0] == 0
    assert allowed(lot_size=101)[1] == "LIMIT_NOTIONAL_25PCT_PER_UNDERLYING"
    assert allowed(lot_size=100) == (1, "")
    assert allowed(option_positions=[p], futures_positions=[dict(underlying="OTHER", notional=1625001)])[1] == "LIMIT_GROSS_FNO_NOTIONAL_50PCT"


def test_legacy_position_blocks_option_without_spending_slot_and_can_exit(tmp_path, monkeypatch):
    from risk import portfolio_risk
    monkeypatch.setattr(portfolio_risk, "_capital", lambda: 10_000_000)
    monkeypatch.setattr(futures, "load_book", lambda: {"open": []})
    with FoPaperStore(tmp_path / "book.db") as store:
        def cycle(und, when, client):
            return run_fo_paper_cycle({"available": True, "candidates": [candidate(und, und+"CE")]},
                                       client=client, now_ist=when, allow_new_entries=True, store=store, capital=10_000_000)
        assert cycle("NIFTY", NOW, Quotes())["opened_count"] == 1
        row, = store.load_positions()
        row.update(strike=0, entry_underlying_spot=0)
        store.replace_positions([row])
        monkeypatch.setattr("product.fo_paper_runtime._reserve_exploration_slot", lambda *a: pytest.fail("slot spent"))
        class Empty:
            def quote(self, keys):
                return {}
        blocked = cycle("BANKNIFTY", NOW + timedelta(minutes=5), Empty())
        assert "FNO_NOTIONAL_UNKNOWN" in blocked["blockers"]
        assert not blocked["new_entries_allowed"] and blocked["opened_count"] == 0
        assert store.load_positions()[0]["trade_id"] == row["trade_id"]
        result = cycle("NIFTY", NOW + timedelta(days=1), Quotes())
        assert result["settled_count"] == 1 and store.load_positions() == []


def test_malformed_future_cannot_finance_another_entry_but_can_exit(tmp_path):
    pos, _ = _open(tmp_path)
    path = tmp_path / "fut.json"
    book = futures.load_book(path)
    del book["open"][0]["notional"]
    futures._save(book, path)
    assert _open(tmp_path, underlying="BANKNIFTY") == (None, "FNO_NOTIONAL_UNKNOWN")
    assert futures.manage({pos["symbol"]: _quote(pos["stop_price"] - 1, pos["stop_price"] + .5)}, now=NOW, path=path)
    assert not futures.load_book(path)["open"]


@pytest.mark.parametrize("field", ["risk_rupees", "margin_current", "notional"])
def test_incomplete_futures_risk_rejects_entries_preserving_exit(tmp_path, field):
    pos, _ = _open(tmp_path)
    path = tmp_path / "fut.json"
    book = futures.load_book(path)
    book["open"][0][field] = None
    futures._save(book, path)
    with pytest.raises(ValueError):
        futures.open_risk_rows(path)
    assert _open(tmp_path, underlying="BANKNIFTY")[0] is None
    assert futures.manage({pos["symbol"]: _quote(pos["stop_price"] - 1, pos["stop_price"] + .5)}, now=NOW, path=path)


def test_future_risk_consumes_options_budget(tmp_path, monkeypatch):
    from risk import portfolio_risk as pr
    pos, _ = _open(tmp_path)
    monkeypatch.setattr(pr, "_capital", lambda: 10_000_000)
    monkeypatch.setattr(pr, "equity_open_rows", lambda: [{"symbol": "X", "qty": 10000, "entry": 100., "stop": 51.}])
    monkeypatch.setattr(futures, "load_book", lambda: {"open": [pos]})
    monkeypatch.setattr("product.fo_paper_runtime._reserve_exploration_slot", lambda *a: pytest.fail("slot spent"))
    with FoPaperStore(tmp_path / "book.db") as store:
        result = run_fo_paper_cycle({"available": True, "candidates": [candidate("BANKNIFTY","BANKNIFTYCE")]},
                                    client=Quotes(), now_ist=NOW, allow_new_entries=True, store=store, capital=10_000_000)
        assert result["opened_count"] == 0
        assert "ACCOUNT_OPEN_RISK_LIMIT" in str(result)
