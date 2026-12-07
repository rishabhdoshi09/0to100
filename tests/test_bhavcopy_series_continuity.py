"""BE/BZ continuity: a stock moved to trade-for-trade keeps its history; eligibility stays EQ-only."""
from __future__ import annotations

from datetime import date

from data import bhavcopy_store as BS

HDR = "SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,AVG_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER\n"


def _row(sym, series, d, px):
    return f"{sym},{series},{d.strftime('%d-%b-%Y')},{px},{px},{px+1},{px-1},{px},{px},{px},1000,1,10,500,50\n"


def _write(tmp_path, d, rows):
    (tmp_path / f"{d.strftime('%d%m%Y')}.csv").write_text(HDR + "".join(rows))


def test_series_kept_with_eq_preference_and_eq_only_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(BS, "_BHAV_DIR", tmp_path)
    d = date(2026, 10, 19)
    _write(tmp_path, d, [_row("AAA", "EQ", d, 100), _row("BBB", "BE", d, 50), _row("AAA", "BE", d, 99),
                         _row("CCC", "BZ", d, 10), _row("DDD", "N1", d, 1000)])
    monkeypatch.setattr(BS, "_day_path", lambda x: tmp_path / f"{x.strftime('%d%m%Y')}.csv")
    f = BS._read_day(d)
    assert dict(zip(f["symbol"], f["series"])) == {"AAA": "EQ", "BBB": "BE", "CCC": "BZ"}
    assert float(f.set_index("symbol").loc["AAA", "close"]) == 100.0
    assert set(BS._read_day(d, ordinary=False)["symbol"]) == {"AAA"}


def test_current_be_symbol_is_not_tradable_but_history_is_continuous(tmp_path, monkeypatch):
    monkeypatch.setattr(BS, "_BHAV_DIR", tmp_path)
    monkeypatch.setattr(BS, "_day_path", lambda x: tmp_path / f"{x.strftime('%d%m%Y')}.csv")
    monkeypatch.setattr(BS, "_save_pkl", lambda: None)
    monkeypatch.setattr(BS, "_ca_events", lambda: {})
    monkeypatch.setattr(BS, "_SERIES_LAST", {})
    days = [date(2026, 10, 19), date(2026, 10, 21), date(2026, 10, 22)]
    series = {"MOVED": ["EQ", "BE", "BE"], "BACK": ["BE", "BZ", "EQ"]}
    for i, d in enumerate(days):
        _write(tmp_path, d, [_row(sym, ser[i], d, 10 + i) for sym, ser in series.items()])
    monkeypatch.setattr(BS, "_store", {})
    monkeypatch.setattr(BS, "_pending", {})
    BS._full_build(days)
    assert BS._pending["MOVED"]["close"].tolist() == [10.0, 11.0, 12.0]       # no BE gap
    monkeypatch.setattr(BS, "_store", dict(BS._pending))
    assert BS.get_ohlcv("MOVED") is None                                      # not a normal-market candidate
    hist = BS.get_ohlcv("MOVED", tradable_only=False)
    assert len(hist) == 3 and "series" not in hist.columns
    assert BS.get_ohlcv("BACK") is not None and len(BS.get_ohlcv("BACK")) == 3
