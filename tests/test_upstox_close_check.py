"""Closing semantics: evening bar close vs the exchange's next-day prev_close_price. Synthetic values only."""
from __future__ import annotations

import subprocess

import pytest

from data import upstox_client as U
from research.sources import upstox_close_check as K


def test_classes_separate_equal_ex_date_different_and_missing():
    stored = {"NSE_EQ|A": 100.0, "NSE_EQ|B": 200.0, "NSE_EQ|C": 50.0, "NSE_EQ|D": 10.0}
    quotes = {"NSE_EQ:A": {"instrument_token": "NSE_EQ|A", "prev_close_price": 100.004},
              "NSE_EQ:B": {"instrument_token": "NSE_EQ|B", "prev_close_price": 100.0},     # 1:1 bonus ex today
              "NSE_EQ:C": {"instrument_token": "NSE_EQ|C", "prev_close_price": 50.25}}
    out = K.compare(stored, quotes, ex_dated={"NSE_EQ|B": 100.0})                   # verified 1:1 bonus
    assert out["counts"] == {"EQUAL": 1, "EX_DATE_ADJUSTED": 1, "DIFFERENT": 1, "NO_QUOTE": 1, "WRONG_SESSION": 0}
    assert out["compared"] == 3 and out["equal_share"] == pytest.approx(1 / 3)
    assert out["different_sample"][0] == {"key": "NSE_EQ|C", "abs_diff_paise": 25.0, "rel_diff_bp": 50.0}


def test_raw_quotes_never_go_into_a_checkout(tmp_path):
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    class Never:
        def quotes(self, *a, **k):
            raise AssertionError("no request may be made")

    with pytest.raises(U.UpstoxRefused):
        K.fetch_full_quotes(Never(), ["NSE_EQ|A"], repo / "store")


def test_f08_ex_date_flag_alone_cannot_explain_difference():
    key = "NSE_EQ|A"
    out = K.compare({key: 200.0}, {key: {"instrument_token": key, "prev_close_price": 137.0}}, ex_dated={key})
    assert out["counts"]["EX_DATE_ADJUSTED"] == 0



def test_quotes_from_another_session_are_never_compared():
    from datetime import datetime, timedelta, timezone
    ist = timezone(timedelta(hours=5, minutes=30))
    ts = int(datetime(2026, 12, 1, 9, 15, tzinfo=ist).timestamp() * 1000)
    q = {"NSE_EQ:A": {"instrument_token": "NSE_EQ|A", "prev_close_price": 100.0, "ohlc": {"ts": ts}},
         "NSE_EQ:B": {"instrument_token": "NSE_EQ|B", "prev_close_price": 50.0, "ohlc": {"ts": ts - 86400000}}}
    out = K.compare({"NSE_EQ|A": 100.0, "NSE_EQ|B": 50.0}, q, expected_next="2026-12-01")
    assert out["counts"]["EQUAL"] == 1 and out["counts"]["WRONG_SESSION"] == 1


def _ts(d: str, hh: int = 15, mm: int = 30) -> int:
    from datetime import datetime, timedelta, timezone
    y, m, dd = map(int, d.split("-"))
    return int(datetime(y, m, dd, hh, mm, tzinfo=timezone(timedelta(hours=5, minutes=30))).timestamp() * 1000)


def test_prev_ohlc_semantics_separates_official_from_evening_values():
    """After the next session opens, is prev_ohlc the exchange's final bar? Counted per field, synthetic values."""
    bars = {"NSE_EQ|A": {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0},
            "NSE_EQ|B": {"open": 20.0, "high": 21.0, "low": 19.0, "close": 20.5, "volume": 50.0},
            "NSE_EQ|C": {"open": 30.0, "high": 31.0, "low": 29.0, "close": 30.5, "volume": 10.0}}
    full = {"a": {"instrument_token": "NSE_EQ|A", "prev_close_price": 10.5},
            "b": {"instrument_token": "NSE_EQ|B", "prev_close_price": 20.7},
            "c": {"instrument_token": "NSE_EQ|C", "prev_close_price": 30.6}}
    ohlc = {"a": {"instrument_token": "NSE_EQ|A", "prev_ohlc": {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
                                                               "volume": 100, "ts": _ts("2026-11-30", 9, 15)}},
            "b": {"instrument_token": "NSE_EQ|B", "prev_ohlc": {"open": 19.9, "high": 21.0, "low": 19.0, "close": 20.7,
                                                               "volume": 50, "ts": _ts("2026-11-30", 9, 15)}},
            "c": {"instrument_token": "NSE_EQ|C", "prev_ohlc": {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                                                               "volume": 1, "ts": _ts("2026-11-27", 9, 15)}}}
    out = K.ohlc_semantics(bars, full, ohlc, "2026-11-30")
    assert out["asked"] == 3 and out["dated"] == 2 and out["undated"] == 1
    assert out["close_equals_official"] == 2 and out["close_equals_evening"] == 1
    assert out["field_equals_evening"]["open"] == 1 and out["field_equals_evening"]["high"] == 2
    assert out["field_equals_evening"]["volume"] == 2


def test_spot_candles_compared_with_official_close_without_requests():
    """The reference receipt's spot checks hold candle minus evening; candle close is recovered, never refetched."""
    bars = {"NSE_EQ|A": {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0},
            "NSE_EQ|B": {"open": 20.0, "high": 21.0, "low": 19.0, "close": 20.5, "volume": 50.0}}
    checks = [{"key": "NSE_INDEX|Nifty 50", "close_equal": True},
              {"isin": "A", "close_diff": 0.2}, {"isin": "B", "close_diff": 0.0}, {"isin": "Z", "candle": "absent"}]
    full = {"a": {"instrument_token": "NSE_EQ|A", "prev_close_price": 10.7},
            "b": {"instrument_token": "NSE_EQ|B", "prev_close_price": 20.5}}
    out = K.candle_semantics(bars, checks, full)
    assert out == {"checked": 2, "candle_equals_official": 2, "evening_equals_official": 1}


def test_prev_ohlc_compared_with_spot_candles():
    bars = {"NSE_EQ|A": {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}}
    checks = [{"isin": "A", "open_diff": -0.1, "high_diff": 0.0, "low_diff": 0.0, "close_diff": 0.2}]
    ohlc = {"a": {"instrument_token": "NSE_EQ|A", "prev_ohlc": {"open": 9.9, "high": 11.0, "low": 9.0, "close": 10.5,
                                                               "ts": _ts("2026-11-30", 9, 15)}}}
    out = K.prev_ohlc_vs_candle(bars, checks, ohlc, "2026-11-30")
    assert out == {"checked": 1, "field_equals_candle": {"open": 1, "high": 1, "low": 1, "close": 0}}


def test_reference_index_previous_close_against_the_stored_evening_close():
    q = {"i": {"instrument_token": "NSE_INDEX|Nifty 50", "prev_close_price": 25050.0,
               "ohlc": {"ts": _ts("2026-12-01", 9, 15)}}}
    rec = {"quotes": {"reference_bar": {"close": 25049.5}}}
    out = K.reference_check(q, rec, "NSE_INDEX|Nifty 50", "2026-12-01")
    assert out == {"prev_close_minus_evening": 0.5, "quote_session": "2026-12-01", "dated_next": True}
    assert K.reference_check({}, rec, "NSE_INDEX|Nifty 50", "2026-12-01")["prev_close_minus_evening"] is None


def test_candle_semantics_ignores_quotes_from_another_session():
    """A3, 1 Dec: one spot name's quote had not rolled to the next session; its prev_close named an older one."""
    bars = {"NSE_EQ|A": {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}}
    checks = [{"isin": "A", "close_diff": 0.0}]
    stale = {"a": {"instrument_token": "NSE_EQ|A", "prev_close_price": 10.2, "ohlc": {"ts": _ts("2026-11-30", 0, 0)}}}
    assert K.candle_semantics(bars, checks, stale, expected_next="2026-12-01")["checked"] == 0
    fresh = {"a": {"instrument_token": "NSE_EQ|A", "prev_close_price": 10.5, "ohlc": {"ts": _ts("2026-12-01", 0, 0)}}}
    assert K.candle_semantics(bars, checks, fresh, expected_next="2026-12-01") == {
        "checked": 1, "candle_equals_official": 1, "evening_equals_official": 1}
