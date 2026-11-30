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
