"""Upstox-only capability profile: coverage, share-count behaviour, discontinuities, quote agreement. No network."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from research.sources import upstox_capability as C

IST = timezone(timedelta(hours=5, minutes=30))


def _r(d, o, c=None, v=100.0):
    c = o if c is None else c
    return {"date": d, "timestamp": f"{d}T00:00:00+05:30", "open": o, "high": max(o, c), "low": min(o, c),
            "close": c, "volume": v, "oi": 0.0}


def test_coverage_against_the_reference_calendar():
    cal = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    rows = [_r("2020-01-02", 10), _r("2020-01-06", 10), _r("2020-01-07", 10), _r("2020-01-08", 10)]
    cov = C.coverage(rows, cal)
    assert cov["first"] == "2020-01-02" and cov["missing_vs_calendar"] == 1 and cov["missing_sample"] == ["2020-01-03"]
    assert cov["calendar_sessions_before_first"] == 1 and cov["extra_vs_calendar"] == 0   # 01-08 is past the calendar
    assert C.coverage([], cal) == {"served": False, "rows": 0}


def test_reference_gaps_are_reported_not_filled():
    series = {"idx": {"key": C.REFERENCE_KEY, "rows": [_r("2020-01-01", 1), _r("2020-01-03", 1)]},
              "a": {"key": "NSE_EQ|A", "rows": [_r("2020-01-02", 1)]},
              "b": {"key": "NSE_EQ|B", "rows": [_r("2020-01-02", 1)]}}
    cal = C.reference_calendar(series)
    assert cal["dates"] == ["2020-01-01", "2020-01-03"] and cal["possible_reference_gaps"] == 1


def test_share_factor_reading():
    assert C.share_factor({"kind": "bonus", "ratio": "1:1"}) == (2.0, "RATIO_ASSUMED_FORMAT")
    assert C.share_factor({"kind": "bonus", "ratio": "1:2"}) == (1.5, "RATIO_ASSUMED_FORMAT")
    assert C.share_factor({"kind": "split", "ratio": "10:1"})[0] == 10.0
    assert C.share_factor({"kind": "split", "ratio": "1:10"})[0] == 10.0
    assert C.share_factor({"kind": "bonus", "ratio": "x"}) == (None, "UNREADABLE")


def test_event_behaviour_tells_adjusted_from_raw():
    raw = [_r("2020-01-02", 200), _r("2020-01-03", 202), _r("2020-01-06", 101), _r("2020-01-07", 100)]
    adj = [_r("2020-01-02", 100), _r("2020-01-03", 101), _r("2020-01-06", 101), _r("2020-01-07", 100)]
    assert C.event_behaviour(raw, "2020-01-06", 2.0)["verdict"] == "UNADJUSTED"
    assert C.event_behaviour(adj, "2020-01-06", 2.0)["verdict"] == "ADJUSTED"
    assert C.event_behaviour(adj, "2019-01-06", 2.0)["verdict"] == "OUTSIDE_SERIES"
    assert C.event_behaviour(adj, "2020-01-02", 2.0)["verdict"] == "NO_PRIOR_SESSION"
    # a 20% gap on a 1:1 bonus is not taken as either
    odd = [_r("2020-01-03", 100), _r("2020-01-06", 70)]
    assert C.event_behaviour(odd, "2020-01-06", 2.0)["verdict"] == "AMBIGUOUS"


def test_discontinuities_are_listed_with_event_attribution():
    rows = [_r("2020-01-02", 200), _r("2020-01-03", 202), _r("2020-01-06", 101)]
    series = {"x": {"key": "NSE_EQ|INE000000001", "rows": rows, "conflicts": []}}
    ca = {"INE000000001": [{"name": "Bonus", "ratio": "1:1", "expiry_date": "06 Jan 2020", "event_details": []}]}
    p = C.profile(series, ca, [])
    d = p["series"]["x"]["discontinuities"]
    assert len(d) == 1 and d[0]["dated_share_event"] is True and p["summary"]["unexplained_discontinuities"] == {}
    assert p["summary"]["split_bonus_adjustment"] == "UNADJUSTED"


def test_quote_agreement_compares_the_same_date():
    ts = int(datetime(2026, 11, 27, 15, 30, tzinfo=IST).timestamp() * 1000)
    q = {"NSE_EQ:X": {"instrument_token": "NSE_EQ|X",
                      "prev_ohlc": {"open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 7, "ts": ts}}}
    rows = {"NSE_EQ|X": [{"date": "2026-11-27", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 7}]}
    out = C.quote_agreement(q, rows)
    assert out[0]["date"] == "2026-11-27" and out[0]["prices_equal"] is True and out[0]["diff"]["volume"] == 0
    rows["NSE_EQ|X"][0]["close"] = 10.55
    assert C.quote_agreement(q, rows)[0]["prices_equal"] is False


def test_missing_runs_and_weekend_split():
    cal = ["2020-01-03", "2020-01-04", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]   # 01-04 is a Saturday
    rows = [_r("2020-01-03", 1), _r("2020-01-09", 1)]
    cov = C.coverage(rows, cal)
    assert cov["missing_weekend_sessions"] == 1 and cov["missing_weekday_sessions"] == 3
    assert cov["missing_weekday_runs"][0] == {"from": "2020-01-06", "to": "2020-01-08", "sessions": 3}


def test_dividend_gap_is_market_adjusted_and_pooled():
    market = [_r("2026-01-15", 100), _r("2026-01-16", 101, 101)]          # market opens +1%
    raw = [_r("2026-01-15", 100), _r("2026-01-16", 99.0, 99.0)]           # +1% market, -2% dividend
    adj = [_r("2026-01-15", 98), _r("2026-01-16", 98.98, 99.0)]           # back-adjusted: only the market move
    ev = [{"kind": "dividend", "ex_date": "2026-01-16", "amount": 2.0}]
    o_raw = C.dividend_behaviour(raw, ev, market)["observations"][0]
    o_adj = C.dividend_behaviour(adj, ev, market)["observations"][0]
    assert abs(o_raw["excess_gap"] + 0.02) < 1e-9 and abs(o_adj["excess_gap"]) < 1e-9
    noise = [0.001, -0.001, 0.0005, -0.0005]
    raw_obs = [{"excess_gap": -0.01 + e, "yield": 0.01} for e in noise]
    adj_obs = [{"excess_gap": 0.0 + e, "yield": 0.01} for e in noise]
    assert C.pooled_dividend_verdict(raw_obs)["verdict"].startswith("RAW_LIKE")
    assert C.pooled_dividend_verdict(adj_obs)["verdict"].startswith("ADJUSTED_LIKE")
    assert C.pooled_dividend_verdict(raw_obs[:2])["verdict"] == "TOO_FEW_EVENTS"


def test_same_day_dividends_are_one_observation_and_conflicted_bars_are_skipped():
    market = [_r("2026-01-15", 100), _r("2026-01-16", 100)]
    rows = [_r("2026-01-15", 100), _r("2026-01-16", 97)]
    ev = [{"kind": "dividend", "ex_date": "2026-01-16", "amount": 1.0},
          {"kind": "dividend", "ex_date": "2026-01-16", "amount": 2.0}]
    out = C.dividend_behaviour(rows, ev, market)
    assert out["events"] == 1 and out["observations"][0]["amount"] == 3.0
    rows[1]["conflict"] = True
    assert C.dividend_behaviour(rows, ev, market)["events"] == 0
