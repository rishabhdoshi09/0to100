"""Permitted-source EOD continuity (data/eod_failover.py). Synthetic values only; no network."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from data import eod_failover as EF

IST = timezone(timedelta(hours=5, minutes=30))
S, NEXT = date(2025, 3, 3), date(2025, 3, 4)


def _ts(d: date, hh=15, mm=30) -> int:
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST).timestamp() * 1000)


def _master(n=300):
    return {f"NSE_EQ|INE{i:07d}": {"symbol": f"S{i:03d}", "series": "EQ"} for i in range(n)}


def _quotes(master, d=S, close=lambda i: 100.0 + i, leg="live_ohlc"):
    out = {}
    for i, key in enumerate(master):
        c = close(i)
        out[key] = {"instrument_token": key, leg: {"ts": _ts(d), "open": c, "high": c * 1.02, "low": c * 0.98,
                                                   "close": c, "volume": 1000 + i}}
    return out


def test_production_roles_keep_kite_out_of_storage_and_nse_official_only_from_disk():
    assert EF.PRODUCTION_EOD_ROLES["kite_quote"]["stored"] is False
    assert EF.PRODUCTION_EOD_ROLES["upstox_eod"]["source_id"] == "upstox_api"
    assert "never downloaded" in EF.PRODUCTION_EOD_ROLES["nse_bhavcopy"]["note"]


def test_only_bars_dated_the_session_and_sane_ohlc_are_used():
    master = _master(5)
    q = _quotes(master)
    keys = list(master)
    q[keys[0]]["live_ohlc"]["ts"] = _ts(S - timedelta(days=1))                 # stale bar
    q[keys[1]]["live_ohlc"]["high"] = 1.0                                     # high < close
    q[keys[2]] = {"instrument_token": keys[2], "prev_ohlc": q[keys[2]].pop("live_ohlc")}   # next-morning leg
    q[keys[3]]["live_ohlc"]["close"] = float("nan")
    master[keys[4]]["series"] = "N1"                                          # not an ordinary series
    bars = EF.bars_from_upstox(q, master, S)
    assert set(bars) == {"S002"}


def test_complete_sane_session_is_accepted_but_explicitly_unreconciled_and_provisional():
    master = _master()
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    prev = {b.symbol: b.close for b in bars.values()}
    d = EF.validate(S, bars, expected_universe=prev, previous_close=prev)
    assert d.accepted and d.level == EF.PROVISIONAL and d.coverage == 1.0
    assert d.reconciliation["status"].startswith("UNRECONCILED")


@pytest.mark.parametrize("problem,reason", [("empty", "STALE_OR_EMPTY"), ("coverage", "INCOMPLETE"),
                                            ("suspect", "SUSPECT_PRICES"), ("recon", "RECONCILIATION_FAILED"),
                                            ("no_universe", "NO_REFERENCE_UNIVERSE")])
def test_incomplete_stale_or_unreconciled_sessions_are_rejected(problem, reason):
    master = _master()
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    prev = {b.symbol: b.close for b in bars.values()}
    universe, cross = set(prev), None
    if problem == "empty":
        bars = {}
    elif problem == "coverage":
        universe |= {f"X{i}" for i in range(20)}                               # 300/320 = 93.75%
    elif problem == "suspect":
        prev = {s: (c * 1.5 if i < 10 else c) for i, (s, c) in enumerate(prev.items())}
    elif problem == "recon":
        cross = {s: c * 1.02 for s, c in prev.items()}                         # every close 2% off
    elif problem == "no_universe":
        universe = set()
    d = EF.validate(S, bars, expected_universe=universe, previous_close=prev, cross_check=cross)
    assert not d.accepted and any(r.startswith(reason) for r in d.reasons), d.reasons


def test_known_corporate_action_is_flagged_not_suspect_and_reconciliation_passes():
    master = _master()
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    prev = {b.symbol: b.close for b in bars.values()}
    prev["S000"] = bars["S000"].close * 2                                      # 1:1 bonus ex today
    cross = {s: c * 1.001 for s, c in prev.items() if s != "S000"}
    d = EF.validate(S, bars, expected_universe=prev, previous_close=prev, ca_symbols={"S000"}, cross_check=cross)
    assert d.accepted and d.ca_flagged == ["S000"] and not d.suspect
    assert d.reconciliation["share"] == 1.0 and d.reconciliation["against"].startswith("kite_quote")


def test_finalize_uses_only_next_session_quotes_and_marks_basis():
    master = _master(3)
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    keys = list(master)
    full = {keys[0]: {"live_ohlc": {"ts": _ts(NEXT, 9, 25)}, "prev_close_price": 100.4},
            keys[1]: {"live_ohlc": {"ts": _ts(S)}, "prev_close_price": 999.0}}   # not yet the next session
    final, n = EF.finalize(bars, full, master, S, NEXT)
    assert n == 1 and final["S000"].close == 100.4 and final["S000"].close_basis == "OFFICIAL"
    assert final["S001"].close == bars["S001"].close and final["S001"].close_basis == "LAST_TRADE"


def test_written_session_parses_with_delivery_unavailable_and_never_touches_official_dir(tmp_path, monkeypatch):
    master = _master()
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    prev = {b.symbol: b.close for b in bars.values()}
    d = EF.validate(S, bars, expected_universe=prev, previous_close=prev)
    path = EF.write_session(tmp_path, S, bars, d)
    assert path.parent.name == "bhav_vendor" and not (tmp_path / "bhav").exists()
    from data import bhavcopy_store as BS
    monkeypatch.setattr(BS, "_day_path", lambda day: path)
    frame = BS._read_day(S)
    assert len(frame) == 300 and frame["deliv_per"].isna().all()               # unavailable, never zero
    assert frame.loc[frame.symbol == "S010", "close"].iloc[0] == pytest.approx(110.0)
    prov = EF.session_provenance(tmp_path, S)
    assert prov["level"] == EF.PROVISIONAL and prov["accepted"] and prov["still_provisional"] == 300
    (tmp_path / "bhav").mkdir()
    (tmp_path / "bhav" / f"{S.strftime('%d%m%Y')}.csv").write_text("x")
    assert EF.session_provenance(tmp_path, S)["level"] == EF.OFFICIAL           # an official file always wins


def test_all_finalized_session_becomes_vendor_final_and_rejected_writes_decision_only(tmp_path):
    master = _master()
    bars = EF.bars_from_upstox(_quotes(master), master, S)
    prev = {b.symbol: b.close for b in bars.values()}
    for b in bars.values():
        b.close_basis = "OFFICIAL"
    d = EF.validate(S, bars, expected_universe=prev, previous_close=prev)
    EF.write_session(tmp_path, S, bars, d)
    assert EF.session_provenance(tmp_path, S)["level"] == EF.FINAL
    other = date(2025, 3, 5)
    bad = EF.validate(other, {}, expected_universe=prev, previous_close=prev)
    assert EF.write_session(tmp_path, other, {}, bad) is None
    assert not (tmp_path / "bhav_vendor" / "05032025.csv").exists()
    assert EF.session_provenance(tmp_path, other)["level"] == "REJECTED"
    assert EF.session_provenance(tmp_path, date(2025, 3, 6))["level"] == "MISSING"


def test_finalize_session_refuses_before_the_next_session_opens(tmp_path):
    with pytest.raises(ValueError, match="09:20"):
        EF.finalize_session(tmp_path, S, NEXT, now=datetime(2025, 3, 4, 9, 0, tzinfo=IST))


def test_previous_day_prefers_official_and_skips_rejected_vendor_days(tmp_path):
    (tmp_path / "bhav").mkdir()
    (tmp_path / "bhav" / "28022025.csv").write_text(
        "SYMBOL, SERIES, DATE1, CLOSE_PRICE\nAAA, EQ, 28-Feb-2025, 10.5\nBBB, N1, 28-Feb-2025, 1\n")
    vd = EF.vendor_dir(tmp_path)
    vd.mkdir()
    (vd / "02032025.csv").write_text("SYMBOL,SERIES,CLOSE_PRICE\nZZZ,EQ,9\n")
    (vd / "02032025.decision.json").write_text(json.dumps({"accepted": False, "level": "VENDOR_PROVISIONAL"}))
    day, closes = EF.previous_day(tmp_path, S)
    assert day == date(2025, 2, 28) and closes == {"AAA": 10.5}


def test_zero_volume_carried_forward_bars_are_not_sessions():
    """18 Dec 2026: Upstox returned o=h=l=c, volume-0 bars for 16 names absent from the official bhavcopy."""
    master = _master(3)
    q = _quotes(master)
    keys = list(master)
    q[keys[1]]["live_ohlc"].update(open=50.0, high=50.0, low=50.0, close=50.0, volume=0)
    bars = EF.bars_from_upstox(q, master, S)
    assert set(bars) == {"S000", "S002"}
