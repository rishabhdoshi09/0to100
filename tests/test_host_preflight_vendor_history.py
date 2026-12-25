"""Host preflight: when nse_web is refused by source permission and QT_EOD_VENDOR_FAILOVER=1, the permitted vendor EOD
route is the REQUIRED history gate (25 Dec 2026: cae59cd1 install was blocked by the archive check under the owner's
no-nse_web policy). Fail-closed in every other case. Synthetic values only (public repo)."""
from types import SimpleNamespace

import pytest

from product import host_preflight as HP

ARCHIVE = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_<session>.csv"


class FakeClient:
    def __init__(self, data=None, exc=None):
        self.data, self.exc = data, exc

    def quotes(self, keys, kind="quotes", interval=None):
        if self.exc:
            raise self.exc
        return SimpleNamespace(data=self.data)


import time as _time
NOW_MS = int(_time.time() * 1000)
GOOD = {"NSE_EQ:TEST": {"last_price": 100.0, "instrument_token": "NSE_EQ|INE002A01018", "prev_ohlc": None,
                        "live_ohlc": {"open": 99.0, "high": 101.0, "low": 98.0, "close": 100.0, "volume": 1000.0, "ts": NOW_MS}}}
STALE = {"NSE_EQ:TEST": {**GOOD["NSE_EQ:TEST"], "live_ohlc": {**GOOD["NSE_EQ:TEST"]["live_ohlc"], "ts": NOW_MS - 30 * 86400000}}}
OTHER = {"NSE_EQ:TEST": {**GOOD["NSE_EQ:TEST"], "instrument_token": "NSE_EQ|INE000X00000"}}
UNDATED = {"NSE_EQ:TEST": {**GOOD["NSE_EQ:TEST"], "live_ohlc": {"close": 100.0}}}


def test_not_applicable_without_vendor_failover(monkeypatch):
    monkeypatch.delenv("QT_EOD_VENDOR_FAILOVER", raising=False)
    assert HP._vendor_history_route(ARCHIVE, client_factory=lambda: FakeClient(GOOD)) is None


def test_not_applicable_when_nse_is_permitted(monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setenv("QT_SOURCE_ALLOW", "nse_web")
    assert HP._vendor_history_route(ARCHIVE, client_factory=lambda: FakeClient(GOOD)) is None


@pytest.mark.parametrize("client,usable", [
    (FakeClient(GOOD), True),
    (FakeClient({"data": GOOD}), True),
    (FakeClient({"NSE_EQ:TEST": {"instrument_token": "NSE_EQ|INE002A01018", "live_ohlc": {"close": 0, "ts": NOW_MS}}}), False),
    (FakeClient({}), False),
    (FakeClient(exc=RuntimeError("401")), False),
    (FakeClient(STALE), False),
    (FakeClient(OTHER), False),
    (FakeClient(UNDATED), False),
])
def test_vendor_route_fail_closed(monkeypatch, client, usable):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    r = HP._vendor_history_route(ARCHIVE, client_factory=lambda: client)
    assert r is not None and r["usable"] is usable and "UNRESOLVED" in r["permission"]


def _report(monkeypatch, vendor_usable):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    refused = HP.CapabilityProbe(HP.ProbeResult("nsearchives.nseindia.com", "nsearchives.nseindia.com", False, "OTHER",
                                                "EgressPermissionBlocked: source permission blocked"),
                                 HP.CAPABILITY_UNREACHABLE, {})
    ok = HP.CapabilityProbe(HP.ProbeResult("h", "h", True, "", "ok"), HP.CAPABILITY_USABLE, {})
    monkeypatch.setitem(HP._CAPABILITY_RUNNERS, "nse_archive", lambda url: refused)
    monkeypatch.setitem(HP._CAPABILITY_RUNNERS, "kite_intraday", lambda url: ok)
    monkeypatch.setitem(HP._CAPABILITY_RUNNERS, "nse_live", lambda url: ok)
    monkeypatch.setattr(HP, "_default_probe", lambda url, timeout=8.0: HP.ProbeResult("h", "h", True, "", "ok"))
    monkeypatch.setattr(HP, "_vendor_history_route",
                        lambda url, **k: {"permission": "nse_web UNRESOLVED", "usable": vendor_usable, "detail": "x",
                                          "evidence": {}})
    checks, _ = HP.probe_market_access()
    return {c.name: c for c in checks}


def test_archive_becomes_optional_and_vendor_required(monkeypatch):
    c = _report(monkeypatch, True)
    assert c["nse_archive"].status == HP.WARN and c["nse_archive"].required is False
    assert c["eod_vendor_history"].status == HP.PASS and c["eod_vendor_history"].required is True


def test_unusable_vendor_blocks(monkeypatch):
    c = _report(monkeypatch, False)
    assert c["eod_vendor_history"].status == HP.FAIL and c["eod_vendor_history"].required is True


@pytest.mark.parametrize("bad", [
    {"close": float("inf")}, {"volume": 0}, {"volume": float("nan")}, {"high": 90.0}, {"low": 105.0}, {"open": -1.0},
])
def test_vendor_bar_must_be_a_valid_ohlc_bar(monkeypatch, bad):
    """25 Dec independent simulation: inf close, zero volume and high<low passed the gate."""
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    row = {**GOOD["NSE_EQ:TEST"], "live_ohlc": {**GOOD["NSE_EQ:TEST"]["live_ohlc"], "volume": 1000.0, **bad}}
    r = HP._vendor_history_route(ARCHIVE, client_factory=lambda: FakeClient({"NSE_EQ:TEST": row}))
    assert r["usable"] is False


def test_zero_volume_preopen_live_bar_falls_back_to_valid_previous_bar(monkeypatch):
    """Review R4-m1: a pre-open live bar (volume 0) must not hide a valid previous-session bar."""
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    row = {"instrument_token": "NSE_EQ|INE002A01018", "last_price": 100.0,
           "live_ohlc": {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0, "ts": NOW_MS},
           "prev_ohlc": {"open": 99.0, "high": 101.0, "low": 98.0, "close": 100.0, "volume": 1000, "ts": NOW_MS - 86400000}}
    r = HP._vendor_history_route(ARCHIVE, client_factory=lambda: FakeClient({"NSE_EQ:TEST": row}))
    assert r["usable"] is True


def test_every_leg_invalid_still_blocks(monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    bad = {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0, "ts": NOW_MS}
    row = {"instrument_token": "NSE_EQ|INE002A01018", "live_ohlc": bad, "ohlc": bad, "prev_ohlc": bad}
    assert HP._vendor_history_route(ARCHIVE, client_factory=lambda: FakeClient({"NSE_EQ:TEST": row}))["usable"] is False
