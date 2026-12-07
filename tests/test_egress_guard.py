"""Source-permission egress guard: registered-but-unpermitted sources fail closed."""
from __future__ import annotations

import pytest
import requests

from data import egress_guard as EG


@pytest.fixture
def guard(monkeypatch):
    calls = []
    monkeypatch.setattr(EG, "_ORIGINAL", lambda self, m, u, *a, **k: calls.append((m, u)) or "SENT")
    monkeypatch.setattr(requests.sessions.Session, "request", EG._guarded)
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    return calls


def test_unresolved_nse_archive_is_blocked_before_any_socket(guard):
    with pytest.raises(EG.EgressPermissionBlocked, match="nse_web"):
        requests.get("https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_01122026.csv")
    assert guard == []


def test_block_is_a_transport_error_callers_already_handle(guard):
    with pytest.raises(requests.exceptions.ConnectionError):
        requests.get("https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20500")


def test_permitted_and_unregistered_hosts_pass(guard):
    assert requests.get("https://api.kite.trade/quote?i=NSE:INFY") == "SENT"
    assert requests.post("https://api.telegram.org/botX/sendMessage") == "SENT"
    assert requests.get("https://example.org/x") == "SENT"


def test_owner_override_reenables_one_source_only(guard, monkeypatch):
    monkeypatch.setenv("QT_SOURCE_ALLOW", "nse_web")
    assert requests.get("https://nsearchives.nseindia.com/x.csv") == "SENT"
    with pytest.raises(EG.EgressPermissionBlocked):
        requests.get("https://query1.finance.yahoo.com/v8/finance/chart/INFY.NS")


def test_curl_cffi_transport_used_by_yfinance_is_guarded(monkeypatch):
    curl = pytest.importorskip("curl_cffi.requests")
    monkeypatch.setattr(EG, "_CURL_ORIGINAL", lambda self, m, u, *a, **k: "SENT")
    monkeypatch.setattr(curl.Session, "request", EG._curl_guarded)
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    with pytest.raises(EG.EgressPermissionBlocked, match="yahoo_finance"):
        curl.Session().request("GET", "https://query2.finance.yahoo.com/v8/finance/chart/INFY.NS")
    assert curl.Session().request("GET", "https://api.kite.trade/quote") == "SENT"
