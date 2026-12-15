"""Sanitized transport diagnostics (1 Dec: 13 consecutive MASTER_UNAVAILABLE:TRANSPORT failures could not be
classified because only the code was kept). Network-free: every exception is built the way requests/urllib3
raise it."""
from __future__ import annotations

import socket
import ssl

import pytest
import requests
import urllib3

from data import upstox_client as U

TOKEN = "tok-SECRET-123"


def _requests_conn_error(inner: BaseException) -> requests.exceptions.ConnectionError:
    return requests.exceptions.ConnectionError(urllib3.exceptions.MaxRetryError(None, "/x", reason=inner))


def _gai():
    e = socket.gaierror(8, "nodename nor servname provided, or not known")
    try:
        raise urllib3.exceptions.NameResolutionError("assets.upstox.com", None, e)
    except TypeError:                                    # older urllib3 signature
        return urllib3.exceptions.NewConnectionError(None, f"Failed to resolve 'assets.upstox.com' ({e})")
    except urllib3.exceptions.NameResolutionError as wrapped:
        return wrapped


@pytest.mark.parametrize("exc,category", [
    (lambda: _requests_conn_error(_gai()), "DNS"),
    (lambda: requests.exceptions.ConnectTimeout(urllib3.exceptions.ConnectTimeoutError(None, "/x", "timed out")),
     "CONNECT_TIMEOUT"),
    (lambda: requests.exceptions.ReadTimeout(urllib3.exceptions.ReadTimeoutError(None, "/x", "Read timed out.")),
     "READ_TIMEOUT"),
    (lambda: requests.exceptions.SSLError(ssl.SSLError(1, "CERTIFICATE_VERIFY_FAILED")), "TLS"),
    (lambda: requests.exceptions.ProxyError("Unable to connect to proxy"), "PROXY"),
    (lambda: _requests_conn_error(urllib3.exceptions.NewConnectionError(
        None, "[Errno 61] Connection refused")), "CONNECTION_REFUSED"),
    (lambda: requests.exceptions.ConnectionError(urllib3.exceptions.ProtocolError(
        "Connection aborted.", ConnectionResetError(54, "Connection reset by peer"))), "CONNECTION_RESET"),
    (lambda: _requests_conn_error(urllib3.exceptions.NewConnectionError(
        None, "[Errno 51] Network is unreachable")), "NETWORK_UNREACHABLE"),
    (lambda: requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead(10 bytes read)"),
     "INCOMPLETE_BODY"),
    (lambda: RuntimeError("something else"), "OTHER_TRANSPORT"),
])
def test_transport_failures_are_classified(exc, category):
    assert U.transport_category(exc()) == category
    assert category in U.TRANSPORT_CATEGORIES


class _Failing:
    def __init__(self, exc):
        self.exc = exc

    def get(self, *a, **k):
        raise self.exc


def test_master_failure_carries_a_category_but_never_the_message_or_token():
    exc = requests.exceptions.ConnectionError(f"GET https://assets.upstox.com/?t={TOKEN} 13.32.1.1 failed")
    client = U.UpstoxClient(token=TOKEN, session=_Failing(_requests_conn_error(_gai())),
                            limiter=U.RateLimiter(sleep=lambda s: None))
    with pytest.raises(U.UpstoxError) as ei:
        client.instrument_file("NSE.json.gz")
    e = ei.value
    assert e.code == "TRANSPORT" and e.detail == "DNS" and e.exception_class == "ConnectionError"
    assert isinstance(e.elapsed_s, float) and e.elapsed_s >= 0
    client2 = U.UpstoxClient(token=TOKEN, session=_Failing(exc), limiter=U.RateLimiter(sleep=lambda s: None))
    with pytest.raises(U.UpstoxError) as ei2:
        client2.instrument_file("NSE.json.gz")
    for field in (ei2.value.detail, ei2.value.exception_class):
        assert TOKEN not in field and "13.32" not in field and "upstox.com" not in field


def test_collector_pending_reason_and_tick_diagnostic_carry_the_category():
    from research.prospective import upstox_collector as UC
    e = U.UpstoxError("x", code="TRANSPORT", detail="READ_TIMEOUT", elapsed_s=30.0, exception_class="ReadTimeout")
    assert UC._unavailable("MASTER_UNAVAILABLE", e) == "MASTER_UNAVAILABLE:TRANSPORT:READ_TIMEOUT"
    d = UC._diagnostic("master", e)
    assert d == {"stage": "master", "code": "TRANSPORT", "category": "READ_TIMEOUT", "exception_class": "ReadTimeout",
                 "elapsed_s": 30.0, "http_status": None}
    # codes without a category keep their old form (RATE_LIMITED, REFUSED, HTTP_503 ...)
    assert UC._unavailable("QUOTES_UNAVAILABLE", U.UpstoxError("x", code="RATE_LIMITED")) == \
        "QUOTES_UNAVAILABLE:RATE_LIMITED"
    assert UC._unavailable("MASTER_UNAVAILABLE", U.UpstoxRefused("budget")) == "MASTER_UNAVAILABLE:REFUSED"


def _tls_eof_chain():
    """The 14 Dec 22:50 crash, built the way requests/urllib3 raise it: ssl sets ``reason`` to a STRING
    ('UNEXPECTED_EOF_WHILE_READING'), which the chain walk must not treat as an exception."""
    eof = ssl.SSLEOFError(8, "EOF occurred in violation of protocol (_ssl.c:1006)")
    eof.reason = "UNEXPECTED_EOF_WHILE_READING"
    eof.library = "SSL"
    inner = urllib3.exceptions.SSLError(eof)
    inner.__context__ = eof
    retry = urllib3.exceptions.MaxRetryError(None, "/v3/market-quote/ohlc", reason=inner)
    retry.__cause__ = inner
    return requests.exceptions.SSLError(retry)


def test_tls_eof_with_string_reason_is_classified_not_raised():
    assert U.transport_category(_tls_eof_chain()) == "TLS"


def test_tls_eof_becomes_a_transport_error_through_the_client():
    client = U.UpstoxClient(token=TOKEN, session=_Failing(_tls_eof_chain()),
                            limiter=U.RateLimiter(sleep=lambda s: None))
    with pytest.raises(U.UpstoxError) as ei:
        client.instrument_file("NSE.json.gz")
    assert ei.value.code == "TRANSPORT" and ei.value.detail == "TLS"
    assert ei.value.exception_class == "SSLError"


def test_exception_chain_ignores_non_exception_links():
    e = RuntimeError("outer")
    e.reason = "a string"            # e.g. ssl.SSLError.reason, http.client reasons
    e.__context__ = ValueError("inner")
    chain = U._exception_chain(e)
    assert [type(x).__name__ for x in chain] == ["RuntimeError", "ValueError"]
