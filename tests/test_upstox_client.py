"""Upstox read-only client: no trading paths, no token leaks, paced, provenance on every response. No network."""
from __future__ import annotations

import gzip
import json

import pytest

from data import upstox_client as U

TOKEN = "eyJ0b2tlbi1zZWNyZXQtdmFsdWUtZm9yLXRlc3Rz"


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, raw=None):
        self.status_code = status
        self.content = raw if raw is not None else json.dumps(payload if payload is not None else {}).encode()
        self.headers = headers or {}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, timeout=None, **kwargs):
        assert kwargs.get("allow_redirects") is False, "every request must refuse redirects (QT-04)"
        self.calls.append((url, dict(headers or {})))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class NoWait(U.RateLimiter):
    def __init__(self):
        super().__init__(clock=lambda: 0.0, sleep=lambda s: None)
        self.slept = []

    def acquire(self):
        return 0.0


def _client(responses, token=TOKEN):
    lim = NoWait()
    lim.sleep = lambda s: lim.slept.append(s)
    return U.UpstoxClient(token, session=FakeSession(responses), limiter=lim), lim


OK_CANDLES = {"status": "success", "data": {"candles": [
    ["2025-01-03T00:00:00+05:30", 101, 103, 100, 102, 1000, 0],
    ["2025-01-02T00:00:00+05:30", 100, 102, 99, 101, 900, 0]]}}


def test_trading_and_account_paths_are_unreachable():
    c, _ = _client([])
    for path in ("/v2/order/place", "/v3/order/place", "/v2/order/cancel", "/v2/portfolio/long-term-holdings",
                 "/v2/user/profile", "/v2/user/get-funds-and-margin", "/v2/order/gtt/place", "/v2/ipo/apply",
                 "/v2/payout/request"):
        with pytest.raises(U.UpstoxRefused):
            c._get(path)
    with pytest.raises(U.UpstoxRefused):
        c._get("https://api.upstox.com/v2/order/place")
    assert c._s.calls == []                                            # nothing was sent


def test_historical_request_is_encoded_authenticated_and_provenanced():
    c, _ = _client([FakeResp(200, OK_CANDLES)])
    r = c.historical_candles("NSE_EQ|INE848E01016", "days", 1, "2025-01-03", "2025-01-01")
    url, headers = c._s.calls[0]
    assert url == "https://api.upstox.com/v3/historical-candle/NSE_EQ%7CINE848E01016/days/1/2025-01-03/2025-01-01"
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert r.provenance["source_id"] == "upstox_api" and r.provenance["token_kind"] == "analytics"
    assert len(r.provenance["body_sha256"]) == 64 and TOKEN not in json.dumps(r.provenance)
    rows, issues = U.candles_to_rows(r.data["candles"])
    assert [x["date"] for x in rows] == ["2025-01-02", "2025-01-03"] and issues == []


def test_no_token_means_no_request_and_errors_never_carry_the_token():
    c, _ = _client([], token="")
    with pytest.raises(U.UpstoxRefused):
        c.historical_candles("NSE_EQ|INE848E01016", "days", 1, "2025-01-03")
    assert c._s.calls == []
    c, _ = _client([ConnectionError(f"proxy said Bearer {TOKEN} was rejected")])
    with pytest.raises(U.UpstoxError) as e:
        c.market_status("NSE")
    assert TOKEN not in str(e.value) and "<redacted>" in str(e.value)


def test_429_honours_retry_after_and_the_circuit_opens():
    c, lim = _client([FakeResp(429, {}, {"Retry-After": "2"}), FakeResp(200, OK_CANDLES)])
    c.historical_candles("NSE_EQ|INE848E01016", "days", 1, "2025-01-03")
    assert lim.slept == [2.0]
    c, _ = _client([FakeResp(429, {})] * 5)
    with pytest.raises(U.UpstoxError) as e:
        c.market_status("NSE")
    assert e.value.code == "RATE_LIMITED"
    with pytest.raises(U.UpstoxRefused):
        c.market_status("NSE")                                         # circuit open: no further requests


def test_upstox_error_payload_is_parsed():
    err = {"status": "error", "errors": [{"errorCode": "UDAPI100011", "message": "Invalid Instrument key"}]}
    c, _ = _client([FakeResp(400, err)])
    with pytest.raises(U.UpstoxError) as e:
        c.historical_candles("NSE_EQ|INE000000000", "days", 1, "2025-01-03")
    assert e.value.code == "UDAPI100011" and e.value.status == 400


def test_quote_and_news_bounds_and_endpoints():
    c, _ = _client([FakeResp(200, {"status": "success", "data": {}})] * 3)
    c.quotes(["NSE_EQ|INE848E01016", "NSE_EQ|INE669E01016"])
    assert c._s.calls[-1][0].startswith("https://api.upstox.com/v3/market-quote/quotes?instrument_key=NSE_EQ%7CINE848E01016,NSE_EQ%7CINE669E01016")
    with pytest.raises(U.UpstoxRefused):
        c.quotes([f"NSE_EQ|K{i}" for i in range(501)])
    with pytest.raises(U.UpstoxRefused):
        c.news([f"NSE_EQ|K{i}" for i in range(31)])
    c.fundamentals("INE002A01018", "corporate-actions")
    assert c._s.calls[-1][0] == "https://api.upstox.com/v2/fundamentals/INE002A01018/corporate-actions"
    with pytest.raises(U.UpstoxRefused):
        c.fundamentals("INE002A01018", "place-order")


def test_rate_limiter_paces_below_every_window():
    t = [0.0]
    waits = []

    def sleep(s):
        waits.append(s)
        t[0] += s

    lim = U.RateLimiter(limits=((1.0, 10), (60.0, 20)), share=0.8, clock=lambda: t[0], sleep=sleep)
    for _ in range(16):
        lim.acquire()
    stamps = list(lim._stamps)
    assert all(sum(1 for x in stamps if 0 <= s - x < 1.0) <= 8 for s in stamps)      # 80% of 10/s
    assert len(stamps) == 16 and t[0] >= 1.0                                         # it had to wait


def test_candle_integrity_issues_are_reported_not_repaired():
    rows, issues = U.candles_to_rows([["2025-01-02", 10, 9, 8, 9.5, 1], ["2025-01-02", 10, 11, 9, 10, 1],
                                      ["2025-01-03", 10, 11, 9, 10, -5], ["x"]])
    assert any("inconsistent OHLC" in i for i in issues) and any("duplicate" in i for i in issues)
    assert any("negative volume" in i for i in issues) and any("short candle" in i for i in issues)
    assert len(rows) == 2


def test_token_loader_reads_only_its_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"KITE_API_KEY=abc\nUPSTOX_ANALYTICS_TOKEN={TOKEN}\n")
    assert U.load_token({}, env_file=env) == TOKEN
    assert U.load_token({"UPSTOX_ANALYTICS_TOKEN": "x"}, env_file=env) == "x"
    assert U.load_token({}, env_file=tmp_path / "missing") is None


def test_instrument_files_are_allowlisted_and_parsed():
    body = gzip.compress(json.dumps([{"instrument_key": "NSE_EQ|INE002A01018", "isin": "INE002A01018"}]).encode())
    c, _ = _client([FakeResp(200, raw=body)])
    rows, prov = c.instrument_file("suspended-instrument.json.gz")
    assert rows[0]["isin"] == "INE002A01018" and prov["token_kind"] == "none"
    with pytest.raises(U.UpstoxRefused):
        c.instrument_file("../../etc/passwd")


def test_health_reports_not_configured_without_raising():
    c, _ = _client([], token="")
    h = c.health()
    assert h["ok"] is False and h["class"] == "NOT_CONFIGURED_OR_REFUSED"


def test_fundamentals_are_never_point_in_time():
    p = U.fundamentals_provenance("income-statement")
    assert p["pit_status"] == "CURRENT_REVISED_UNDATED" and p["historical_research_use"] is False


def test_corporate_actions_keep_dates_and_never_infer():
    data = [{"name": "Dividend", "expiry_date": "14 Aug 2025", "amount": 5.5, "ratio": None,
             "event_details": [{"name": "Announcement date", "value": "25 Apr 2025"},
                               {"name": "Record date", "value": "14 Aug 2025"}]},
            {"name": "Bonus", "expiry_date": "28 Oct 2024", "amount": None, "ratio": "1:1", "event_details": []},
            {"name": "Rights", "expiry_date": "01 Jan 2024", "amount": None, "ratio": "1:10", "event_details": []},
            {"name": "Dividend", "expiry_date": "not a date", "amount": 1.0, "event_details": []},
            {"name": "Split", "expiry_date": "02 Feb 2023", "ratio": None, "event_details": []}]
    ev, issues = U.corporate_actions_to_events(data)
    assert [e["kind"] for e in ev] == ["rights", "bonus", "dividend"]
    div = ev[-1]
    assert (div["ex_date"], div["announced"], div["amount"]) == ("2025-08-14", "2025-04-25", 5.5)
    assert ev[0]["status"] == "UNRESOLVED"
    assert len(issues) == 2                                   # undated dividend and ratio-less split are reported, not guessed


def test_instrument_keys_cannot_smuggle_queries_or_paths():
    c, _ = _client([])
    for key in ("NSE_EQ|X?x=", "NSE_EQ|X#frag", "NSE_EQ|X%2F..", "NSE_EQ|../../v2/order", "nse_eq|lower"):
        with pytest.raises(U.UpstoxRefused):
            c.historical_candles(key, "days", 1, "2025-01-03")
    with pytest.raises(U.UpstoxRefused):
        c._get("/v2/news?category=positions")                     # params only through `params`
    assert c._s.calls == []


def test_index_keys_with_spaces_are_allowed_and_encoded():
    c, _ = _client([FakeResp(200, OK_CANDLES)])
    c.historical_candles("NSE_INDEX|Nifty 50", "days", 1, "2025-01-03", "2025-01-01")
    assert c._s.calls[0][0] == "https://api.upstox.com/v3/historical-candle/NSE_INDEX%7CNifty%2050/days/1/2025-01-03/2025-01-01"


# ---------------------------------------------------------------- review 9 (QT-04/05/10/11)
def test_authenticated_get_disables_redirects():
    """QT-04: requests must never follow a redirect to an unchecked destination."""
    class Session:
        def __init__(self):
            self.kwargs = []

        def get(self, url, **kwargs):
            self.kwargs.append(kwargs)
            return FakeResp(200, {"status": "success", "data": {}})

    s = Session()
    U.UpstoxClient("test-marker", session=s, limiter=NoWait()).market_status("NSE")
    assert s.kwargs[0].get("allow_redirects") is False


def test_redirect_response_is_refused_not_followed():
    c, _ = _client([FakeResp(302, headers={"Location": "/v2/order/place"}), FakeResp(200, {})])
    with pytest.raises(U.UpstoxError) as e:
        c.market_status("NSE")
    assert e.value.code == "REDIRECT_REFUSED" and len(c._s.calls) == 1
    c, _ = _client([FakeResp(301, headers={"Location": "https://elsewhere.test/x"})])
    with pytest.raises(U.UpstoxError) as e:
        c.instrument_file("NSE.json.gz")
    assert e.value.code == "REDIRECT_REFUSED"


def test_path_fields_are_validated_before_the_path_is_built():
    c, _ = _client([])
    for kwargs in ({"unit": "days/../../v2/order"}, {"to_date": "2025-01-03/x"}, {"to_date": "2025-02-30"},
                   {"interval": 0}, {"interval": True}):
        args = {"instrument_key": "NSE_EQ|INE848E01016", "unit": "days", "interval": 1, "to_date": "2025-01-03"}
        args.update(kwargs)
        with pytest.raises(U.UpstoxRefused):
            c.historical_candles(**args)
    for bad in (lambda: c.market_status("NSE/../order"), lambda: c.timings("2025-01-03?x=1"),
                lambda: c.fundamentals("INE002A01018/../x", "key-ratios")):
        with pytest.raises(U.UpstoxRefused):
            bad()
    assert c._s.calls == []


def test_health_redacts_echoed_error_code():
    """QT-05: an upstream errorCode echoing the token never reaches health(), the console or a manifest."""
    marker = "synthetic-secret-marker"
    c, _ = _client([FakeResp(400, {"status": "error", "errors": [{"errorCode": marker}]})], token=marker)
    assert marker not in json.dumps(c.health())
    shaped = "UDAPISECRET123"                                  # a token that happens to look like a code
    c, _ = _client([FakeResp(400, {"status": "error", "errors": [{"errorCode": shaped}]})], token=shaped)
    with pytest.raises(U.UpstoxError) as e:
        c.market_status("NSE")
    assert shaped not in e.value.code and shaped not in str(e.value) and shaped not in json.dumps(e.value.provenance)


def test_provenance_never_carries_the_token_from_params():
    c, _ = _client([FakeResp(200, {"status": "success", "data": {}})])
    r = c._get("/v2/news", {"category": TOKEN})
    assert TOKEN not in json.dumps(r.provenance)


def test_circuit_recovers_after_all_windows_expire():
    """QT-10: the circuit has a cooldown deadline, then lets one probe through."""
    c, limiter = _client([FakeResp(429)] * 3 + [FakeResp(200)])
    clock = [0.0]
    limiter.clock = lambda: clock[0]
    with pytest.raises(U.UpstoxError):
        c.market_status("NSE")
    clock[0] = 100.0
    with pytest.raises(U.UpstoxRefused):
        c.market_status("NSE")                                   # still cooling down: nothing sent
    assert len(c._s.calls) == 3
    clock[0] = 3600.0
    assert c.market_status("NSE").provenance["http_status"] == 200


def test_a_429_on_the_probe_reopens_the_circuit_at_once():
    c, limiter = _client([FakeResp(429)] * 4)
    clock = [0.0]
    limiter.clock = lambda: clock[0]
    with pytest.raises(U.UpstoxError):
        c.market_status("NSE")
    clock[0] = 3600.0
    with pytest.raises(U.UpstoxError):
        c.market_status("NSE")
    assert len(c._s.calls) == 4                                  # exactly one probe, no retry burst
    with pytest.raises(U.UpstoxRefused):
        c.market_status("NSE")


def test_retry_after_is_not_shortened():
    c, limiter = _client([FakeResp(429, headers={"Retry-After": "120"}), FakeResp(200)])
    c.market_status("NSE")
    assert limiter.slept == [120.0]


def test_a_very_long_retry_after_opens_the_circuit_instead_of_blocking():
    c, limiter = _client([FakeResp(429, headers={"Retry-After": "7200"}), FakeResp(200)])
    with pytest.raises(U.UpstoxError) as e:
        c.market_status("NSE")
    assert e.value.code == "RATE_LIMITED" and limiter.slept == [] and limiter.cooldown_until >= 7200


def test_clients_without_an_explicit_limiter_share_pacing_and_circuit(monkeypatch):
    monkeypatch.setattr(U, "_SHARED_LIMITER", None)
    a = U.UpstoxClient(TOKEN, session=FakeSession([]))
    b = U.UpstoxClient(TOKEN, session=FakeSession([]))
    assert a._limiter is b._limiter


def test_mapping_shaped_error_remains_typed():
    """QT-11: a malformed error envelope is a typed UpstoxError, never a KeyError."""
    c, _ = _client([FakeResp(400, {"errors": {"errorCode": "BAD"}})])
    with pytest.raises(U.UpstoxError) as exc:
        c.market_status("NSE")
    assert exc.value.status == 400 and exc.value.code == "MALFORMED_ERROR_ENVELOPE"
    c, _ = _client([FakeResp(400, {"errors": {"errorCode": "BAD"}})])
    assert c.health()["ok"] is False


def test_unparseable_candles_are_reported_not_raised():
    rows, issues = U.candles_to_rows([["2025-01-02", "x", 1, 1, 1, 1], ["2025-01-03", 1, 1, 1, float("nan"), 1],
                                      "not-a-row", ["2025-01-06", 10, 11, 9, 10, 1]])
    assert [r["date"] for r in rows] == ["2025-01-06"]
    assert sum("unparseable" in i for i in issues) == 2 and any("short candle" in i for i in issues)


def test_provenance_records_the_server_date_header_for_clock_checks():
    """The Upstox collector cross-checks the local clock against the server's Date header (as the NSE one does)."""
    c, _ = _client([FakeResp(200, OK_CANDLES, headers={"Date": "Mon, 30 Nov 2026 14:37:16 GMT"}),
                    FakeResp(200, raw=gzip.compress(b"[]"), headers={"Date": "Mon, 30 Nov 2026 14:37:17 GMT"})])
    r = c.historical_candles("NSE_EQ|INE002A01018", "days", 1, "2025-01-03", "2025-01-01")
    assert r.provenance["server_date"] == "Mon, 30 Nov 2026 14:37:16 GMT"
    _, prov = c.instrument_file("NSE.json.gz")
    assert prov["server_date"] == "Mon, 30 Nov 2026 14:37:17 GMT"


def test_instrument_file_can_filter_while_parsing():
    rows = [{"segment": "NSE_EQ", "instrument_type": "EQ", "isin": "INE002A01018"},
            {"segment": "NSE_FO", "instrument_type": "FUT"}, {"segment": "NSE_EQ", "instrument_type": "SG"}]
    body = gzip.compress(json.dumps(rows, indent=1).encode())
    c, _ = _client([FakeResp(200, raw=body), FakeResp(200, raw=body), FakeResp(200, raw=gzip.compress(b"[{}, "))])
    full, _ = c.instrument_file("NSE.json.gz")
    kept, prov = c.instrument_file("NSE.json.gz", keep=lambda r: r.get("instrument_type") == "EQ")
    assert kept == [r for r in full if r.get("instrument_type") == "EQ"] and prov["body_sha256"]
    with pytest.raises(U.UpstoxError) as e:
        c.instrument_file("NSE.json.gz", keep=lambda r: True)              # truncated array
    assert e.value.code == "PARSER_CHANGED"


# ------------------------------------------------ Codex review (UPX-07/10)
def test_upx07_candle_budget_counts_wire_retries(tmp_path):
    from research.sources import upstox_history as H
    client, _ = _client([FakeResp(429), FakeResp(200, OK_CANDLES)])
    chunk = H.Chunk("NSE_EQ|INE848E01016", "days", 1, "2025-01-01", "2025-01-03")
    H.acquire(client, H.Store(tmp_path), [chunk], max_requests=1)
    assert len(client._s.calls) <= 1


@pytest.mark.parametrize("body", [b'{"rows":[{}]}', b"[{} {}]", b"[{}] garbage"])
def test_upx10_filtered_master_rejects_invalid_top_level_array(body):
    client, _ = _client([FakeResp(200, raw=gzip.compress(body))])
    with pytest.raises(U.UpstoxError) as exc:
        client.instrument_file("NSE.json.gz", keep=lambda row: True)
    assert exc.value.code == "PARSER_CHANGED"
