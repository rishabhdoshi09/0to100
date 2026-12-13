"""Web Zerodha login: token exchange persists atomically; failures never persist; orders stay locked."""
from __future__ import annotations

from fastapi.testclient import TestClient


def test_callback_persists_session_and_rejects_failures(tmp_path, monkeypatch):
    import data.kite_client as KC
    import terminal_product_api as T

    env = tmp_path / ".env"
    env.write_text("KITE_API_KEY=k\nKITE_ACCESS_TOKEN=old\nOTHER=1\n")
    monkeypatch.setattr(KC, "_ENV_PATH", env)
    monkeypatch.setattr(KC, "_ENV_CACHE", None)

    class Fake:
        def generate_session(self, token):
            assert token == "abc"
            return "fresh-token"

    monkeypatch.setattr(KC, "KiteClient", Fake)
    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    client = TestClient(T.app, base_url="https://testserver")
    state = KS.issue()
    client.cookies.set("qt_kite_state", state, path="/api/kite")
    r = client.get(f"/api/kite/callback?request_token=abc&status=success&state={state}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/?kite=connected"
    text = env.read_text()
    assert "KITE_ACCESS_TOKEN=fresh-token" in text and "OTHER=1" in text and "old" not in text
    assert (env.stat().st_mode & 0o777) == 0o600
    replay = client.get(f"/api/kite/callback?request_token=abc&status=success&state={state}", follow_redirects=False)
    assert replay.headers["location"] == "/?kite=state_invalid"                      # single use
    s2 = KS.issue()
    client.cookies.set("qt_kite_state", s2, path="/api/kite")
    bad = client.get(f"/api/kite/callback?request_token=zzz&status=cancelled&state={s2}", follow_redirects=False)
    assert bad.headers["location"] == "/?kite=login_failed"
    assert "fresh-token" in env.read_text()


def test_login_requires_configured_app_keys(monkeypatch):
    import data.kite_client as KC
    import terminal_product_api as T

    monkeypatch.setattr(KC, "_fresh_env", lambda name, default="": "")
    r = TestClient(T.app).get("/api/kite/login", follow_redirects=False)
    assert r.status_code == 409


def test_callback_without_matching_state_or_cookie_is_refused(tmp_path, monkeypatch):
    import terminal_product_api as T
    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    client = TestClient(T.app, base_url="https://testserver")
    assert client.get("/api/kite/callback?request_token=a&status=success", follow_redirects=False).headers["location"] == "/?kite=state_invalid"
    s = KS.issue()
    # state echoed but browser cookie missing (login started elsewhere) -> refused, state not burned
    r = client.get(f"/api/kite/callback?request_token=a&status=success&state={s}", follow_redirects=False)
    assert r.headers["location"] == "/?kite=state_invalid"
    client.cookies.set("qt_kite_state", "other", path="/api/kite")
    assert client.get(f"/api/kite/callback?request_token=a&status=success&state={s}", follow_redirects=False).headers["location"] == "/?kite=state_invalid"


def test_expired_state_is_refused(tmp_path, monkeypatch):
    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    s = KS.issue()
    monkeypatch.setattr(KS.time, "time", lambda: 10**12)
    assert KS.consume(s) is False


def test_login_redirect_carries_state_and_sets_cookie(tmp_path, monkeypatch):
    import data.kite_client as KC
    import terminal_product_api as T
    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    monkeypatch.setattr(KC, "_fresh_env", lambda name, default="": "x")

    class Fake:
        def login_url(self):
            return "https://kite.zerodha.com/connect/login?api_key=x&v=3"

    monkeypatch.setattr(KC, "KiteClient", Fake)
    r = TestClient(T.app, base_url="https://testserver").get("/api/kite/login", follow_redirects=False)
    assert r.status_code == 307 and "redirect_params=state%3D" in r.headers["location"]
    assert "qt_kite_state=" in r.headers.get("set-cookie", "") and "HttpOnly" in r.headers["set-cookie"]


def test_live_states_are_bounded(tmp_path, monkeypatch):
    import json

    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    first = KS.issue()
    for _ in range(KS.MAX_LIVE + 5):
        KS.issue()
    assert len(json.loads((tmp_path / "states.json").read_text())) == KS.MAX_LIVE
    assert KS.consume(first) is False


# ── Safari: a Secure cookie set over plain HTTP is not stored, even on 127.0.0.1 ──────────

def _login(monkeypatch, tmp_path, base_url, headers=None, peer="127.0.0.1"):
    import data.kite_client as KC
    import terminal_product_api as T
    from product import kite_login_state as KS

    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    monkeypatch.setattr(KC, "_fresh_env", lambda name, default="": "x")

    class Fake:
        def login_url(self):
            return "https://kite.zerodha.com/connect/login?api_key=x&v=3"

    monkeypatch.setattr(KC, "KiteClient", Fake)
    r = TestClient(T.app, base_url=base_url, client=(peer, 50123)).get(
        "/api/kite/login", headers=headers or {}, follow_redirects=False)
    assert r.status_code == 307
    cookie = r.headers["set-cookie"]
    assert "qt_kite_state=" in cookie and "HttpOnly" in cookie and "samesite=lax" in cookie.lower()
    assert "Path=/api/kite" in cookie
    return cookie


import pytest  # noqa: E402


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:8765", "http://localhost:5173", "http://[::1]:8765",
                                      "http://127.0.0.2:8765"])
def test_plain_http_loopback_login_cookie_is_not_secure(tmp_path, monkeypatch, base_url):
    monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    assert "Secure" not in _login(monkeypatch, tmp_path, base_url)


@pytest.mark.parametrize("base_url,headers,public", [
    ("https://127.0.0.1:8765", {}, ""),                                     # TLS: always Secure
    ("https://desk.example", {}, ""),
    ("http://192.168.1.20:8765", {}, ""),                                   # LAN over HTTP: fails closed
    ("http://desk.example", {}, ""),
    ("http://127.0.0.1:8765", {"x-forwarded-proto": "https"}, ""),          # behind a TLS proxy
    ("http://127.0.0.1:8765", {"x-forwarded-host": "desk.example"}, ""),    # behind a proxy for a real host
    ("http://127.0.0.1:8765", {"x-forwarded-host": "192.168.1.20:5173"}, ""),
    ("http://127.0.0.1:8765", {}, "1"),                                     # public read-only mode
])
def test_every_other_login_cookie_stays_secure(tmp_path, monkeypatch, base_url, headers, public):
    if public:
        monkeypatch.setenv("QT_PUBLIC_READ_ONLY", public)
    else:
        monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    assert "Secure" in _login(monkeypatch, tmp_path, base_url, headers)


def test_loopback_forwarded_host_keeps_the_loopback_exception(tmp_path, monkeypatch):
    monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    assert "Secure" not in _login(monkeypatch, tmp_path, "http://127.0.0.1:8765",
                                  {"x-forwarded-host": "localhost:5173", "x-forwarded-proto": "http"})


def test_a_plain_http_loopback_login_round_trips_through_the_callback(tmp_path, monkeypatch):
    """The whole flow over http://127.0.0.1: the client stores the cookie and the callback accepts it."""
    import data.kite_client as KC
    import terminal_product_api as T
    from product import kite_login_state as KS
    from urllib.parse import parse_qs, urlsplit

    monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    env = tmp_path / ".env"
    env.write_text("KITE_API_KEY=k\n")
    monkeypatch.setattr(KC, "_ENV_PATH", env)
    monkeypatch.setattr(KC, "_ENV_CACHE", None)
    monkeypatch.setattr(KS, "_path", lambda: tmp_path / "states.json")
    monkeypatch.setattr(KC, "_fresh_env", lambda name, default="": "x")

    class Fake:
        def login_url(self):
            return "https://kite.zerodha.com/connect/login?api_key=x&v=3"

        def generate_session(self, token):
            return "fresh-token"

    monkeypatch.setattr(KC, "KiteClient", Fake)
    client = TestClient(T.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50123))
    r = client.get("/api/kite/login", follow_redirects=False)
    state = parse_qs(parse_qs(urlsplit(r.headers["location"]).query)["redirect_params"][0])["state"][0]
    assert client.cookies.get("qt_kite_state") == state          # stored over plain HTTP
    done = client.get(f"/api/kite/callback?request_token=abc&status=success&state={state}", follow_redirects=False)
    assert done.headers["location"] == "/?kite=connected"
    assert "KITE_ACCESS_TOKEN=fresh-token" in env.read_text()


@pytest.mark.parametrize("peer", ["192.168.1.50", "203.0.113.9", "testclient", "localhost", ""])
def test_a_spoofed_loopback_host_from_a_non_loopback_peer_stays_secure(tmp_path, monkeypatch, peer):
    """Host: 127.0.0.1 is the client's claim; the connection's peer address decides (host-session review)."""
    monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    assert "Secure" in _login(monkeypatch, tmp_path, "http://127.0.0.1:8765", peer=peer)


def test_an_ipv6_loopback_peer_keeps_the_exception(tmp_path, monkeypatch):
    monkeypatch.delenv("QT_PUBLIC_READ_ONLY", raising=False)
    assert "Secure" not in _login(monkeypatch, tmp_path, "http://[::1]:8765", peer="::1")
