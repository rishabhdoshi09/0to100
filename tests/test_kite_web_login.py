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
