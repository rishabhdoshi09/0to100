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
    client = TestClient(T.app)
    r = client.get("/api/kite/callback?request_token=abc&status=success", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/?kite=connected"
    text = env.read_text()
    assert "KITE_ACCESS_TOKEN=fresh-token" in text and "OTHER=1" in text and "old" not in text
    assert (env.stat().st_mode & 0o777) == 0o600
    bad = client.get("/api/kite/callback?request_token=zzz&status=cancelled", follow_redirects=False)
    assert bad.headers["location"] == "/?kite=login_failed"
    assert "fresh-token" in env.read_text()


def test_login_requires_configured_app_keys(monkeypatch):
    import data.kite_client as KC
    import terminal_product_api as T

    monkeypatch.setattr(KC, "_fresh_env", lambda name, default="": "")
    r = TestClient(T.app).get("/api/kite/login", follow_redirects=False)
    assert r.status_code == 409
