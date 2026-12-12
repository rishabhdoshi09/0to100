"""The egress guard covers every transport hop, not only requests' first URL (12 Dec 2026).

Reproduced before the fix, each in a process with the guard installed:
* requests followed a 302 from a local server to nse_web into the transport adapter
  (the guard wrapped Session.request, which redirects never pass through);
* urllib.request.urlopen reached its HTTPS handler for an nse_web URL;
* news/fetcher.py's feedparser fallback re-fetched a refused news_web feed through urllib.
Every case runs in a fresh interpreter and stops before any real network.
"""
from __future__ import annotations

import json
import pytest
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = textwrap.dedent("""
    import http.server, json, sys, threading
    sys.path.insert(0, sys.argv[1])
    from data import egress_guard
    egress_guard.install()
    NSE = "https://nsearchives.nseindia.com/content/indices/ind_close_all_11122026.csv"

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302); self.send_header("Location", NSE); self.end_headers()
        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    LOCAL = f"http://127.0.0.1:{srv.server_address[1]}/feed"
""")


def _run(body: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"QT_SOURCE_ALLOW", "PYTHONPATH"}}
    r = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(body), str(ROOT)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_requests_redirect_to_a_refused_source_never_reaches_the_transport():
    out = _run("""
        import requests, requests.adapters as A
        seen, orig = [], A.HTTPAdapter.send
        def spy(self, req, **k):
            seen.append(req.url)
            if "127.0.0.1" in req.url:
                return orig(self, req, **k)
            raise AssertionError("a non-local request reached the transport")
        A.HTTPAdapter.send = spy
        try:
            requests.get(LOCAL, timeout=5)
            err = None
        except Exception as e:
            err = type(e).__name__
        print(json.dumps({"err": err, "nse_at_adapter": any("nseindia" in u for u in seen),
                          "local_at_adapter": any("127.0.0.1" in u for u in seen)}))
    """)
    assert out == {"err": "EgressPermissionBlocked", "nse_at_adapter": False, "local_at_adapter": True}


def test_urllib_refuses_a_registered_unpermitted_source_and_its_redirects():
    out = _run("""
        import urllib.error, urllib.request as U
        reached = []
        def spy(self, req):
            reached.append(req.full_url); raise AssertionError("reached the HTTPS handler")
        U.HTTPSHandler.https_open = spy
        res = {}
        for name, url in (("direct", NSE), ("redirect", LOCAL)):
            try:
                U.urlopen(url, timeout=5)
                res[name] = None
            except urllib.error.URLError as e:          # urllib callers keep their own except clause
                res[name] = [type(e).__name__, "nse_web" in str(e)]
        res["reached"] = reached
        print(json.dumps(res))
    """)
    assert out == {"direct": ["UrllibEgressPermissionBlocked", True],
                   "redirect": ["UrllibEgressPermissionBlocked", True], "reached": []}


def test_news_fetcher_does_not_fall_back_to_feedparser_for_a_refused_feed():
    out = _run("""
        import feedparser
        fetched, original = [], feedparser.parse
        def spy(arg, *a, **k):
            if isinstance(arg, str) and arg.startswith("http"):
                fetched.append(arg)
            return original(b"<rss></rss>")
        feedparser.parse = spy
        from news.fetcher import NewsFetcher
        rows = NewsFetcher()._fetch_rss("https://news.google.com/rss/search?q=nifty", 24)
        print(json.dumps({"rows": len(rows), "feedparser_fetched": fetched}))
    """)
    assert out == {"rows": 0, "feedparser_fetched": []}


def test_permitted_and_unregistered_hosts_still_pass_through_urllib():
    """Negative control: the urllib hook refuses only registered, unpermitted sources."""
    out = _run("""
        import urllib.request as U
        class Ok(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            def log_message(self, *a):
                pass
        s2 = http.server.HTTPServer(("127.0.0.1", 0), Ok)
        threading.Thread(target=s2.serve_forever, daemon=True).start()
        body = U.urlopen(f"http://127.0.0.1:{s2.server_address[1]}/", timeout=5).read().decode()
        print(json.dumps({"body": body, "status": egress_guard.status()["urllib_guarded"]}))
    """)
    assert out == {"body": "ok", "status": True}


def test_owner_override_releases_urllib_too():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["QT_SOURCE_ALLOW"] = "nse_web"
    code = PRELUDE + textwrap.dedent("""
        import urllib.request as U
        reached = []
        def spy(self, req):
            reached.append(req.full_url); raise OSError("stop before network")
        U.HTTPSHandler.https_open = spy
        try:
            U.urlopen(NSE, timeout=5)
        except Exception as e:
            pass
        print(json.dumps({"reached": len(reached)}))
    """)
    r = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {"reached": 1}


STRICT_PROBE = """
    import requests, requests.adapters as A
    reached = []
    def spy(self, req, **k):
        reached.append(req.url); raise requests.exceptions.ConnectionError("stop before network")
    A.HTTPAdapter.send = spy
    out = {}
    for name, url in (("news", "https://www.livemint.com/rss/markets"), ("nse", NSE), ("upstox", "https://api.upstox.com/v2/x"),
                      ("loopback", "http://127.0.0.1:9/x"), ("private", "http://192.168.1.20/x")):
        try:
            requests.get(url, timeout=1)
        except Exception as e:
            out[name] = type(e).__name__
    out["reached"] = sorted(u.split("/")[2] for u in reached)
    out["strict"] = egress_guard.status()["strict_unknown_hosts"]
    print(json.dumps(out))
"""


def _strict_run(flag: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"QT_SOURCE_ALLOW", "PYTHONPATH", "QT_EGRESS_STRICT"}}
    if flag is not None:
        env["QT_EGRESS_STRICT"] = flag
    r = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(STRICT_PROBE), str(ROOT)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_strict_mode_refuses_unregistered_hosts_but_never_local_or_permitted_ones():
    out = _strict_run("1")
    assert out["strict"] is True
    assert out["news"] == "EgressPermissionBlocked" and out["nse"] == "EgressPermissionBlocked"
    assert out["reached"] == ["127.0.0.1:9", "192.168.1.20", "api.upstox.com"]


def test_default_mode_is_unchanged_for_unregistered_hosts():
    out = _strict_run(None)
    assert out["strict"] is False and out["nse"] == "EgressPermissionBlocked"
    assert "www.livemint.com" in out["reached"]


CURL_PROBE = """
    from curl_cffi import requests as curl
    from curl_cffi.requests import exceptions as CE
    seen = []
    class Srv(http.server.BaseHTTPRequestHandler):
        def _go(self):
            seen.append((self.command, self.path, self.headers.get("Authorization")))
            if self.path.startswith("/hop"):
                self.send_response(302); self.send_header("Location", "/final?q=v"); self.end_headers(); return
            if self.path.startswith("/see"):
                self.send_response(303); self.send_header("Location", "/final"); self.end_headers(); return
            if self.path.startswith("/xhost"):
                self.send_response(302); self.send_header("Location", OTHER + "/final"); self.end_headers(); return
            self.send_response(200); self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b"final")
        do_GET = do_HEAD = do_POST = _go
        def log_message(self, *a):
            pass
    s2 = http.server.HTTPServer(("127.0.0.1", 0), Srv)
    s3 = http.server.HTTPServer(("127.0.0.1", 0), Srv)
    for srv_ in (s2, s3):
        threading.Thread(target=srv_.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s2.server_address[1]}"
    OTHER = f"http://localhost:{s3.server_address[1]}"
    sess = curl.Session()
    out = {}
    try:
        sess.get(LOCAL, timeout=5)
    except CE.RequestException as e:                       # yfinance-style except clause
        out["to_nse"] = [isinstance(e, egress_guard.EgressPermissionBlocked), "nse_web" in str(e)]
    try:
        curl.Session(base_url="https://www.nseindia.com").get("/api/quote", timeout=5)
    except egress_guard.EgressPermissionBlocked:
        out["base_url"] = "blocked"
    try:
        sess.get("https://www.nseindia.com./api/quote", timeout=5)
    except egress_guard.EgressPermissionBlocked:
        out["trailing_dot"] = "blocked"
    seen.clear(); r = sess.get(base + "/hop", params={"x": "1"}, timeout=5)
    out["local_hop"] = [r.status_code, r.text, seen[-1][1], len(getattr(r, "history", []) or [])]
    out["no_follow"] = sess.get(base + "/hop", timeout=5, allow_redirects=False).status_code
    out["session_no_follow"] = curl.Session(allow_redirects=False).get(base + "/hop", timeout=5).status_code
    out["none_means_default"] = sess.get(base + "/hop", timeout=5, allow_redirects=None).status_code
    seen.clear(); sess.head(base + "/see", timeout=5)
    out["head_303"] = [m for m, _, _ in seen]
    seen.clear(); sess.get(base + "/xhost", headers={"Authorization": "Bearer t"}, timeout=5)
    out["auth"] = [a for _, _, a in seen]
    print(json.dumps(out))
"""


def test_curl_cffi_redirects_are_checked_hop_by_hop():
    pytest.importorskip("curl_cffi")
    out = _run(CURL_PROBE)
    assert out["to_nse"] == [True, True]
    assert out["base_url"] == "blocked" and out["trailing_dot"] == "blocked"
    assert out["local_hop"] == [200, "final", "/final?q=v", 1]          # params sent once, history kept
    assert out["no_follow"] == 302 and out["session_no_follow"] == 302 and out["none_means_default"] == 200
    assert out["head_303"] == ["HEAD", "HEAD"]
    assert out["auth"] == ["Bearer t", None]                             # dropped when the host changes


CURL_SESSION_AUTH_PROBE = """
    from curl_cffi import requests as curl
    seen = []
    class Srv(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.server.server_address[1], self.headers.get("Authorization")))
            if self.path.startswith("/xhost"):
                self.send_response(302); self.send_header("Location", OTHER + "/final"); self.end_headers(); return
            if self.path.startswith("/same"):
                self.send_response(302); self.send_header("Location", "/final"); self.end_headers(); return
            self.send_response(200); self.end_headers(); self.wfile.write(b"final")
        def log_message(self, *a):
            pass
    s2 = http.server.HTTPServer(("127.0.0.1", 0), Srv)
    s3 = http.server.HTTPServer(("127.0.0.1", 0), Srv)
    for srv_ in (s2, s3):
        threading.Thread(target=srv_.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s2.server_address[1]}"
    OTHER = f"http://localhost:{s3.server_address[1]}"
    out = {}
    for name, sess in (("session_header", curl.Session(headers={"Authorization": "Bearer s"})),
                       ("session_auth", curl.Session(auth=("u", "p")))):
        seen.clear(); r = sess.get(base + "/xhost", timeout=5)
        out[name] = [r.status_code, [a is not None for _, a in seen]]
        seen.clear(); sess.get(base + "/same", timeout=5)
        out[name + "_same_host"] = [a is not None for _, a in seen]
    print(json.dumps(out))
"""


def test_curl_cffi_cross_host_redirect_drops_session_level_credentials():
    """Re-review minor (12 Dec): only the per-request Authorization header was dropped on a
    cross-host hop; Session(headers={"Authorization": ...}) and Session(auth=...) were re-sent
    to the new host. libcurl itself never forwards credentials to another host."""
    pytest.importorskip("curl_cffi")
    out = _run(CURL_SESSION_AUTH_PROBE)
    assert out["session_header"] == [200, [True, False]]
    assert out["session_auth"] == [200, [True, False]]
    assert out["session_header_same_host"] == [True, True]          # same host keeps them
    assert out["session_auth_same_host"] == [True, True]
