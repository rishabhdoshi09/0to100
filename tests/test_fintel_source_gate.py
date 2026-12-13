"""FinTel's scrapers obey QuantTerm's source-permission registry (found 13 Dec 2026).

FinTel (fintel/, its own Docker stack) scraped www.nseindia.com, www.screener.in and the BSE API
through Playwright and httpx with no permission check: QuantTerm's egress guard never runs in
FinTel's containers. These tests pin the gate in ``fintel/backend/app/core/source_gate.py``.

No request ever goes to a real data source: browser tests use fixture hosts (``*.test``) mapped to
a local server, and every real refused host stays unresolvable in that browser.
"""
from __future__ import annotations

import ast
import asyncio
import http.server
import importlib.util
import os
import socket
import sys
import threading
from pathlib import Path

import pytest

from data import source_permissions as SP

ROOT = Path(__file__).resolve().parents[1]
FINTEL = ROOT / "fintel" / "backend"
GATE_PATH = FINTEL / "app" / "core" / "source_gate.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("fintel_source_gate_under_test", GATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load_gate()

# ---------------------------------------------------------------------------------------------
# The copy cannot drift from the registry
# ---------------------------------------------------------------------------------------------


def test_fintel_registry_copy_matches_quantterm_registry_exactly():
    canonical = tuple((p.source_id, p.hosts, p.status, p.path_prefixes) for p in SP.SOURCES)
    assert G.SOURCES == canonical, "update fintel/backend/app/core/source_gate.py SOURCES with the registry"
    assert G.ALLOWED_STATUSES == SP.ALLOWED_STATUSES


def _sample_urls():
    urls = ["https://unknown.example/x", "http://127.0.0.1:8000/api", "http://localhost/x", "https://10.1.2.3/"]
    for p in SP.SOURCES:
        for h in p.hosts:
            urls += [f"https://{h}/", f"https://{h}./api/x", f"https://{h.upper()}/a"]
            urls += [f"https://{h}{pre}file.csv" for pre in p.path_prefixes]
    return urls


@pytest.mark.parametrize("allow", ["", "nse_web", "screener,bse_web", "iima_factor_library"])
def test_decisions_match_the_registry_for_every_registered_host(allow):
    env = {"QT_SOURCE_ALLOW": allow}
    overrides = SP.owner_overrides(env)
    for url in _sample_urls():
        mine = G.decision(url, env=env)
        if SP.profile_for(url) is None:
            assert mine[0] is True, url                      # unknown host, not strict: QuantTerm guard default
        else:
            assert mine[:3] == SP.decision(url, allow=overrides)[:3], url


def test_strict_mode_refuses_unknown_hosts_but_never_loopback_or_private():
    env = {"QT_EGRESS_STRICT": "1"}
    assert G.decision("https://unknown.example/x", env=env)[0] is False
    for url in ("http://127.0.0.1:8000/", "http://localhost/", "http://192.168.1.4/", "http://[::1]:3000/"):
        assert G.decision(url, env=env)[0] is True, url


def test_every_url_fintel_scrapes_is_refused_by_default():
    """The scrape targets named in FinTel's code: settings defaults and the BSE API."""
    config = ast.parse((FINTEL / "app" / "core" / "config.py").read_text())
    urls = [n.value.value for n in ast.walk(config)
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id.endswith("_base_url")]
    bse = ast.parse((FINTEL / "app" / "scrapers" / "bse.py").read_text())
    urls += [n.value.value for n in ast.walk(bse)
             if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_BSE_API" for t in n.targets)]
    assert len(urls) == 4, urls
    for url in urls:
        with pytest.raises(G.SourcePermissionBlocked):
            G.check(url, env={})
    assert {G.decision(u, env={})[1] for u in urls} == {"nse_web", "bse_web", "screener"}


def test_owner_override_reopens_one_source_only():
    env = {"QT_SOURCE_ALLOW": "screener"}
    G.check("https://www.screener.in/company/X/", env=env)
    with pytest.raises(G.SourcePermissionBlocked, match="nse_web"):
        G.check("https://www.nseindia.com/api/quote-equity?symbol=X", env=env)


def test_browser_rules_and_env_cover_every_refused_host():
    hosts = G.refused_hosts(env={})
    assert {"www.nseindia.com", "www.screener.in", "api.bseindia.com", "www.bseindia.com"} <= set(hosts)
    assert "api.upstox.com" not in hosts and "api.telegram.org" not in hosts
    (arg,) = G.chromium_args(env={})
    assert arg.startswith("--host-resolver-rules=")
    assert all(f"MAP {h} ~NOTFOUND" in arg for h in hosts)
    env = G.browser_env({"no_proxy": "localhost,127.0.0.1", "PATH": "/bin"})
    for key in ("no_proxy", "NO_PROXY"):
        parts = env[key].split(",")
        assert set(hosts) <= set(parts)
    assert env["no_proxy"].startswith("localhost,127.0.0.1,")
    assert "www.screener.in" not in G.refused_hosts(env={"QT_SOURCE_ALLOW": "screener"})
    # path-scoped refused profiles: the browser refuses the whole host (review 13 Dec)
    assert {"faculty.iima.ac.in", "web.iima.ac.in", "mba.tuck.dartmouth.edu"} <= set(hosts)
    assert "faculty.iima.ac.in" not in G.refused_hosts(env={"QT_SOURCE_ALLOW": "iima_factor_library"})


# ---------------------------------------------------------------------------------------------
# Wiring: every transport in FinTel goes through the gate
# ---------------------------------------------------------------------------------------------


def _calls(tree, func_name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            return [ast.unparse(n) for n in ast.walk(node) if isinstance(n, ast.Call)], node
    raise AssertionError(f"{func_name} not found")


def test_browser_pool_launch_and_context_are_gated():
    tree = ast.parse((FINTEL / "app" / "scrapers" / "base.py").read_text())
    start, _ = _calls(tree, "start")
    launch = [c for c in start if ".launch(" in c]
    assert launch and "source_gate.chromium_args()" in launch[0] and "env=source_gate.browser_env()" in launch[0]
    assert "proxy=" not in launch[0], "a launch proxy would bypass the host-resolver rules"
    ctx, _ = _calls(tree, "new_context")
    assert any("service_workers='block'" in c for c in ctx), "a service worker's fetches skip context routes"
    assert any(c.startswith("ctx.route('**/*', source_gate.playwright_route)") for c in ctx)


def test_every_navigation_and_in_page_fetch_is_checked_first():
    files = {"base.py": ["_navigate_with_retry"], "nse.py": ["_call_internal_api"], "bse.py": ["scrape_company"]}
    for name, funcs in files.items():
        tree = ast.parse((FINTEL / "app" / "scrapers" / name).read_text())
        for func in funcs:
            calls, node = _calls(tree, func)
            src = ast.unparse(node)
            sink = "page.goto(" if func == "_navigate_with_retry" else "page.evaluate("
            assert "source_gate.check(url)" in src, (name, func)
            assert src.index("source_gate.check(url)") < src.index(sink), (name, func)
    for name in ("base.py", "nse.py", "bse.py", "screener.py"):
        src = (FINTEL / "app" / "scrapers" / name).read_text()
        assert "page.goto(" not in src or name == "base.py", f"{name} navigates outside _navigate_with_retry"
    assert "fetch(" not in (FINTEL / "app" / "scrapers" / "screener.py").read_text()


def test_httpx_client_has_the_request_hook():
    tree = ast.parse((FINTEL / "app" / "utils" / "http.py").read_text())
    calls, _ = _calls(tree, "get_http_client")
    client = [c for c in calls if "AsyncClient(" in c]
    assert client and "event_hooks={'request': [source_gate.httpx_async_request_hook]}" in client[0]


def test_no_other_http_transport_in_fintel():
    """New transports must be gated too: only the gated httpx client and Playwright are allowed."""
    offenders = []
    for path in (FINTEL / "app").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                root = n.split(".")[0]
                if root in {"requests", "urllib3", "aiohttp", "pycurl", "curl_cffi", "httplib2", "http", "urllib"}:
                    if n not in {"urllib.parse"}:
                        offenders.append(f"{path.relative_to(ROOT)}: {n}")
                if root == "httpx" and path.name not in {"http.py", "ai_extraction.py"}:
                    offenders.append(f"{path.relative_to(ROOT)}: {n}")
                if root == "httpx" and isinstance(node, ast.ImportFrom):
                    offenders.append(f"{path.relative_to(ROOT)}: from {n} import ...")
            # ai_extraction imports httpx (unused): any attribute use other than the gated client is a transport
            if path.name != "http.py" and isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "httpx":
                offenders.append(f"{path.relative_to(ROOT)}: httpx.{node.attr}")
            # Playwright's APIRequestContext runs in the driver: no context route, no resolver rules
            if isinstance(node, ast.Attribute) and node.attr == "request" and isinstance(node.ctx, ast.Load):
                owner = ast.unparse(node.value)
                if owner.split(".")[-1] in {"page", "ctx", "context", "browser_context", "playwright", "_playwright"}:
                    offenders.append(f"{path.relative_to(ROOT)}: {owner}.request")
    assert not offenders, offenders


# ---------------------------------------------------------------------------------------------
# Behaviour: httpx (runs where httpx is installed; FinTel's own dependency, not QuantTerm's)
# ---------------------------------------------------------------------------------------------


def test_httpx_hook_refuses_first_request_and_redirect_hop(monkeypatch):
    httpx = pytest.importorskip("httpx")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    monkeypatch.delenv("QT_EGRESS_STRICT", raising=False)
    sent = []

    def handler(request):
        sent.append(str(request.url))
        if request.url.path == "/redir":
            return httpx.Response(302, headers={"Location": "https://www.screener.in/company/X/"})
        return httpx.Response(200, json={"ok": True})

    async def run():
        hooks = {"request": [G.httpx_async_request_hook]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True,
                                     event_hooks=hooks) as client:
            assert (await client.get("https://unknown.example/ok")).status_code == 200
            with pytest.raises(G.SourcePermissionBlocked, match="nse_web"):
                await client.get("https://www.nseindia.com/api/quote-equity?symbol=X")
            with pytest.raises(G.SourcePermissionBlocked, match="screener"):
                await client.get("https://unknown.example/redir")

    asyncio.run(run())
    assert sent == ["https://unknown.example/ok", "https://unknown.example/redir"], sent


def _fake_app_packages(monkeypatch):
    """FinTel's ``app`` package without its settings/pydantic stack: only app.core.source_gate."""
    app, core = type(sys)("app"), type(sys)("app.core")
    core.source_gate = G
    app.core = core
    monkeypatch.setitem(sys.modules, "app", app)
    monkeypatch.setitem(sys.modules, "app.core", core)
    monkeypatch.setitem(sys.modules, "app.core.source_gate", G)


def test_fintel_http_client_module_uses_the_hook(monkeypatch):
    pytest.importorskip("httpx")
    _fake_app_packages(monkeypatch)
    spec = importlib.util.spec_from_file_location("fintel_http_under_test", FINTEL / "app" / "utils" / "http.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    client = mod.get_http_client()
    assert G.httpx_async_request_hook in client.event_hooks["request"]
    asyncio.run(mod.close_http_client())


# ---------------------------------------------------------------------------------------------
# Behaviour: FinTel's real BrowserPool + BaseScraper (runs where Python Playwright + Chromium exist)
# ---------------------------------------------------------------------------------------------

FIXTURE_SOURCE = ("fixture_refused_source", ("refused.test",), G.UNRESOLVED, ())


class _Server:
    def __init__(self):
        seen = self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.headers.get("Host", "").split(":")[0], self.path))
                if self.path.startswith("/redir"):
                    self.send_response(302)
                    self.send_header("Location", f"http://refused.test:{self.server.server_address[1]}/landed")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<p>fixture</p>")

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def hosts(self):
        return {h for h, _ in self.seen}


class _RecordingProxy:
    """Accepts proxy connections and records the request line, then closes (never forwards)."""

    def __init__(self):
        self.lines = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                conn.settimeout(2)
                self.lines.append(conn.recv(4096).split(b"\r\n", 1)[0].decode("latin-1"))
            except OSError:
                pass
            finally:
                conn.close()


def _load_base(monkeypatch, *, extra_env=None, gate_rules=True):
    pytest.importorskip("playwright.async_api")
    monkeypatch.setattr(G, "SOURCES", G.SOURCES + (FIXTURE_SOURCE,))
    real_args, real_env = G.chromium_args, G.browser_env
    if gate_rules:
        monkeypatch.setattr(G, "chromium_args", lambda: real_args(extra_rules=("MAP *.test 127.0.0.1",)))
    else:   # negative control: the same browser without the gate's refusal rules
        # real refused hosts stay unresolvable even here; only the fixture host loses its rule
        monkeypatch.setattr(G, "chromium_args", lambda: ["--host-resolver-rules=" + ", ".join(
            [f"MAP {h} ~NOTFOUND" for h in G.refused_hosts() if h != "refused.test"] + ["MAP *.test 127.0.0.1"])])
    base_env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    base_env.update(extra_env or {})
    monkeypatch.setattr(G, "browser_env", lambda: real_env(base_env) if gate_rules else dict(base_env))
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    monkeypatch.delenv("QT_EGRESS_STRICT", raising=False)
    _fake_app_packages(monkeypatch)
    spec = importlib.util.spec_from_file_location("fintel_base_under_test", FINTEL / "app" / "scrapers" / "base.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)       # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


async def _browser_or_skip(base):
    pool = base.BrowserPool()
    try:
        await pool.start()
    except Exception as exc:
        # skip only when no browser is installed; a launch broken by the gate's switches must FAIL
        if "Executable doesn't exist" in str(exc) or "playwright install" in str(exc):
            pytest.skip(f"Chromium unavailable: {exc}")
        raise
    return pool


def test_browser_refuses_navigation_in_page_fetch_and_redirect_hop(monkeypatch):
    base = _load_base(monkeypatch)
    srv = _Server()
    p = srv.port

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            scraper = base.BaseScraper(pool)
            await scraper._navigate_with_retry(page, f"http://allowed.test:{p}/", wait_for="load")
            calls_before = len(srv.seen)
            with pytest.raises(G.SourcePermissionBlocked, match="fixture_refused_source"):
                await scraper._navigate_with_retry(page, f"http://refused.test:{p}/", wait_for="load")
            assert len(srv.seen) == calls_before                      # refused before any request, no retries
            fetched = await page.evaluate(
                f"async () => {{ try {{ await fetch('http://refused.test:{p}/api'); return 'sent'; }}"
                f" catch (e) {{ return 'refused'; }} }}")
            assert fetched == "refused"
            with pytest.raises(Exception, match="ERR_NAME_NOT_RESOLVED"):
                await page.goto(f"http://allowed.test:{p}/redir", wait_until="load", timeout=10000)
            await ctx.close()
        finally:
            await pool.stop()

    asyncio.run(run())
    assert "refused.test" not in srv.hosts(), srv.seen
    assert ("allowed.test", "/redir") in srv.seen


@pytest.mark.parametrize("route_on", [True, False])
def test_context_route_alone_refuses_in_page_fetch(monkeypatch, route_on):
    """Resolver rules off for the fixture host, so only the context route can stop the fetch (review 13 Dec:
    the route had no behavioural test). route_on=False is the control: a pass-through route lets it out."""
    base = _load_base(monkeypatch, gate_rules=False)
    if not route_on:
        async def passthrough(route):
            await route.continue_()
        monkeypatch.setattr(G, "playwright_route", passthrough)
    srv = _Server()
    p = srv.port

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            await page.goto(f"http://allowed.test:{p}/", wait_until="load", timeout=10000)
            return await page.evaluate(
                f"async () => {{ try {{ await fetch('http://refused.test:{p}/api', {{mode: 'no-cors'}});"
                f" return 'sent'; }} catch (e) {{ return 'refused'; }} }}")
        finally:
            await pool.stop()

    result = asyncio.run(run())
    if route_on:
        assert result == "refused" and "refused.test" not in srv.hosts(), srv.seen
    else:
        assert ("refused.test", "/api") in srv.seen, srv.seen


def test_negative_control_without_the_gate_rules_the_redirect_hop_is_sent(monkeypatch):
    base = _load_base(monkeypatch, gate_rules=False)
    srv = _Server()

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            await page.goto(f"http://allowed.test:{srv.port}/redir", wait_until="load", timeout=10000)
            await ctx.close()
        finally:
            await pool.stop()

    asyncio.run(run())
    assert ("refused.test", "/landed") in srv.seen, "the control must show the hop the gate stops"


@pytest.mark.parametrize("gated", [True, False])
def test_a_configured_proxy_cannot_resolve_refused_hosts(monkeypatch, gated):
    proxy = _RecordingProxy()
    srv = _Server()
    env = {"http_proxy": f"http://127.0.0.1:{proxy.port}", "https_proxy": f"http://127.0.0.1:{proxy.port}",
           "no_proxy": "allowed.test"}
    base = _load_base(monkeypatch, extra_env=env, gate_rules=gated)

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            try:
                await page.goto(f"http://allowed.test:{srv.port}/redir", wait_until="load", timeout=10000)
            except Exception:
                pass
            await ctx.close()
        finally:
            await pool.stop()

    asyncio.run(run())
    assert ("allowed.test", "/redir") in srv.seen
    to_refused = [line for line in proxy.lines if "refused.test" in line]
    if gated:
        assert not to_refused and "refused.test" not in srv.hosts(), (proxy.lines, srv.seen)
    else:
        assert to_refused, "control: without the gate the proxy is asked for the refused host"
