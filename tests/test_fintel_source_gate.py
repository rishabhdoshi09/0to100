"""FinTel's scrapers obey QuantTerm's source-permission registry (found 13 Dec 2026).

FinTel (fintel/, its own Docker stack) scraped www.nseindia.com, www.screener.in and the BSE API
through Playwright and httpx with no permission check: QuantTerm's egress guard never runs in
FinTel's containers. These tests pin the gate in ``fintel/backend/app/core/source_gate.py``:
allowlist-only, every hop (redirects, WebSockets, subresources), unknown hosts and unregistered
subdomains of refused sources included.

No request ever goes to a real data source. Browser tests use ``*.localhost`` fixture hosts, which
Chromium resolves to loopback by itself (RFC 6761), and a local server; the gate's own rules are
used unmodified, and the negative controls drop them to show each request would otherwise be sent.

Set ``FINTEL_BROWSER_TESTS_REQUIRED=1`` (the FinTel Source Gate workflow does) to turn a missing
Playwright/Chromium into a failure instead of a skip.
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
REQUIRED = os.environ.get("FINTEL_BROWSER_TESTS_REQUIRED", "").strip() == "1"


def _load_gate():
    spec = importlib.util.spec_from_file_location("fintel_source_gate_under_test", GATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load_gate()


def _skip_or_fail(reason: str):
    if REQUIRED:
        pytest.fail(f"FINTEL_BROWSER_TESTS_REQUIRED=1 but {reason}")
    pytest.skip(reason)


def _import_or_skip(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        _skip_or_fail(f"{name} unavailable: {exc}")


import importlib  # noqa: E402

# ---------------------------------------------------------------------------------------------
# The copy cannot drift from the registry
# ---------------------------------------------------------------------------------------------


def test_fintel_registry_copy_matches_quantterm_registry_exactly():
    canonical = tuple((p.source_id, p.hosts, p.status, p.path_prefixes, p.domain_suffixes) for p in SP.SOURCES)
    assert G.SOURCES == canonical, "update fintel/backend/app/core/source_gate.py SOURCES with the registry"
    assert G.ALLOWED_STATUSES == SP.ALLOWED_STATUSES


def _sample_urls():
    urls = []
    for p in SP.SOURCES:
        for h in p.hosts:
            urls += [f"https://{h}/", f"https://{h}./api/x", f"https://{h.upper()}/a"]
            urls += [f"https://{h}{pre}file.csv" for pre in p.path_prefixes]
        for d in p.domain_suffixes:
            urls += [f"https://{d}/x", f"https://unlisted-sub.{d}/x", f"wss://ws.{d}/stream"]
    return urls


@pytest.mark.parametrize("allow", ["", "nse_web", "screener,bse_web", "iima_factor_library"])
def test_decisions_match_the_registry_for_every_registered_host(allow):
    env = {"QT_SOURCE_ALLOW": allow}
    overrides = SP.owner_overrides(env)
    for url in _sample_urls():
        assert G.decision(url, env=env)[:3] == SP.decision(url, allow=overrides)[:3], url


@pytest.mark.parametrize("strict", ["", "0", "1"])
def test_unknown_hosts_are_refused_whatever_strict_mode_says(strict):
    env = {"QT_EGRESS_STRICT": strict, "QT_SOURCE_ALLOW": "unknown"}
    for url in ("https://unknown.example/x", "https://evilnseindia.com/", "https://cdn.screener-assets.example/",
                "wss://stream.example/ws", "http://unknown.localhost/"):
        assert G.decision(url, env=env)[:2] == (False, "unknown"), url
    for url in ("http://127.0.0.1:8000/", "http://localhost/", "http://192.168.1.4/", "http://[::1]:3000/",
                "http://10.0.0.5:6333/collections"):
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
    # a settings override to the bare domain or another subdomain is the same source
    for url in ("https://nseindia.com", "https://www1.nseindia.com", "https://bseindia.com", "https://beta.screener.in"):
        with pytest.raises(G.SourcePermissionBlocked):
            G.check(url, env={})


def test_owner_override_reopens_one_source_only():
    env = {"QT_SOURCE_ALLOW": "screener"}
    G.check("https://www.screener.in/company/X/", env=env)
    with pytest.raises(G.SourcePermissionBlocked, match="screener"):     # domain host: listed hosts only
        G.check("https://beta.screener.in/company/X/", env=env)
    with pytest.raises(G.SourcePermissionBlocked, match="nse_web"):
        G.check("https://www.nseindia.com/api/quote-equity?symbol=X", env=env)


# ---------------------------------------------------------------------------------------------
# Browser rules (unit level)
# ---------------------------------------------------------------------------------------------


def _rules(env):
    (arg, noproxy) = G.chromium_args(env=env)
    assert arg.startswith("--host-resolver-rules=") and noproxy == "--no-proxy-server"
    return arg[len("--host-resolver-rules="):].split(", ")


def test_resolver_rules_are_allowlist_only_and_ordered():
    rules = _rules({})
    assert rules[-1] == "MAP * ~NOTFOUND", "the catch-all must come last (first match wins)"
    hosts = G.refused_hosts(env={})
    first_allow = min(i for i, r in enumerate(rules) if not r.endswith("~NOTFOUND"))
    assert all(rules.index(f"MAP {h} ~NOTFOUND") < first_allow for h in hosts), "listed refusals first"
    assert {"www.nseindia.com", "www.screener.in", "api.bseindia.com", "www.bseindia.com"} <= set(hosts)
    for h in hosts:
        assert f"MAP {h} ~NOTFOUND" in rules
    for d in ("nseindia.com", "nseindia.in", "bseindia.com", "screener.in", "niftyindices.com", "yahoo.com"):
        assert f"MAP {d} ~NOTFOUND" in rules and f"MAP *.{d} ~NOTFOUND" in rules, d
    allowed = G.allowed_hosts(env={})
    assert {"api.upstox.com", "api.kite.trade", "api.telegram.org"} <= set(allowed)
    assert not set(allowed) & set(hosts)
    for h in allowed + ["localhost", "127.0.0.1"]:
        assert f"MAP {h} {h}" in rules
    assert not [r for r in rules if r.startswith("EXCLUDE")], "EXCLUDE is global in Chromium; never used"
    # path-scoped refused profiles: the browser refuses the whole host
    assert {"faculty.iima.ac.in", "web.iima.ac.in", "mba.tuck.dartmouth.edu"} <= set(hosts)


def test_resolver_rules_follow_owner_overrides():
    rules = _rules({"QT_SOURCE_ALLOW": "screener"})
    # the override opens the listed hosts only; the rest of the domain stays refused (review 13 Dec)
    assert "MAP www.screener.in www.screener.in" in rules and "MAP screener.in screener.in" in rules
    assert rules.index("MAP www.screener.in www.screener.in") < rules.index("MAP *.screener.in ~NOTFOUND")
    assert not [r for r in rules if r.startswith("EXCLUDE")]
    assert "MAP *.nseindia.com ~NOTFOUND" in rules
    assert G.decision("https://beta.screener.in/x", env={"QT_SOURCE_ALLOW": "screener"})[:2] == (False, "screener")
    # a path-scoped source cannot be opened in the browser by its override: the rest of the host is unknown,
    # and the resolver can only decide per host (fail closed); check()/httpx still allow its prefix
    assert "faculty.iima.ac.in" in G.refused_hosts(env={"QT_SOURCE_ALLOW": "iima_factor_library"})
    assert G.decision("https://faculty.iima.ac.in/iffm/x.csv", env={"QT_SOURCE_ALLOW": "iima_factor_library"})[0]


def test_browser_env_drops_every_proxy_variable():
    env = G.browser_env({"HTTPS_PROXY": "http://p:1", "http_proxy": "http://p:1", "ALL_PROXY": "socks5://p",
                         "no_proxy": "x", "PATH": "/bin", "HOME": "/root"})
    assert env == {"PATH": "/bin", "HOME": "/root"}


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
    assert "proxy-server" not in launch[0].replace("source_gate.chromium_args()", "")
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
# Behaviour: httpx (runs where httpx is installed)
# ---------------------------------------------------------------------------------------------


def test_httpx_hook_refuses_every_hop_to_refused_and_unknown_hosts(monkeypatch):
    httpx = pytest.importorskip("httpx")
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    sent = []

    def handler(request):
        sent.append(str(request.url))
        if request.url.path == "/to-screener":
            return httpx.Response(302, headers={"Location": "https://beta.screener.in/company/X/"})
        if request.url.path == "/to-unknown":
            return httpx.Response(302, headers={"Location": "https://cdn.unknown.example/x"})
        return httpx.Response(200, json={"ok": True})

    async def run():
        hooks = {"request": [G.httpx_async_request_hook]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True,
                                     event_hooks=hooks) as client:
            assert (await client.get("http://127.0.0.1:6333/ok")).status_code == 200
            assert (await client.get("https://api.upstox.com/ok")).status_code == 200
            with pytest.raises(G.SourcePermissionBlocked, match="nse_web"):
                await client.get("https://nseindia.com/api/quote-equity?symbol=X")
            with pytest.raises(G.SourcePermissionBlocked, match="unknown"):
                await client.get("https://unknown.example/x")
            with pytest.raises(G.SourcePermissionBlocked, match="screener"):
                await client.get("http://127.0.0.1:6333/to-screener")
            with pytest.raises(G.SourcePermissionBlocked, match="unknown"):
                await client.get("https://api.upstox.com/to-unknown")

    asyncio.run(run())
    assert sent == ["http://127.0.0.1:6333/ok", "https://api.upstox.com/ok", "http://127.0.0.1:6333/to-screener",
                    "https://api.upstox.com/to-unknown"], sent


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
# Behaviour: FinTel's real BrowserPool + BaseScraper with the gate's own rules
# ---------------------------------------------------------------------------------------------

FIXTURE_SOURCES = (
    ("fixture_allowed", ("allowed.localhost",), G.PERMITTED, (), ()),
    ("fixture_refused", ("refused.localhost",), G.UNRESOLVED, (), ()),
    ("fixture_refused_domain", (), G.UNRESOLVED, (), ("refdomain.localhost",)),
)


class _Server:
    """Records the Host of every request (WebSocket upgrades included) and never contacts anything."""

    def __init__(self):
        seen = self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.headers.get("Host", "").split(":")[0], self.path))
                if self.path.startswith("/redir/"):
                    host = self.path.split("/")[2]
                    self.send_response(302)
                    self.send_header("Location", f"http://{host}:{self.server.server_address[1]}/landed")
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


def _load_base(monkeypatch, *, gated=True, route=True):
    _import_or_skip("playwright.async_api")
    monkeypatch.setattr(G, "SOURCES", G.SOURCES + FIXTURE_SOURCES)
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    if not gated:   # negative control: the same browser without the gate's resolver rules
        monkeypatch.setattr(G, "chromium_args", lambda: [])
        monkeypatch.setattr(G, "browser_env", lambda: dict(os.environ))
    if not route:
        async def passthrough(r):
            await r.continue_()
        monkeypatch.setattr(G, "playwright_route", passthrough)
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
            _skip_or_fail(f"Chromium unavailable: {exc}")
        raise
    return pool


_WS_JS = """async (url) => await new Promise(done => {
  const ws = new WebSocket(url);
  ws.onopen = () => done('open'); ws.onerror = () => done('error');
  setTimeout(() => done('timeout'), 4000);
})"""
_FETCH_JS = ("async (url) => { try { await fetch(url, {mode: 'no-cors'}); return 'sent'; }"
             " catch (e) { return 'refused'; } }")
BLOCKED_HOSTS = ("refused.localhost", "unknown.localhost", "sub.refdomain.localhost", "refdomain.localhost")


async def _exercise(base, port):
    """Every path out of a page: navigation, redirect hop, in-page fetch, WebSocket."""
    out = {}
    pool = await _browser_or_skip(base)
    try:
        ctx = await pool.new_context()
        for host in BLOCKED_HOSTS:
            page = await ctx.new_page()          # a fresh page: a failed navigation leaves an error page loading
            try:
                await page.goto(f"http://allowed.localhost:{port}/redir/{host}", wait_until="load", timeout=10000)
                out[("redirect", host)] = "loaded"
            except Exception as exc:
                out[("redirect", host)] = "ERR_NAME_NOT_RESOLVED" if "ERR_NAME_NOT_RESOLVED" in str(exc) else str(exc)
            await page.close()
            page = await ctx.new_page()
            await page.goto(f"http://allowed.localhost:{port}/", wait_until="load", timeout=10000)
            out[("fetch", host)] = await page.evaluate(_FETCH_JS, f"http://{host}:{port}/api")
            out[("ws", host)] = await page.evaluate(_WS_JS, f"ws://{host}:{port}/stream")
            await page.close()
        await ctx.close()
    finally:
        await pool.stop()
    return out


def test_browser_refuses_every_hop_to_refused_unknown_and_subdomain_hosts(monkeypatch):
    base = _load_base(monkeypatch)
    srv = _Server()

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            scraper = base.BaseScraper(pool)
            await scraper._navigate_with_retry(page, f"http://allowed.localhost:{srv.port}/", wait_for="load")
            for host, sid in (("refused.localhost", "fixture_refused"), ("unknown.localhost", "unknown"),
                              ("x.refdomain.localhost", "fixture_refused_domain")):
                with pytest.raises(G.SourcePermissionBlocked, match=sid):
                    await scraper._navigate_with_retry(page, f"http://{host}:{srv.port}/", wait_for="load")
            await ctx.close()
        finally:
            await pool.stop()
        return await _exercise(base, srv.port)

    out = asyncio.run(run())
    for host in BLOCKED_HOSTS:
        assert out[("redirect", host)] == "ERR_NAME_NOT_RESOLVED", (host, out)
        assert out[("fetch", host)] == "refused", (host, out)
        assert out[("ws", host)] == "error", (host, out)
    assert not set(BLOCKED_HOSTS) & srv.hosts(), srv.seen
    assert ("allowed.localhost", "/redir/unknown.localhost") in srv.seen


def test_negative_control_without_the_gate_every_hop_is_sent(monkeypatch):
    base = _load_base(monkeypatch, gated=False, route=False)
    srv = _Server()
    out = asyncio.run(_exercise(base, srv.port))
    for host in BLOCKED_HOSTS:
        assert (host, "/landed") in srv.seen, (host, srv.seen)
        assert (host, "/api") in srv.seen, (host, srv.seen)
        assert (host, "/stream") in srv.seen, (host, srv.seen)       # the WebSocket upgrade request
    assert out[("redirect", "unknown.localhost")] == "loaded"


@pytest.mark.parametrize("route_on", [True, False])
def test_context_route_alone_refuses_in_page_fetch(monkeypatch, route_on):
    """Resolver rules off, so only the context route can stop the fetch; route_on=False is the control."""
    base = _load_base(monkeypatch, gated=False, route=route_on)
    srv = _Server()

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            await page.goto(f"http://allowed.localhost:{srv.port}/", wait_until="load", timeout=10000)
            return await page.evaluate(_FETCH_JS, f"http://unknown.localhost:{srv.port}/api")
        finally:
            await pool.stop()

    result = asyncio.run(run())
    if route_on:
        assert result == "refused" and "unknown.localhost" not in srv.hosts(), srv.seen
    else:
        assert ("unknown.localhost", "/api") in srv.seen, srv.seen


@pytest.mark.parametrize("gated", [True, False])
def test_a_configured_proxy_is_never_used_by_the_browser(monkeypatch, gated):
    proxy = _RecordingProxy()
    srv = _Server()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(key, f"http://127.0.0.1:{proxy.port}")
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(key, "localhost,127.0.0.1")
    base = _load_base(monkeypatch, gated=gated, route=False)

    async def run():
        pool = await _browser_or_skip(base)
        try:
            ctx = await pool.new_context()
            page = await ctx.new_page()
            await page.goto(f"http://allowed.localhost:{srv.port}/", wait_until="load", timeout=10000)
            try:     # a name only a proxy could resolve
                await page.goto("http://proxied-only.example/", wait_until="load", timeout=8000)
            except Exception:
                pass
            await ctx.close()
        finally:
            await pool.stop()

    asyncio.run(run())
    assert ("allowed.localhost", "/") in srv.seen
    if gated:
        assert proxy.lines == [], proxy.lines
    else:
        assert any("proxied-only.example" in line for line in proxy.lines), "control: the proxy is asked"
