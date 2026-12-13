"""The egress guard covers httpx, the transport under the openai/anthropic/qdrant SDKs (13 Dec 2026).

Reproduced before the fix in a process with the guard installed (no network: a FIXTURE stub
replaced httpcore's connection pool and recorded each request): ``httpx.get`` of an
nsearchives.nseindia.com URL (nse_web: UNRESOLVED, D2) reached the connection pool, and so did
an unregistered host under QT_EGRESS_STRICT=1. The guard wrapped requests, urllib and curl_cffi
only. httpx is installed with every desk (openai and anthropic depend on it), so any code or
dependency that used it bypassed the source registry.

The guard now checks every hop at httpx's network transports (``HTTPTransport.handle_request``
and ``AsyncHTTPTransport.handle_async_request``), which carry each redirect hop as well as the
first request. A refusal is both EgressPermissionBlocked and ``httpx.ConnectError``, so httpx
callers keep their own except clauses.

Every case runs in a fresh interpreter. Non-local requests stop at the FIXTURE stub (it raises
before any socket); loopback requests reach a local server as the positive control.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = textwrap.dedent("""
    import http.server, importlib, json, sys, threading
    sys.path.insert(0, sys.argv[1])
    HX = importlib.import_module(sys.argv[2])                  # the httpx-family client under test
    httpx = HX
    REACHED = []

    def _stub_pools():
        # FIXTURE stub on every httpx-family connection pool present (httpcore, httpcore2): records the
        # host and raises before any socket, except loopback (positive control).
        for core_name in ("httpcore", "httpcore2"):
            try:
                core = importlib.import_module(core_name)
            except ImportError:
                continue
            def make(core, orig, orig_async):
                def stub(self, request):
                    host = request.url.host.decode()
                    REACHED.append(host)
                    if host == "127.0.0.1":
                        return orig(self, request)
                    raise core.ConnectError("FIXTURE stub transport: no network in tests")
                async def astub(self, request):
                    host = request.url.host.decode()
                    REACHED.append(host)
                    if host == "127.0.0.1":
                        return await orig_async(self, request)
                    raise core.ConnectError("FIXTURE stub transport: no network in tests")
                return stub, astub
            core.ConnectionPool.handle_request, core.AsyncConnectionPool.handle_async_request = make(
                core, core.ConnectionPool.handle_request, core.AsyncConnectionPool.handle_async_request)
    _stub_pools()

    NSE = "https://nsearchives.nseindia.com/content/indices/ind_close_all_11122026.csv"

    class Srv(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/to-nse"):
                self.send_response(302); self.send_header("Location", NSE); self.end_headers(); return
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Srv)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    LOCAL = f"http://127.0.0.1:{srv.server_address[1]}"

    def attempt(fn):
        try:
            r = fn()
            return ["ok", r.status_code]
        except Exception as e:
            return [type(e).__name__, isinstance(e, httpx.ConnectError), "nse_web" in str(e)]
""")


def _modules() -> list[str]:
    import importlib

    found = []
    for name in ("httpx", "httpx2"):
        try:
            importlib.import_module(name)
            found.append(name)
        except ImportError:
            pass
    return found


#: every httpx-family client installed here (httpx2 arrives with recent openai releases)
MODULES = _modules()


def _run(body: str, guard: bool = True, module: str = "httpx", **env_extra: str) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in {"QT_SOURCE_ALLOW", "PYTHONPATH", "QT_EGRESS_STRICT", "QT_EGRESS_GUARD"}}
    env.update(env_extra)
    install = "from data import egress_guard\negress_guard.install()\n" if guard else ""
    r = subprocess.run([sys.executable, "-c", PRELUDE + install + textwrap.dedent(body), str(ROOT), module], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", MODULES)
def test_httpx_refuses_a_refused_source_before_the_connection_pool(module):
    out = _run("""
        print(json.dumps({"nse": attempt(lambda: httpx.get(NSE, timeout=5)),
                          "local": attempt(lambda: httpx.get(LOCAL + "/", timeout=5)),
                          "reached": REACHED, "flag": sys.argv[2] in egress_guard.status()["httpx_guarded"],
                          "blocked": egress_guard.status()["blocked_requests"].get("nse_web")}))
    """, module=module)
    assert out["nse"] == ["HttpxEgressPermissionBlocked", True, True]
    assert out["local"] == ["ok", 200]                       # positive control: the stub was live
    assert out["reached"] == ["127.0.0.1"]
    assert out["flag"] is True and out["blocked"] == 1


@pytest.mark.parametrize("module", MODULES)
def test_refusal_is_also_the_guard_class_callers_catch(module):
    out = _run("""
        try:
            httpx.get(NSE, timeout=5)
            res = None
        except egress_guard.EgressPermissionBlocked as e:
            res = [type(e).__name__, isinstance(e, httpx.TransportError), isinstance(e, httpx.RequestError)]
        print(json.dumps({"res": res}))
    """, module=module)
    assert out["res"] == ["HttpxEgressPermissionBlocked", True, True]


@pytest.mark.parametrize("module", MODULES)
def test_httpx_redirect_hop_into_a_refused_source_is_refused(module):
    out = _run("""
        res = attempt(lambda: httpx.get(LOCAL + "/to-nse", follow_redirects=True, timeout=5))
        print(json.dumps({"res": res, "reached": REACHED}))
    """, module=module)
    assert out == {"res": ["HttpxEgressPermissionBlocked", True, True], "reached": ["127.0.0.1"]}


@pytest.mark.parametrize("module", MODULES)
def test_async_client_is_guarded_too(module):
    out = _run("""
        import asyncio
        async def go():
            async with httpx.AsyncClient(timeout=5) as c:
                res = {}
                for name, url, follow in (("nse", NSE, False), ("redirect", LOCAL + "/to-nse", True),
                                          ("local", LOCAL + "/", False)):
                    try:
                        r = await c.get(url, follow_redirects=follow)
                        res[name] = ["ok", r.status_code]
                    except Exception as e:
                        res[name] = [type(e).__name__, isinstance(e, httpx.ConnectError)]
                return res
        res = asyncio.run(go())
        print(json.dumps({"res": res, "reached": REACHED}))
    """, module=module)
    assert out["res"] == {"nse": ["HttpxEgressPermissionBlocked", True],
                          "redirect": ["HttpxEgressPermissionBlocked", True], "local": ["ok", 200]}
    assert out["reached"] == ["127.0.0.1", "127.0.0.1"]


@pytest.mark.parametrize("module", MODULES)
def test_without_the_guard_the_request_reaches_the_pool(module):
    """Negative control: the same probe with no guard sends the nse_web request to the (stub) pool."""
    out = _run("""
        res = attempt(lambda: httpx.get(NSE, timeout=5))
        print(json.dumps({"res": res, "reached": REACHED}))
    """, guard=False, module=module)
    assert out == {"res": ["ConnectError", True, False], "reached": ["nsearchives.nseindia.com"]}


@pytest.mark.parametrize("module", MODULES)
def test_permitted_and_unregistered_hosts_pass_in_default_mode(module):
    out = _run("""
        for url in ("https://api.upstox.com/v2/x", "https://www.livemint.com/rss/markets"):
            attempt(lambda: httpx.get(url, timeout=5))
        print(json.dumps({"reached": REACHED}))
    """, module=module)
    assert out == {"reached": ["api.upstox.com", "www.livemint.com"]}


@pytest.mark.parametrize("module", MODULES)
def test_strict_mode_refuses_unregistered_hosts_on_httpx(module):
    out = _run("""
        res = {name: attempt(lambda: httpx.get(url, timeout=5)) for name, url in (
            ("permitted", "https://api.upstox.com/v2/x"), ("unknown", "https://www.livemint.com/rss/markets"),
            ("local", LOCAL + "/"))}
        print(json.dumps({"res": res, "reached": REACHED}))
    """, module=module, QT_EGRESS_STRICT="1")
    assert out["res"]["unknown"][0] == "HttpxEgressPermissionBlocked"
    assert out["res"]["local"] == ["ok", 200]
    assert out["reached"] == ["api.upstox.com", "127.0.0.1"]


@pytest.mark.parametrize("module", MODULES)
def test_owner_override_releases_httpx_too(module):
    out = _run("""
        res = attempt(lambda: httpx.get(NSE, timeout=5))
        print(json.dumps({"res": res, "reached": REACHED}))
    """, module=module, QT_SOURCE_ALLOW="nse_web")
    assert out == {"res": ["ConnectError", True, False], "reached": ["nsearchives.nseindia.com"]}


def test_openai_sdk_requests_go_through_the_guard():
    """The SDK path that made httpx reachable. Recent openai releases transport through httpx2, not
    httpx (found 13 Dec while writing this test: the first version stubbed httpcore only, and one
    connection attempt for www.nseindia.com left this sandbox; the sandbox egress proxy refused it, no
    response). An OpenAI-compatible client pointed at a refused host is now refused at its transport
    (no hop reaches any pool) and the SDK reports a connection error."""
    pytest.importorskip("openai")
    out = _run("""
        import openai
        client = openai.OpenAI(base_url="https://www.nseindia.com/api", api_key="FIXTURE-not-a-key", max_retries=0)
        try:
            client.models.list()
            res = None
        except openai.APIConnectionError as e:
            res = [type(e).__name__, type(e.__cause__).__name__]
        # positive control: the same client against an unregistered fixture host reaches the stub pool
        ctl = openai.OpenAI(base_url="https://fixture.invalid/api", api_key="FIXTURE-not-a-key", max_retries=0)
        try:
            ctl.models.list()
        except openai.APIConnectionError:
            pass
        print(json.dumps({"res": res, "reached": REACHED}))
    """)
    assert out == {"res": ["APIConnectionError", "HttpxEgressPermissionBlocked"], "reached": ["fixture.invalid"]}


@pytest.mark.parametrize("module", MODULES)
def test_children_get_the_httpx_guard_through_the_site_hook(module):
    """A child that never imports ``data`` is guarded by the exported site hook, httpx included."""
    code = textwrap.dedent(f"""
        import importlib, json, sys
        hx = importlib.import_module({module!r})
        reached = []
        for core_name in ("httpcore", "httpcore2"):
            try:
                core = importlib.import_module(core_name)
            except ImportError:
                continue
            def _stub(self, request, core=core):
                reached.append(request.url.host.decode()); raise core.ConnectError("FIXTURE stub")
            core.ConnectionPool.handle_request = _stub
        try:
            hx.get("https://nsearchives.nseindia.com/content/x.csv", timeout=5)
            err = None
        except Exception as e:
            err = type(e).__name__
        print(json.dumps({{"err": err, "reached": reached, "data_loaded": "data" in sys.modules}}))
    """)
    parent = textwrap.dedent(f"""
        import subprocess, sys
        sys.path.insert(0, {str(ROOT)!r})
        from data import egress_guard
        egress_guard.install()
        r = subprocess.run([sys.executable, "-c", {code!r}], capture_output=True, text=True, cwd="/")
        sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    """)
    env = {k: v for k, v in os.environ.items()
           if k not in {"QT_SOURCE_ALLOW", "PYTHONPATH", "QT_EGRESS_STRICT", "QT_EGRESS_GUARD"}}
    r = subprocess.run([sys.executable, "-c", parent], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"err": "HttpxEgressPermissionBlocked", "reached": [], "data_loaded": False}


@pytest.mark.parametrize("module", MODULES)
def test_repeated_install_wraps_each_transport_once(module):
    """Review 13 Dec: a double wrap would pass every behaviour test above (same class, one count)."""
    out = _run("""
        first = (HX.HTTPTransport.handle_request, HX.AsyncHTTPTransport.handle_async_request)
        for _ in range(3):
            egress_guard.install()
        again = (HX.HTTPTransport.handle_request, HX.AsyncHTTPTransport.handle_async_request)
        inner = [c.cell_contents for c in first[0].__closure__ if callable(c.cell_contents)]
        print(json.dumps({"same": first == again,
                          "inner_is_guard": any(getattr(f, "__module__", "") == egress_guard.__name__ for f in inner
                                                if f.__name__ == "handle_request")}))
    """, module=module)
    assert out == {"same": True, "inner_is_guard": False}


def test_installed_but_unwrappable_httpx_fails_closed():
    """Review 13 Dec: an httpx-family module that imports but cannot be wrapped used to be skipped
    silently (install() still returned True). It now raises, so loading ``data``, entry points and the site
    hook fail rather than run with that client unguarded."""
    out = _run("""
        import types
        sys.modules["httpx2"] = types.ModuleType("httpx2")       # importable, not httpx-shaped
        try:
            from data import egress_guard                            # importing data installs the guard
            res = "installed"
        except AttributeError:
            res = "refused"
        print(json.dumps({"res": res}))
    """, guard=False)
    assert out == {"res": "refused"}


def test_anthropic_sdk_requests_go_through_the_guard():
    pytest.importorskip("anthropic")
    out = _run("""
        import anthropic
        client = anthropic.Anthropic(base_url="https://www.nseindia.com/api", api_key="FIXTURE-not-a-key",
                                     max_retries=0)
        try:
            client.models.list()
            res = None
        except anthropic.APIConnectionError as e:
            res = [type(e).__name__, type(e.__cause__).__name__]
        print(json.dumps({"res": res, "reached": REACHED}))
    """)
    assert out == {"res": ["APIConnectionError", "HttpxEgressPermissionBlocked"], "reached": []}
