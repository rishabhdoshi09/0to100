"""The egress guard is a compliance control (E3 F1): it only works in a process that installs it.

`product/host_supervisor.py` launches the canonical stack. Every Python child it starts must
either install `data.egress_guard` before any acquisition code runs, or be a process that
makes no outbound request at all. A new child, or a refactor that moves an entry point,
must fail here until someone decides which it is. Also pins `/api/source-permissions`,
the desk's read of what the guard refuses (it had no backend test).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

#: child name -> how its entry point is guarded
GUARDED = {
    "autonomy": "main.py",                             # main() installs before parsing args
    "market_ops": "operations/market_ops.py",          # __main__ installs before run_worker()
    "market_api": "terminal_product_api_parallel.py",  # module top level, before importing the app
    "report_api": "report_api.py",                     # module top level (8 Dec: was unguarded)
}
#: Python children proven to make no outbound request, so they need no guard (none today)
NO_EGRESS: dict[str, str] = {}
_NETWORK_MODULES = ("requests", "httpx", "urllib.request", "urllib3", "aiohttp", "curl_cffi", "yfinance",
                    "data.", "scan.", "kiteconnect", "socket")


def _python_children() -> dict[str, tuple[str, ...]]:
    from product import host_supervisor

    return {spec.name: spec.argv for spec in host_supervisor.child_specs() if spec.argv[0] == sys.executable}


def test_every_python_child_is_classified():
    assert set(_python_children()) == set(GUARDED) | set(NO_EGRESS), (
        "a host_supervisor child was added or renamed: install data.egress_guard in its entry point "
        "(and add it to GUARDED) or prove it makes no outbound request (NO_EGRESS)")


def _calls_install(body: list[ast.stmt]) -> int | None:
    """Index of the first statement in ``body`` that calls egress_guard.install(), else None."""
    for i, stmt in enumerate(body):
        for node in ast.walk(stmt):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "install"
                    and isinstance(node.func.value, ast.Name) and "egress_guard" in node.func.value.id):
                return i
    return None


def test_main_installs_the_guard_before_dispatching_any_command():
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    at = _calls_install(main.body)
    assert at is not None and at <= 1, "main() must install the egress guard first"
    argv = _python_children()["autonomy"]
    assert argv[-2:] == ("main.py", "autonomy")


def test_market_ops_installs_the_guard_before_the_worker_runs():
    tree = ast.parse((ROOT / "operations" / "market_ops.py").read_text(encoding="utf-8"))
    guard = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    assert guard, "operations/market_ops.py has no __main__ block"
    body = guard[-1].body
    at = _calls_install(body)
    runs = next(i for i, s in enumerate(body) if "run_worker" in ast.unparse(s))
    assert at is not None and at < runs
    assert _python_children()["market_ops"][-2:] == ("-m", "operations.market_ops")


@pytest.mark.parametrize("name,module", [("market_api", "terminal_product_api_parallel"),
                                         ("report_api", "report_api")])
def test_the_launched_api_modules_are_guarded_on_import(name, module):
    assert f"{module}:app" in _python_children()[name]
    rt = Path(os.environ.get("QT_RUNTIME_ROOT") or ROOT / "logs") / f"egress-guard-{name}"
    rt.mkdir(parents=True, exist_ok=True)
    code = ("import sys, importlib; sys.path.insert(0, sys.argv[1])\n"
            "importlib.import_module(sys.argv[2])\n"
            "from data import egress_guard\n"
            "raise SystemExit(0 if egress_guard.status()['installed'] else 3)\n")
    r = subprocess.run([sys.executable, "-c", code, str(ROOT), module], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "QT_RUNTIME_ROOT": str(rt)}, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]


def test_report_api_installs_the_guard_before_anything_else_runs():
    tree = ast.parse((ROOT / "report_api.py").read_text(encoding="utf-8"))
    body = [s for s in tree.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    at = _calls_install(body)
    assert at is not None and at <= 2          # after `from __future__` and the guard import only


@pytest.mark.parametrize("name", sorted(NO_EGRESS))
def test_unguarded_children_import_no_network_code(name):
    tree = ast.parse((ROOT / NO_EGRESS[name]).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    risky = sorted(m for m in imported if any(m == p.rstrip(".") or m.startswith(p) for p in _NETWORK_MODULES))
    assert not risky, f"{name} now imports {risky}: install data.egress_guard in it and move it to GUARDED"


# ── /api/source-permissions ─────────────────────────────────────────────────────

def _permissions(monkeypatch, allow: str | None):
    import terminal_product_api as T

    if allow is None:
        monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    else:
        monkeypatch.setenv("QT_SOURCE_ALLOW", allow)
    r = TestClient(T.app).get("/api/source-permissions")
    assert r.status_code == 200
    body = r.json()
    return body, {s["source_id"]: s for s in body["sources"]}


def test_source_permissions_report_unresolved_sources_as_not_automatable(monkeypatch):
    body, sources = _permissions(monkeypatch, None)
    assert body["schema_version"] == 1
    assert set(body["guard"]) >= {"installed", "blocked_requests", "owner_overrides"}
    assert body["guard"]["owner_overrides"] == []
    for sid in ("nse_web", "nse_indices", "yahoo_finance", "google_finance"):
        assert sources[sid]["automation_allowed"] is False and sources[sid]["owner_override"] is False
    assert any(s["automation_allowed"] for s in sources.values())          # permitted ones exist
    assert all(isinstance(c, dict) for c in body["capabilities"])


def test_source_permissions_show_an_owner_override_for_that_source_only(monkeypatch):
    body, sources = _permissions(monkeypatch, "nse_indices")
    assert sources["nse_indices"]["automation_allowed"] is True and sources["nse_indices"]["owner_override"] is True
    assert sources["nse_web"]["automation_allowed"] is False
    assert body["guard"]["owner_overrides"] == ["nse_indices"]


def test_source_permissions_is_read_only(monkeypatch):
    import terminal_product_api as T

    client = TestClient(T.app)
    for method in ("post", "put", "delete"):
        assert getattr(client, method)("/api/source-permissions").status_code in (403, 404, 405)
