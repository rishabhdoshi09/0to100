"""Loading QuantTerm's data layer installs the egress guard (13 Dec 2026).

The guard used to be installed only by entry points (pinned in
test_egress_guard_launchers.py, test_egress_guard_host_root.py and
test_egress_guard_script_mains.py). The script-main sweep only saw literal URLs, so a
module whose ``__main__`` reaches a refused source through an import was missed. A
trace on 13 Dec found two, reproduced against a recording stub transport (no network):

* ``python -m scan.signal_backtest`` runs ``bhavcopy_store.build_store()`` first;
  795 nsearchives.nseindia.com requests (nse_web: UNRESOLVED, D2) reached the
  transport, with the guard not installed.
* ``python -m gauntlet.momentum`` did the same (default ``--source bhav``).

A transitive import sweep found 82 runnable modules in that position. Rather than
add an install line to each, ``data/__init__.py`` installs the guard, and every module
outside ``data`` that names a refused source (or imports yfinance/curl_cffi) imports
the ``data`` package at module top level. A process that can reach a refused source
through QuantTerm code is therefore guarded, whatever its entry point. That also
covers children started with ``python -I``/``-E``/``-S`` or an empty environment
(the site hook does not run there), a gap the T6 review listed as known.

No test here touches the network: every subprocess replaces requests' transport
adapter with a FIXTURE stub that records the URL and raises. A loopback request is
the positive control showing the stub was live, so a missing NSE URL means the guard
refused it.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NSE = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_11122026.csv"
CONTROL = "http://127.0.0.1:9/fixture-control"

#: a recording, network-free transport (FIXTURE stub) prepended to every child
STUB = textwrap.dedent("""
    import json, sys, time
    import requests, requests.adapters
    REACHED = []
    def _stub_send(self, request, *args, **kwargs):
        REACHED.append(request.url)
        raise requests.exceptions.ConnectionError("FIXTURE stub transport: no network in tests")
    requests.adapters.HTTPAdapter.send = _stub_send
    time.sleep = lambda *_a, **_k: None          # retries must not slow the test down
    def _report(**extra):
        guard = sys.modules.get("data.egress_guard")
        print("RESULT " + json.dumps({"reached": REACHED,
                                      "guard_active": bool(guard and guard.status()["installed"]),
                                      "blocked": (guard.status()["blocked_requests"] if guard else {}), **extra},
                                     default=str))
""")


def _clean_env(**extra: str) -> dict:
    drop = {"PYTHONPATH", "QT_EGRESS_GUARD", "QT_SOURCE_ALLOW", "QT_EGRESS_STRICT", "KITE_ACCESS_TOKEN",
            "KITE_API_KEY", "KITE_API_SECRET", "UPSTOX_ACCESS_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
            "DEEPSEEK_API_KEY"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(extra)
    return env


def _run(argv: list[str], env: dict, timeout: int = 240) -> dict:
    r = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, (r.returncode, r.stdout[-1500:], r.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def _restricted(urls: list[str]) -> list[str]:
    from data import source_permissions as SP

    return [u for u in urls if SP.profile_for(u) is not None and not SP.decision(u, allow=frozenset())[0]]


# ── behaviour ────────────────────────────────────────────────────────────────────

def test_importing_the_data_package_installs_the_guard_even_under_python_isolated_mode(tmp_path):
    """-I skips PYTHONPATH and the site hook; importing ``data`` is now enough."""
    code = STUB + textwrap.dedent(f"""
        sys.path.insert(0, {str(ROOT)!r})
        import data
        refused = ""
        try:
            requests.get({NSE!r}, timeout=1)
        except requests.exceptions.ConnectionError as exc:
            refused = type(exc).__name__
        try:
            requests.get({CONTROL!r}, timeout=1)
        except requests.exceptions.ConnectionError:
            pass
        _report(refused=refused, isolated=bool(sys.flags.isolated))
    """)
    out = _run([sys.executable, "-I", "-c", code], _clean_env(QT_RUNTIME_ROOT=str(tmp_path / "rt")))
    assert out["isolated"] is True and out["guard_active"] is True
    assert out["refused"] == "EgressPermissionBlocked"
    assert out["reached"] == [CONTROL]                    # the stub was live; the NSE request never got there


def test_an_owner_override_still_reaches_the_transport_after_import(tmp_path):
    code = STUB + textwrap.dedent(f"""
        import data
        try:
            requests.get({NSE!r}, timeout=1)
        except requests.exceptions.ConnectionError:
            pass
        _report()
    """)
    out = _run([sys.executable, "-c", code], _clean_env(QT_RUNTIME_ROOT=str(tmp_path / "rt"), QT_SOURCE_ALLOW="nse_web"))
    assert out["guard_active"] is True and out["reached"] == [NSE]


@pytest.mark.parametrize("module", ["scan.signal_backtest", "gauntlet.momentum"])
def test_hand_run_research_mains_cannot_reach_nse_web(module, tmp_path):
    """The two reproduced entry points, run as ``python -m`` would, with no guard set up by the caller.

    QT_EGRESS_STRICT=1 also refuses hosts outside the registry, so nothing but loopback can reach even
    the stub; the loopback request afterwards proves the stub was live."""
    code = STUB + textwrap.dedent(f"""
        import runpy
        sys.argv = [{module!r}]
        err = ""
        try:
            runpy.run_module({module!r}, run_name="__main__", alter_sys=True)
        except SystemExit:
            pass
        except Exception as exc:
            err = type(exc).__name__
        try:
            requests.get({CONTROL!r}, timeout=1)
        except requests.exceptions.ConnectionError:
            pass
        _report(error=err)
    """)
    env = _clean_env(QT_RUNTIME_ROOT=str(tmp_path / "rt"), QT_EGRESS_STRICT="1", PYTHONPATH=str(ROOT))
    out = _run([sys.executable, "-c", code], env)
    assert out["guard_active"] is True, out
    assert out["blocked"].get("nse_web", 0) > 0, out          # the main really ran into the refusal (not vacuous)
    assert _restricted(out["reached"]) == [], out["reached"][:5]
    assert out["reached"] == [CONTROL], out["reached"][:5]


# ── static rule ──────────────────────────────────────────────────────────────────

_SKIP_PARTS = {"tests", "node_modules", ".venv", "venv", ".git", "frontend", "__pycache__", "fintel"}
_URL = re.compile(r"https?://[A-Za-z0-9.\-]+[^\s'\"]*")
_CLIENT_LIBS = {"yfinance", "curl_cffi"}        # Yahoo is refused; curl_cffi is yfinance's transport


def _imports_data_at_top_level(tree: ast.Module) -> bool:
    for node in tree.body:
        for stmt in ([node] if not isinstance(node, ast.Try) else node.body):
            if isinstance(stmt, ast.Import) and any(a.name == "data" or a.name.startswith("data.") for a in stmt.names):
                return True
            if (isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module
                    and (stmt.module == "data" or stmt.module.startswith("data."))):
                return True
    return False


def _reasons(text: str, tree: ast.Module) -> list[str]:
    from data import source_permissions as SP

    out = set()
    for url in _URL.findall(text):
        profile = SP.profile_for(url)
        if profile is not None and not SP.decision(url, allow=frozenset())[0]:
            out.add(profile.source_id)
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        out.update(n.split(".")[0] for n in names if n.split(".")[0] in _CLIENT_LIBS)
    return sorted(out)


def _violations(paths) -> list[str]:
    bad = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        reasons = _reasons(text, tree)
        if reasons and not _imports_data_at_top_level(tree):
            bad.append(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {reasons}")
    return bad


def _modules_outside_data():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part in _SKIP_PARTS for part in rel.parts) or rel.parts[0] == "data":
            continue
        yield path


def test_the_data_package_installs_the_guard_before_anything_else():
    tree = ast.parse((ROOT / "data" / "__init__.py").read_text(encoding="utf-8"))
    body = [s for s in tree.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    calls = [i for i, s in enumerate(body) if "_egress_guard.install()" in ast.unparse(s)]
    assert calls and calls[0] <= 2          # after `from __future__` and the guard import only


def test_every_module_that_can_reach_a_refused_source_loads_the_data_package_on_import():
    """Modules inside ``data`` are covered by the package itself."""
    assert _violations(_modules_outside_data()) == []


def test_the_static_rule_flags_an_unguarded_module(tmp_path):
    """Negative control: the scanner is not vacuous."""
    bad = tmp_path / "bad.py"
    bad.write_text('import requests\nURL = "https://www.nseindia.com/api/x"\n')
    bad_yf = tmp_path / "bad_yf.py"
    bad_yf.write_text("def f():\n    import yfinance as yf\n    return yf.download('^NSEI')\n")
    good = tmp_path / "good.py"
    good.write_text('from data import egress_guard as _g  # noqa: F401\nURL = "https://www.nseindia.com/api/x"\n')
    late = tmp_path / "late.py"                        # a function-level import runs too late to count
    late.write_text('URL = "https://www.nseindia.com/api/x"\ndef f():\n    from data import egress_guard\n')
    permitted = tmp_path / "permitted.py"
    permitted.write_text('URL = "https://api.kite.trade/quote"\n')
    flagged = sorted(Path(v.split(":")[0]).name for v in _violations([bad, bad_yf, good, late, permitted]))
    assert flagged == ["bad.py", "bad_yf.py", "late.py"]
