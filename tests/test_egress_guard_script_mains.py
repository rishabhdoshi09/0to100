"""Every runnable module that names a non-permitted source installs the guard (13 Dec 2026).

The guard only works in a process that installs it. Launcher children, the APIs
and the installed host's root process are pinned elsewhere. Operator scripts run
by hand are roots too: a sweep on 13 Dec found three with a ``__main__`` block
that request nse_web (UNRESOLVED; D2) with no guard:

* ``scripts/verify_nse_calendar.py --fetch`` (www.nseindia.com holiday master)
* ``scripts/phase_a_bulk_financials.py`` (corporates-financial-results listing)
* ``core/regime_engine.py`` run directly (option chain and FII/DII APIs)

This file pins the rule for every such module, including future ones: if a
module's source names a URL whose registered source is not allowed by default,
its ``if __name__ == "__main__":`` block must call ``egress_guard.install()``
first. Network-free: the behaviour test uses a recording stub transport.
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

ROOT = Path(__file__).resolve().parents[1]
_SKIP_PARTS = {"tests", "node_modules", ".venv", "venv", ".git", "frontend", "__pycache__"}
_URL = re.compile(r"https?://[A-Za-z0-9.\-]+[^\s'\"]*")


def _main_block(tree: ast.Module) -> ast.If | None:
    blocks = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    return blocks[-1] if blocks else None


def _installs_first(block: ast.If) -> bool:
    for i, stmt in enumerate(block.body[:2]):
        for node in ast.walk(stmt):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "install"
                    and "egress_guard" in ast.unparse(node.func.value)):
                return True
    return False


def _restricted_sources(text: str) -> list[str]:
    from data import source_permissions as SP

    out = set()
    for url in _URL.findall(text):
        profile = SP.profile_for(url)
        if profile is not None and not SP.decision(url, allow=frozenset())[0]:
            out.add(profile.source_id)
    return sorted(out)


def _violations(paths) -> list[str]:
    bad = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "__main__" not in text:
            continue
        sources = _restricted_sources(text)
        if not sources:
            continue
        block = _main_block(ast.parse(text))
        if block is None or not _installs_first(block):
            bad.append(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {sources}")
    return bad


def _runnable_modules():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part in _SKIP_PARTS for part in rel.parts):
            continue
        yield path


def test_every_runnable_module_naming_a_restricted_source_installs_the_guard_first():
    assert _violations(_runnable_modules()) == []


def test_the_sweep_flags_an_unguarded_main(tmp_path):
    """Negative control: the scanner is not vacuous."""
    bad = tmp_path / "bad.py"
    bad.write_text('import requests\nURL = "https://www.nseindia.com/api/x"\n'
                   'if __name__ == "__main__":\n    requests.get(URL)\n')
    good = tmp_path / "good.py"
    good.write_text('import requests\nURL = "https://www.nseindia.com/api/x"\n'
                    'if __name__ == "__main__":\n    from data import egress_guard\n    egress_guard.install()\n'
                    '    requests.get(URL)\n')
    permitted = tmp_path / "permitted.py"
    permitted.write_text('URL = "https://api.kite.trade/quote"\nif __name__ == "__main__":\n    print(URL)\n')
    assert [v.split(":")[0] for v in _violations([bad, good, permitted])] == [str(bad)]


def test_verify_nse_calendar_fetch_is_refused_before_the_transport(tmp_path):
    code = textwrap.dedent(f"""
        import json, runpy, sys
        import requests, requests.adapters
        REACHED = []
        def _stub_send(self, request, *a, **k):
            REACHED.append(request.url)
            raise requests.exceptions.ConnectionError("FIXTURE stub transport: no network in tests")
        requests.adapters.HTTPAdapter.send = _stub_send
        sys.argv = ["verify_nse_calendar.py", "--fetch", "--year", "2026",
                    "--manifest", {str(tmp_path / "m.json")!r}, "--holidays", {str(tmp_path / "h.json")!r}]
        err = ""
        try:
            runpy.run_path({str(ROOT / "scripts" / "verify_nse_calendar.py")!r}, run_name="__main__")
        except SystemExit:
            pass
        except Exception as exc:
            err = type(exc).__name__
        print("RESULT " + json.dumps({{"reached": REACHED, "error": err}}))
    """)
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "QT_EGRESS_GUARD", "QT_SOURCE_ALLOW"}}
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, (r.returncode, r.stdout[-1000:], r.stderr[-2000:])
    out = json.loads(lines[-1][len("RESULT "):])
    assert out["reached"] == [] and out["error"] == "EgressPermissionBlocked", out
    assert not (tmp_path / "m.json").exists()                     # nothing written on a refusal
