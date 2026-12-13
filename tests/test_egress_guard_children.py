"""The egress guard follows the process tree (12 Dec 2026).

A traced fixture acceptance run found Python children of guarded processes that
ran unguarded: the due-diligence acquisition child reached www.nseindia.com and
www.screener.in, and the host-bootstrap child runs build_store (NSE bhavcopy).
install() now exports data/_egress_site (a chaining sitecustomize) on PYTHONPATH,
so every descendant interpreter installs the guard before its own code runs.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NSE = "https://nsearchives.nseindia.com/content/indices/ind_close_all_11122026.csv"

#: run inside a child: 0 = the request was refused by the guard, 4 = it was not
CHILD_REFUSES = textwrap.dedent(f"""
    import sys, requests
    try:
        requests.get({NSE!r}, timeout=1)
    except requests.exceptions.ConnectionError as exc:
        sys.exit(0 if type(exc).__name__ == "EgressPermissionBlocked" else 3)
    sys.exit(4)
""")


def _clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "QT_EGRESS_GUARD", "QT_SOURCE_ALLOW"}}
    env.update(extra)
    return env


def _run(code: str, env: dict, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


def test_install_exports_the_site_hook():
    r = _run("import os, json\nfrom data import egress_guard\negress_guard.install()\n"
             "print(json.dumps([os.environ['PYTHONPATH'].split(os.pathsep)[0], os.environ['QT_EGRESS_GUARD'],"
             " egress_guard.status()['children_inherit']]))", _clean_env(PYTHONPATH="/somewhere/else"))
    assert r.returncode == 0, r.stderr
    import json
    first, flag, inherit = json.loads(r.stdout.strip().splitlines()[-1])
    assert first == str(ROOT / "data" / "_egress_site") and flag == "1" and inherit is True


def test_children_and_grandchildren_of_a_guarded_process_are_guarded(tmp_path):
    # The parent installs the guard, then starts a child from a directory outside
    # the repo (as a script would) that never imports the guard itself; the child
    # starts a grandchild the same way. Both must refuse nse_web.
    plain = tmp_path / "plain_child.py"
    plain.write_text(textwrap.dedent(f"""
        import os, subprocess, sys
        import requests
        refused = False
        try:
            requests.get({NSE!r}, timeout=1)
        except requests.exceptions.ConnectionError as exc:
            refused = type(exc).__name__ == "EgressPermissionBlocked"
        if not refused:
            sys.exit(5)
        if os.environ.get("QT_DEPTH") == "1":
            env = dict(os.environ, QT_DEPTH="2")
            sys.exit(subprocess.run([sys.executable, __file__], env=env).returncode)
        sys.exit(0)
    """))
    parent = (f"import subprocess, sys, os\nfrom data import egress_guard\negress_guard.install()\n"
              f"env = dict(os.environ, QT_DEPTH='1')\n"
              f"sys.exit(subprocess.run([sys.executable, {str(plain)!r}], cwd={str(tmp_path)!r}, env=env).returncode)")
    r = _run(parent, _clean_env())
    assert r.returncode == 0, (r.returncode, r.stderr[-1500:])


def test_an_unguarded_parent_does_not_guard_its_children(tmp_path):
    """Negative control: without install() the same child is not guarded (the old behaviour)."""
    plain = tmp_path / "probe.py"
    plain.write_text("import sys\nprint('data.egress_guard' in sys.modules)\n")
    r = subprocess.run([sys.executable, str(plain)], cwd=tmp_path, env=_clean_env(), capture_output=True, text=True,
                       timeout=60)
    assert r.stdout.strip() == "False"


def test_the_site_hook_chains_an_existing_sitecustomize(tmp_path):
    other = tmp_path / "other_site"
    other.mkdir()
    marker = tmp_path / "chained.txt"
    (other / "sitecustomize.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    env = _clean_env(PYTHONPATH=os.pathsep.join([str(ROOT / "data" / "_egress_site"), str(other)]))
    r = _run(CHILD_REFUSES, env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-1500:]
    assert marker.read_text() == "ran"


def test_owner_override_reaches_children():
    code = ("from data import source_permissions as SP\n"
            f"ok, sid, status, _ = SP.decision({NSE!r})\n"
            "import sys; sys.exit(0 if (ok, sid) == (True, 'nse_web') else 6)")
    env = _clean_env(PYTHONPATH=str(ROOT / "data" / "_egress_site"), QT_SOURCE_ALLOW="nse_web")
    assert _run(code, env).returncode == 0


def test_importing_the_guard_does_not_import_the_data_layer():
    r = _run("import sys\nfrom data import egress_guard\negress_guard.install()\n"
             "heavy = [m for m in ('kiteconnect', 'pandas', 'data.kite_client', 'data.historical') if m in sys.modules]\n"
             "print(heavy)", _clean_env())
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "[]"


def test_lazy_data_exports_still_resolve():
    r = _run("from data import KiteClient, InstrumentManager, HistoricalDataFetcher\nprint('ok')", _clean_env())
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-800:]


def _first_install_index(path: Path, func: str) -> int | None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    for i, stmt in enumerate(fn.body):
        if "egress_guard.install()" in ast.unparse(stmt):
            return i
    return None


def test_network_capable_children_install_the_guard_first():
    for path in (ROOT / "product" / "due_diligence" / "isolation.py", ROOT / "product" / "host_bootstrap.py"):
        at = _first_install_index(path, "_child_main")
        assert at is not None and at <= 3, path


def test_a_child_that_cannot_install_the_guard_does_not_start(tmp_path):
    # requests made unimportable: before the fix site.py printed "Error in sitecustomize" and the
    # child ran unguarded with exit status 0.
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "requests.py").write_text("raise ImportError('requests unavailable in this test')\n")
    env = _clean_env(PYTHONPATH=os.pathsep.join([str(ROOT / "data" / "_egress_site"), str(broken)]))
    r = subprocess.run([sys.executable, "-c", "print('child ran')"], cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 70 and "child ran" not in r.stdout
    assert "refusing to run unguarded" in r.stderr


def test_a_child_with_its_own_data_module_keeps_it_and_is_still_guarded(tmp_path):
    (tmp_path / "data.py").write_text("OWN = True\n")
    code = textwrap.dedent(f"""
        import sys, requests
        import data
        assert getattr(data, "OWN", False), data
        try:
            requests.get({NSE!r}, timeout=1)
        except requests.exceptions.ConnectionError as exc:
            sys.exit(0 if type(exc).__name__ == "EgressPermissionBlocked" else 5)
        sys.exit(4)
    """)
    script = tmp_path / "child.py"
    script.write_text(code)
    env = _clean_env(PYTHONPATH=str(ROOT / "data" / "_egress_site"))
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, (r.returncode, r.stderr[-1200:])


def test_the_site_hook_does_not_change_sys_path(tmp_path):
    env = _clean_env(PYTHONPATH=str(ROOT / "data" / "_egress_site"))
    r = subprocess.run([sys.executable, "-c", f"import sys; print({str(ROOT)!r} in sys.path)"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr[-800:]


def test_a_child_outside_the_repo_has_one_guard_instance_after_importing_the_canonical_module(tmp_path):
    """Re-review minor (12 Dec): a child started without the repo on sys.path is guarded by a
    private copy (_quantterm_egress_data). When its entry point later puts the repo on sys.path
    and imports data.egress_guard, that module was a second, uninstalled instance: status()
    said "not installed" while the private copy was refusing requests, its exception class
    did not match the one actually raised, and install() wrapped the wrappers again."""
    code = textwrap.dedent(f"""
        import json, sys, requests
        private = "_quantterm_egress_data.egress_guard" in sys.modules
        sys.path.insert(0, {str(ROOT)!r})
        from data import egress_guard
        before = egress_guard.status()["installed"]
        caught = False
        try:
            requests.get({NSE!r}, timeout=1)
        except egress_guard.EgressPermissionBlocked:
            caught = True
        counted = egress_guard.status()["blocked_requests"].get("nse_web", 0)
        wrapper = requests.sessions.Session.request
        egress_guard.install()
        print(json.dumps({{"private": private, "installed_before": before, "caught": caught, "counted": counted,
                          "rewrapped": requests.sessions.Session.request is not wrapper}}))
    """)
    script = tmp_path / "entry.py"
    script.write_text(code)
    env = _clean_env(PYTHONPATH=str(ROOT / "data" / "_egress_site"))
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-1500:]
    import json
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {
        "private": True, "installed_before": True, "caught": True, "counted": 1, "rewrapped": False}
