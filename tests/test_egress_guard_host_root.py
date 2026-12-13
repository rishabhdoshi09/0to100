"""The installed host's ROOT process is guarded too (13 Dec 2026).

tests/test_egress_guard_launchers.py pins every Python child that
``product/host_supervisor.py`` starts. The process that starts them was not
covered: launchd/systemd run ``python -m product.host_entrypoint``, which runs
``host_supervisor.main()`` in-process, and neither installed the guard. That
process runs ``host_preflight.probe_market_access()`` at start-up and on every
re-probe, and the probe requests www.nseindia.com (cookie priming plus the
equity-stockIndices API) and the nsearchives bhavcopy route: ``nse_web``, an
UNRESOLVED source that D2 never allows. ``python -m product.host_install`` (and
the two install_existing wrappers) ran the same probe through
``run_host_preflight(skip_network=False)``, unguarded as well.

No test here touches the network. Every subprocess replaces requests' transport
adapter with a stub that records the URL and raises, so "reached the transport"
is observable without a single packet; the guard sits above the adapter
(Session.request / Session.send), so a guarded request never reaches the stub.
The ``control`` endpoint (pypi.org) must reach the stub in every run: that is
the positive control showing the stub was live, so a missing NSE URL means the
guard refused it, not that nothing ran.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: prepended to every child: a recording, network-free transport (FIXTURE stub)
STUB_TRANSPORT = textwrap.dedent("""
    import json, sys
    import requests, requests.adapters
    REACHED = []
    def _stub_send(self, request, *args, **kwargs):
        REACHED.append(request.url)
        raise requests.exceptions.ConnectionError("FIXTURE stub transport: no network in tests")
    requests.adapters.HTTPAdapter.send = _stub_send
    def _report(**extra):
        from data import egress_guard
        print("RESULT " + json.dumps({"reached": REACHED, "guard_active": egress_guard.status()["installed"], **extra},
                                     default=str))
""")

#: the real probe set minus Kite: no broker path is exercised from tests, not even against a stub
PROBE_WITHOUT_BROKER = textwrap.dedent("""
    from product import host_preflight as HP
    endpoints = tuple(e for e in HP.market_endpoints() if e[0] != "kite_intraday")
    checks, environment = HP.probe_market_access(endpoints=endpoints)
    by_name = {c.name: c.to_dict() for c in checks}
""")


def _clean_env(**extra: str) -> dict:
    drop = {"PYTHONPATH", "QT_EGRESS_GUARD", "QT_SOURCE_ALLOW", "QT_EGRESS_STRICT", "KITE_ACCESS_TOKEN",
            "KITE_API_KEY", "KITE_API_SECRET"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(extra)
    return env


def _run(code: str, env: dict | None = None, tmp_path: Path | None = None) -> dict:
    env = _clean_env() if env is None else env
    if tmp_path is not None:
        env.setdefault("QT_RUNTIME_ROOT", str(tmp_path / "runtime"))
    r = subprocess.run([sys.executable, "-c", STUB_TRANSPORT + textwrap.dedent(code)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=180)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, (r.returncode, r.stdout[-1500:], r.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def _nse_web(urls: list[str]) -> list[str]:
    from data import source_permissions as SP

    return [u for u in urls if (SP.profile_for(u) is not None and SP.profile_for(u).source_id == "nse_web")]


def test_the_market_probe_never_sends_an_nse_web_request_from_an_unguarded_process(tmp_path):
    out = _run(PROBE_WITHOUT_BROKER + "_report(by_name=by_name)\n", tmp_path=tmp_path)
    assert any("pypi.org" in u for u in out["reached"]), out          # positive control: the stub transport was live
    assert _nse_web(out["reached"]) == [], out["reached"]
    assert out["guard_active"] is True


def test_a_refused_route_is_reported_as_not_permitted_not_as_a_firewall(tmp_path):
    out = _run(PROBE_WITHOUT_BROKER + "_report(by_name=by_name, environment=environment)\n", tmp_path=tmp_path)
    archive = out["by_name"]["nse_archive"]
    assert archive["status"] == "FAIL" and archive["required"] is True          # still fails closed
    assert archive["evidence"]["failure_class"] == "SOURCE_NOT_PERMITTED", archive
    assert "nse_web" in archive["detail"]
    assert out["environment"]["failure_class"] == "", out["environment"]       # no "selective egress" claim


def test_an_owner_override_still_lets_the_probe_ask_nse(tmp_path):
    """The guard enforces the registry; it does not overrule an explicit owner decision (QT_SOURCE_ALLOW)."""
    out = _run(PROBE_WITHOUT_BROKER + "_report()\n", env=_clean_env(QT_SOURCE_ALLOW="nse_web"), tmp_path=tmp_path)
    assert _nse_web(out["reached"]), out["reached"]


def test_host_entrypoint_installs_the_guard_before_anything_else(tmp_path):
    out = _run("""
        class _Stop(Exception):
            pass
        import product.host_entrypoint as E
        def _first(*_a, **_k):
            raise _Stop()
        E.trim_inherited_log = _first          # main()'s first call before the fix
        E.load_env_file = _first
        try:
            E.main()
        except _Stop:
            pass
        _report()
    """, tmp_path=tmp_path)
    assert out["guard_active"] is True


def test_host_supervisor_main_installs_the_guard_before_constructing_the_supervisor(tmp_path):
    out = _run("""
        class _Stop(Exception):
            pass
        import product.host_supervisor as HS
        class _Probe:
            def __init__(self):
                raise _Stop()
        HS.HostSupervisor = _Probe
        try:
            HS.main()
        except _Stop:
            pass
        _report()
    """, tmp_path=tmp_path)
    assert out["guard_active"] is True


def test_the_guard_exports_to_the_supervisors_children_before_they_start(tmp_path):
    """Children set PYTHONPATH=REPO_ROOT and install the guard themselves (pinned in
    test_egress_guard_launchers.py); the root's own install must not have changed that."""
    out = _run("""
        import os
        from data import egress_guard
        import product.host_supervisor as HS
        class _Probe:
            def __init__(self):
                raise SystemExit(0)
        HS.HostSupervisor = _Probe
        try:
            HS.main()
        except SystemExit:
            pass
        _report(flag=os.environ.get("QT_EGRESS_GUARD"), first=os.environ.get("PYTHONPATH", "").split(os.pathsep)[0],
                site=egress_guard.SITE_DIR)
    """, tmp_path=tmp_path)
    assert out["guard_active"] is True and out["flag"] == "1" and out["first"] == out["site"]


def test_classify_failure_names_a_registry_refusal():
    from data.egress import SOURCE_NOT_PERMITTED, _TRANSPORT_CLASSES, classify_failure

    detail = ("EgressPermissionBlocked: source permission blocked: nse_web is UNRESOLVED (terms not reviewed); "
              "set QT_SOURCE_ALLOW=nse_web only with owner approval")
    assert classify_failure(detail) == SOURCE_NOT_PERMITTED
    assert SOURCE_NOT_PERMITTED not in _TRANSPORT_CLASSES            # we never asked: says nothing about the network
    # a real proxy refusal is still a proxy refusal
    assert classify_failure("ProxyError: Tunnel connection failed: 403 Forbidden") == "ENVIRONMENT_EGRESS_BLOCKED"
