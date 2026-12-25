"""Defence in depth (25 Dec 2026): fetchers refuse a refused source themselves, even with the egress guard REMOVED.

Each case runs in a subprocess: `import data` installs the guard, the test then restores requests' original methods
(guard absent) and replaces the transport with a recording FIXTURE stub that raises, so no request can leave the
machine. A loopback positive control proves the stub was live. With QT_SOURCE_ALLOW=nse_web the URL reaches the stub,
which shows the new check (not the guard) is what refused it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = textwrap.dedent("""
    import json, sys, datetime
    import data                                         # installs the guard
    import data.egress_guard as G
    import requests, requests.adapters
    requests.Session.request = G._ORIGINAL or requests.Session.request    # REMOVE the guard (requests layer)
    if G._SEND_ORIGINAL:
        requests.adapters.HTTPAdapter.send = G._SEND_ORIGINAL
    seen = []
    def stub(self, request, **kw):
        seen.append(request.url)
        raise requests.exceptions.ConnectionError("FIXTURE stub: no network")
    requests.adapters.HTTPAdapter.send = stub
    out = {}
    import data.bhavcopy_store as BS
    out["bhav"] = BS._download_day(datetime.date(2025, 12, 24), retries=0, verified_special=True)
    import data.index_store as IS
    IS._day_path = lambda d: __import__("pathlib").Path("/nonexistent/qt_idx_%s.csv" % d)
    out["index"] = IS._download_day(datetime.date(2025, 12, 24), retries=0)
    import data.nse_live as NL
    NL._last_fetch_ts, NL._last_snapshot = 0.0, {}
    out["live"] = NL.fetch_live_snapshot()
    import data.nse_universe as NU
    try:
        NU._fetch_nse_equity_list(); out["universe"] = "FETCHED"
    except Exception as e:
        out["universe"] = type(e).__name__
    try:
        requests.get("http://127.0.0.1:9/positive-control", timeout=1)
    except Exception:
        pass
    out["seen"] = seen
    print(json.dumps(out, default=str))
""")


def _run(env_extra: dict, tmp_path) -> dict:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": str(ROOT), "QT_RUNTIME_ROOT": str(tmp_path / "rt"),
           **env_extra}
    cp = subprocess.run([sys.executable, "-c", CHILD], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr[-2000:]
    return json.loads(cp.stdout.strip().splitlines()[-1])


def test_fetchers_refuse_without_the_guard_and_send_nothing(tmp_path):
    out = _run({}, tmp_path)
    assert out["seen"] == ["http://127.0.0.1:9/positive-control"]          # stub live, no NSE URL reached it
    assert out["bhav"] is False and out["index"] is False and out["live"] == {}
    assert out["universe"] == "SourcePermissionBlocked"


def test_the_refusal_comes_from_the_permission_check(tmp_path):
    out = _run({"QT_SOURCE_ALLOW": "nse_web"}, tmp_path)
    nse = [u for u in out["seen"] if "nseindia.com" in u]
    assert nse, out                                                      # allowed -> request reaches the (raising) stub
    assert all("127.0.0.1" in u or "nseindia.com" in u for u in out["seen"])


def test_require_raises_and_never_fetches():
    from data import source_permissions as SP
    import pytest
    with pytest.raises(SP.SourcePermissionBlocked):
        SP.require("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv")
    SP.require("https://api.upstox.com/v3/market-quote/ltp")              # permitted: no exception
