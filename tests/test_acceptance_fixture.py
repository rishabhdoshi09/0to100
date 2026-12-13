"""Product Acceptance fixture lane: synthetic history is usable only in its CI lane.

Every case runs in a fresh interpreter with its own QT_RUNTIME_ROOT, because the
store resolves its paths at import time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "acceptance_fixture_history.py"
LAST = "2026-12-11"


def _env(runtime: Path, **extra: str) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in {"GITHUB_ACTIONS", "QT_ACCEPTANCE_FIXTURE", "QT_FIXTURE_LOCAL_TEST", "QT_RUNTIME_ROOT"}}
    env["QT_RUNTIME_ROOT"] = str(runtime)
    env["PYTHONPATH"] = str(ROOT)
    env.update(extra)
    return env


def _gen(runtime: Path, *, sessions: int = 80, seed: str | None = None, **extra: str):
    args = [sys.executable, str(GEN), "--sessions", str(sessions), "--last", LAST]
    if seed:
        args += ["--seed", seed]
    return subprocess.run(args, cwd=ROOT, env=_env(runtime, **extra), capture_output=True, text=True, timeout=120)


def _probe(runtime: Path, code: str, **extra: str) -> dict:
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(runtime, **extra),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


STATUS = """
import json
from data import bhavcopy_runtime as br, bhavcopy_store as bs
built = bs.build_from_local()
st = br.status()
df = bs.get_ohlcv("RELIANCE")
print(json.dumps({"built": built, "ready": st["ready"], "integrity": st["session_integrity"],
                  "provenance": st["provenance"], "source": st["source"], "latest": st["latest_date"],
                  "sessions": st["sessions"], "ohlcv_rows": 0 if df is None else len(df)}))
"""

CI = {"GITHUB_ACTIONS": "true", "QT_ACCEPTANCE_FIXTURE": "1"}


def test_generator_refuses_outside_ci(tmp_path):
    res = _gen(tmp_path)
    assert res.returncode != 0
    assert "REFUSED" in (res.stdout + res.stderr)
    assert not (tmp_path / "logs" / "bhav").exists() or not list((tmp_path / "logs" / "bhav").glob("*.csv"))
    # opting in on one variable is not enough
    assert _gen(tmp_path, GITHUB_ACTIONS="true").returncode != 0
    assert _gen(tmp_path, QT_ACCEPTANCE_FIXTURE="1").returncode != 0


def test_generator_is_deterministic_and_labelled(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ra, rb = _gen(a, **CI), _gen(b, **CI)
    assert ra.returncode == 0 and rb.returncode == 0, ra.stderr
    ja, jb = json.loads(ra.stdout), json.loads(rb.stdout)
    assert ja["sha256"] == jb["sha256"]
    assert ja["sessions"] == 80 and ja["last"] == LAST
    assert "not market data" in ja["label"]
    other = _gen(tmp_path / "c", seed="another-seed", **CI)
    assert json.loads(other.stdout)["sha256"] != ja["sha256"]
    marker = json.loads((a / "logs" / "FIXTURE_PROVENANCE.json").read_text())
    assert marker["provenance"] == "FIXTURE" and "not market data" in marker["label"]


def test_generator_never_mixes_with_official_archives(tmp_path):
    bhav = tmp_path / "logs" / "bhav"
    bhav.mkdir(parents=True)
    (bhav / "10122026.csv").write_text("SYMBOL,SERIES,DATE1,CLOSE_PRICE,TTL_TRD_QNTY\n")
    res = _gen(tmp_path, **CI)
    assert res.returncode != 0 and "never mix" in (res.stdout + res.stderr)
    assert not (tmp_path / "logs" / "FIXTURE_PROVENANCE.json").exists()


def test_fixture_history_is_unusable_outside_the_ci_lane(tmp_path):
    assert _gen(tmp_path, QT_FIXTURE_LOCAL_TEST="1").returncode == 0
    p = _probe(tmp_path, STATUS)
    assert p["ready"] is False
    assert p["integrity"] == "FIXTURE_OUTSIDE_CI"
    assert p["provenance"] == "FIXTURE" and p["source"] == "acceptance_fixture"
    assert p["built"] == 0 and p["ohlcv_rows"] == 0


def test_fixture_history_is_current_and_labelled_inside_the_ci_lane(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    p = _probe(tmp_path, STATUS, **CI)
    assert p["ready"] is True and p["integrity"] == "OK"
    assert p["provenance"] == "FIXTURE" and p["source"] == "acceptance_fixture"
    assert p["latest"] == LAST and p["sessions"] == 80 and p["ohlcv_rows"] == 80


def test_official_runtime_is_unchanged(tmp_path):
    p = _probe(tmp_path, """
import json
from data import bhavcopy_runtime as br
st = br.status()
print(json.dumps({"provenance": st["provenance"], "source": st["source"], "ready": st["ready"]}))
""", **CI)
    assert p == {"provenance": "OFFICIAL", "source": "official_nse_bhavcopy", "ready": False}


def test_fixture_runtime_never_downloads(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    p = _probe(tmp_path, """
import json, sys, types
from datetime import date
calls = []
import data   # loads the egress guard with the real requests before the fake replaces it
fake = types.ModuleType("requests")
def get(*a, **k):
    calls.append(a)
    raise AssertionError("network")
fake.get = get
sys.modules["requests"] = fake
from data import bhavcopy_store as bs
ok = bs._download_day(date(2026, 12, 14))   # a Monday not in the fixture
print(json.dumps({"ok": ok, "calls": len(calls)}))
""", **CI)
    assert p == {"ok": False, "calls": 0}


INDEX = """
import json
from data import index_store as I
built = I.build_from_local()
nifty = I.get_index_ohlcv_as_of_cached("^NSEI", "2026-12-11")
vix = I.recent_index_closes("^INDIAVIX", 5)
print(json.dumps({"built": built, "nifty_rows": 0 if nifty is None else len(nifty), "vix": len(vix)}))
"""


def test_fixture_indices_are_served_only_inside_the_ci_lane(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    inside = _probe(tmp_path, INDEX, **CI)
    assert inside["built"] == 11 and inside["nifty_rows"] == 80 and inside["vix"] == 5
    outside = _probe(tmp_path, INDEX)
    assert outside["nifty_rows"] == 0 and outside["vix"] == 0


def test_fixture_runtime_never_downloads_index_archives(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    p = _probe(tmp_path, """
import json, sys, types
from datetime import date
calls = []
import data   # loads the egress guard with the real requests before the fake replaces it
fake = types.ModuleType("requests")
def get(*a, **k):
    calls.append(a)
    raise AssertionError("network")
fake.get = get
sys.modules["requests"] = fake
from data import index_store as I
print(json.dumps({"ok": I._download_day(date(2026, 12, 14)), "calls": len(calls)}))
""", **CI)
    assert p == {"ok": False, "calls": 0}


def test_generator_refuses_a_runtime_with_official_index_archives(tmp_path):
    idx = tmp_path / "logs" / "indices"
    idx.mkdir(parents=True)
    (idx / "10122026.csv").write_text("Index Name,Index Date\n")
    res = _gen(tmp_path, **CI)
    assert res.returncode != 0 and "never mix" in (res.stdout + res.stderr)
    assert not (tmp_path / "logs" / "FIXTURE_PROVENANCE.json").exists()


def test_deleting_the_marker_does_not_make_fixture_prices_official(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    (tmp_path / "logs" / "FIXTURE_PROVENANCE.json").unlink()
    outside = _probe(tmp_path, STATUS)
    assert outside["ready"] is False and outside["provenance"] == "FIXTURE"
    assert outside["integrity"] == "FIXTURE_OUTSIDE_CI" and outside["ohlcv_rows"] == 0
    p = _probe(tmp_path, INDEX)
    assert p["nifty_rows"] == 0


def test_every_store_accessor_refuses_fixture_history_outside_ci(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    built = _probe(tmp_path, "import json\nfrom data import bhavcopy_store as bs\nprint(json.dumps({'n': bs.build_from_local()}))", **CI)
    assert built["n"] == 320                               # a CI-built pickle now sits in the runtime
    p = _probe(tmp_path, """
import json
from data import bhavcopy_store as bs
bs._load_pkl()
today, prev, day = bs.latest_two_eq_sessions()
rows, meta = bs.membership_rows()
print(json.dumps({"movers": 0 if today is None else len(today), "membership": len(rows), "ready": bs.is_ready(),
                  "symbols": len(bs.store_symbols()), "ohlcv": bs.get_ohlcv("RELIANCE") is None}))
""")
    assert p == {"movers": 0, "membership": 0, "ready": False, "symbols": 0, "ohlcv": True}


def test_generator_refuses_a_runtime_with_an_official_store_cache(tmp_path):
    bhav = tmp_path / "logs" / "bhav"
    bhav.mkdir(parents=True)
    (bhav / "store_cache.pkl").write_bytes(b"x")
    res = _gen(tmp_path, **CI)
    assert res.returncode != 0 and "never mix" in (res.stdout + res.stderr)


def test_fixture_archives_carry_the_inband_label(tmp_path):
    assert _gen(tmp_path, **CI).returncode == 0
    for sub in ("bhav", "indices"):
        f = sorted((tmp_path / "logs" / sub).glob("*.csv"))[-1]
        lines = f.read_text().splitlines()
        assert lines[0].endswith("QT_PROVENANCE")
        assert all(line.endswith("ACCEPTANCE_FIXTURE") for line in lines[1:])


RACE = """
import json, pathlib
from data import fixture_provenance as fp
from core.runtime_paths import logs_path
bhav = logs_path("bhav")
bhav.mkdir(parents=True, exist_ok=True)
(bhav / "cm11DEC2026bhav.csv").write_text("SYMBOL,SERIES,OPEN\\nRELIANCE,EQ,1\\n")
out = {"quiet": fp.is_fixture_runtime()}
glob, calls = pathlib.Path.glob, []
def racy(self, pattern, *a, **k):
    found = list(glob(self, pattern, *a, **k))
    if self == bhav and not calls:
        calls.append(1)                                      # listed, then removed by a concurrent writer
        found.append(self / "cm10DEC2026bhav.csv")
    return iter(found)
pathlib.Path.glob = racy
fp._INBAND_CACHE.clear()
out["race"] = fp.is_fixture_runtime()
pathlib.Path.glob = glob
opener = pathlib.Path.open
def denied(self, *a, **k):
    if self.suffix == ".csv":
        raise PermissionError("unreadable archive")
    return opener(self, *a, **k)
pathlib.Path.open = denied
fp._INBAND_CACHE.clear()
out["unreadable"] = fp.is_fixture_runtime()
print(json.dumps(out))
"""


def test_a_listing_race_does_not_mark_an_official_runtime_as_fixture(tmp_path):
    """Re-review minor (12 Dec): an archive removed between glob() and stat() raised OSError and
    is_fixture_runtime() failed closed, blocking that call on an official runtime. A vanished
    file is skipped and the check retried once; a persistent read error still fails closed."""
    out = _probe(tmp_path, RACE)
    assert out == {"quiet": False, "race": False, "unreadable": True}
