"""Isolated host and paper-desk failure tests. No host, Telegram or broker calls."""
import errno
import json
import sqlite3
import sys
import urllib.error
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

import pytest

from scripts import release_state as rs
from product import daily_desk, operator_health as oh


@pytest.fixture
def storage(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(rs, "_git_sha", lambda: "1" * 40)
    monkeypatch.setattr(rs, "_answers", lambda api: False)
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "book.json").write_text('{"n":1}')
    (logs / "events.jsonl").write_text("{}\n")
    return logs, tmp_path / "backups"


def test_roundtrip_sqlite_and_text(storage):
    logs, dest = storage
    db = logs / "account.db"
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE fills(id INTEGER PRIMARY KEY)")
    con.execute("INSERT INTO fills VALUES(1)")
    con.commit()
    assert rs.backup(dest) == 0
    con.execute("DELETE FROM fills")
    con.commit()
    con.close()
    (logs / "book.json").write_text("{}")
    assert rs.restore(dest, True, "local") == 0
    con = sqlite3.connect(db)
    assert con.execute("SELECT id FROM fills").fetchall() == [(1,)]
    con.close()
    assert json.loads((logs / "book.json").read_text()) == {"n": 1}


@pytest.mark.parametrize("problem", ["oversize", "linked", "damaged", "escape", "duplicate", "wrong_root", "busy"])
def test_refuse_before_overwrite(storage, monkeypatch, problem):
    logs, dest = storage
    if problem == "oversize":
        monkeypatch.setattr(rs, "MAX_BYTES", 3)
    if problem == "linked":
        (logs / "link.json").symlink_to(logs / "book.json")
    assert rs.backup(dest) == int(problem in ("oversize", "linked"))
    src = rs.backup_dir(dest)
    f = src / "manifest.json"
    m = json.loads(f.read_text())
    if problem == "damaged":
        (src / "logs/events.jsonl").write_text("bad")
    elif problem == "escape":
        m["files"][0]["path"] = "../manifest.json"
    elif problem == "duplicate":
        m["files"].append(m["files"][0])
    elif problem == "wrong_root":
        m["runtime_logs"] = str(dest)
    elif problem == "busy":
        monkeypatch.setattr(rs, "_answers", lambda api: True)
    f.write_text(json.dumps(m))
    (logs / "book.json").write_text("current")
    assert rs.restore(src, True, "local") == 2
    assert (logs / "book.json").read_text() == "current"


def test_interrupted_install_can_resume(storage, monkeypatch):
    logs, dest = storage
    assert rs.backup(dest) == 0
    original = rs.os.replace
    def crash(src, dst):
        if dst == logs / "events.jsonl":
            raise OSError("drive failure")
        original(src, dst)
    monkeypatch.setattr(rs.os, "replace", crash)
    assert rs.restore(dest, True, "local") == 2
    marker = logs / ".qt-restore-pending"
    assert marker.exists()
    with pytest.raises(ValueError, match="Pending"):
        rs.backup(dest)
    monkeypatch.setattr(rs.os, "replace", original)
    assert rs.restore(dest, True, "local") == 0
    assert not marker.exists()


@pytest.mark.parametrize("code", [errno.ECONNREFUSED, errno.ETIMEDOUT, errno.ENETUNREACH])
def test_ambiguous_network_error_blocks_restore(monkeypatch, code):
    def fail(*a, **kw):
        raise urllib.error.URLError(OSError(code, "fixture"))
    monkeypatch.setattr(rs.urllib.request, "urlopen", fail)
    assert rs._answers("local") is (code != errno.ECONNREFUSED)


@pytest.fixture
def api(monkeypatch, tmp_path):
    session = "2026-12-18"
    lock = dict(live_locked=True, live_lock_verified=True, live_execution_authorized=False)
    health = dict(service="quantterm-terminal-api", ok=True, operational_ready=True, lifecycle="READY",
                  history=dict(provenance="OFFICIAL", current=True, available_session=session, expected_session=session), **lock)
    desk = daily_desk.build_daily_desk(scan={"as_of_session": session, "coverage": {"total": 1}},
             capital=10000000, exploration_cap=8, session_ready=True, scorecard={"schema": "selection-scorecard/1"})
    data = dict(history_current=True, operations_running=True, scan_saved=True,
                bhavcopy=dict(available_session=session, expected_latest_completed_session=session))
    routes = dict(health=health, **{"paper-autopilot":lock, "daily-desk":desk, "data-readiness":data})
    monkeypatch.setattr(rs, "_get", lambda api, path: routes[path.split("/")[-1]])
    monkeypatch.setattr(rs, "_load_host_env", lambda: None)
    monkeypatch.setattr(rs, "_git_sha", lambda: "test")
    monkeypatch.setenv("QT_NATIVE_LIFECYCLE_ROOT", str(tmp_path))
    (tmp_path / "actions.jsonl").write_text("{}\n")
    monkeypatch.setitem(sys.modules, "alerts.telegram_alerts", SimpleNamespace(
        AlertEngine=lambda: SimpleNamespace(is_configured=lambda: True)))
    return routes


def test_no_trade_can_be_operational(api):
    assert api["daily-desk"]["day_state"] == "NO TRADE"
    assert rs.verify("local", False) == 0


@pytest.mark.parametrize("field", ["token", "stale", "fixture", "offline", "missing_journal"])
def test_startup_does_not_claim_daily_readiness(api, monkeypatch, field):
    if field == "token":
        monkeypatch.setenv("KITE_ACCESS_TOKEN", "dummy")
        api["daily-desk"]["fno"]["session_ready"] = False
    if field == "stale":
        api["daily-desk"]["session"] = "2026-12-17"
    if field == "fixture":
        api["health"]["history"]["provenance"] = "FIXTURE"
    if field == "offline":
        api["data-readiness"]["operations_running"] = False
    if field == "missing_journal":
        monkeypatch.delenv("QT_NATIVE_LIFECYCLE_ROOT")
    assert rs.verify("local", False, startup=True) == 0
    assert rs.verify("local", False) == 1


@pytest.mark.parametrize("kind", ["unknown", "unlocked", "failed", "overcap", "wrong_service"])
def test_no_false_ready(api, kind):
    if kind == "unknown":
        del api["paper-autopilot"]["live_lock_verified"]
    if kind == "unlocked":
        api["health"]["live_execution_authorized"] = True
    if kind == "failed":
        api["health"]["ok"] = False
    if kind == "overcap":
        api["daily-desk"]["lanes"]["EXPLORATION"]["cap_per_day"] = 9
    if kind == "wrong_service":
        api["health"]["service"] = "unrelated"
    assert rs.verify("local", False, startup=True) == 1


def test_session_missing_wins_over_cached_quote():
    candidate = dict(symbol="NIFTY", decision="PAPER_OPTION_CANDIDATE",
        selected_contract=dict(symbol="TESTCE", eligible=True, bid=99, ask=100),
        forward_evidence=dict(probability_claim_available=True, n=40))
    result = daily_desk.fno_view({"candidates":[candidate]}, session_ready=False)["index"][0]
    assert result["decision_state"] == "NO TRADE"
    assert not result["probability"]["available"]


def test_future_auth_evidence_rejected():
    now = datetime(2026, 12, 18, 10, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert not oh._auth_evidence_is_current({"finished_at": now.timestamp()+3600}, now)
    assert oh._auth_evidence_is_current({"finished_at": now.timestamp()-60}, now)


def test_default_capital_is_not_the_configured_book(api):
    api["daily-desk"]["capital"] = 100000
    assert rs.verify("local", False, startup=True) == 1


def test_inconsistent_broker_evidence(monkeypatch):
    from product import readiness
    monkeypatch.setattr(readiness, "kite_snapshot_id", lambda: "today")
    monkeypatch.setattr(oh, "_auth_evidence_is_current", lambda job: True)
    job = dict(status="SUCCEEDED", result_summary="NOT_AUTH_READY")
    monkeypatch.setattr(oh, "_cached_auth_job", lambda: job)
    assert not oh._broker_lane()["live_data_ready"]
    job.update(result_summary="AUTH_READY", error_code="TOKEN_MISSING")
    assert not oh._broker_lane()["live_data_ready"]
    job.update(error_code="")
    assert oh._broker_lane()["live_data_ready"]


@pytest.mark.parametrize("step", ["stop", "stack", "pending"])
def test_release_shell_never_reports_false_success(tmp_path, step):
    import os
    import shutil
    import subprocess
    from pathlib import Path
    # Isolate all host commands. No real service is started or stopped.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(Path(rs.__file__).with_name("quantterm_release.sh"), scripts)
    for name, cmd in {"uname":"echo Linux", "git":"echo test", "curl":"echo '{}'",
                      "python-stub":'case "$*" in *verify_quantterm_stack* ) exit 47;; esac\nexit 0'}.items():
        dest = tmp_path / name
        dest.write_text("#!/bin/bash\n" + cmd + "\n")
        dest.chmod(0o700)
    (scripts / "quantterm_stop.sh").write_text("exit 43" if step == "stop" else "exit 0")
    (scripts / "install_quantterm_host.sh").write_text("touch did-install")
    (scripts / "quantterm_start.sh").write_text("touch did-start")
    env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ["PATH"], PYTHON=str(tmp_path/"python-stub"))
    if step == "pending":
        (scripts / "release_state.py").write_text("def _load_host_env(): pass\n")
        (scripts / "__init__.py").touch()
        (tmp_path / "core").mkdir()
        (tmp_path / "core/__init__.py").touch()
        (tmp_path / "core/runtime_paths.py").write_text("from pathlib import Path\ndef logs_dir(): return Path.cwd()\n")
        (tmp_path / ".qt-restore-pending").touch()
        env["PYTHON"] = sys.executable
    proc = subprocess.run(["bash", "scripts/quantterm_release.sh", "start" if step == "pending" else "install"],
                          env=env, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert proc.returncode == {"stop":43, "stack":47, "pending":1}[step], proc.stderr
    assert "Startup passed" not in proc.stdout
    assert not (tmp_path / "did-start").exists()
    assert (tmp_path / "did-install").exists() == (step == "stack")


def test_host_backup_dir_setting_is_used_when_no_destination_is_given(storage, monkeypatch, tmp_path):
    logs, _ = storage
    ssd = tmp_path / "ssd-backups"
    monkeypatch.setattr(rs, "_load_host_env", lambda: None)
    monkeypatch.setenv("QT_RELEASE_BACKUP_DIR", str(ssd))
    assert rs.main(["backup"]) == 0
    (made,) = ssd.glob("release-*")
    assert json.loads((made / "manifest.json").read_text())["runtime_logs"] == str(logs.resolve())
    monkeypatch.delenv("QT_RELEASE_BACKUP_DIR")
    assert rs.main(["backup"]) == 0
    assert len(list((tmp_path / "backups").glob("release-*"))) == 1     # unset: the runtime's backups folder
