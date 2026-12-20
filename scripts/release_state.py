#!/usr/bin/env python3
"""Release helper: back up, restore and verify the QuantTerm paper and learning state.

    python scripts/release_state.py backup  [--to DIR]
    python scripts/release_state.py restore --from DIR --yes      (desk must be stopped)
    python scripts/release_state.py verify  [--telegram-test]      (API address: --api or QT_API_URL)

backup : every SQLite database under the runtime logs is copied with SQLite's online backup API and checked with
         integrity_check; JSON and JSONL state is copied byte for byte. A sha256 manifest records each file and
         the git commit. Large rebuildable caches (price stores, archives) are not paper state and are skipped.
restore: refuses while the API answers; verifies the manifest first, then replaces each file atomically.
verify : read-only checks of the running desk. Never places an order. --telegram-test sends ONE test message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import urllib.request
import urllib.error
import errno
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_BYTES = 300 * 1024 * 1024
SQLITE_SUFFIXES = {".db", ".sqlite3", ".sqlite"}
TEXT_SUFFIXES = {".json", ".jsonl"}
SKIP_DIRS = {"bhavcopy", "bhavcopy_cache", "archives", "snapshots", "backups", "cache", "__pycache__"}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _state_files(logs: Path):
    def fail(error):
        raise error
    for folder, dirs, names in os.walk(logs, onerror=fail):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        if any((Path(folder) / d).is_symlink() for d in dirs):
            raise ValueError("Linked state directory requires explicit backup review")
        for name in sorted(names):
            path = Path(folder) / name
            if path.suffix in SQLITE_SUFFIXES | TEXT_SUFFIXES:
                yield path


def _snapshot(src, out):
    if src.is_symlink() or not src.is_file():
        raise ValueError("Expected regular state file")
    if src.stat().st_size > MAX_BYTES:
        raise ValueError("State exceeds backup size limit, review before release")
    if src.suffix in SQLITE_SUFFIXES:
        with closing(sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as con:
            # Read the source through mmap so the backup's in-order page walk gets kernel read-ahead: on the
            # Mac's USB HDD runtime one 4 KB pread per page ran at ~0.3 MB/s, mmap at ~0.9 MB/s (20 Dec drill).
            con.execute("PRAGMA mmap_size=268435456")
            with closing(sqlite3.connect(out)) as bak:
                con.backup(bak)
                bak.execute("PRAGMA journal_mode=DELETE")
                if bak.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("SQLite integrity check failed")
    else:
        shutil.copy2(src, out)
        if _sha(src) != _sha(out):
            raise ValueError("Source changed during backup")


def backup(to: Path | None) -> int:
    from core.runtime_paths import logs_dir, runtime_root
    from core.atomic_io import atomic_write_text
    logs = logs_dir().resolve(strict=True)
    if (logs / ".qt-restore-pending").exists():
        raise ValueError("Pending restore, backup refused")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    dest = ((to or runtime_root() / "backups") / f"release-{stamp}").resolve()
    if logs in dest.parents or dest == logs:
        raise ValueError("Choose a destination outside logs")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    files, failed = [], []
    for src in _state_files(logs):
        rel = src.relative_to(logs)
        out = dest / "logs" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            _snapshot(src, out)
            files.append({"path": str(rel), "sha256": _sha(out), "bytes": out.stat().st_size})
        except Exception as exc:
            failed.append({"path": str(rel), "error": f"{type(exc).__name__}: {exc}"[:200]})
    if not files:
        failed.append({"path": ".", "error": "Empty backup cannot protect a release"})
    manifest = {"schema": "quantterm-release-backup/1", "created_utc": stamp, "git_sha": _git_sha(),
                "runtime_logs": str(logs), "files": files, "failed": failed}
    atomic_write_text(dest / "manifest.json", json.dumps(manifest, indent=1), durable=True)
    print(f"BACKUP {'OK' if not failed else 'INCOMPLETE'} files={len(files)} failed={len(failed)} dir={dest}")
    print(f"rollback: bash scripts/quantterm_release.sh rollback {dest}")
    for f in failed:
        print(f"  FAILED {f['path']}: {f['error']}")
    return 0 if not failed else 1


def _answers(api: str) -> bool:
    try:
        with urllib.request.urlopen(f"{api}/api/health", timeout=3):
            return True
    except urllib.error.URLError as exc:
        return getattr(exc.reason, "errno", None) != errno.ECONNREFUSED
    except Exception:
        return True


def backup_dir(src):
    if not (src / "manifest.json").is_file():
        inner = sorted(p for p in src.glob("release-*") if (p / "manifest.json").is_file())
        if not inner:
            raise ValueError("No release manifest")
        src = inner[-1]
    return src.resolve(strict=True)


def _validate(src, logs):
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "quantterm-release-backup/1" or manifest.get("failed") != []
            or not isinstance(manifest.get("git_sha"), str) or not manifest.get("files") or Path(manifest["runtime_logs"]).resolve() != logs):
        raise ValueError("Incomplete backup or wrong runtime")
    seen = set()
    for entry in manifest["files"]:
        name = entry["path"]
        rel = Path(name)
        if (name != str(rel) or rel.is_absolute() or ".." in rel.parts or name.casefold() in seen
                or rel.suffix not in SQLITE_SUFFIXES | TEXT_SUFFIXES):
            raise ValueError("Invalid or duplicate path")
        seen.add(name.casefold())
        source, target = src / "logs" / rel, logs / rel
        if (source.resolve(strict=True) != source or target.resolve() != target
                or (target.exists() and not target.is_file()) or source.stat().st_size != entry["bytes"]
                or _sha(source) != entry["sha256"]):
            raise ValueError("State path or checksum mismatch")
    return manifest


def restore(src: Path, yes: bool, api: str) -> int:
    from core.runtime_paths import logs_dir
    try:
        src = backup_dir(src)
        logs = logs_dir().resolve(strict=True)
        manifest = _validate(src, logs)
        if not yes:
            print(f"Verified {len(manifest['files'])} files. Restore requires --yes and stopped services.")
            return 0
        if _answers(api):
            raise ValueError("Cannot confirm stopped API")
        # Stage every replacement before touching any existing database or its sidecars.
        with tempfile.TemporaryDirectory(dir=logs, prefix=".qt-stage-") as tmp:
            for entry in manifest["files"]:
                rel = entry["path"]
                staged = Path(tmp) / rel
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / "logs" / rel, staged)
                if _sha(staged) != entry["sha256"]:
                    raise ValueError("Staged checksum mismatch")
            if _answers(api) or logs_dir().resolve(strict=True) != logs:
                raise ValueError("Desk restarted or runtime changed")
            marker = logs / ".qt-restore-pending"
            if marker.exists() and marker.read_text() != str(src):
                raise ValueError("Resume the previous interrupted restore first")
            from core.atomic_io import atomic_write_text
            atomic_write_text(marker, str(src), durable=True)
            for entry in manifest["files"]:
                target = logs / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.suffix in SQLITE_SUFFIXES:
                    for suffix in ("-wal", "-shm", "-journal"):
                        Path(str(target) + suffix).unlink(missing_ok=True)
                os.replace(Path(tmp) / entry["path"], target)
            marker.unlink()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        print(f"REFUSED restore: {exc}")
        return 2
    print(f"RESTORED files={len(manifest['files'])} git_sha={manifest['git_sha']}")
    return 0


def _get(api: str, path: str):
    with urllib.request.urlopen(f"{api}{path}", timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_host_env() -> None:
    """The desk reads its settings from the host .env; a plain shell does not. Read it here (never printed)."""
    path = Path(os.environ.get("QT_HOST_ENV_FILE") or ROOT / ".env")
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except OSError:
        pass


def _locked(payload):
    return (payload.get("live_lock_verified") is True and payload.get("live_locked") is True
            and payload.get("live_execution_authorized") is False)


def _current_scan(desk, health, data):
    history = health.get("history") or {}
    session = desk.get("session")
    return bool(session and desk.get("scan_available") is True
                and desk.get("day_state") in ("NO TRADE", "EXPLORATION", "VALIDATED")
                and health.get("lifecycle") == "READY" and history.get("provenance") == "OFFICIAL"
                and history.get("current") is True and data.get("history_current") is True
                and data.get("operations_running") is True and data.get("scan_saved") is True
                and session == history.get("expected_session") == history.get("available_session")
                == data["bhavcopy"]["expected_latest_completed_session"] == data["bhavcopy"]["available_session"])


def _quota(desk):
    lane = desk["lanes"]["EXPLORATION"]
    cap, used, left = (lane[k] for k in ("cap_per_day", "used_today", "remaining"))
    return (all(type(v) is int for v in (cap, used, left)) and 0 <= used <= cap <= 8
            and left == cap - used), f"used={used} cap={cap} remaining={left}"


def verify(api: str, telegram_test: bool, *, startup=False) -> int:
    _load_host_env()
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, type(exc).__name__
        checks.append((name, bool(ok), str(detail)))

    health = {}
    def api_health():
        health.update(_get(api, "/api/health"))
        return (health.get("service") == "quantterm-terminal-api" and health.get("ok") is True
                and health.get("lifecycle") in ("READY", "DEGRADED") and health.get("operational_ready") is True
                and _locked(health)), f"lifecycle={health.get('lifecycle')} verified_lock={_locked(health)}"
    check("API health", api_health)
    check("Paper execution interlock", lambda: (_locked(_get(api, "/api/paper-autopilot")),
                                                 "broker boundary must be verified and locked"))
    desk: dict = {}

    def _desk():
        desk.update(_get(api, "/api/daily-desk"))
        return desk.get("schema") == "daily-desk/1", f"day_state={desk.get('day_state')} session={desk.get('session') or '-'}"
    check("Daily desk", _desk)
    check("Live trading locked", lambda: (desk.get("live_trading") == "LOCKED", desk.get("live_trading")))
    check("Validated lane holds only registered strategies",
          lambda: (desk["lanes"]["VALIDATED"]["strategies"] == [], "empty: nothing has passed its test"))
    check("Paper account", lambda: (desk.get("capital") == 10_000_000,
                                     f"configured={desk.get('capital')} expected=10000000"))
    check("Exploration cap", lambda: _quota(desk))
    if not startup:
        check("Current official session", lambda: (_current_scan(desk, health, _get(api, "/api/data-readiness")),
                                                    f"scan={desk.get('session')} expected={(health.get('history') or {}).get('expected_session')}"))
    check("No probability without evidence on exploration cards",
          lambda: (all(not c["probability"]["available"] and not c["expectancy"]["available"]
                       for c in desk["top_five"]["cards"] if c["lane"] == "EXPLORATION"),
                   f"{len(desk['top_five']['cards'])} card(s)"))
    check("Scorecard readable", lambda: (desk["scorecard"].get("schema") == "selection-scorecard/1",
                                         f"frozen_sessions={desk['scorecard'].get('frozen_sessions')}"))

    def _telegram():
        from alerts.telegram_alerts import AlertEngine
        engine = AlertEngine()
        if not engine.is_configured():
            return False, "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set on this host"
        if telegram_test:
            sent = bool(engine.send_test())
            return sent, "one test message sent" if sent else "test delivery failed"
        return True, "configured (run with --telegram-test to send one test message)"
    check("Telegram", _telegram)

    if not startup:
        check("Confirmed previous close (new entries)", lambda: (
            (desk.get("data_quality") or {}).get("confirmed", True) is True,
            f"level={(desk.get('data_quality') or {}).get('level', 'OFFICIAL')} "
            "(provisional = preliminary rankings; finalized after 09:20 IST)"))
        check("Zerodha auth and snapshot", lambda: (desk["fno"]["session_ready"] is True,
                                                    "requires current auth check and a broker snapshot"))

    def _futures():
        lim = desk["fno"]["futures_limits"]
        ok = (lim["margin_per_underlying_pct"], lim["notional_per_underlying_pct"], lim["gross_fno_notional_pct"]) == (10, 25, 50)
        return ok, "margin 10% / notional 25% per index, gross F&O notional 50%; unverified margin = shadow simulation"
    check("Index futures limits", _futures)

    def _research():
        root = os.environ.get("QT_NATIVE_LIFECYCLE_ROOT", "").strip()
        journal = Path(root) / "actions.jsonl" if root else None
        if not journal or not journal.exists():
            return False, "Research journal missing. Check QT_NATIVE_LIFECYCLE_ROOT."
        age_h = (datetime.now(timezone.utc).timestamp() - journal.stat().st_mtime) / 3600.0
        return 0 <= age_h < 80 and journal.stat().st_size > 0, f"last research action {age_h:.0f}h ago" + ("" if age_h < 80 else " — NOTE: stale, check the research supervisor")
    if not startup:
        check("Overnight research journal", _research)

    width = max(len(n) for n, _, _ in checks)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")
    failed = [n for n, ok, _ in checks if not ok]
    mode = "STARTUP ONLY" if startup else "DAILY PAPER CHECK"
    print(f"{mode} VERIFY {'OK' if not failed else 'FAILED'} passed={len(checks) - len(failed)} failed={len(failed)} git_sha={_git_sha()[:12]}")
    return 0 if not failed else 1


def _host_backup_dir() -> Path | None:
    """Host setting QT_RELEASE_BACKUP_DIR (from the host .env): where release backups go when --to is not given.

    On the Mac the runtime lives on a USB HDD sparsebundle (~20 random IOPS): a 2.25 GB backup with its SQLite
    integrity checks onto that volume takes hours with the desk stopped. An internal-SSD folder is fast and
    keeps the copy off the drive whose loss it protects against. Unset: the runtime's backups folder."""
    raw = os.environ.get("QT_RELEASE_BACKUP_DIR", "").strip()
    return Path(raw).expanduser() if raw else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--to", type=Path)
    r = sub.add_parser("restore")
    r.add_argument("--from", dest="src", type=Path, required=True)
    r.add_argument("--yes", action="store_true")
    r.add_argument("--api", default=os.environ.get("QT_API_URL", "http://127.0.0.1:8765"))
    v = sub.add_parser("verify")
    v.add_argument("--api", default=os.environ.get("QT_API_URL", "http://127.0.0.1:8765"))
    v.add_argument("--startup", action="store_true")
    v.add_argument("--telegram-test", action="store_true")
    args = ap.parse_args(argv)
    _load_host_env()
    if args.cmd == "backup":
        return backup(args.to or _host_backup_dir())
    if args.cmd == "restore":
        return restore(args.src, args.yes, args.api)
    return verify(args.api.rstrip("/"), args.telegram_test, startup=args.startup)


if __name__ == "__main__":
    raise SystemExit(main())
