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
    for path in sorted(logs.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(logs).parts):
            continue
        if path.suffix in SQLITE_SUFFIXES | TEXT_SUFFIXES and path.stat().st_size <= MAX_BYTES:
            yield path


def backup(to: Path | None) -> int:
    from core.runtime_paths import logs_dir, runtime_root
    logs = logs_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest = (to or runtime_root() / "backups") / f"release-{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    files, failed = [], []
    for src in _state_files(logs):
        rel = src.relative_to(logs)
        out = dest / "logs" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src.suffix in SQLITE_SUFFIXES:
                con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
                bak = sqlite3.connect(out)
                with bak:
                    con.backup(bak)
                check = bak.execute("PRAGMA integrity_check").fetchone()[0]
                bak.close()
                con.close()
                if check != "ok":
                    raise RuntimeError(f"integrity_check: {check}")
            else:
                shutil.copy2(src, out)
            files.append({"path": str(rel), "sha256": _sha(out), "bytes": out.stat().st_size})
        except Exception as exc:
            failed.append({"path": str(rel), "error": f"{type(exc).__name__}: {exc}"[:200]})
    manifest = {"schema": "quantterm-release-backup/1", "created_utc": stamp, "git_sha": _git_sha(),
                "runtime_logs": str(logs), "files": files, "failed": failed}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"BACKUP {'OK' if not failed else 'INCOMPLETE'} files={len(files)} failed={len(failed)} dir={dest}")
    print(f"rollback: bash scripts/quantterm_release.sh rollback {dest}")
    for f in failed:
        print(f"  FAILED {f['path']}: {f['error']}")
    return 0 if not failed else 1


def _answers(api: str) -> bool:
    try:
        urllib.request.urlopen(f"{api}/api/health", timeout=3)
        return True
    except Exception:
        return False


def restore(src: Path, yes: bool, api: str) -> int:
    from core.runtime_paths import logs_dir
    if not (src / "manifest.json").exists():
        inner = sorted(p for p in src.glob("release-*") if (p / "manifest.json").exists())
        if not inner:
            print(f"REFUSED: no backup manifest in {src}. Pass the release-... folder printed by the backup command.")
            return 2
        src = inner[-1]
        print(f"using the newest backup in that folder: {src}")
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if _answers(api):
        print("REFUSED: the desk API is answering. Stop the desk first (bash scripts/quantterm_stop.sh).")
        return 2
    bad = [f["path"] for f in manifest["files"] if _sha(src / "logs" / f["path"]) != f["sha256"]]
    if bad or manifest.get("failed"):
        print(f"REFUSED: backup is not intact (mismatched={len(bad)} failed_at_backup={len(manifest.get('failed') or [])}).")
        return 2
    if not yes:
        print(f"Would restore {len(manifest['files'])} files from commit {manifest['git_sha'][:12]}. Re-run with --yes.")
        return 0
    logs = logs_dir()
    for f in manifest["files"]:
        target = logs / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f"{target.name}.restore-{os.getpid()}")
        shutil.copy2(src / "logs" / f["path"], staged)
        for suffix in ("-wal", "-shm"):
            Path(str(target) + suffix).unlink(missing_ok=True)
        os.replace(staged, target)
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


def verify(api: str, telegram_test: bool) -> int:
    _load_host_env()
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"[:160]
        checks.append((name, bool(ok), str(detail)))

    check("API health", lambda: (True, str(_get(api, "/api/health").get("status", "ok"))))
    desk: dict = {}

    def _desk():
        desk.update(_get(api, "/api/daily-desk"))
        return desk.get("schema") == "daily-desk/1", f"day_state={desk.get('day_state')} session={desk.get('session') or '-'}"
    check("Daily desk", _desk)
    check("Live trading locked", lambda: (desk.get("live_trading") == "LOCKED", desk.get("live_trading")))
    check("Validated lane holds only registered strategies",
          lambda: (desk["lanes"]["VALIDATED"]["strategies"] == [], "empty: nothing has passed its test"))
    check("Exploration cap", lambda: (0 <= int(desk["lanes"]["EXPLORATION"]["cap_per_day"]) <= 8,
                                      f"{desk['lanes']['EXPLORATION']['cap_per_day']} a day"))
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
            return bool(engine.send_test()), "one test message sent"
        return True, "configured (run with --telegram-test to send one test message)"
    check("Telegram", _telegram)

    def _zerodha():
        token = bool(os.environ.get("KITE_ACCESS_TOKEN", "").strip())
        return True, "session token present" if token else "no session today: log in from the desk (paper entries and F&O quotes wait for it)"
    check("Zerodha session", _zerodha)

    def _futures():
        lim = desk["fno"]["futures_limits"]
        ok = (lim["margin_per_underlying_pct"], lim["notional_per_underlying_pct"], lim["gross_fno_notional_pct"]) == (10, 25, 50)
        return ok, "margin 10% / notional 25% per index, gross F&O notional 50%; unverified margin = shadow simulation"
    check("Index futures limits", _futures)

    def _research():
        root = os.environ.get("QT_NATIVE_LIFECYCLE_ROOT", "").strip()
        journal = Path(root) / "actions.jsonl" if root else None
        if not journal or not journal.exists():
            return True, "NOTE: research journal not found (set QT_NATIVE_LIFECYCLE_ROOT); overnight research not confirmed"
        age_h = (datetime.now(timezone.utc).timestamp() - journal.stat().st_mtime) / 3600.0
        return True, f"last research action {age_h:.0f}h ago" + ("" if age_h < 80 else " — NOTE: stale, check the research supervisor")
    check("Overnight research journal", _research)

    width = max(len(n) for n, _, _ in checks)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")
    failed = [n for n, ok, _ in checks if not ok]
    print(f"VERIFY {'OK' if not failed else 'FAILED'} passed={len(checks) - len(failed)} failed={len(failed)} git_sha={_git_sha()[:12]}")
    return 0 if not failed else 1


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
    v.add_argument("--telegram-test", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "backup":
        return backup(args.to)
    if args.cmd == "restore":
        return restore(args.src, args.yes, args.api)
    return verify(args.api.rstrip("/"), args.telegram_test)


if __name__ == "__main__":
    raise SystemExit(main())
