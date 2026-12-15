"""Owner switch: no NEW F&O paper entries; existing option positions stay managed.

Why this exists (owner, 15 Dec 2026): cash equity is the primary mandate and F&O
is secondary. The owner can suspend new F&O paper entries pending an audit,
while every open option position keeps its stop/target/EOD supervision. Before
this switch the deployed build had no such control:

* the owner pause (``new_entries_paused``) reaches only the equity PAPER_CYCLE
  (``research.autonomy.jobs._entry_reason``); ``operations.market_ops._run_fno``
  gates new option risk on the clock alone;
* ``QT_FO_DIRECTIONAL_ENABLED=0`` stops scheduling FNO_REFRESH altogether, which
  would also stop marking the open positions -- the opposite of what is wanted.

The switch is enforced at the single opener of F&O paper positions,
``product.fo_paper_runtime.run_fo_paper_cycle``, so every caller honours it.
Settlement and exit management never read it.

State lives in ``logs/product/fo_entry_suspension.json``. Fail-closed for NEW
entries only: a state file that exists but cannot be read counts as suspended.
``QT_FNO_NEW_ENTRIES=suspended`` (or 0/off/false/no) also suspends; the
environment can never lift a suspension recorded in the file.

Live trading is untouched: this module only removes paper entry permission.

CLI::

    python -m product.fo_entry_suspension status
    python -m product.fo_entry_suspension suspend --reason "F&O audit pending"
    python -m product.fo_entry_suspension resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "quantterm.fo-entry-suspension/1"
ENV = "QT_FNO_NEW_ENTRIES"
REASON_CODE = "FNO_NEW_ENTRIES_SUSPENDED"
_ENV_SUSPEND = {"suspended", "suspend", "0", "off", "false", "no"}
_HISTORY_KEEP = 50


def state_path() -> Path:
    from core.runtime_paths import logs_path

    return logs_path("product", "fo_entry_suspension.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _env_suspended() -> bool:
    return os.environ.get(ENV, "").strip().lower() in _ENV_SUSPEND


def read_state(path: str | Path | None = None) -> dict[str, Any]:
    """The current switch. Never raises.

    ``suspended`` is True when the file records a suspension, when the file
    exists but cannot be read, or when the environment asks for it.
    """
    target = Path(path) if path is not None else None
    try:
        target = target or state_path()
    except Exception as exc:  # runtime root itself unresolvable
        return {"suspended": True, "source": "unreadable", "reason": "",
                "since": "", "by": "", "detail": f"state path unavailable: {type(exc).__name__}",
                "reason_code": REASON_CODE}
    out: dict[str, Any] = {"suspended": False, "source": "none", "reason": "", "since": "",
                           "by": "", "detail": "", "reason_code": REASON_CODE,
                           "path": str(target)}
    try:
        exists = target.exists()
    except OSError as exc:
        exists, out["detail"] = True, f"state file not checkable: {type(exc).__name__}"
    if exists:
        try:
            body = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(body, dict) or body.get("schema") != SCHEMA:
                raise ValueError("unexpected schema")
            flag = body.get("suspended")
            if not isinstance(flag, bool):
                raise ValueError("'suspended' is not a boolean")
        except Exception as exc:
            out.update(suspended=True, source="unreadable",
                       detail=f"state file unreadable ({type(exc).__name__}: {str(exc)[:120]}); "
                              "new F&O entries stay suspended until it is fixed or rewritten")
            return out
        if flag:
            out.update(suspended=True, source="file", reason=str(body.get("reason") or ""),
                       since=str(body.get("since") or ""), by=str(body.get("by") or ""))
            return out
    if _env_suspended():
        out.update(suspended=True, source="env", reason=f"{ENV}={os.environ.get(ENV, '')}")
    return out


def _history(path: Path) -> list[dict[str, Any]]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        rows = body.get("history") if isinstance(body, dict) else None
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    except Exception:
        return []


def _write(body: dict[str, Any], path: Path) -> None:
    from core.atomic_io import atomic_write_text

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(body, indent=2, sort_keys=True) + "\n", durable=True)


def suspend(reason: str, *, by: str = "owner", path: str | Path | None = None) -> dict[str, Any]:
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("a reason is required to suspend new F&O paper entries")
    target = Path(path) if path is not None else state_path()
    when = _now()
    history = _history(target) + [{"action": "SUSPEND", "at": when, "by": by, "reason": reason}]
    _write({"schema": SCHEMA, "suspended": True, "reason": reason, "since": when, "by": by,
            "history": history[-_HISTORY_KEEP:]}, target)
    return read_state(target)


def resume(*, by: str = "owner", note: str = "", path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else state_path()
    when = _now()
    history = _history(target) + [{"action": "RESUME", "at": when, "by": by, "reason": note}]
    _write({"schema": SCHEMA, "suspended": False, "reason": "", "since": when, "by": by,
            "history": history[-_HISTORY_KEEP:]}, target)
    return read_state(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m product.fo_entry_suspension",
                                     description="Suspend or resume NEW F&O paper entries.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    s = sub.add_parser("suspend")
    s.add_argument("--reason", required=True)
    s.add_argument("--by", default="owner")
    r = sub.add_parser("resume")
    r.add_argument("--by", default="owner")
    r.add_argument("--note", default="")
    args = parser.parse_args(argv)
    if args.cmd == "suspend":
        result = suspend(args.reason, by=args.by)
    elif args.cmd == "resume":
        result = resume(by=args.by, note=args.note)
    else:
        result = read_state()
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.cmd == "resume" and result.get("suspended"):
        print(f"still suspended (source: {result.get('source')})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
