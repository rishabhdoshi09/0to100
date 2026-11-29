"""Operate the research-only EOD prospective collector.

    python -m research.prospective init   --root R --start YYYY-MM-DD [--history-dir DIR]
    python -m research.prospective tick   --root R          # one idempotent unit of work
    python -m research.prospective status --root R
    python -m research.prospective verify --root R          # re-hash chain and bindings
    python -m research.prospective backup --root R --dest D # copy-only, digest-verified

Scheduling is launchd (one short tick every 15 minutes); see
deploy/launchd/com.quantterm.research.prospective.plist and docs/takeover/.
The tick never contacts a broker and never touches production stores.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from research.prospective import collector as c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m research.prospective")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("init", "tick", "status", "verify", "backup"):
        sp = sub.add_parser(name)
        sp.add_argument("--root", required=True)
        sp.add_argument("--ephemeral-test", action="store_true",
                        help="allow a /tmp root; receipts are labelled as a test")
        if name == "init":
            sp.add_argument("--start", required=True)
            sp.add_argument("--history-dir")
        if name == "tick":
            sp.add_argument("--min-free-gib", type=float, default=2.0)
        if name == "backup":
            sp.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "init":
        out = c.init(a.root, start=date.fromisoformat(a.start), history_dir=a.history_dir,
                     ephemeral_test=a.ephemeral_test)
    elif a.cmd == "tick":
        out = c.tick(a.root, ephemeral_test=a.ephemeral_test, min_free_bytes=int(a.min_free_gib * 1024**3))
    elif a.cmd == "status":
        root = c.check_root(Path(a.root), ephemeral_test=a.ephemeral_test)
        f = root / "status.json"
        out = json.loads(f.read_text()) if f.exists() else c.summarize(c.Store(root))
    elif a.cmd == "verify":
        out = c.verify(a.root)
    else:
        out = c.backup(a.root, a.dest)
    print(json.dumps(out, indent=1, default=str))
    if a.cmd == "verify" and not out["ok"]:
        return 3
    if a.cmd == "tick" and out.get("errors"):
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
