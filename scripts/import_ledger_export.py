#!/usr/bin/env python3
"""Import the other machine's DalalOS request-ledger export into the shared credit ledger.

    QT_DALALOS_LEDGER_ROOT=<ledger root> python3 scripts/import_ledger_export.py <dalalos_request_ledgers.tar.gz>

Requests and costs only: no market data is in the file and none is written. Prints the shared ledger's status.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    from data.credit_ledger import SharedLedger
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print(__doc__)
        return 2
    led = SharedLedger()
    led.root.mkdir(parents=True, exist_ok=True)
    report = led.import_export(args[0])
    print(json.dumps({"imported": report, "status": led.status()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
