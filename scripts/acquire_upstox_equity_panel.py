"""Resumable acquisition of the permitted Upstox NSE equity daily panel (research use, provenance kept).

    QT_UPSTOX_BULK_ROOT=/root/qt_upstox PYTHONPATH=. python scripts/acquire_upstox_equity_panel.py [--max N]

Universe: every NSE_EQ / EQ row in today's instrument master **plus** the suspended-instrument file's
EQ rows (recent delistings), so the survivorship gap is measured, not assumed. Window 2016-01-01 →
2025-10-31 (reserve boundary). Re-running resumes from the manifest; completed windows are never refetched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

START, END = date(2016, 1, 1), date(2025, 10, 31)   # one decade window per key


def _eq(row: dict) -> bool:
    return row.get("segment") == "NSE_EQ" and row.get("instrument_type") == "EQ"


def main() -> int:
    from data import egress_guard
    from data.upstox_client import UpstoxClient, load_token
    from research.sources import upstox_history as UH

    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=6000)
    a = ap.parse_args()
    egress_guard.install()
    root = Path(os.environ["QT_UPSTOX_BULK_ROOT"])
    if not load_token():
        print("BLOCKED: UPSTOX_ANALYTICS_TOKEN missing", file=sys.stderr)
        return 2
    client = UpstoxClient()
    uni_path = root / "universe.json"
    if uni_path.exists():
        universe = json.loads(uni_path.read_text())
    else:
        live, _ = client.instrument_file("NSE.json.gz", keep=_eq)
        susp, _ = client.instrument_file("suspended-instrument.json.gz", keep=_eq)
        universe = {"as_of": date.today().isoformat(), "live": [
            {k: r.get(k) for k in ("instrument_key", "trading_symbol", "isin", "name")} for r in live],
            "suspended": [{k: r.get(k) for k in ("instrument_key", "trading_symbol", "isin", "name")} for r in susp]}
        root.mkdir(parents=True, exist_ok=True)
        uni_path.write_text(json.dumps(universe))
    live = sorted({r["instrument_key"] for r in universe["live"] if r.get("instrument_key")})
    keys = live + sorted({r["instrument_key"] for r in universe["suspended"] if r.get("instrument_key")} - set(live))
    chunks = [c for k in keys for c in UH.plan_chunks(k, "days", 1, START, END)]
    store = UH.Store(root)
    rep = UH.acquire(client, store, chunks, max_requests=a.max, allow_bulk=True)
    rep["keys"] = len(keys)
    rep["live"], rep["suspended"] = len(universe["live"]), len(universe["suspended"])
    print(json.dumps(rep, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
