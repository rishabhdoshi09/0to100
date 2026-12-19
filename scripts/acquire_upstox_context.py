"""Resumable acquisition of permitted Upstox context history (free; research use; provenance kept).

    QT_UPSTOX_BULK_ROOT=/root/qt_upstox_ctx PYTHONPATH=. python scripts/acquire_upstox_context.py indices
    QT_UPSTOX_BULK_ROOT=/root/qt_upstox_intraday PYTHONPATH=. python scripts/acquire_upstox_context.py intraday --names 150

indices : daily bars of every NSE index Upstox lists (broad, sector, strategy, India VIX), 2012-01-01 -> 2025-10-31.
intraday: 30-minute bars, 2022-01-03 -> 2025-10-31 (Upstox serves intraday history from January 2022), for the
          Nifty 50 and Nifty Bank indices and the most liquid of TODAY'S F&O underlyings. The underlying list is
          today's, so names that left F&O before today are missing (stated in the coverage report).
Both stop at the reserve boundary. Each store is separate from the equity panel store, so the equity loaders
never see an index or an intraday series. Re-running resumes; completed windows are never requested again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

END = date(2025, 10, 31)
INTRADAY_START = date(2022, 1, 3)
INTRADAY_INTERVAL = 30


def main() -> int:
    from data import egress_guard
    from data.upstox_client import UpstoxClient, load_token
    from research.sources import upstox_history as UH

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("indices", "intraday"))
    ap.add_argument("--names", type=int, default=150)
    ap.add_argument("--max", type=int, default=6000)
    a = ap.parse_args()
    egress_guard.install()
    root = Path(os.environ["QT_UPSTOX_BULK_ROOT"])
    if not load_token():
        print("BLOCKED: UPSTOX_ANALYTICS_TOKEN missing", file=sys.stderr)
        return 2
    client = UpstoxClient()
    root.mkdir(parents=True, exist_ok=True)
    uni = root / "universe.json"
    if a.mode == "indices":
        if uni.exists():
            keys = json.loads(uni.read_text())["keys"]
        else:
            rows, _ = client.instrument_file("NSE.json.gz", keep=lambda r: r.get("segment") == "NSE_INDEX")
            keys = sorted({r["instrument_key"] for r in rows if "BHARATBOND" not in r["instrument_key"]})
            uni.write_text(json.dumps({"as_of": date.today().isoformat(), "keys": keys}))
        ref = [UH.REFERENCE_KEY] if UH.REFERENCE_KEY in keys else []
        keys = ref + [k for k in keys if k not in ref]                    # reference first: it settles the others
        chunks = [c for k in keys for c in UH.plan_chunks(k, "days", 1, date(2012, 1, 1), END)]
    else:
        if uni.exists():
            keys = json.loads(uni.read_text())["keys"]
        else:
            fo, _ = client.instrument_file("NSE.json.gz", keep=lambda r: r.get("segment") == "NSE_FO"
                                           and r.get("instrument_type") == "FUT" and r.get("underlying_type") == "EQUITY")
            under = sorted({r["underlying_key"] for r in fo if r.get("underlying_key")})
            ranked = _rank_by_turnover(under)[: a.names]
            keys = [UH.REFERENCE_KEY, "NSE_INDEX|Nifty Bank"] + ranked
            uni.write_text(json.dumps({"as_of": date.today().isoformat(), "keys": keys, "fo_underlyings_today": len(under),
                                       "ranked_by": "median close x volume, 2021 (before the intraday window)"}))
        chunks = [c for k in keys for c in UH.plan_chunks(k, "minutes", INTRADAY_INTERVAL, INTRADAY_START, END)]
    store = UH.Store(root)
    rep = UH.acquire(client, store, chunks, max_requests=a.max, allow_bulk=True)
    rep["keys"] = len(keys)
    print(json.dumps(rep, default=str))
    return 0


def _rank_by_turnover(keys: list[str]) -> list[str]:
    """Most liquid first, measured on 2021 only (before the intraday window), from the held equity panel."""
    from research.alpha_lab import panel as P
    frames = P.load(end="2021-12-31")
    tv = (frames["close"] * frames["volume"]).loc["2021-01-01":"2021-12-31"].median()
    held = [k for k in keys if k in tv.index and tv[k] == tv[k]]
    return sorted(held, key=lambda k: -tv[k])


if __name__ == "__main__":
    raise SystemExit(main())
