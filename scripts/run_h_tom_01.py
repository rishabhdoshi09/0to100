"""Run H-TOM-01 once on permitted Upstox index history.  PYTHONPATH=. python scripts/run_h_tom_01.py"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone


def main() -> int:
    from core.runtime_paths import runtime_root
    from data import egress_guard
    from data.upstox_client import UpstoxClient, load_token
    from research import trend_exposure as TE
    from research import turn_of_month as TOM

    egress_guard.install()
    if not load_token():
        print("BLOCKED: UPSTOX_ANALYTICS_TOKEN is not configured", file=sys.stderr)
        return 2
    out = runtime_root() / "research" / "h_tom_01"
    if (out / "result.json").exists():
        print("REFUSING: H-TOM-01 already ran; the holdout look is spent", file=sys.stderr)
        return 3
    client = UpstoxClient()
    n50 = TE.fetch_index(client, "NSE_INDEX|Nifty 50", out / "raw")
    n500 = TE.fetch_index(client, "NSE_INDEX|Nifty 500", out / "raw")
    rep = {"run_utc": datetime.now(timezone.utc).isoformat(), "evidence_class": "HISTORICAL_RESEARCH",
           "primary_nifty50": TOM.evaluate(n50), "replication_nifty500": TOM.evaluate(n500)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k]["status"] for k in ("primary_nifty50", "replication_nifty500")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
