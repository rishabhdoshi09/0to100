"""Run H-TS-01 on permitted Upstox index history (one run; the holdout is opened at most once).

    PYTHONPATH=. python scripts/run_h_ts_01.py
Writes raw responses + provenance and the result JSON under the runtime root (outside the checkout).
Refuses to run twice: a second holdout look would spend the look budget.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone


def main() -> int:
    from core.runtime_paths import runtime_root
    from data import egress_guard
    from data.upstox_client import UpstoxClient, load_token
    from research import trend_exposure as TE

    egress_guard.install()
    if not load_token():
        print("BLOCKED: UPSTOX_ANALYTICS_TOKEN is not configured", file=sys.stderr)
        return 2
    out_dir = runtime_root() / "research" / "h_ts_01"
    result_path = out_dir / "result.json"
    if result_path.exists() and "--force-replication-only" not in sys.argv:
        print(f"REFUSING: H-TS-01 already ran ({result_path}); the holdout look is spent", file=sys.stderr)
        return 3
    client = UpstoxClient()
    raw = out_dir / "raw"
    series = {k: TE.fetch_index(client, k, raw) for k in ("NSE_INDEX|Nifty 500", "NSE_INDEX|Nifty 50")}
    report = {"run_utc": datetime.now(timezone.utc).isoformat(), "evidence_class": "HISTORICAL_RESEARCH",
              "coverage": {k: {"sessions": int(len(s)), "first": str(s.index.min().date()) if len(s) else None,
                               "last": str(s.index.max().date()) if len(s) else None} for k, s in series.items()}}
    report["integrity_issues_recorded"] = {k: {"count": len(v), "sample": v[:5]} for k, v in TE.ISSUES.items()}
    report["primary_nifty500"] = TE.evaluate(series["NSE_INDEX|Nifty 500"])
    # replication is descriptive: it never changes the verdict
    report["replication_nifty50"] = TE.evaluate(series["NSE_INDEX|Nifty 50"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: {L: v.get("status") for L, v in report[k]["variants"].items()}
                      for k in ("primary_nifty500", "replication_nifty50")}))
    print(f"result: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
