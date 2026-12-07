"""Run H-SR-01 once on permitted Upstox sector-index history.

    PYTHONPATH=. python scripts/run_h_sr_01.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone


def main() -> int:
    import pandas as pd

    from core.runtime_paths import runtime_root
    from data import egress_guard
    from data.upstox_client import UpstoxClient, UpstoxError, load_token
    from research import sector_rotation as SR
    from research import trend_exposure as TE

    egress_guard.install()
    if not load_token():
        print("BLOCKED: UPSTOX_ANALYTICS_TOKEN is not configured", file=sys.stderr)
        return 2
    out = runtime_root() / "research" / "h_sr_01"
    if (out / "result.json").exists():
        print("REFUSING: H-SR-01 already ran; the holdout look is spent", file=sys.stderr)
        return 3
    client, raw = UpstoxClient(), out / "raw"
    series, missing = {}, {}
    for name in SR.SECTORS:
        try:
            s = TE.fetch_index(client, f"NSE_INDEX|{name}", raw)
        except UpstoxError as exc:
            missing[name] = str(getattr(exc, "code", "") or exc)[:80]
            continue
        if len(s):
            series[name] = s
        else:
            missing[name] = "NO_ROWS"
    bench = TE.fetch_index(client, "NSE_INDEX|Nifty 500", out / "raw")
    closes = pd.DataFrame(series)
    rep = SR.evaluate(closes, benchmark=bench)
    rep.update(run_utc=datetime.now(timezone.utc).isoformat(), evidence_class="HISTORICAL_RESEARCH",
               not_served=missing, coverage={k: [str(v.index.min().date()), str(v.index.max().date()), int(len(v))]
                                             for k, v in series.items()},
               integrity_issues_recorded={k: len(v) for k, v in TE.ISSUES.items()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({F: v.get("status") for F, v in rep.get("variants", {}).items()} or rep.get("status")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
