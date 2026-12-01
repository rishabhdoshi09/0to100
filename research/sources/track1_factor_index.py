"""Track 1 study (pre-registered: docs/research/track1_factor_index_study_prereg_2026-12-01.md).

NSE factor PRICE indices against the Nifty 500 PRICE index, from Upstox daily
candles. Descriptive decision support for D9 only: no QuantTerm signal is
evaluated and no candidate is selected.

**Measures** (as registered), for each index:
- annualised return difference and tracking error;
- monthly beta and alpha, with Newey–West SE;
- maximum drawdown, absolute and relative.

**Periods:**
- full history;
- the 2021-08 → 2025-12 window;
- the LIVE period, only when a verified launch date is supplied. Otherwise it
  is reported as "launch date unverified".
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from research.sources import upstox_history as H

BENCH = "NSE_INDEX|Nifty 500"
KEYS = ("NSE_INDEX|Nifty200Momentm30", "NSE_INDEX|Nifty500Momentm50", "NSE_INDEX|Nifty200 Value 30",
        "NSE_INDEX|Nifty500 Value 50", "NSE_INDEX|Nifty50 Value 20", "NSE_INDEX|NIFTY100 LowVol30",
        "NSE_INDEX|Nifty500 LowVol50", "NSE_INDEX|NIFTY500 MULTICAP", BENCH)
START = date(2005, 1, 1)
MAX_REQUESTS = 30


def chunks(end: date) -> list[H.Chunk]:
    out = []
    for k in KEYS:
        out += H.plan_chunks(k, "days", 1, START, end)
    return out


def monthly(rows: list[dict]) -> pd.Series:
    s = pd.Series({pd.Timestamp(r["date"]): r["close"] for r in rows if not r.get("conflict")}).sort_index()
    return s.resample("ME").last().pct_change().dropna()


def measures(idx: pd.Series, bench: pd.Series) -> dict:
    from research import harness
    j = pd.concat([idx.rename("i"), bench.rename("b")], axis=1).dropna()
    if len(j) < 12:
        return {"months": int(len(j)), "note": "too few months"}
    d = j["i"] - j["b"]
    X = np.column_stack([np.ones(len(j)), j["b"].to_numpy()])
    coef, *_ = np.linalg.lstsq(X, j["i"].to_numpy(), rcond=None)
    resid = j["i"].to_numpy() - X @ coef
    nw = harness.newey_west_mean(resid + coef[0])          # SE of the intercept via its residual series
    wealth_i, wealth_b = (1 + j["i"]).cumprod(), (1 + j["b"]).cumprod()
    dd = lambda w: float((w / w.cummax() - 1).min())
    return {"months": int(len(j)), "first": str(j.index[0].date()), "last": str(j.index[-1].date()),
            "ann_return_diff": float((1 + j["i"]).prod() ** (12 / len(j)) - (1 + j["b"]).prod() ** (12 / len(j))),
            "tracking_error_ann": float(d.std(ddof=1) * np.sqrt(12)),
            "beta": float(coef[1]), "alpha_monthly": float(coef[0]), "alpha_nw": nw,
            "max_drawdown": dd(wealth_i), "bench_max_drawdown": dd(wealth_b),
            "relative_max_drawdown": dd(wealth_i / wealth_b)}


def analyse(store: H.Store, launch: dict[str, str] | None = None) -> dict:
    launch = launch or {}
    bench = monthly(H.assemble(store, BENCH)[0])
    out = {"benchmark": BENCH, "label": "DESCRIPTIVE (price indices; backfilled history is in-sample to index "
                                        "design); decision support for D9 only", "indices": {}}
    for k in KEYS:
        if k == BENCH:
            continue
        rows, conflicts = H.assemble(store, k)
        s = monthly(rows)
        entry = {"full": measures(s, bench), "conflicts": len(conflicts),
                 "window_2021_08_2025": measures(s["2021-08":"2025-12"], bench["2021-08":"2025-12"])}
        if k in launch:
            entry["live"] = measures(s[launch[k]:], bench[launch[k]:])
            entry["launch_date"] = launch[k]
        else:
            entry["live"] = "launch date unverified"
        out["indices"][k] = entry
    return out


def main(argv=None) -> int:
    import argparse
    from data import upstox_client as U
    ap = argparse.ArgumentParser(description="Track 1 factor-index study (pre-registered; descriptive)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--launch-json", default=None, help="verified launch dates {key: YYYY-MM-DD}")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser().resolve()
    if H.inside_checkout(root):
        print(json.dumps({"error": "ROOT_INSIDE_CHECKOUT"}))
        return 2
    store = H.Store(root)
    if not a.offline:
        client = U.UpstoxClient()
        rep = H.acquire(client, store, chunks(date.fromisoformat(a.end)), max_requests=MAX_REQUESTS)
        print(json.dumps({"acquire": rep}))
    launch = json.loads(Path(a.launch_json).read_text()) if a.launch_json else None
    res = analyse(store, launch)
    (root / "track1_report.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
