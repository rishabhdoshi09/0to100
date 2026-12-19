"""Historical replay, stage 1: run the REAL production scanner as of each past session on held Upstox history.

    QT_RUNTIME_ROOT=/root/qt_replay PYTHONPATH=. python -m research.replay.scan_history --start 2017-02-01 --workers 6

For each session the in-memory bar store holds only bars dated on or before that session, so the scanner sees
exactly what it would have seen that evening. One parquet per month is written; a month already on disk is
skipped, so the job resumes. Output is HISTORICAL SIMULATION material: it is never paper-forward evidence.

Known differences from the live evening scan (stated in every report that uses this output):
- the universe is today's listed names plus the few delisted names Upstox still serves (survivorship);
- prices are Upstox's adjusted series; delivery share is absent (NaN), so delivery-based reasons never fire;
- a liquidity floor (20-session median turnover of Rs 1 crore) bounds the universe.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = ("symbol", "price", "score", "rsi", "volume_ratio", "entry", "stop", "target", "reward_risk", "chase_risk",
        "status", "verdict", "momentum_5d", "change_pct", "pivot_distance_pct", "breakout_conviction", "breakout_grade",
        "avg_vol20", "above_sma50", "above_sma200", "upside_pct", "downside_pct", "plan_complete", "edge_gated")
MIN_TURNOVER = 1e7
WINDOW = 300


def out_dir() -> Path:
    from research.alpha_lab import panel as P
    return P.cache_dir().parent / "replay" / "scans"


def _month_sessions(index: pd.DatetimeIndex, start: str, end: str) -> dict[str, list[pd.Timestamp]]:
    days = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    out: dict[str, list[pd.Timestamp]] = {}
    for d in days:
        out.setdefault(d.strftime("%Y-%m"), []).append(d)
    return out


def _scan_months(months: list[str], start: str, end: str) -> list[dict]:
    warnings.filterwarnings("ignore")
    os.environ.setdefault("QT_LOG_LEVEL", "WARNING")
    from data import egress_guard
    egress_guard.install()
    import data.bhavcopy_store as BS
    import scan.bulk_fetcher as BF
    from product import daily_desk
    from research.alpha_lab import panel as P
    from scan.market_scan_service import run_whole_market_scan

    F = P.load(end=end)
    sym = P.symbols()["symbol"]
    idx = F["close"].index
    liquid = ((F["close"] * F["volume"]).rolling(20, min_periods=15).median() >= MIN_TURNOVER)
    full = {}
    for k in F["close"].columns:
        df = pd.DataFrame({f: F[f][k] for f in P.FIELDS})
        df["deliv_per"] = np.nan
        df = df.reset_index().rename(columns={df.index.name or "index": "date"})
        df.columns = ["date"] + list(df.columns[1:])
        full[k] = df
    present = F["close"].notna().to_numpy()
    cols = list(F["close"].columns)
    by_month = _month_sessions(idx, start, end)
    BF._bhav_ok = True
    done = []
    for month in months:
        target = out_dir() / f"{month}.parquet"
        rows, t0 = [], time.perf_counter()
        for day in by_month.get(month, []):
            i = idx.get_loc(day)
            lo = max(0, i - WINDOW + 1)
            store = {}
            liq = liquid.iloc[i].to_numpy()
            for j, k in enumerate(cols):
                if not liq[j] or present[lo:i + 1, j].sum() < 200:
                    continue
                name = sym.get(k) or k
                df = full[k].iloc[lo:i + 1]
                store[name.upper()] = df[df["close"].notna()].reset_index(drop=True)
            BS._store = store
            BS._store_last_day = day.date()
            BS._store_sessions = WINDOW
            rep = run_whole_market_scan(universe_provider=lambda s=store: {x: x for x in s},
                                        prefetch_fn=lambda symbols, progress=None: len(symbols),
                                        fno_provider=lambda: set(), save=False)
            payload = dict(getattr(rep, "payload", {}) or {})
            for r in payload.get("records") or []:
                row = {k: r.get(k) for k in KEEP}
                row["date"] = day
                row["signals"] = "|".join(str(s) for s in (r.get("signals") or []))
                rank = daily_desk.exploration_rank(r)
                row["desk_eligible"] = bool(rank.get("eligible"))
                row["desk_score"] = float(rank.get("score") or 0.0)
                row["universe"] = len(store)
                rows.append(row)
        if rows:
            df = pd.DataFrame(rows)
            for c in ("chase_risk", "above_sma50", "above_sma200", "plan_complete", "edge_gated"):
                df[c] = df[c].fillna(False).astype(bool)
            for c in ("status", "verdict", "breakout_grade", "symbol", "signals"):
                df[c] = df[c].fillna("").astype(str)
            target.parent.mkdir(parents=True, exist_ok=True)
            import io
            from core.atomic_io import atomic_write_bytes
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            atomic_write_bytes(target, buf.getvalue())
        done.append({"month": month, "sessions": len(by_month.get(month, [])), "rows": len(rows),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(json.dumps(done[-1]), flush=True)
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-02-01")
    ap.add_argument("--end", default="2025-10-31")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = (os.environ.get("QT_RUNTIME_ROOT") or "").strip()
    here = os.path.realpath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    if not root or os.path.realpath(root).startswith(here + os.sep):
        raise SystemExit("QT_RUNTIME_ROOT must be an isolated replay runtime outside the checkout")
    from research.alpha_lab import panel as P
    idx = pd.read_parquet(P.cache_dir() / "close.parquet", columns=[]).index
    months = [m for m in _month_sessions(idx, a.start, a.end) if not (out_dir() / f"{m}.parquet").exists()]
    if not months:
        print("nothing to do")
        return 0
    parts = [months[i::a.workers] for i in range(a.workers)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(_scan_months, [p for p in parts if p], [a.start] * a.workers, [a.end] * a.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
