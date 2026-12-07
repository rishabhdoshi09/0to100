"""Reproducible scan benchmark on an isolated synthetic fixture runtime (never product evidence).

Usage (fixture must be seeded first with scripts/seed_replay_store.py, outside the checkout):
    QT_RUNTIME_ROOT=/root/qt_bench PYTHONPATH=. python scripts/bench_scan.py --symbols 2000 --profile
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import statistics
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    if not (os.environ.get("QT_RUNTIME_ROOT") or "").strip():
        raise SystemExit("QT_RUNTIME_ROOT (isolated synthetic fixture) is required")
    from data import egress_guard

    egress_guard.install()
    from data import bhavcopy_store as BS
    from scan.market_scan_service import run_whole_market_scan

    t0 = time.perf_counter()
    built = BS.build_from_local()
    build_s = time.perf_counter() - t0
    syms = sorted(BS.store_symbols())[: a.symbols]
    if not syms:
        raise SystemExit("fixture store is empty: seed it with scripts/seed_replay_store.py first")
    universe = lambda: {s: s for s in syms}  # noqa: E731
    times, rep = [], None
    prof = cProfile.Profile() if a.profile else None
    for _ in range(a.repeat):
        t = time.perf_counter()
        if prof:
            prof.enable()
        rep = run_whole_market_scan(universe_provider=universe, save=False)
        if prof:
            prof.disable()
        times.append(time.perf_counter() - t)
    out = {"evidence_class": "TEST_FIXTURE", "symbols_requested": a.symbols,
           "status": getattr(rep, "status", None), "error": getattr(rep, "error_code", None),
           "scanned": getattr(rep, "scanned", None) or getattr(rep, "total", None),
           "store_build_s": round(build_s, 2), "store_symbols": built,
           "median_s": statistics.median(times), "max_s": max(times), "runs": len(times)}
    print(json.dumps(out, default=str))
    if prof:
        pstats.Stats(prof).sort_stats("cumulative").print_stats(25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
