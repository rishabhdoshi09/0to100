"""Dashboard API latency benchmark: median / p95 / max per read endpoint against a running API.

    python scripts/bench_api.py --base http://127.0.0.1:8001 --n 15 --out docs/e3/bench_api.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

ENDPOINTS = (
    "/api/health", "/api/dashboard", "/api/radar-home", "/api/recommendations-workspace",
    "/api/command-center-workspace", "/api/operations", "/api/product-readiness",
    "/api/system-health-contract", "/api/research-status", "/api/research-director",
    "/api/learning-dashboard", "/api/forward-evidence", "/api/evolution-lab", "/api/forward-soak",
    "/api/autonomous-learning", "/api/decision-journal", "/api/decision-simulation-gate",
    "/api/strategy-catalog", "/api/scan-audit", "/api/watchlist", "/api/access",
    "/api/market-reports-workspace", "/api/paper-autopilot", "/api/desk-pipeline",
)


def _get(url: str, timeout: float) -> tuple[int, float]:
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception:
        code = 0
    return code, time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for ep in ENDPOINTS:
        _get(a.base + ep, a.timeout)                       # warm the cache once (cached-read target)
        samples, codes = [], set()
        for _ in range(a.n):
            c, s = _get(a.base + ep, a.timeout)
            samples.append(s)
            codes.add(c)
        samples.sort()
        rows.append({"endpoint": ep, "codes": sorted(codes), "median_ms": round(statistics.median(samples) * 1e3, 1),
                     "p95_ms": round(samples[max(0, int(0.95 * len(samples)) - 1)] * 1e3, 1),
                     "max_ms": round(samples[-1] * 1e3, 1),
                     "under_1s": samples[-1] < 1.0})
    for r in rows:
        print(f"{r['endpoint']:<36} {str(r['codes']):<8} med {r['median_ms']:>8} p95 {r['p95_ms']:>8} max {r['max_ms']:>8}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"base": a.base, "n": a.n, "rows": rows}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
