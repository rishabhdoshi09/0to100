#!/usr/bin/env python3
"""Incremental usefulness of each price/volume context factor. DESCRIPTIVE, development window only.

    QT_UPSTOX_BULK_ROOT=/root/qt_upstox PYTHONPATH=. python scripts/factor_usefulness.py

Window: 2018-01..2021-12 (the H-XS-E3-01 development window, already used for development; the 2022-2025
confirmation window and the reserved holdout are not read for outcomes). Monthly decisions, next-open entry,
the H-XS label. For each factor: the mean monthly rank IC alone, and the IC of what is left after removing the
other nine factors (cross-sectional least squares each month). Ten factors are tested, so a factor is a LEAD only
if its incremental |t| clears the Bonferroni bar. This is a diagnostic: it promotes nothing.
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = {"f1": "Momentum 12-1 months", "f2": "Momentum 6-1 months", "f3": "1-month reversal", "f4": "Nearness to 52-week high",
         "f5": "Low volatility (60 sessions)", "f6": "Residual momentum (beta-adjusted)", "f7": "Illiquidity (low turnover)",
         "f8": "Overnight return (60 sessions)", "f9": "Share of up days (126 sessions)", "f10": "Momentum 3 months"}
UNMEASURED = [
    {"factor": "Delivery share", "status": "DATA UNAVAILABLE", "note": "No delivery data on any permitted source."},
    {"factor": "Derivatives positioning", "status": "DATA UNAVAILABLE", "note": "No permitted history of open interest; collected forward only."},
    {"factor": "Market regime", "status": "NOT MEASURED", "note": "Market-level factor; index trend exposure failed its registered test (H-TS-01)."},
    {"factor": "Breadth", "status": "NOT MEASURED", "note": "Market-level factor; no registered test yet."},
    {"factor": "Sector strength", "status": "ADDS NOTHING", "note": "Sector rotation failed its registered test (H-SR-01)."},
    {"factor": "Fundamentals", "status": "DEFERRED", "note": "No permitted point-in-time source in this release."},
]
BONFERRONI_T = 2.81            # two-sided 5% over 10 tests


def _t(x) -> tuple[float, float, int]:
    n = len(x)
    mean = sum(x) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in x) / (n - 1))
    return mean, (mean / (sd / math.sqrt(n)) if sd > 0 else 0.0), n


def main() -> int:
    import numpy as np

    from research import xs_rank as X
    from scripts.run_h_xs_e3_01 import load_panel
    root = Path(os.environ["QT_UPSTOX_BULK_ROOT"])
    frames, cov = load_panel(root)
    last_dev_outcome = X.DEV[1]
    frames = {k: v[v.index <= last_dev_outcome] for k, v in frames.items()}          # nothing after the dev window is read
    rows = X.build_rows(frames["open"], frames["high"], frames["close"], frames["volume"])
    rows = rows[(rows["date"] >= X.DEV[0]) & (rows["date"] <= X.DEV[1]) & ~rows["no_entry"]]
    alone = {f: [] for f in X.FEATURES}
    incr = {f: [] for f in X.FEATURES}
    for _, g in rows.groupby("date"):
        y = g["label_rank"].to_numpy()
        M = g[X.FEATURES].to_numpy()
        for j, f in enumerate(X.FEATURES):
            x = M[:, j]
            if x.std() == 0 or y.std() == 0:
                continue
            alone[f].append(float(np.corrcoef(x, y)[0, 1]))
            others = np.column_stack([np.delete(M, j, axis=1), np.ones(len(x))])
            resid = x - others @ np.linalg.lstsq(others, x, rcond=None)[0]
            if resid.std() > 0:
                incr[f].append(float(np.corrcoef(resid, y)[0, 1]))
    out = []
    for f in X.FEATURES:
        a_mean, a_t, n = _t(alone[f])
        i_mean, i_t, _ = _t(incr[f])
        status = "LEAD BEFORE COSTS, NOT CONFIRMED" if abs(i_t) >= BONFERRONI_T else "SUGGESTIVE, NOT PROVEN" if abs(i_t) >= 2.0 else "ADDS NOTHING"
        out.append({"factor": NAMES[f], "id": f, "months": n, "ic_alone": round(a_mean, 4), "t_alone": round(a_t, 2),
                    "ic_incremental": round(i_mean, 4), "t_incremental": round(i_t, 2), "status": status})
    out.sort(key=lambda r: -abs(r["t_incremental"]))
    result = {"schema": "factor-usefulness/1", "evidence_class": "DESCRIPTIVE · DEVELOPMENT WINDOW 2018-2021 · NOT A CONFIRMATION",
              "run_utc": datetime.now(timezone.utc).isoformat(), "window": [str(X.DEV[0])[:10], str(X.DEV[1])[:10]],
              "bonferroni_t": BONFERRONI_T, "coverage": cov, "decisions": int(rows["date"].nunique()), "rows": int(len(rows)),
              "factors": out, "unmeasured": UNMEASURED,
              "note": "Sign follows each factor's definition. A factor marked LEAD cleared the 10-test bar on the development window only; it is a lead for a registered forward test, "
                      "not a validated signal."}
    (root / "factor_usefulness").mkdir(exist_ok=True)
    (root / "factor_usefulness" / "result.json").write_text(json.dumps(result, indent=1))
    (ROOT / "docs" / "research" / "factor_usefulness_2026-12.json").write_text(json.dumps(result, indent=1) + "\n")
    for r in out:
        print(f"{r['status']:24s} {r['factor']:34s} alone {r['ic_alone']:+.4f} (t {r['t_alone']:+.2f})  incremental {r['ic_incremental']:+.4f} (t {r['t_incremental']:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
