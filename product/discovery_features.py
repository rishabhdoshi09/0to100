"""Point-in-time candidate attributes shared by research discovery and the desk's lead tagging.

Lives in product/ so that product code never imports research.* (research.daily_discovery re-exports it)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ("mom20", "mom120", "dist52", "atrp", "volr", "clv", "gap", "contraction", "deliv", "risk_frac")


def candidate_features(hist: pd.DataFrame) -> dict[str, float]:
    """Point-in-time attributes from bars up to and including the decision session (last row of ``hist``)."""
    c, h, l, o, v = (hist[k].to_numpy(dtype=float) for k in ("close", "high", "low", "open", "volume"))
    out = {k: float("nan") for k in NUMERIC if k != "risk_frac"}
    n = len(c)
    if n >= 121:
        out["mom120"] = c[-1] / c[-121] - 1
    if n >= 21:
        out["mom20"] = c[-1] / c[-21] - 1
        out["volr"] = v[-1] / max(np.mean(v[-21:-1]), 1.0)
    out["dist52"] = c[-1] / np.max(h[-252:]) - 1 if n else float("nan")
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1]) if n > 1 else np.array([])
    if len(tr) >= 20:
        out["atrp"] = float(np.mean(tr[-14:]) / c[-1])
        out["contraction"] = float(np.mean(tr[-5:]) / max(np.mean(tr[-20:]), 1e-12))
    rng = h[-1] - l[-1]
    out["clv"] = float((c[-1] - l[-1]) / rng) if rng > 0 else 0.5
    out["gap"] = float(o[-1] / c[-2] - 1) if n > 1 else float("nan")
    if "deliv_per" in hist:
        d = hist["deliv_per"].to_numpy(dtype=float)
        out["deliv"] = float(d[-1]) if len(d) and np.isfinite(d[-1]) else float("nan")
    return out
