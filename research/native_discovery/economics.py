"""Descriptive discovery diagnostics only. No signals, authority or parameter search."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Fixed full-replacement scenario from the v5 experimental book. This is
# a sensitivity assumption, not a broker quote or a real portfolio result.
COST = 0.00456


def top_five(factor, eligible, forward, sessions, horizon, direction):
    """Compare five fixed picks with all eligible names, at the next open.

    Score direction comes from search A, never from test B. Use the same
    forward labels already checked by evaluate_factor. Skip no outcomes
    silently: suppress aggregate results for incomplete cohorts. No filling
    missing names from lower ranks or substituting another date.
    """
    if direction not in (-1, 1) or horizon < 1:
        raise ValueError("invalid direction or horizon")
    dates = pd.DatetimeIndex(sessions)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("expected ascending unique sessions")
    out = {"status": "INSUFFICIENT_DATA", "direction_from_search": direction,
           "cost_bps_round_trip": round(COST * 10000, 2), "horizon": horizon,
           "scheduled": 0, "cohorts": 0, "too_few": 0, "missing_picks": 0,
           "missing_universe": 0, "authority": "diagnostic_only"}
    steps = dates[:-horizon:horizon]
    out["scheduled"] = len(steps)
    keys = ["date", "symbol"]

    def subset(df, fields):
        sub = df.loc[df.date.isin(steps), keys + fields].copy()
        sub["date"] = pd.to_datetime(sub.date).astype("datetime64[ns]")
        return sub

    universe = subset(eligible, [])
    scores = subset(factor, ["value"])
    panel = universe.merge(scores, how="left", on=keys, validate="one_to_one")
    # Determine membership before looking at any outcome. Stable ties.
    ranked = panel.loc[np.isfinite(panel.value)].sort_values(
        ["date", "value", "symbol"], ascending=[True, direction < 0, True])
    ranked = ranked[ranked.groupby("date").symbol.transform("size") >= 20]
    chosen = ranked.groupby("date").head(5)[keys].assign(pick=True)
    out["cohorts"] = len(chosen) // 5
    out["too_few"] = len(steps) - out["cohorts"]
    if not out["cohorts"]:
        return out
    labels = subset(forward, ["fwd", "fwd_status"])
    obs = universe[universe.date.isin(chosen.date)].merge(
        chosen, how="left", on=keys, validate="one_to_one").merge(
        labels, how="left", on=keys, validate="one_to_one")
    bad = ~obs.fwd_status.eq("OK") | ~np.isfinite(obs.fwd)
    selected = obs.pick.eq(True)
    out["missing_picks"] = int((bad & selected).sum())
    out["missing_universe"] = int(bad.sum())
    if bad.any():
        return dict(out, status="INCOMPLETE_OUTCOMES")
    gross = obs[selected].groupby("date").fwd.mean()
    basket = obs.groupby("date").fwd.mean()
    net = gross - COST
    return dict(out, status="DESCRIPTIVE_ONLY", top5_gross=float(gross.mean()),
                top5_net=float(net.mean()), universe_gross=float(basket.mean()),
                vs_equal_cost_universe=float((gross - basket).mean()),
                vs_gross_universe=float((net - basket).mean()))
