"""Offline attribution on the original cached cohort. No fitting and no new scan."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.replay import dataset as DS, diagnosis as D, predict as P


from research.replay.capacity import replay


def compare(frame, scores, calendar=None, *, funded=False):
    if (frame.date.max() >= pd.Timestamp("2025-11-01") or scores.date.max() >= pd.Timestamp("2025-11-01")
            or frame.date.isna().any() or scores.date.isna().any()):
        raise ValueError("Dates missing or outside the discovery period")
    keys = ["date", "symbol"]
    df = frame.loc[frame.date.isin(scores.date)].reset_index(drop=True)
    if (not df[keys].equals(scores[keys].reset_index(drop=True)) or not np.isfinite(scores.score_ridge).all()):
        raise ValueError("Cache and frozen scores do not match in date, symbol and row order")
    eligible = df.desk_eligible.to_numpy() > 0
    days = df.loc[eligible, "date"].drop_duplicates().sort_values()
    ranks = pd.Series(0., index=df.index)
    fixed = np.zeros(len(df), dtype=bool)
    for _, g in df.groupby("date", sort=True):
        idx = DS.production_top(g).index
        ranks.loc[idx] = np.arange(1, len(idx) + 1)
        fixed[idx] = True
    top = {"production": fixed, "ridge": P.top_mask(scores.score_ridge.to_numpy(), df.date.to_numpy(), eligible),
           "momentum": P.top_mask(df.mom_12_1.fillna(-9).to_numpy(), df.date.to_numpy(), eligible)}
    result, series = {}, {}
    for name, mask in top.items():
        picks = df.loc[mask].copy()
        fills = picks.bs_filled > 0
        gross = pd.Series(0., index=picks.index)
        gross.loc[fills] = (picks.loc[fills, "bs_capital"] *
                            (picks.loc[fills, "bs_exit"] / picks.loc[fills, "bs_fill"] - 1) / D.RISK_BUDGET)
        if not np.isfinite(gross).all() or not np.isfinite(picks.bs_y).all():
            raise ValueError("Incomplete fill price, capital or net result")
        daily = picks.bs_y.groupby(picks.date).mean().reindex(days, fill_value=0.)
        daily_gross = gross.groupby(picks.date).mean().reindex(days, fill_value=0.)
        series[name] = daily
        pf = D.portfolio(picks)
        result[name] = {"gross_r_per_slot": D._mean_t(daily_gross),
                        "execution_drag_r_per_slot": D._mean_t(daily - daily_gross),
                        "net_r_per_slot": D._mean_t(daily), "filled_share": float(fills.mean()),
                        "net_r_per_fill": float(picks.loc[fills, "bs_y"].mean()) if fills.any() else None,
                        "portfolio": pf}
        if calendar is not None:
            if name == "production":
                picks["admission_rank"] = ranks.loc[picks.index]
            else:
                score = (pd.Series(scores.score_ridge.to_numpy(), index=df.index)
                         if name == "ridge" else df.mom_12_1.fillna(-9))
                picks["admission_rank"] = score.loc[picks.index].groupby(picks.date).rank(
                    method="first", ascending=False)
            source, base = replay(picks, calendar, priority="source")
            ranked, alt = replay(picks, calendar)
            result[name]["fill_session_comparison"] = {
                "window": [str(base.index[0].date()), str(base.index[-1].date())],
                "source_order": source, "rank_order": ranked,
                "paired_daily_rupees_rank_minus_source": D._mean_t(alt - base)}
            if funded:
                cash_source, cash_base = replay(picks, calendar, priority="source", funded=True)
                cash_rank, cash_alt = replay(picks, calendar, funded=True)
                result[name]["funded_comparison"] = {
                    "source_order": cash_source, "rank_order": cash_rank,
                    "paired_daily_rupees_rank_minus_source": D._mean_t(cash_alt - cash_base),
                    "paired_daily_rupees_funded_minus_fixed_rank": D._mean_t(cash_alt - alt)}
    result["ridge_minus_production"] = D._mean_t(series["ridge"] - series["production"])
    result["ridge_minus_momentum"] = D._mean_t(series["ridge"] - series["momentum"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DS.cache_path().parent)
    parser.add_argument("--calendar", type=Path, help="Session-indexed close.parquet")
    args = parser.parse_args()
    frame = pd.read_parquet(args.cache / "dataset.parquet")
    scores = pd.read_parquet(args.cache / "prediction_report.oos.parquet")
    if len(scores) != 679260 or scores.date.nunique() != 1686:
        raise ValueError("Wrong prediction cohort for this release")
    path = args.calendar or args.cache.parent / "panel" / "close.parquet"
    calendar = None
    if path.exists() or args.calendar is not None:
        idx = pd.read_parquet(path, columns=[]).index
        if not isinstance(idx, pd.DatetimeIndex) or not idx.is_unique or not idx.is_monotonic_increasing:
            raise ValueError("Expected a unique chronological session index")
        calendar = idx[(idx >= scores.date.min()) & (idx < pd.Timestamp("2025-11-01"))]
        if not scores.date.isin(calendar).all():
            raise ValueError("Session index omits a scored day")
    comparisons = compare(frame, scores, calendar, funded=True)
    comparisons["fill_session_status"] = ("SIMULATED simultaneous triggers, slots held through exit"
                                          if calendar is not None else "UNAVAILABLE missing session calendar")
    if any(abs(comparisons[k]["net_r_per_slot"]["mean"] - value) > .00051
           for k, value in [("ridge", .012), ("production", -.024), ("momentum", .025)]):
        raise ValueError("Ranking self-check failed")
    # Never fall through to DS.build(), which could recreate an absent cache.
    diag = D.run(frame=frame)
    if (diag["portfolio"]["trades"] != 2887 or diag["sessions"] != 1931
            or diag["window"] != ["2018-01-01", "2025-10-16"]
            or abs(diag["portfolio"]["r_per_trade"] + .094) > .00051):
        raise ValueError("Wrong production replay for this release")
    print(json.dumps({"evidence": "HISTORICAL SIMULATION", "ranking": comparisons,
                      "production": diag}, indent=2, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
