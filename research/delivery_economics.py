"""After-cost economics of a long signal against identical simple benchmarks (secondary to a confirmation look).

Used by PR-2026-12-18-DELIV60-LEGACY; reported, never decisive. Every 10th session (non-overlapping), bought
at the next open, held to the 10th close (the frozen ``research.factor_eval.forward_returns`` label):

- BASE: equal weight over the point-in-time eligible names that have a signal value;
- TOP: equal weight over the top ``quantile`` of them by ``sign * signal`` (ties by symbol);
- MOM: the same size of book from the top of 12-1 momentum (a simple, documented benchmark).

A name without a measurable outcome takes the formation's worst measured gross (all books). Costs: drift-adjusted
traded weight times ``one_way_cost`` (first formation pays a full entry). Uncertainty: stationary bootstrap.
Robustness: by year, by liquidity tercile at the decision date, and at other cost levels.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from research.max_exclusion_study import _curve_stats, _drift, _turnover, momentum_12_1, stationary_bootstrap_p


def books(signal: pd.DataFrame, elig: pd.DataFrame, fwd: pd.DataFrame, decisions, *, sign: int = 1,
          quantile: float = 0.2, one_way_cost: float = 0.00228, mom: pd.DataFrame | None = None,
          liquidity: pd.DataFrame | None = None, min_names: int = 50) -> pd.DataFrame:
    held = {"base": {}, "top": {}, "mom": {}}
    rows = []
    for d in decisions:
        mask = elig.loc[d].fillna(False).astype(bool) & signal.loc[d].notna()
        U = sorted(mask.index[mask.to_numpy()])
        if len(U) < min_names:
            rows.append({"date": d, "skipped": f"fewer than {min_names} names ({len(U)})"})
            continue
        k = int(math.ceil(quantile * len(U)))
        sv = signal.loc[d, U] * sign
        top = sorted(U, key=lambda s: (-float(sv[s]), s))[:k]
        sets = {"base": U, "top": top}
        if mom is not None:
            m = mom.loc[d, U].dropna()
            sets["mom"] = sorted(m.index, key=lambda s: (-float(m[s]), s))[:k]
        g = fwd.loc[d, U]
        worst = float(g.dropna().min()) if g.notna().any() else np.nan
        gross_all = g.fillna(worst).to_dict()
        row = {"date": d, "n": len(U), "k": k, "missing": int(g.isna().sum())}
        if liquidity is not None:
            terc = np.ceil(liquidity.loc[d, U].rank(pct=True) * 3).clip(1, 3)
            for t in (1, 2, 3):
                tU = [s for s in U if terc.get(s) == t]
                tt = [s for s in top if terc.get(s) == t]
                if tU and tt:
                    row[f"tercile{t}_top_minus_base_gross"] = float(np.mean([gross_all[s] for s in tt]) -
                                                                    np.mean([gross_all[s] for s in tU]))
        for b, names in sets.items():
            if not names:
                continue
            w = {s: 1.0 / len(names) for s in names}
            turn = _turnover(w, held[b]) if held[b] else 1.0
            gross = float(np.mean([gross_all[s] for s in names]))
            row.update({f"{b}_gross": gross, f"{b}_turnover": turn, f"{b}_cost": turn * one_way_cost,
                        f"{b}_net": gross - turn * one_way_cost})
            held[b] = _drift(w, {s: gross_all[s] for s in names})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(t: pd.DataFrame, *, periods_per_year: float = 25.0, costs=(0.0015, 0.0050)) -> dict:
    ok = t[t.get("base_net", pd.Series(dtype=float)).notna() & t.get("top_net", pd.Series(dtype=float)).notna()] \
        if "base_net" in t else t.iloc[0:0]
    out = {"formations": int(len(ok)), "skipped": int(t["skipped"].notna().sum()) if "skipped" in t else 0,
           "missing_outcomes": int(ok["missing"].sum()) if len(ok) else 0}
    for a, b in (("top", "base"), ("top", "mom")):
        if f"{b}_net" not in ok:
            continue
        d = (ok[f"{a}_net"] - ok[f"{b}_net"]).dropna().to_numpy(dtype=float)
        bs = stationary_bootstrap_p(d)
        rel = np.cumprod(1 + ok[f"{a}_net"].to_numpy()) / np.cumprod(1 + ok[f"{b}_net"].to_numpy())
        out[f"{a}_minus_{b}"] = {**bs, "per_year": float(np.mean(d) * periods_per_year) if len(d) else None,
                                  "hit_rate": float(np.mean(d > 0)) if len(d) else None,
                                  "relative_max_drawdown": float(np.min(rel / np.maximum.accumulate(rel) - 1))
                                  if len(rel) else None}
    for b in ("base", "top", "mom"):
        if f"{b}_net" in ok:
            out[b] = {**_curve_stats(ok[f"{b}_net"], periods_per_year),
                      "turnover_per_rebalance": float(ok[f"{b}_turnover"].iloc[1:].mean()) if len(ok) > 1 else None,
                      "cost_drag_per_year": float(ok[f"{b}_cost"].iloc[1:].mean() * periods_per_year) if len(ok) > 1 else None}
    years = pd.to_datetime(ok["date"]).dt.year.to_numpy()
    out["by_year_top_minus_base_net"] = {int(y): float(v) for y, v in
                                         pd.Series((ok["top_net"] - ok["base_net"]).to_numpy(), index=years)
                                         .groupby(level=0).mean().items()}
    out["by_liquidity_tercile_gross"] = {c: float(ok[c].mean()) for c in ok.columns if c.startswith("tercile")}
    sens = {}
    for c in costs:
        dd = ((ok["top_gross"] - ok["top_turnover"] * c) - (ok["base_gross"] - ok["base_turnover"] * c)).to_numpy()
        sens[f"{c:.4f}"] = float(np.mean(dd) * periods_per_year) if len(dd) else None
    out["cost_sensitivity_per_year"] = sens
    return out


def run(panel_dir, last: str, reserve: str, first: str, primitive: str, *, sign: int, horizon: int = 10,
        min_turnover_lacs: float = 100.0) -> tuple[pd.DataFrame, dict]:
    from research.factor_eval import forward_returns
    from research.native_discovery import panel_io
    from research.native_discovery import primitives as PR
    returns, wide = panel_io.load_panel_light(panel_dir, last, primitive)
    sig = PR.compute(primitive, wide)
    e = PR.eligible(wide, min_turnover_lacs=min_turnover_lacs)
    elig = pd.crosstab(e["date"], e["symbol"]).astype(bool).reindex(index=wide["ret"].index, columns=wide["ret"].columns,
                                                                    fill_value=False)
    fw = forward_returns(returns, horizon)
    fw = fw[fw["exit_date"] < pd.Timestamp(reserve)]
    fwd = fw.pivot(index="date", columns="symbol", values="fwd")
    dates = sorted(wide["ret"].index)
    start = max(d for d in dates if str(d)[:10] < first)
    valid = [d for d in dates if d >= start and d in fwd.index and fwd.loc[d].notna().any()]
    decisions = valid[::horizon]
    cols = fwd.columns
    liq = wide["turnover_lacs"].rolling(20, min_periods=15).median().reindex(columns=cols)
    t = books(sig.reindex(columns=cols), elig.reindex(columns=cols, fill_value=False), fwd, decisions, sign=sign,
              mom=momentum_12_1(wide["ret"]).reindex(columns=cols), liquidity=liq)
    return t, summarise(t, periods_per_year=250.0 / horizon)
