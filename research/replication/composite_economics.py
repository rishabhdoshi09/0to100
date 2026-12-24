"""EXPLORATORY economic decomposition of the replicated lead composite (not confirmation; see docs).

    PYTHONPATH=. python -m research.replication.composite_economics --panel <dir> --end <YYYY-MM-DD> --out <json>

Both admissible windows were already looked at for these primitives (2014-2019 replication, 2019-2024 discovery), so
nothing here can promote. It explains WHERE the economics break: horizon, turnover, winners vs losers, portfolio
width, buffering, liquidity, costs; and it computes break-even costs. The holdout (>= 2025-11-01) is refused by the
end-date check.

Execution model (same as research.native_discovery): decision at the close of a rebalance date, entry at the next
open, exit at the open h sessions later (factor_eval.forward_returns), equal weights, non-overlapping rebalances,
cost = one-way turnover x round-trip cost (45.6 bp base, 91.2 bp stress).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_eval import forward_returns
from research.native_discovery import primitives as PR
from research.native_discovery.economics import COST

HORIZONS = (5, 10, 20, 60)
RESERVE = "2025-11-01"
LEADS = (("max5_of_21", -1), ("overnight_mean_21", -1), ("reversal_5", 1))
SEED = 20261225


def _pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    return df.where(mask).rank(axis=1, pct=True)


def _stats(per: np.ndarray, h: int) -> dict:
    per = per[np.isfinite(per)]
    if len(per) < 8:
        return {"n": int(len(per))}
    ppy = 248.0 / h
    m, sd = float(per.mean()), float(per.std(ddof=1))
    curve = np.cumprod(1 + per)
    dd = float(((np.maximum.accumulate(curve) - curve) / np.maximum.accumulate(curve)).max())
    return {"n": int(len(per)), "mean": m, "t": m / (sd / math.sqrt(len(per))) if sd > 0 else None,
            "ann": float((1 + m) ** ppy - 1), "sharpe": m / sd * math.sqrt(ppy) if sd > 0 else None,
            "win_rate": float((per > 0).mean()), "max_dd": dd,
            "ci95": [m - 1.96 * sd / math.sqrt(len(per)), m + 1.96 * sd / math.sqrt(len(per))]}


def _book(sel_by_date: dict, fw: pd.DataFrame, dates, univ_mean: pd.Series, h: int) -> dict:
    gross, turn, prev, missing = [], [], set(), []
    for d in dates:
        s = sel_by_date.get(d) or set()
        if not s:
            gross.append(np.nan); turn.append(np.nan); continue
        r = fw.loc[d, list(s)]
        missing.append(float(r.isna().mean()))
        gross.append(float(r.mean()) if r.notna().any() else np.nan)      # names without a label are dropped and counted
        turn.append(1.0 if not prev else 1.0 - len(s & prev) / len(s))
        prev = s
    g = np.array(gross); tu = np.array(turn); u = univ_mean.reindex(dates).to_numpy()
    out = {"gross": _stats(g, h), "turnover_oneway_mean": float(np.nanmean(tu)), "excess_vs_universe": _stats(g - u, h),
           "missing_label_share": float(np.mean(missing)) if missing else None}
    for label, c in (("net", COST), ("net_2x_cost", 2 * COST)):
        out[label] = _stats(g - tu * c, h)
        out[label + "_excess"] = _stats(g - tu * c - u, h)
    ex = np.nanmean(g - u)
    out["break_even_round_trip_bp"] = float(ex / np.nanmean(tu) * 1e4) if np.nanmean(tu) > 0 else None
    return out


def run(panel: str, end: str) -> dict:
    if end >= RESERVE:
        raise SystemExit("end date inside the protected holdout")
    returns, wide = PR.load_panel(panel, end)
    for k in wide:                                   # one session dtype everywhere (panels store timestamps)
        wide[k].index = pd.to_datetime(wide[k].index)
    el = PR.eligible(wide).assign(v=True).pivot(index="date", columns="symbol", values="v")
    el = el.reindex(index=wide["ret"].index, columns=wide["ret"].columns).fillna(False).astype(bool)
    feats = {name: d * PR.compute(name, wide) for name, d in LEADS}
    pct = {k: _pct(v, el) for k, v in feats.items()}
    comp_raw = sum(pct.values()) / 3.0
    comp = _pct(comp_raw, el)
    lr = np.log1p(wide["ret"])
    mom = lr.rolling(231, min_periods=200).sum().shift(21)
    vol = wide["ret"].rolling(252, min_periods=200).std()
    scores = {"composite": comp, "max_avoid": pct["max5_of_21"], "overnight_avoid": pct["overnight_mean_21"],
              "reversal": pct["reversal_5"], "mom_12_1": _pct(mom, el), "mom_vol_adj": _pct(mom / vol, el)}
    medturn = wide["turnover_lacs"].rolling(20, min_periods=15).median()
    res = {"panel": panel, "end": end, "cost_round_trip": COST, "evidence": "EXPLORATORY (windows already inspected)",
           "horizons": {}}
    rng = np.random.default_rng(SEED)
    for h in HORIZONS:
        fl = forward_returns(returns, h)
        fw = fl.assign(fwd=fl["fwd"].where(fl["fwd_status"].eq("OK"))).pivot(index="date", columns="symbol", values="fwd")
        fw.index = pd.to_datetime(fw.index)
        fw = fw.reindex(index=wide["ret"].index, columns=wide["ret"].columns)
        all_dates = [d for d in wide["ret"].index[260::h] if d in fw.index and fw.loc[d].notna().sum() > 50]
        dates = all_dates[:-1] if len(all_dates) > 1 else all_dates
        univ = {d: set(el.columns[el.loc[d] & fw.loc[d].notna()]) for d in dates}
        univ_mean = pd.Series({d: float(fw.loc[d, list(univ[d])].mean()) for d in dates})
        H = {"rebalances": len(dates), "universe_mean_names": float(np.mean([len(v) for v in univ.values()])),
             "equal_weight_universe": _stats(univ_mean.to_numpy(), h), "books": {}, "quintiles": {}, "asymmetry": {}}
        for sname, s in scores.items():
            q_means = {q: [] for q in range(1, 6)}
            for d in dates:
                row = s.loc[d, list(univ[d])].dropna()
                if len(row) < 50:
                    continue
                qq = np.minimum(5, 1 + (row * 5 - 1e-9).astype(int))
                for q in range(1, 6):
                    names = qq.index[qq == q]
                    q_means[q].append(float(fw.loc[d, names].mean()) - univ_mean[d])
            H["quintiles"][sname] = {str(q): float(np.mean(v)) if v else None for q, v in q_means.items()}
            if q_means[1] and q_means[5]:
                H["asymmetry"][sname] = {"best_q_minus_universe": float(np.mean(q_means[5])),
                                         "universe_minus_worst_q": float(-np.mean(q_means[1]))}
            for N in (5, 10, 20):
                sel = {d: set(s.loc[d, list(univ[d])].dropna().nlargest(N).index) for d in dates}
                H["books"][f"{sname}_top{N}"] = _book(sel, fw, dates, univ_mean, h)
            selq = {d: set(s.loc[d, list(univ[d])].dropna().pipe(lambda x: x[x > 0.8]).index) for d in dates}
            H["books"][f"{sname}_topQ"] = _book(selq, fw, dates, univ_mean, h)
            if sname == "composite":
                selx = {d: set(s.loc[d, list(univ[d])].dropna().pipe(lambda x: x[x > 0.2]).index) for d in dates}
                H["books"]["universe_ex_worstQ_composite"] = _book(selx, fw, dates, univ_mean, h)
                held, selb = set(), {}
                for d in dates:                                   # buffered top quintile: enter >0.8, keep while >0.6
                    row = s.loc[d, list(univ[d])].dropna()
                    held = {x for x in held if x in row.index and row[x] > 0.6} | set(row[row > 0.8].index)
                    selb[d] = set(held)
                H["books"]["composite_topQ_buffer_0.6"] = _book(selb, fw, dates, univ_mean, h)
                for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001)):   # liquidity terciles (PIT median turnover)
                    sel = {}
                    for d in dates:
                        u = list(univ[d]); lt = medturn.loc[d, u].rank(pct=True)
                        uu = lt.index[(lt > lo) & (lt <= hi)]
                        row = s.loc[d, uu].dropna()
                        sel[d] = set(row[row > row.quantile(0.8)].index)
                    H["books"][f"composite_topQ_liq_{round(lo, 2)}_{round(hi, 2)}"] = _book(sel, fw, dates, univ_mean, h)
        rnd = {}
        for N in (5, 10, 20):
            draws = []
            for k in range(20):
                sel = {d: set(rng.choice(sorted(univ[d]), size=min(N, len(univ[d])), replace=False)) for d in dates}
                b = _book(sel, fw, dates, univ_mean, h)
                draws.append(b["net"].get("mean"))
            rnd[f"random_top{N}_net_mean_over_20_draws"] = float(np.nanmean([x for x in draws if x is not None]))
        H["random"] = rnd
        res["horizons"][str(h)] = H
        print(f"h={h}: rebalances {len(dates)} done", flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run(a.panel, a.end)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
