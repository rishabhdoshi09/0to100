"""PR-2026-12-25-WHAT-WHEN (EXPLORATORY historical stage): slow momentum chooses WHAT, the fast composite decides WHEN.

    PYTHONPATH=. python -m research.replication.what_when --panel <dir> --end <date> --out <json>

Frozen before any result (25 Dec 2026). Both historical eras were already inspected for these signals, so this stage
can only REJECT the idea or justify a PROSPECTIVE lane; it can never promote. Holdout (>= 2025-11-01) refused.

Universe: research.native_discovery eligibility (>= Rs 1 crore median turnover). WHAT: volatility-adjusted 12-1
momentum (231-session log return lagged 21, / 252-session vol). WHEN/AVOID: equal-rank composite of -MAX5/21,
-overnight21, +reversal5 (PR-2026-12-25-LEADS-ERA). Rebalance every h sessions, next-open entry, equal weight,
identical book size and costs for every variant (45.6 bp round trip; 91.2 bp stress):
  M     momentum top quintile
  M_A   M minus names in the worst composite quintile (avoid at entry; held names are not force-sold)
  M_T   M, but a NEW entry only when its composite percentile >= 0.5 (timing); existing holdings kept while in M
  M_B   M with a buffer: enter top 20%, keep while momentum percentile > 0.6 (turnover control)
  M_AB  M_A with the same buffer
Primary statistic per variant: mean net excess over the equal-weight universe per rebalance and its difference vs M
(paired by date), t-stat, turnover, max drawdown of the net excess curve. h in {10, 20}.
Decision (frozen): a variant is CONTINUE PROSPECTIVE EVALUATION only if its paired net improvement over M is > 0 with
t >= 2 in BOTH eras at 45.6 bp and > 0 at 91.2 bp; otherwise REJECT for that variant.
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

RESERVE = "2025-11-01"
LEADS = (("max5_of_21", -1), ("overnight_mean_21", -1), ("reversal_5", 1))
VARIANTS = ("M", "M_A", "M_T", "M_B", "M_AB")


def _pct(df, mask):
    return df.where(mask).rank(axis=1, pct=True)


def _t(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 8 or x.std(ddof=1) == 0:
        return None
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def _dd(x):
    c = np.cumprod(1 + np.nan_to_num(np.asarray(x, dtype=float)))
    return float(((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)).max()) if len(c) else None


def run(panel: str, end: str) -> dict:
    if end >= RESERVE:
        raise SystemExit("end date inside the protected holdout")
    returns, wide = PR.load_panel(panel, end)
    for k in wide:
        wide[k].index = pd.to_datetime(wide[k].index)
    el = PR.eligible(wide).assign(v=True).pivot(index="date", columns="symbol", values="v")
    el.index = pd.to_datetime(el.index)
    el = el.reindex(index=wide["ret"].index, columns=wide["ret"].columns).fillna(False).astype(bool)
    lr = np.log1p(wide["ret"])
    mom = _pct(lr.rolling(231, min_periods=200).sum().shift(21) / wide["ret"].rolling(252, min_periods=200).std(), el)
    comp = _pct(sum(_pct(d * PR.compute(n, wide), el) for n, d in LEADS) / 3.0, el)
    out = {"panel": panel, "end": end, "registration": "PR-2026-12-25-WHAT-WHEN (exploratory stage)", "horizons": {}}
    for h in (10, 20):
        fl = forward_returns(returns, h)
        fw = fl.assign(fwd=fl["fwd"].where(fl["fwd_status"].eq("OK"))).pivot(index="date", columns="symbol", values="fwd")
        fw.index = pd.to_datetime(fw.index)
        fw = fw.reindex(index=wide["ret"].index, columns=wide["ret"].columns)
        dates = [d for d in wide["ret"].index[260::h] if fw.loc[d].notna().sum() > 50][:-1]
        books = {v: set() for v in VARIANTS}
        series = {v: {"ex": [], "turn": []} for v in VARIANTS}
        for d in dates:
            u = el.loc[d] & fw.loc[d].notna()
            names = u.index[u]
            m, c = mom.loc[d, names].dropna(), comp.loc[d, names]
            if len(m) < 50:
                continue
            topq = set(m.index[m > 0.8])
            worst = set(c.index[c <= 0.2])
            good_timing = set(c.index[c >= 0.5])
            keep_b = set(m.index[m > 0.6])
            new = {"M": topq,
                   "M_A": topq - worst,
                   "M_T": (books["M_T"] & topq) | (topq & good_timing),
                   "M_B": (books["M_B"] & keep_b) | topq,
                   "M_AB": (books["M_AB"] & keep_b) | (topq - worst)}
            base = float(fw.loc[d, names].mean())
            for v in VARIANTS:
                s = new[v]
                if not s:
                    series[v]["ex"].append(np.nan); series[v]["turn"].append(np.nan); continue
                prev = books[v]
                turn = 1.0 if not prev else 1.0 - len(s & prev) / max(len(s), 1)
                g = float(fw.loc[d, list(s)].mean())
                series[v]["ex"].append(g - base); series[v]["turn"].append(turn)
                books[v] = s
        H = {"rebalances": len(dates), "variants": {}}
        base_net = {c: np.array(series["M"]["ex"]) - np.array(series["M"]["turn"]) * c for c in (COST, 2 * COST)}
        for v in VARIANTS:
            ex, tu = np.array(series[v]["ex"]), np.array(series[v]["turn"])
            rec = {"turnover": float(np.nanmean(tu)), "gross_excess": float(np.nanmean(ex))}
            for tag, c in (("1x", COST), ("2x", 2 * COST)):
                net = ex - tu * c
                rec[f"net_excess_{tag}"] = float(np.nanmean(net))
                rec[f"t_net_{tag}"] = _t(net)
                rec[f"max_dd_net_{tag}"] = _dd(net)
                if v != "M":
                    diff = net - base_net[c]
                    rec[f"paired_vs_M_{tag}"] = float(np.nanmean(diff))
                    rec[f"t_paired_vs_M_{tag}"] = _t(diff)
            H["variants"][v] = rec
        out["horizons"][str(h)] = H
        print(f"h={h} done", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run(a.panel, a.end)
    from core.atomic_io import atomic_write_text
    atomic_write_text(Path(a.out), json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
