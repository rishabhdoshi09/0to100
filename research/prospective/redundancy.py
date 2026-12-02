"""Redundancy of information families across many feature formations (features only; no outcome is read).

A single freeze can make two signals look distinct or identical by accident. This study rebuilds each
candidate's score as of EVERY session the collector's stored history supports, with the collector's own
corporate-action-aware returns pipeline and its own feature formulas, and reports per pair:

- the rank correlation (Spearman) across the eligible universe, per date: mean, min, max;
- top-quintile overlap and top-5 overlap;
- each score's persistence (rank autocorrelation at lags of 5 and 20 sessions), which sets its turnover;
- each book's EX-ANTE risk: median trailing volatility, beta and lottery exposure of its top 5.

It answers "is this a different bet?" and "how much does it trade?", never "does it make money?": a low
correlation is necessary for distinctness, not evidence of profit.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

LIQUID_LACS = 1000.0          # the collector's eligibility floor: Rs 10 crore median 20-session turnover
MIN_HISTORY = 60


def load(store_root) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns and turnover (sessions x isin) for the whole stored history, via the collector."""
    from research.panel import fullpanel as fp
    from research.prospective import upstox_collector as X
    store = X.UpstoxStore(Path(store_root))
    hist = store.history_sessions()
    panel = X._panel(store, hist)
    r = fp.daily_returns(panel, store.actions(), store.adjacency_frame(hist)).astype({"ret": "float64"})
    df = panel.merge(r[["date", "symbol", "ret"]], on=["date", "symbol"])
    ret = df.pivot(index="date", columns="symbol", values="ret").astype("float64")
    turn = df.pivot(index="date", columns="symbol", values="turnover_lacs").astype("float64")
    # the freeze admits ordinary equity only: ISIN INE..., series EQ ON THE FORMATION DAY (features themselves use
    # every past return, as the collector's do). The day's series is carried as a boolean frame.
    eq = df.pivot(index="date", columns="symbol", values="series").eq("EQ").reindex_like(ret).fillna(False)
    ret.attrs["eq"] = eq                          # all instruments stay: the market basket uses them all
    return ret, turn


def scores_at(ret: pd.DataFrame, turn: pd.DataFrame, i: int) -> pd.DataFrame:
    """Candidate scores as of row ``i`` (inclusive), from rows <= i only; NaN where history is too short."""
    w_all = ret.iloc[: i + 1]
    t_all = turn.iloc[: i + 1]
    n_hist = w_all.notna().sum()
    turnover_ok = t_all.iloc[-20:].median() >= LIQUID_LACS
    # the collector's market basket: every name above the turnover floor (no history filter), as in its freeze
    basket = w_all.loc[:, turnover_ok].iloc[-60:].mean(axis=1)
    eq_today = ret.attrs["eq"].iloc[i] if "eq" in ret.attrs else pd.Series(True, index=ret.columns)
    ordinary = pd.Series([str(c).startswith("INE") for c in n_hist.index], index=n_hist.index)
    liquid = (turnover_ok & (n_hist >= MIN_HISTORY) & ordinary
              & eq_today.reindex(n_hist.index).fillna(False).astype(bool))
    names = liquid[liquid].index
    w, t = w_all[names], t_all[names]

    def comp(n, lag=0):
        x = w.iloc[len(w) - n - lag: len(w) - lag] if lag else w.iloc[-n:]
        ok = x.notna().sum() >= int(0.9 * n)
        return ((1 + x.fillna(0)).prod() - 1).where(ok)

    out = pd.DataFrame(index=names)
    out["vol_60"] = w.iloc[-60:].std()
    out["max_ret_20"] = w.iloc[-20:].max()
    out["ret_20"] = comp(20)
    r60 = w.iloc[-60:]
    var = basket.var()
    out["beta_60"] = (r60.sub(r60.mean()).mul(basket - basket.mean(), axis=0).sum() / (len(basket) - 1) / var
                      if var and np.isfinite(var) else np.nan)
    out["amihud_20"] = (w.abs() / (t / 100.0)).iloc[-20:].mean()
    idx = (1 + w.fillna(0)).cumprod()
    out["dist_52wh"] = (idx.iloc[-1] / idx.iloc[-252:].max() - 1).where(n_hist[names] >= 240) if len(w) >= 252 \
        else np.nan
    if len(w) >= 252:
        out["mom_12_1"] = comp(231, lag=21)
        win = w.iloc[len(w) - 252: len(w) - 21]
        okw = win.notna().sum() >= 200
        pret = (1 + win.fillna(0)).prod() - 1
        ID = (np.sign(pret) * ((win < 0).sum() / win.notna().sum() - (win > 0).sum() / win.notna().sum())).where(okw)
    else:
        out["mom_12_1"], ID = np.nan, pd.Series(np.nan, index=names)
    sig = pd.DataFrame(index=names)
    sig["B1_momentum"] = out["mom_12_1"]
    sig["R2_registered"] = out["mom_12_1"] - out["beta_60"] * out["mom_12_1"].median()
    sig["R2c_info_diffusion"] = out["mom_12_1"].rank(pct=True) + (-ID).rank(pct=True)
    sig["LR_low_volatility"] = -out["vol_60"]
    sig["LR_low_beta"] = -out["beta_60"]
    sig["LOT_low_max_return"] = -out["max_ret_20"]
    sig["STR_reversal_20"] = -out["ret_20"]
    sig["B2_near_52w_high"] = out["dist_52wh"]
    sig["ILLIQ_amihud"] = out["amihud_20"]
    return sig.join(out[["vol_60", "beta_60", "max_ret_20"]])


SIGNALS = ("B1_momentum", "R2_registered", "R2c_info_diffusion", "LR_low_volatility", "LR_low_beta",
           "LOT_low_max_return", "STR_reversal_20", "B2_near_52w_high", "ILLIQ_amihud")


def study(ret: pd.DataFrame, turn: pd.DataFrame, *, every: int = 5, k: int = 5) -> dict:
    per_date = {}
    for i in range(MIN_HISTORY + 20, len(ret), every):
        per_date[ret.index[i]] = scores_at(ret, turn, i)
    pairs: dict = {}
    for d, s in per_date.items():
        for a_i, a in enumerate(SIGNALS):
            for b in SIGNALS[a_i + 1:]:
                x = s[[a, b]].dropna()
                if len(x) < 100:
                    continue
                rho = x[a].corr(x[b], method="spearman")
                q = int(len(x) * 0.2)
                ta, tb = set(x[a].nlargest(q).index), set(x[b].nlargest(q).index)
                t5a, t5b = set(x[a].nlargest(k).index), set(x[b].nlargest(k).index)
                pairs.setdefault((a, b), []).append((rho, len(ta & tb) / q, len(t5a & t5b) / k))
    summary = {f"{a} | {b}": {"dates": len(v), "rho_mean": float(np.mean([x[0] for x in v])),
                               "rho_min": float(np.min([x[0] for x in v])), "rho_max": float(np.max([x[0] for x in v])),
                               "top_quintile_overlap_mean": float(np.mean([x[1] for x in v])),
                               "top5_overlap_mean": float(np.mean([x[2] for x in v]))}
               for (a, b), v in pairs.items()}
    dates = sorted(per_date)
    # persistence pairs each sampled date with the session EXACTLY ``lag`` sessions earlier (independent review L4:
    # stepping back lag // every samples compared a date with itself when every > lag, and mislabelled the lag
    # when every does not divide it). Lagged scores are computed once and cached; when every divides the lag
    # they are sampled dates already, so the default (every = 5) is unchanged.
    cache = {int(ret.index.get_loc(d)): s for d, s in per_date.items()}

    def scores(i: int) -> pd.DataFrame:
        if i not in cache:
            cache[i] = scores_at(ret, turn, i)
        return cache[i]

    persistence, risk = {}, {}
    for sname in SIGNALS:
        for lag in (5, 20):
            ac, turnover = [], []
            for d in dates:
                i = int(ret.index.get_loc(d))
                if i - lag < MIN_HISTORY + 20:
                    continue
                a, b = scores(i - lag)[sname], per_date[d][sname]
                common = a.dropna().index.intersection(b.dropna().index)
                if len(common) >= 100:
                    ac.append(a[common].corr(b[common], method="spearman"))
                    turnover.append(1 - len(set(a[common].nlargest(k).index) & set(b[common].nlargest(k).index)) / k)
            if ac:
                persistence.setdefault(sname, {})[f"lag_{lag}"] = {"lag_sessions": lag,
                                                                   "rank_autocorr": float(np.mean(ac)),
                                                                   "top5_replaced": float(np.mean(turnover)),
                                                                   "pairs": len(ac)}
        vols, betas, lots = [], [], []
        for d in dates:
            s = per_date[d]
            top = s[sname].dropna().nlargest(k).index
            if len(top) == k:
                vols.append(float(s.loc[top, "vol_60"].median()))
                betas.append(float(s.loc[top, "beta_60"].median()))
                lots.append(float(s.loc[top, "max_ret_20"].median()))
        if vols:
            uni = [float(per_date[d]["vol_60"].median()) for d in dates]
            risk[sname] = {"top5_vol_60_median": float(np.median(vols)), "universe_vol_60_median": float(np.median(uni)),
                           "top5_beta_median": float(np.median(betas)), "top5_max_ret_20_median": float(np.median(lots))}
    return {"dates": [str(pd.Timestamp(d).date()) for d in dates], "pairs": summary, "persistence": persistence,
            "ex_ante_top5_risk": risk, "note": "features only; no outcome read; distinctness is not profitability"}


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m research.prospective.redundancy")
    ap.add_argument("--store-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args(argv)
    ret, turn = load(a.store_root)
    res = study(ret, turn, every=a.every)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"dates": len(res["dates"]), "first": res["dates"][0], "last": res["dates"][-1]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
