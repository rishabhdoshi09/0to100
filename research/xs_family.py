"""Executable definition of PR-2026-12-07-XS8 (+ amendment A1): a family of 8 cross-sectional scores.

``research/preregistered/pr_2026_12_07_xs_family.json`` (and ``..._amendment1.json``) are the
frozen authority; their SHA-256s are pinned below and checked before anything runs. This module
only computes the registered scores on a survivorship-aware ``research.panel`` directory and hands
them, unchanged, to ``research.factor_eval.evaluate_factor``. Research only: no alpha look is spent
here (stage B reserves its own), nothing reaches the BUY gate, the paper book or a broker.

Point-in-time: every score at decision close ``c`` uses sessions <= c only; the label is the
engine's next-open-to-close-of-c+21 return; a window that cannot be measured is UNMEASURED.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "preregistered" / "pr_2026_12_07_xs_family.json"
AMEND_PATH = HERE / "preregistered" / "pr_2026_12_07_xs_family_amendment1.json"
AMEND2_PATH = HERE / "preregistered" / "pr_2026_12_07_xs_family_amendment2.json"
STAGE_A_OUTCOMES_BEFORE = "2018-01-01"      # A2: no overlap with E3's consumed 2018-2025 stock outcomes
D2_MARKER = Path("/Users/apple/QuantTermResearch/xs8/D2_CONFIRMED_BY_OWNER.txt")
FROZEN_SHA256 = "9d298ca0c1ccfa8c09d7b49a2f86e92ee20f10af4db149ea84897f841e9be749"
PANELS = {"A": "/Volumes/Expansion/QuantTermResearch/panels/legacy-cm-752d5067-2014-bridged-v2",
          "B": "/Volumes/Expansion/QuantTermResearch/panels/full-da58279f-2019-bridged-v3"}
SCORES = ("F1_MOM_6_1", "F2_SECTOR_REL_MOM", "F3_SECTOR_MOM", "F4_VOL_ADJ_MOM",
          "F5_TREND_PERSIST", "F6_AMIHUD", "F7_TURNOVER_TREND", "F8_REGIME_MOM")
TWO_SIDED = {"F7_TURNOVER_TREND"}
H, TOP_N, MIN_HIST, PRICE_FLOOR, COST = 21, 500, 252, 20.0, 0.0032
CASH_ANNUAL = 0.065


def spec_sha256(path: Path = SPEC_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen() -> None:
    if spec_sha256() != FROZEN_SHA256:
        raise RuntimeError("XS8 spec changed after freezing; refusing to run")


def load_panel(panel_dir: str | Path) -> dict[str, Any]:
    """Long returns (engine format, keyed by rename-bridged entity) + wide close/traded value."""
    p = Path(panel_dir)
    r = pd.read_parquet(p / "returns.parquet", columns=["date", "symbol", "ret", "intraday", "status", "entity"])
    b = pd.read_parquet(p / "bars.parquet", columns=["date", "symbol", "close", "turnover_lacs", "isin"])
    b = b[b["isin"].astype(str).str.startswith("INE")]
    m = r.merge(b[["date", "symbol", "close", "turnover_lacs"]], on=["date", "symbol"], how="inner")
    m["symbol"] = m["entity"].fillna(m["symbol"]).astype(str)
    m = m.drop(columns=["entity"]).sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"], keep="last")
    dates = np.array(sorted(m["date"].unique()), dtype="datetime64[ns]")
    ents = np.array(sorted(m["symbol"].unique()))
    wide = {c: m.pivot(index="date", columns="symbol", values=c).reindex(index=dates, columns=ents)
            for c in ("ret", "close", "turnover_lacs")}
    ok = (m.assign(o=(m["status"] == "OK").astype(float)).pivot(index="date", columns="symbol", values="o")
          .reindex(index=dates, columns=ents).to_numpy() == 1.0)
    integ = json.loads((p / "integrity.json").read_text())
    return {"long": m[["date", "symbol", "ret", "intraday", "status"]], "dates": dates, "ents": ents,
            "ret": wide["ret"].to_numpy(float), "close": wide["close"].to_numpy(float),
            "tv_cr": wide["turnover_lacs"].to_numpy(float) / 100.0, "ok": ok, "integrity": integ,
            "present": wide["close"].notna().to_numpy()}


def _window_ret(cslog, csbad, a, b):
    """Total return over sessions (a, b] from prefix sums; NaN if any session is not OK."""
    bad = csbad[b + 1] - csbad[a + 1]
    val = np.expm1(cslog[b + 1] - cslog[a + 1])
    return np.where(bad == 0, val, np.nan)


def compute_scores(P: dict[str, Any], sector_of: dict[str, str]) -> dict[str, Any]:
    ret, ok, close, tv, present = P["ret"], P["ok"], P["close"], P["tv_cr"], P["present"]
    T, N = ret.shape
    good = ok & np.isfinite(ret) & (ret > -1)
    logr = np.where(good, np.log1p(np.where(good, ret, 0.0)), 0.0)
    cslog = np.vstack([np.zeros((1, N)), np.cumsum(logr, axis=0)])
    csbad = np.vstack([np.zeros((1, N), dtype=np.int64), np.cumsum((~good).astype(np.int64), axis=0)])
    hist = np.cumsum(present, axis=0)
    sectors = np.array([sector_of.get(e, "UNKNOWN") for e in P["ents"]])
    rows, elig, univ_by_t = [], [], {}
    for c in range(MIN_HIST, T):
        med = np.nanmedian(np.where(np.isfinite(tv[c - 62:c + 1]), tv[c - 62:c + 1], np.nan), axis=0)
        cand = present[c] & good[c] & (close[c] >= PRICE_FLOOR) & (hist[c] >= MIN_HIST) & np.isfinite(med)
        idx = np.where(cand)[0]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-med[idx], kind="stable")[:TOP_N]]
        univ_by_t[c] = idx
        f1 = _window_ret(cslog, csbad, c - 126, c - 21)[idx]
        mom12 = _window_ret(cslog, csbad, c - 252, c - 21)[idx]
        sec = sectors[idx]
        smed = pd.Series(f1).groupby(sec).transform("median").to_numpy()
        win = np.where(good[c - 125:c - 20, idx], ret[c - 125:c - 20, idx], np.nan)
        nval = np.isfinite(win).sum(axis=0)
        sd = np.where(nval >= 80, np.nanstd(win, axis=0, ddof=1), np.nan)
        hz = [_window_ret(cslog, csbad, c - h, c)[idx] for h in (21, 63, 126, 252)]
        f5 = np.where(np.all(np.isfinite(hz), axis=0), np.sum([x > 0 for x in hz], axis=0), np.nan)
        a_r = np.where(good[c - 62:c + 1, idx], np.abs(ret[c - 62:c + 1, idx]), np.nan)
        a_tv = tv[c - 62:c + 1, idx]
        ill = a_r / np.where(a_tv > 0, a_tv, np.nan)
        f6 = np.where(np.isfinite(ill).sum(axis=0) >= 40, np.nanmean(ill, axis=0), np.nan)
        s21 = np.nanmean(np.where(tv[c - 20:c + 1, idx] > 0, tv[c - 20:c + 1, idx], np.nan), axis=0)
        s126 = np.nanmean(np.where(tv[c - 125:c + 1, idx] > 0, tv[c - 125:c + 1, idx], np.nan), axis=0)
        f7 = np.log(s21 / s126)
        sc = {"F1_MOM_6_1": f1, "F2_SECTOR_REL_MOM": f1 - smed, "F3_SECTOR_MOM": smed,
              "F4_VOL_ADJ_MOM": f1 / sd, "F5_TREND_PERSIST": f5, "F6_AMIHUD": f6,
              "F7_TURNOVER_TREND": f7, "MOM12_1_BENCH": mom12}
        d = P["dates"][c]
        for name, v in sc.items():
            rows.append(pd.DataFrame({"date": d, "symbol": P["ents"][idx], "score": name, "value": v}))
        elig.append(pd.DataFrame({"date": d, "symbol": P["ents"][idx]}))
    # F8: regime = equal-weight universe index above its 200-session mean (membership = latest decision <= day)
    ew = np.full(T, np.nan)
    last_idx = None
    for t in range(T):
        if t in univ_by_t:
            last_idx = univ_by_t[t]
        if last_idx is not None and t > 0:
            g = good[t, last_idx]
            if g.any():
                ew[t] = float(np.mean(ret[t, last_idx][g]))
    lvl = np.cumprod(1 + np.nan_to_num(ew, nan=0.0))
    started = np.cumsum(np.isfinite(ew))
    up = {t for t in univ_by_t if started[t] >= 200 and lvl[t] > np.mean(lvl[t - 199:t + 1])}
    allrows = pd.concat(rows, ignore_index=True)
    f8 = allrows[(allrows["score"] == "F1_MOM_6_1") & allrows["date"].isin(P["dates"][sorted(up)])].copy()
    f8["score"] = "F8_REGIME_MOM"
    allrows = pd.concat([allrows, f8], ignore_index=True)
    return {"rows": allrows, "eligible": pd.concat(elig, ignore_index=True),
            "regime_up_share": len(up) / max(1, len(univ_by_t)), "decision_dates": len(univ_by_t)}


def portfolio(scores: pd.DataFrame, fwd: pd.DataFrame, eligible: pd.DataFrame, *, direction: str = "+",
              stress: float | None = None) -> dict[str, Any]:
    """Top-quintile EW portfolio on non-overlapping 21-session rebalances (engine spacing), net of costs."""
    f = scores.merge(eligible, on=["date", "symbol"]).merge(fwd[["date", "symbol", "fwd"]], on=["date", "symbol"], how="left")
    f = f[np.isfinite(f["value"].astype(float))]
    dates = np.array(sorted(f["date"].unique()))[::H]
    per, prev, out = [], None, []
    for d in dates:
        g = f[f["date"] == d]
        if len(g) < 100:
            continue
        v = g["value"].astype(float) * (-1 if direction == "-" else 1)
        q = pd.qcut(v.rank(method="first"), 5, labels=False)
        top = g[q == 4]
        fill = (lambda s: s.fillna(stress)) if stress is not None else (lambda s: s)
        top_r, bas_r = fill(top["fwd"]).mean(), fill(g["fwd"]).mean()
        names = set(top["symbol"])
        turn = 1.0 if prev is None else len(names - prev) / max(1, len(names))
        prev = names
        out.append({"date": str(pd.Timestamp(d).date()), "top": float(top_r), "basket": float(bas_r),
                    "turnover": turn, "top_net": float(top_r - turn * COST),
                    "unmeasured_top": float(top["fwd"].isna().mean())})
    df = pd.DataFrame(out)
    if df.empty:
        return {"periods": 0}
    ex = df["top_net"] - df["basket"]
    n = len(ex)
    se = float(ex.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t = float(ex.mean() / se) if se and se > 0 else float("nan")
    from scipy import stats as _st
    p1 = float(1 - _st.t.cdf(t, n - 1)) if np.isfinite(t) else None

    def summ(x):
        eq = np.cumprod(1 + x)
        dd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
        ann = float(eq[-1] ** (12 / len(x)) - 1)
        vol = float(np.std(x, ddof=1) * math.sqrt(12))
        cash = (1 + CASH_ANNUAL) ** (1 / 12) - 1
        return {"ann_return": ann, "ann_vol": vol, "sharpe_rf0": float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(12)),
                "sharpe_rf6_5": float((np.mean(x) - cash) / np.std(x, ddof=1) * math.sqrt(12)), "max_drawdown": dd}
    return {"periods": n, "first": df["date"].iloc[0], "last": df["date"].iloc[-1],
            "net_excess_mean": float(ex.mean()), "net_excess_t": t, "net_excess_p_one_sided": p1,
            "mean_turnover": float(df["turnover"].mean()), "cost_drag_per_year": float(df["turnover"].mean() * COST * 12),
            "top_net": summ(df["top_net"].to_numpy()), "basket": summ(df["basket"].to_numpy()),
            "cash_annual": CASH_ANNUAL, "unmeasured_top_mean": float(df["unmeasured_top"].mean())}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, keep, stop = len(order), {}, False
    for i, k in enumerate(order):
        ok = (not stop) and pvals[k] <= alpha / (m - i)
        stop = stop or not ok
        keep[k] = ok
    return keep


def run_stage(stage: str, out: str | Path, *, only: list[str] | None = None) -> dict[str, Any]:
    check_frozen()
    if not D2_MARKER.exists():
        raise SystemExit("XS8 is BLOCKED: owner decision D2 (private research use of the held NSE archives) is not confirmed")
    from research.factor_eval import evaluate_factor, forward_returns
    from scan.sector_heat import _load_map
    P = load_panel(PANELS[stage])
    S = compute_scores(P, _load_map())
    if stage == "A":                                   # A2: label windows must end before 2018-01-01
        ds = pd.Series(P["dates"])
        ok_dates = set(ds[[i + H < len(ds) and str(pd.Timestamp(ds[i + H]).date()) < STAGE_A_OUTCOMES_BEFORE
                           for i in range(len(ds))]])
        S["rows"] = S["rows"][S["rows"]["date"].isin(ok_dates)]
        S["eligible"] = S["eligible"][S["eligible"]["date"].isin(ok_dates)]
    fwd = forward_returns(P["long"], H)
    names = [s for s in SCORES if not only or s in only]
    rep: dict[str, Any] = {"spec": "PR-2026-12-07-XS8+A1", "spec_sha256": FROZEN_SHA256,
                           "amendment_sha256": spec_sha256(AMEND_PATH), "amendment2_sha256": spec_sha256(AMEND2_PATH), "stage": stage, "panel": PANELS[stage],
                           "panel_content_sha256": P["integrity"].get("content_sha256"),
                           "decision_dates": S["decision_dates"], "regime_up_share": S["regime_up_share"],
                           "scores": {}}
    pvals = {}
    for name in names + ["MOM12_1_BENCH"]:
        rows = S["rows"][S["rows"]["score"] == name][["date", "symbol", "value"]]
        ev = evaluate_factor(rows, P["long"], H, quantiles=5, eligible=S["eligible"], round_trip_cost=COST,
                             min_names=100, forward=fwd)
        ro = ev.get("rank_ic_overlap_robust") or {}
        t, p2 = ro.get("t"), ro.get("p_two_sided")
        if name in TWO_SIDED or p2 is None or t is None:
            p = p2
        else:
            p = p2 / 2 if t > 0 else 1 - p2 / 2
        direction = "+"
        if name in TWO_SIDED and t is not None and t < 0:
            direction = "-"
        port = portfolio(rows, fwd, S["eligible"], direction=direction)
        stress = portfolio(rows, fwd, S["eligible"], direction=direction, stress=-0.5)
        stress100 = portfolio(rows, fwd, S["eligible"], direction=direction, stress=-1.0)
        rep["scores"][name] = {"rank_ic_overlap_robust": ro, "p_registered": p, "direction_used": direction,
                               "engine": {k: ev.get(k) for k in ("annualised", "top_turnover_per_rebalance",
                                          "quantile_mean_forward", "unmeasured_share_by_quantile",
                                          "top_minus_basket_net_non_overlapping", "mean_names_per_date", "counts")},
                               "portfolio": port, "portfolio_stress_minus50": stress, "portfolio_stress_minus100": stress100}
        if name != "MOM12_1_BENCH":
            pvals[name] = p if p is not None else 1.0
    if stage == "A":
        h = holm(pvals, 0.05)
        rep["holm"] = h
        rep["nominated"] = [k for k, v in h.items() if v
                            and (rep["scores"][k]["portfolio"].get("net_excess_mean") or 0) > 0
                            and (rep["scores"][k]["portfolio_stress_minus50"].get("net_excess_mean") or 0) > 0]
    body = json.dumps(rep, indent=1, default=str, sort_keys=True)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(body)
    tmp.replace(out)
    return rep


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("A", "B"))
    ap.add_argument("--only", help="comma-separated scores (stage B: the stage-A nominated set only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.stage == "B" and not a.only:
        raise SystemExit("stage B evaluates only the stage-A nominated scores (--only)")
    rep = run_stage(a.stage, a.out, only=a.only.split(",") if a.only else None)
    print(json.dumps({k: rep.get(k) for k in ("stage", "decision_dates", "holm", "nominated")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
