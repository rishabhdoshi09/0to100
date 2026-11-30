"""H-INS-02 reporting addendum: pre-registered secondary reports, NOT gated.

Registered before the look (see docs/research/h_ins_02_reporting_addendum.md).
The verdict comes only from ``ins02_study.run``.  This module runs only AFTER
an immutable ``result.json`` exists for the authorized protocol hash, re-verifies
the same bound inputs, reproduces the headline information means exactly (and
refuses to report if it cannot), and writes one immutable ``report.json``:

R1  dividend-omission sensitivity: information means with dividend legs set to
    zero for both books (the 2014-19 admission condition);
R2  executable Rs 1 lakh book (research.execution_sim, approved limits: 5 names,
    10% per name, 1% risk at a 10% stop, whole shares, DP-inclusive costs) that
    buys each family-A event at its entry open, largest disclosed value first,
    and holds >= 120 sessions; vs the broad event book and the Nifty 500 proxy;
R3  information mean for events entered while Nifty 500 is >= 15% below its
    252-session high (at day -1) vs the rest;
R4  economics with Nifty MidSmallcap 400 (theoretical, 0.30%/yr) as the funding leg.

Withdrawn BEFORE the look (never computed): stake-change terciles, multi-filer
clusters, within-10-sessions-after-results split.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research import execution_sim as es
from research.events import ins02_study as s2
from research.events import ins_study as ins1
from research.events import insider
from research.events import overlay as ov


def _named_index_legs(index_dir, dates, aliases, expense_per_year):
    """Index legs by NSE FILE-NAME date (never the content date: see h_ins_01_result note 2); None if absent."""
    rows = []
    for f in Path(index_dir).glob("*.csv"):
        try:
            x = pd.read_csv(f)
        except Exception:
            continue
        x.columns = [c.strip() for c in x.columns]
        if "Index Name" not in x:
            continue
        x = x[x["Index Name"].astype(str).str.strip().str.lower().isin([a.lower() for a in aliases])]
        if not len(x):
            continue
        named = pd.to_datetime(Path(f).name[:8], format="%d%m%Y", errors="coerce")
        date = pd.to_datetime(x["Index Date"], format="%d-%m-%Y", errors="coerce") if pd.isna(named) \
            else pd.Series(named, index=x.index)
        rows.append(pd.DataFrame({"date": date, "open": pd.to_numeric(x["Open Index Value"], errors="coerce"),
                                  "close": pd.to_numeric(x["Closing Index Value"], errors="coerce"),
                                  "dy": pd.to_numeric(x.get("Div Yield"), errors="coerce")}))
    if not rows:
        return None
    ix = pd.concat(rows).dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()
    ix = ix.reindex(pd.DatetimeIndex(dates))
    gap = ix["open"] / ix["close"].shift(1) - 1
    intra = ix["close"] / ix["open"] - 1 - expense_per_year / 252
    return gap.to_numpy(), intra.to_numpy(), (ix["dy"].fillna(0) / 100 / 252).to_numpy()


def _info_monthly(sch, legs, controls, first):
    ev = ov.slot_book(sch, *legs).loc[first:]
    ct = ov.slot_book(sch, *legs, control_returns=controls).loc[first:]
    return ins1._monthly(ev["ret"] - ct["ret"]), ev


def report(out_dir, *, panel_dir, pit_paths, index_dir) -> dict:
    out = Path(out_dir)
    res_path = out / "result.json"
    if not res_path.exists():
        raise PermissionError("the reporting addendum runs only after the H-INS-02 look has produced result.json")
    result = json.loads(res_path.read_text())
    digest = s2.protocol_sha256()
    if result.get("protocol_sha256") != digest:
        raise PermissionError("result.json was produced under a different protocol hash")
    auth = json.loads((out / "authorization.json").read_text())
    paths = s2.input_paths(panel_dir, pit_paths)
    s2._verify_inputs(auth, paths, index_dir)
    returns, bars = pd.read_parquet(paths["returns.parquet"]), pd.read_parquet(paths["bars.parquet"])
    pit = insider.load_pit(sorted(pit_paths))
    s = s2._setup(returns, bars, pit, index_dir)
    R = s["R"]
    first = R.index[s2.PROTOCOL["burn_in_sessions"]]
    legs = (s["PG"], s["I"], s["DY"], s["S"])
    legs_no_div = (s["PG"], s["I"], s["DY"] * 0.0, s["S"])
    busy = {}
    for f in s["families"].values():
        for r in f["events"].itertuples(index=False):
            k = R.index.get_indexer([pd.Timestamp(r.entry)])[0]
            if k >= 0:
                busy.setdefault(int(k), set()).add(r.symbol)
    # Nifty 500 stress state at day -1 (price index, official file dates)
    fg, fi, fdv = s["fund"]
    lvl = np.cumprod(1 + np.nan_to_num(fg)) * np.cumprod(1 + np.nan_to_num(fi))
    lvl = pd.Series(lvl, index=R.index)
    drawdown = lvl / lvl.rolling(252, min_periods=60).max() - 1
    rep = {"protocol_sha256": digest, "families": {}, "withdrawn_before_look":
           ["stake-change terciles", "multi-filer clusters", "within 10 sessions after results"]}
    for fam, f in s["families"].items():
        sched = f["sched"]
        sch = sched[sched["status"] == "SCHEDULED"].copy().reset_index(drop=True)
        sch["Index_id"] = np.arange(len(sch))
        controls, sizes, gaps = ins1._matched_controls(sch, R, s["I"], s["T"], s["elig"], busy)
        sch = sch[sch["Index_id"].map(lambda i: controls[i] is not None)].copy()
        if not len(sch):
            rep["families"][fam] = {"evaluated_events": 0}
            continue
        info_m, ev_book = _info_monthly(sch, legs, controls, first)
        headline = (result["families"].get(fam) or {}).get("information", {}).get("mean")
        if headline is None or abs(float(info_m.mean()) - float(headline)) > 1e-12:
            raise RuntimeError(f"{fam}: could not reproduce the headline information mean; refusing to report")
        nodiv_m, _ = _info_monthly(sch, legs_no_div, controls, first)
        stressed = sch["k_entry"].map(lambda k: bool(drawdown.iloc[int(k) - 1] <= -0.15)
                                      if np.isfinite(drawdown.iloc[int(k) - 1]) else False)
        split = {}
        for label, mask in (("stressed_entry", stressed), ("calm_entry", ~stressed)):
            sub = sch[mask.to_numpy()]
            if len(sub):
                m, _ = _info_monthly(sub, legs, controls, first)
                split[label] = {"events": int(len(sub)), "information_mean": float(m.mean())}
            else:
                split[label] = {"events": 0}
        msc_legs = _named_index_legs(index_dir, R.index, ("Nifty MidSmallcap 400", "NIFTY MIDSMALLCAP 400"), 0.0030)
        c, sl = s2.PROTOCOL["costs_one_way"], s2.PROTOCOL["slots"]
        cost = {int(i): (c["stock_turnover_ge_10cr"] if liq else c["stock_turnover_2_to_10cr"])
                for i, liq in zip(sch["Index_id"], sch["liquid"])}
        if msc_legs is None or np.isnan(msc_legs[1][s2.PROTOCOL["burn_in_sessions"]:]).mean() > 0.02:
            msc = None
        else:
            gm, gi, gd = msc_legs
            o = ov.funding_overlay(sch, *legs, np.nan_to_num(gm), np.nan_to_num(gi), np.nan_to_num(gd),
                                   slot_weight=sl["weight"], max_slots=sl["max"], cost_stock=cost,
                                   cost_fund=c["fund"], open_ok=s["open_ok"], close_ok=s["close_ok"]).loc[first:]
            msc = ins1._monthly(o["book"]) - ins1._monthly(o["fund"])
        rep["families"][fam] = {
            "evaluated_events": int(len(sch)),
            "R1_information_mean_price_only": float(nodiv_m.mean()),
            "R1_information_mean_with_dividends": float(info_m.mean()),
            "R3_stress_split": split,
            "R4_economics_vs_midsmallcap400_theoretical": ({"months": int(len(msc)), "mean": float(msc.mean())}
                                                           if msc is not None else {"status": "UNAVAILABLE"}),
        }
        if fam == "A_all_insiders":
            rep["R2_executable_book"] = _executable(sch, R, returns, bars, ev_book, fg, fi, fdv)
    fd = os.open(out / "report.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rep, indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    return rep


def _executable(sch, R, returns, bars, ev_book, fg, fi, fdv) -> dict:
    """Rs 1 lakh under the approved limits, buying events at their entry open (decision = day -1 close)."""
    dates = R.index
    sc = pd.DataFrame({"date": [dates[int(k) - 1] for k in sch["k_entry"]], "symbol": sch["symbol"].to_numpy(),
                       "value": sch["value"].astype(float).to_numpy()})
    rules = es.BookRules(rebalance_every=1, min_hold_sessions=s2.PROTOCOL["holding_sessions"], keep_rank=1)
    lo = pd.Timestamp(dates[s2.PROTOCOL["burn_in_sessions"]])
    b = bars[pd.to_datetime(bars["date"]) >= lo]
    r = returns[pd.to_datetime(returns["date"]) >= lo]
    book = es.simulate_book(sc[sc["date"] >= lo], b, r, rules)
    proxy = pd.Series((1 + np.nan_to_num(fg)) * (1 + np.nan_to_num(fi)) - 1 + np.nan_to_num(fdv), index=dates).loc[lo:]
    broad = ev_book["ret"].where(ev_book["n"] > 0)
    return {"summary": {k: v for k, v in book.summary.items() if k != "rules"}, "rules": book.summary["rules"],
            "vs_broad_event_book": es.implementation_gap(book, broad.dropna()),
            "vs_nifty500_theoretical_proxy": es.implementation_gap(book, proxy)}
