"""H-INS-01: insider open-market purchases, NSE cash equities.  PRE-REGISTERED, NOT RUN.

``run`` refuses to execute without ``authorization.json`` bound to
``protocol_sha256()`` (PROTOCOL + this source file + the overlay source),
refuses reserved-period input, and claims the single look atomically after all
outcome-free preparation.  ``preflight`` performs every input check without
computing any post-decision return.

Mechanism.  Promoters, directors and key managers know more about their firm
than outside investors; buying shares in the open market with their own money
is a costly, credible signal (Seyhun 1986; Lakonishok & Lee 2001; Jeng, Metrick
& Zeckhauser 2003; Cohen, Malloy & Pomorski 2012).  Under SEBI PIT, the
disclosure becomes public on exchange dissemination, typically ~2 days after the
trade.  Hypothesis: liquid NSE stocks bought by insiders outperform comparable
stocks over the following six months, by enough to survive realistic costs.

Distinct from every earlier test: the information is insider trading
disclosures, not prices or results; benchmarks are characteristic-matched
(liquidity x 12-1 momentum) so a momentum or liquidity tilt cannot pass the
information gate; the implementation uses fixed slots funded from an
INVESTABLE index (no daily re-equalisation, the H-EAR-01 lesson).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research.events import ear_study as ear
from research.events import overlay as ov

PROTOCOL = {
    "id": "H-INS-01",
    "events": ("SEBI-PIT disclosures classified OPEN_MARKET_PURCHASE (Market Purchase + Buy, equity shares) by "
               "Promoters / Promoter Group / Director / Key Managerial Personnel, value >= Rs 10 lakh per disclosure, "
               "no timing error; aggregated per (symbol, entry session)"),
    "public_time": "exchange dissemination timestamp; entry at the open of the first session whose 09:15 open follows it",
    "universe_at_day_minus_1": {"series": "EQ", "isin_prefix": "INE", "min_history_sessions_of_80": 60,
                                "median_turnover_20_lacs_min": 200.0},
    "issuer_continuity": "observed bar ISIN issuer (first 7 chars) unchanged from day -1 through exit; a break freezes",
    "repeat_rule": "a symbol with a slot opened in the previous 120 sessions does not open another (repeat buys counted)",
    "holding_sessions": 120,
    "burn_in_sessions": 252,
    "matched_control": ("equal-weight basket of the 10 eligible names at day -1, in the same tercile of 20-session "
                        "median turnover, nearest in 12-1 total-return momentum percentile; excludes names with an "
                        "insider purchase event in the prior 120 sessions; identical slot timing; an event with fewer "
                        "than 5 available controls is dropped and counted"),
    "funding_asset": "Nifty MidSmallcap 400 (official NSE index; price legs + reported dividend yield / 252), "
                     "minus 0.30%/yr expense",
    "slots": {"weight": 0.01, "max": 100},
    "costs_one_way": {"stock_turnover_ge_10cr": 0.0016, "stock_turnover_2_to_10cr": 0.0030, "fund": 0.0005,
                      "stress_multiplier": 1.6},
    "sample": {"last_exit_on_or_before": "2025-10-31", "reserve": "input rows on/after 2025-11-01 are refused"},
    "inference": {"bootstrap": "stationary block, research.harness.block_bootstrap_mean_ci", "n_boot": 5000,
                  "seed": 20261130, "alpha_one_sided": 0.05, "family": "single look; H-EAR-01 recorded separately"},
    "advance_if_all": ["INFORMATION: one-sided 95% lower bound of mean monthly (event book - matched-control book) "
                       "gross excess > 0, with covariate balance: mean |event - control momentum percentile| <= 0.05",
                       "ECONOMICS: mean monthly overlay excess over the funding asset > 0 at base AND stress costs",
                       ">= 48 evaluated months and >= 20 mean occupied slots"],
    "reject_if": "mean monthly event-minus-control gross excess <= 0",
    "otherwise": "INCONCLUSIVE",
    "status_on_advance": "DISCOVERY ONLY: prospective confirmation on disclosures after the freeze date required",
    "reported_not_gated": ["by insider category", "within 10 sessions after a results release vs not",
                           "by event value tercile", "yearly", "overlay vs equal-weight eligible basket",
                           "correlation of monthly information excess with a 12-1 momentum portfolio",
                           "skipped slots (capacity / funding / untradeable open)"],
}

FUND_INDEX = "Nifty MidSmallcap 400"
FUND_EXPENSE_PER_DAY = 0.0030 / 252


def protocol_sha256() -> str:
    from research.events import insider as ins
    src = b"\n".join(Path(m.__file__).read_bytes() for m in (__import__(__name__, fromlist=["x"]), ov, ear, ins))
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode() + b"\n" + src).hexdigest()


def index_legs(index_dir, dates, name=FUND_INDEX):
    """Official NSE index legs aligned to panel rows: (gap, intraday, dividend), NaN where absent."""
    rows = []
    for f in Path(index_dir).glob("*.csv"):
        try:
            x = pd.read_csv(f)
        except Exception:
            continue
        x.columns = [c.strip() for c in x.columns]
        if "Index Name" not in x:
            continue
        x = x[x["Index Name"].astype(str).str.strip().str.lower() == name.lower()]
        if len(x):
            rows.append(pd.DataFrame({"date": pd.to_datetime(x["Index Date"], format="%d-%m-%Y", errors="coerce"),
                                      "open": pd.to_numeric(x["Open Index Value"], errors="coerce"),
                                      "close": pd.to_numeric(x["Closing Index Value"], errors="coerce"),
                                      "dy": pd.to_numeric(x.get("Div Yield"), errors="coerce")}))
    ix = pd.concat(rows).dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()
    ix = ix.reindex(pd.DatetimeIndex(dates))
    gap = ix["open"] / ix["close"].shift(1) - 1
    intra = ix["close"] / ix["open"] - 1 - FUND_EXPENSE_PER_DAY
    div = ix["dy"].fillna(0) / 100 / 252
    return gap.to_numpy(), intra.to_numpy(), div.to_numpy()


def _prepare_events(events, R, T, ISIN, ordeq, official, gap_day):
    """Schedule events: eligibility, issuer continuity, repeat rule, entry/exit on the official grid."""
    u = PROTOCOL["universe_at_day_minus_1"]
    hist = R.notna().astype(float).rolling(80, min_periods=1).sum()
    med = T.rolling(20, min_periods=15).median()
    elig = ordeq & (med >= u["median_turnover_20_lacs_min"]) & (hist >= u["min_history_sessions_of_80"])
    Ev, Mv, Iv = elig.to_numpy(), med.to_numpy(), (ISIN.to_numpy() if ISIN is not None else None)
    pos = {d: i for i, d in enumerate(R.index)}
    col = {s: j for j, s in enumerate(R.columns)}
    H, burn, n = PROTOCOL["holding_sessions"], PROTOCOL["burn_in_sessions"], len(R.index)
    last_open, out = {}, []
    for r in events.sort_values("entry").itertuples(index=False):
        k, j = pos.get(pd.Timestamp(r.entry)), col.get(r.symbol)
        rec = {"symbol": r.symbol, "entry": r.entry, "value": r.value, "categories": r.categories, "status": None,
               "k_entry": None, "k_exit": None, "k_break": None, "exit_at_mark": False, "cost": None}
        if k is None or j is None:
            rec["status"] = "NOT_IN_PANEL"
        elif k < max(burn, 1) or official[-1] < official[k] + H - 1:
            rec["status"] = "OUTSIDE_WINDOW"
        elif gap_day.iloc[k]:
            rec["status"] = "ENTRY_SESSION_AFTER_MISSING_SESSION"
        elif not Ev[k - 1, j]:
            rec["status"] = "INELIGIBLE_AT_DAY_MINUS_1"
        elif r.symbol in last_open and k - last_open[r.symbol] < H:
            rec["status"] = "REPEAT_WITHIN_OPEN_WINDOW"
        else:
            issuer = str(Iv[k - 1, j])[:7] if Iv is not None else None
            observed = lambda kk: Iv is not None and isinstance(Iv[kk, j], str) and bool(Iv[kk, j])
            if observed(k) and str(Iv[k, j])[:7] != issuer:
                rec["status"] = "ISSUER_MISMATCH_AT_ENTRY"
            else:
                target = official[k] + H - 1
                k_exit = int(np.searchsorted(official, target, side="left"))
                k_break = next((kk for kk in range(k + 1, k_exit + 1) if observed(kk)
                                and str(Iv[kk, j])[:7] != issuer), n)
                c = PROTOCOL["costs_one_way"]
                rec.update(status="SCHEDULED", k_entry=k, k_exit=k_exit, k_break=k_break,
                           exit_at_mark=bool(official[k_exit] != target),
                           cost=c["stock_turnover_ge_10cr"] if Mv[k - 1, j] >= 1000 else c["stock_turnover_2_to_10cr"])
                last_open[r.symbol] = k
        out.append(rec)
    return pd.DataFrame(out), elig


def _matched_controls(sched, R, I, T, elig, event_symbols_by_k):
    """Per scheduled event: daily EW returns of its liquidity x momentum matched control basket."""
    n = len(R.index)
    Rv, Iv = R.to_numpy(), I.to_numpy()
    mom = np.expm1(np.log1p(R.fillna(0).clip(lower=-0.999)).rolling(231).sum().shift(21)).to_numpy()   # 12-1
    med = T.rolling(20, min_periods=15).median().to_numpy()
    E = elig.to_numpy()
    col = {s: j for j, s in enumerate(R.columns)}
    controls, sizes, gaps = {}, {}, {}
    for r in sched.itertuples(index=False):
        k, j = int(r.k_entry), col[r.symbol]
        names = np.flatnonzero(E[k - 1])
        names = names[np.isfinite(mom[k - 1, names]) & np.isfinite(med[k - 1, names])]
        if j not in names or len(names) < 30:
            controls[r.Index_id], sizes[r.Index_id] = None, 0
            continue
        lt = np.quantile(med[k - 1, names], [1 / 3, 2 / 3])
        tercile = lambda c: int(np.searchsorted(lt, med[k - 1, c], side="right"))
        mvals = mom[k - 1, names]
        pct = {c: float((mvals < mom[k - 1, c]).mean()) for c in names}          # momentum percentile
        busy = set().union(*[event_symbols_by_k.get(kk, set()) for kk in range(max(0, k - 120), k + 1)])
        pool = [c for c in names if c != j and tercile(c) == tercile(j) and R.columns[c] not in busy]
        same = sorted(pool, key=lambda c: (abs(pct[c] - pct[j]), R.columns[c]))[:10]
        gaps[r.Index_id] = pct[j] - float(np.mean([pct[c] for c in same])) if same else np.nan
        if len(same) < 5:
            controls[r.Index_id], sizes[r.Index_id] = None, len(same)
            continue
        ret = np.zeros(n)
        ret[k] = np.nanmean(Iv[k, same])                                 # bought at the open
        for kk in range(k + 1, int(r.k_exit) + 1):
            v = Rv[kk, same]
            ret[kk] = np.nanmean(v) if np.isfinite(v).any() else 0.0
        controls[r.Index_id], sizes[r.Index_id] = np.nan_to_num(ret), len(same)
    return controls, sizes, gaps


def _monthly(daily):
    g = daily.groupby([daily.index.year, daily.index.month])
    return g.apply(lambda x: float(np.prod(1 + x) - 1))


def _bound(m):
    from research.harness import block_bootstrap_mean_ci
    inf = PROTOCOL["inference"]
    b = block_bootstrap_mean_ci(m.to_numpy(), n_boot=inf["n_boot"], alpha=2 * inf["alpha_one_sided"], seed=inf["seed"])
    return {"months": int(len(m)), "mean": float(m.mean()), "one_sided_lower": b["ci_lower"],
            "yearly": {str(k): float(v) for k, v in m.groupby(level=0).mean().items()}}


def _setup(returns, bars, events, index_dir):
    ear._check_inputs(returns, bars, events.rename(columns={"entry": "day0"}))
    R, G, I, S, F, D, T, ISIN, O, C, ordeq, PG, DY, open_ok, close_ok, official, gap_day = ear._prepare(returns, bars)
    if len(R.index) <= PROTOCOL["burn_in_sessions"] + PROTOCOL["holding_sessions"]:
        raise ValueError("panel too short for burn-in + holding")
    fg, fi, fd = index_legs(index_dir, R.index)
    if np.isnan(fi[PROTOCOL["burn_in_sessions"]:]).mean() > 0.02:
        raise ValueError("funding index legs missing on more than 2% of evaluated sessions")
    sched, elig = _prepare_events(events, R, T, ISIN, ordeq, official, gap_day)
    return dict(R=R, I=I, S=S, T=T, PG=PG, DY=DY, open_ok=open_ok, close_ok=close_ok, fund=(fg, fi, fd),
                sched=sched, elig=elig)


def preflight(returns, bars, events, index_dir):
    """Every input check of the look; counts only; no post-decision return; no claim."""
    s = _setup(returns, bars, events, index_dir)
    return {"sessions": int(len(s["R"].index)), "events": int(len(events)),
            "schedule": s["sched"]["status"].value_counts().to_dict(),
            "fund_index_coverage": float(1 - np.isnan(s["fund"][1]).mean()), "protocol_sha256": protocol_sha256()}


def run(out_dir, *, returns, bars, events, index_dir):
    out = Path(out_dir)
    digest = protocol_sha256()
    auth = out / "authorization.json"
    if not auth.exists() or json.loads(auth.read_text()).get("protocol_sha256") != digest:
        raise PermissionError(f"H-INS-01 is not authorized for protocol {digest}")
    s = _setup(returns, bars, events, index_dir)                       # outcome-free; failures happen before the claim
    try:
        fd_ = os.open(out / "claim.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError:
        raise PermissionError("H-INS-01 look already claimed or spent") from None
    os.write(fd_, json.dumps({"protocol_sha256": digest}).encode())
    os.close(fd_)
    R, sched = s["R"], s["sched"]
    sch = sched[sched["status"] == "SCHEDULED"].copy().reset_index(drop=True)
    sch["Index_id"] = np.arange(len(sch))
    by_k = {}
    for r in sched.itertuples(index=False):
        if r.k_entry is not None and not pd.isna(r.k_entry):
            by_k.setdefault(int(r.k_entry), set()).add(r.symbol)
    for r in events.itertuples(index=False):                           # all purchase events mark names busy
        k = R.index.get_indexer([pd.Timestamp(r.entry)])[0]
        if k >= 0:
            by_k.setdefault(int(k), set()).add(r.symbol)
    controls, sizes, gaps = _matched_controls(sch, R, s["I"], s["T"], s["elig"], by_k)
    sch["control_size"] = sch["Index_id"].map(sizes)
    sch = sch[sch["Index_id"].map(lambda i: controls[i] is not None)].copy()
    gap = sch["Index_id"].map(gaps)
    balance = {"mean_momentum_pct_gap": float(gap.mean()), "mean_abs_momentum_pct_gap": float(gap.abs().mean())}
    first = R.index[PROTOCOL["burn_in_sessions"]]
    legs = (s["PG"], s["I"], s["DY"], s["S"])
    ev_book = ov.slot_book(sch, *legs).loc[first:]
    ct_book = ov.slot_book(sch, *legs, control_returns=controls).loc[first:]
    info_daily = (ev_book["ret"] - ct_book["ret"]).where(ev_book["n"] > 0, 0.0)
    info = _bound(_monthly(info_daily))
    fg, fi, fdv = s["fund"]
    sl = PROTOCOL["slots"]
    c = PROTOCOL["costs_one_way"]
    res = {"protocol_sha256": digest, "schedule": sched["status"].value_counts().to_dict(),
           "evaluated_events": int(len(sch)), "median_control_size": float(sch["control_size"].median()),
           "information": info, "matching_balance": balance, "mean_occupied_slots": float(ev_book["n"].mean())}
    for label, mult in (("base", 1.0), ("stress", c["stress_multiplier"])):
        cost = {int(i): float(v) * mult for i, v in zip(sch["Index_id"], sch["cost"])}
        o = ov.funding_overlay(sch, *legs, np.nan_to_num(fg), np.nan_to_num(fi), np.nan_to_num(fdv),
                               slot_weight=sl["weight"], max_slots=sl["max"], cost_stock=cost,
                               cost_fund=c["fund"] * mult, open_ok=s["open_ok"], close_ok=s["close_ok"]).loc[first:]
        m = _monthly(o["book"]) - _monthly(o["fund"])
        res[f"economics_{label}"] = {**_bound(m), "mean_slots": float(o["slots"].mean()),
                                     "mean_monthly_cost": float(_monthly(o["cost"]).mean()),
                                     "skipped": o.attrs["skipped"]}
    # reported, not gated
    for name, mask in (("promoter_or_group", sch["categories"].str.contains("Promoter")),
                       ("director_or_kmp_only", ~sch["categories"].str.contains("Promoter"))):
        sub = sch[mask]
        if len(sub):
            e = ov.slot_book(sub, *legs).loc[first:]
            cc = ov.slot_book(sub, *legs, control_returns=controls).loc[first:]
            res[f"information_{name}"] = float(_monthly((e["ret"] - cc["ret"]).where(e["n"] > 0, 0.0)).mean())
    mom = ear.momentum_monthly_excess(R, s["elig"], R.where(s["elig"].shift(1, fill_value=False)).mean(axis=1))
    both = pd.concat([_monthly(info_daily).rename("info"), mom.rename("mom")], axis=1).dropna()
    res["corr_information_with_momentum"] = float(both.corr().iloc[0, 1]) if len(both) > 6 else None
    crit = [info["one_sided_lower"] > 0 and balance["mean_abs_momentum_pct_gap"] <= 0.05,
            res["economics_base"]["mean"] > 0, res["economics_stress"]["mean"] > 0,
            info["months"] >= 48 and res["mean_occupied_slots"] >= 20]
    res["criteria"] = crit
    res["verdict"] = ("ADVANCE_TO_PROSPECTIVE_CONFIRMATION" if all(crit)
                      else "REJECTED" if info["mean"] <= 0 else "INCONCLUSIVE")
    fd2 = os.open(out / "result.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd2, "w") as fh:
        fh.write(json.dumps(res, indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    return res
