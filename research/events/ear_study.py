"""H-EAR-01: earnings-announcement-return drift, long-only NSE cash equities.

PRE-REGISTERED.  This module computes outcomes only through :func:`run`, which
refuses to execute unless ``authorization.json`` in the output directory binds
the owner's approval to the exact protocol hash below (which covers this
source file).  Nothing here is executed on real outcomes by tests.

Mechanism.  Investors underreact to quarterly results (limited attention,
gradual diffusion).  The market's own two-day abnormal reaction is a
model-free surprise measure (Brandt, Kishore, Santa-Clara & Venkatachalam
2008; Chan, Jegadeesh & Lakonishok 1996).  Stocks with the strongest positive
reaction should keep outperforming the eligible market for weeks.

Why it is not a renamed failure.  Every prior test ranked generic price paths
on fixed calendar windows (scanner patterns, 12-1 momentum, low volatility,
reversal, continuation, turnover, overnight gap, PIVOT-01 multifactor).  EAR
ranks only issuers with a dated, exchange-timestamped information shock and
measures the response to that shock alone; non-announcers are never ranked.
Its correlation with generic momentum is REPORTED, not assumed away.

The rules are in ``PROTOCOL``; ``docs/research/h_ear_01_protocol.md`` is the
human-readable copy.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL = {
    "id": "H-EAR-01",
    "universe": {"isin_prefix": "INE", "series": "EQ", "min_history_sessions_of_80": 60,
                 "median_turnover_20_lacs_min": 1000.0, "eligibility_as_of": "close of day -1"},
    "event": "earliest exchange broadcast per (ISIN, quarter-end); day0 by research.events.earnings.assign_day0",
    "ear": "prod(1+r_i) - prod(1+b) over day0 and day0+1 total returns; both days must be status OK",
    "basket": ("equal-weight mean total return of names eligible at the prior close (available case); on a "
               "market-wide missing session both basket and positions earn only the intraday leg"),
    "selection": {"quantile": 0.80, "reference_window_sessions": 250, "min_reference_events": 500,
                  "reference": "EARs measured strictly before the candidate's measurement close"},
    "entry": "open of day0+2 (bar-simulated); no trade that day = NO_ENTRY, excluded and counted",
    "holding_sessions": 50,
    "secondary_holding_sessions": [20],
    "weighting": ("equal weight; incumbents earn the overnight leg on prior-close weights, entrants are bought "
                  "at the open, exits sold at their last close; re-equalised only when composition changes; "
                  "turnover measured on executable weights at each trade"),
    "no_positions": "capital in the basket that day (excess 0); days below 10 positions are reported",
    "costs_bps_one_way": {"base": 16, "stress": 26},
    "unresolved_path": "position stops earning at the last valid mark; -100% sensitivity reported",
    "exit_unavailable": "last valid close; -30% sensitivity reported",
    "sample": {"first_entry_after_burn_in_sessions": 250, "last_exit_on_or_before": "2025-10-31",
               "reserve": "input rows on/after 2025-11-01 are refused"},
    "statistic": "mean monthly net excess vs basket (compounded within calendar month)",
    "inference": {"bootstrap": "stationary block, research.harness.block_bootstrap_mean_ci", "n_boot": 5000,
                  "seed": 20261129, "hac": "Newey-West lag 3", "family_looks": 1, "alpha_one_sided": 0.05},
    "advance_if_all": ["one-sided lower bound of mean monthly net excess (base cost) > 0",
                       "mean monthly net excess under stress cost > 0",
                       "mean monthly gross excess of selected minus all-measured-events portfolio > 0",
                       ">= 48 evaluated months and mean open positions >= 20"],
    "reject_if": "mean monthly net excess (base cost) <= 0",
    "otherwise": "INCONCLUSIVE",
    "status_on_advance": "DISCOVERY ONLY: requires prospective confirmation on events after the freeze date",
    "reported_not_gated": ["bottom-quintile portfolio", "correlation of daily excess with a 12-1 momentum top-quintile "
                           "excess", "release-bucket split", "yearly means", "position counts", "coverage"],
}


def protocol_sha256() -> str:
    src = Path(__file__).read_bytes()
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode() + b"\n" + src).hexdigest()


# ------------------------------------------------------------- mechanics ----
def eligibility(R, ordinary_eq, turnover):
    hist = R.notna().astype(float).rolling(80, min_periods=1).sum()
    med20 = turnover.rolling(20, min_periods=15).median()
    u = PROTOCOL["universe"]
    return ordinary_eq & (med20 >= u["median_turnover_20_lacs_min"]) & (hist >= u["min_history_sessions_of_80"])


def basket_returns(R, elig, G=None, I=None):
    """Available-case EW basket of names eligible at the prior close.

    Returns (close-to-close, coverage) and, when ``G``/``I`` are given, the
    overnight and intraday legs.  On a market-wide missing session the
    close-to-close mean is unknown; the basket then earns its intraday leg,
    the same leg the strategy earns that day.
    """
    prior = elig.shift(1, fill_value=False)
    masked = R.where(prior)
    cc, cov = masked.mean(axis=1), masked.notna().sum(axis=1)
    if G is None:
        return cc, cov
    gap = G.where(prior).mean(axis=1)
    intra = I.where(prior).mean(axis=1)
    cc = cc.where(cc.notna(), intra)
    return cc, cov, gap, intra


def measure_ears(events, R, elig, basket, isin=None):
    """EAR per event, known at the close of day0+1.  Unmeasurable events are kept with a reason.

    ``isin`` (dated ISIN per bar) guards against a reused ticker: the bar at
    day -1 must carry the event issuer's ISIN prefix.
    """
    pos = {d: i for i, d in enumerate(R.index)}
    cols = {s: j for j, s in enumerate(R.columns)}
    Rv, Ev, Bv = R.to_numpy(), elig.to_numpy(), basket.to_numpy()
    Iv = isin.to_numpy() if isin is not None else None
    out = []
    for ev in events.itertuples(index=False):
        k0, j = pos.get(pd.Timestamp(ev.day0)), cols.get(ev.trading_symbol)
        rec = {"isin": ev.isin, "symbol": ev.trading_symbol, "day0": ev.day0, "bucket": ev.release_bucket,
               "ear": np.nan, "k_measured": None, "reason": None}
        if k0 is None or j is None:
            rec["reason"] = "NOT_IN_PANEL"
        elif k0 < 1 or k0 + 1 >= len(R.index):
            rec["reason"] = "OUTSIDE_SAMPLE"
        elif Iv is not None and str(Iv[k0 - 1, j])[:7] != str(ev.isin)[:7]:
            rec["reason"] = "ISSUER_MISMATCH"
        elif not Ev[k0 - 1, j]:
            rec["reason"] = "INELIGIBLE_AT_DAY_MINUS_1"
        elif not (np.isfinite(Rv[k0, j]) and np.isfinite(Rv[k0 + 1, j])):
            rec["reason"] = "REACTION_RETURN_WITHHELD"
        else:
            rec["ear"] = (1 + Rv[k0, j]) * (1 + Rv[k0 + 1, j]) - (1 + Bv[k0]) * (1 + Bv[k0 + 1])
            rec["k_measured"] = k0 + 1
        out.append(rec)
    return pd.DataFrame(out)


def select(ears):
    """Top-quantile flag using only EARs measured strictly earlier, within the window."""
    s = PROTOCOL["selection"]
    m = ears.dropna(subset=["ear"]).copy()
    m["k_measured"] = m["k_measured"].astype(int)
    m = m.sort_values("k_measured", kind="mergesort").reset_index(drop=True)
    k = m["k_measured"].to_numpy()
    v = m["ear"].to_numpy()
    flags, thr = np.zeros(len(m), dtype=bool), np.full(len(m), np.nan)
    for i in range(len(m)):
        lo = np.searchsorted(k, k[i] - s["reference_window_sessions"], side="left")
        hi = np.searchsorted(k, k[i], side="left")          # strictly earlier closes
        if hi - lo >= s["min_reference_events"]:
            thr[i] = np.quantile(v[lo:hi], s["quantile"])
            flags[i] = v[i] >= thr[i]
    m["threshold"], m["selected"] = thr, flags
    m["reference_ok"] = np.isfinite(thr)
    lo_thr = np.full(len(m), np.nan)
    for i in range(len(m)):
        if m.at[i, "reference_ok"]:
            lo = np.searchsorted(k, k[i] - s["reference_window_sessions"], side="left")
            hi = np.searchsorted(k, k[i], side="left")
            lo_thr[i] = np.quantile(v[lo:hi], 1 - s["quantile"])
    m["bottom"] = m["reference_ok"] & (v <= lo_thr)
    return m


def momentum_monthly_excess(R, elig, basket):
    """Reported only: top-quintile 12-1 total-return momentum, monthly rebalance, gross vs basket."""
    idx = R.index
    month_end = pd.Series(idx).groupby([idx.year, idx.month]).max().tolist()
    rows = []
    for m0, m1 in zip(month_end[:-1], month_end[1:]):
        i0, i1 = idx.get_loc(m0), idx.get_loc(m1)
        if i0 < 252:
            continue
        past = (1 + R.iloc[i0 - 251:i0 - 20].fillna(0)).prod() - 1
        e = elig.loc[m0] & R.iloc[i0 - 251:i0 - 20].notna().sum().ge(200)
        cand = past[e]
        if len(cand) < 50:
            continue
        top = cand[cand >= cand.quantile(0.8)].index
        port = R.iloc[i0 + 1:i1 + 1][top].mean(axis=1).fillna(0)
        rows.append(((m1.year, m1.month), float(np.prod(1 + port) - 1) - float(np.prod(1 + basket.iloc[i0 + 1:i1 + 1].fillna(0)) - 1)))
    return pd.Series(dict(rows))


MARKET_GAP = "NONADJACENT_SESSION"


def simulate(positions, G, I, S, basket, H, cost_one_way, *, basket_gap=None,
             unresolved_value=None, exit_missing_value=None):
    """Calendar-time equal-weight portfolio with trades at the open and the close.

    Day t:  incumbents (held from the prior close) earn their overnight total
    return ``G`` (gap, with ex-date actions) on their close weights; entrants
    are bought at the open; everyone earns intraday ``I``; positions whose last
    holding day is t are sold at that close.  The book is re-equalised only
    when its composition changes (an open with entrants, a close with exits).
    Turnover is measured on executable weights at each trade and charged at
    ``cost_one_way``.  With no position the capital is in the basket: that day
    (or overnight leg, ``basket_gap``) earns the basket and excess is zero.

    ``S`` statuses: a withheld status freezes the position at its last mark;
    ``unresolved_value`` (sensitivity) is applied once at the freeze.  A
    market-wide missing session has an unknown overnight leg for every name
    and the basket alike, so it contributes zero and positions continue.
    ``exit_missing_value`` (sensitivity) applies when the name did not trade
    on its scheduled exit day.
    """
    T = len(G.index)
    cols = {s: j for j, s in enumerate(G.columns)}
    Gv, Iv, Sv = G.to_numpy(), I.to_numpy(), S.to_numpy()
    bgap = basket_gap.to_numpy() if basket_gap is not None else np.zeros(T)
    bas = basket.to_numpy()
    live_on: dict[int, list[int]] = {}
    meta = {}
    for p in positions.itertuples(index=False):
        j = cols.get(p.symbol)
        k = int(p.k_entry)
        if j is None or k >= T:
            continue
        pid = int(p.Index_id)
        meta[pid] = (j, k, k + H - 1)
        for t in range(k, min(k + H, T)):
            live_on.setdefault(t, []).append(pid)
    frozen: set[int] = set()
    w_close: dict[int, float] = {}          # weights after the prior close
    rows = []

    def leg(pid, t, kind):
        j, k, last = meta[pid]
        if pid in frozen:
            return 0.0
        st = Sv[t, j]
        val = (Gv if kind == "gap" else Iv)[t, j]
        if np.isfinite(val):
            return float(val)
        if st == MARKET_GAP:
            return 0.0
        if isinstance(st, str) and st != "OK" and kind == "gap":
            frozen.add(pid)
            return float(unresolved_value) if unresolved_value is not None else 0.0
        if kind == "intra" and t == last and exit_missing_value is not None and not isinstance(st, str):
            return float(exit_missing_value)   # no trade on the exit day
        return 0.0                              # did not trade: marked at its last close

    for t in range(T):
        b = float(bas[t]) if np.isfinite(bas[t]) else 0.0
        live = live_on.get(t, [])
        if not live:
            rows.append({"date": G.index[t], "gross": b, "net": b, "basket": b, "n": 0, "cost": 0.0})
            w_close = {}
            continue
        incumbents = [pid for pid in live if pid in w_close]
        entrants = [pid for pid in live if pid not in w_close]
        if incumbents:
            grow = {pid: w_close[pid] * (1 + leg(pid, t, "gap")) for pid in incumbents}
            overnight = sum(grow.values())
            w_open = {pid: v / overnight for pid, v in grow.items()} if overnight > 0 else {}
        else:
            g = float(bgap[t]) if np.isfinite(bgap[t]) else 0.0
            overnight, w_open = 1 + g, {}        # capital came from the basket overnight
        turnover = 0.0
        if entrants:
            target = {pid: 1.0 / len(live) for pid in live}
            turnover += sum(abs(target[pid] - w_open.get(pid, 0.0)) for pid in live)
            w_open = target
        intra = {pid: 1 + leg(pid, t, "intra") for pid in live}
        growth = sum(w_open[pid] * intra[pid] for pid in live)
        gross = overnight * growth - 1
        w_drift = {pid: w_open[pid] * intra[pid] / growth for pid in live} if growth > 0 else {}
        exits = [pid for pid in live if meta[pid][2] == t or t == T - 1]
        remaining = [pid for pid in live if pid not in exits]
        if exits:
            turnover += sum(w_drift.get(pid, 0.0) for pid in exits)
            if remaining:
                tgt = 1.0 / len(remaining)
                turnover += sum(abs(tgt - w_drift.get(pid, 0.0)) for pid in remaining)
                w_close = {pid: tgt for pid in remaining}
            else:
                w_close = {}
        else:
            w_close = w_drift
        cost = turnover * cost_one_way
        rows.append({"date": G.index[t], "gross": gross, "net": gross - cost, "basket": b, "n": len(live),
                     "cost": cost})
    return pd.DataFrame(rows).set_index("date")


def monthly(daily, col):
    g = daily.groupby([daily.index.year, daily.index.month])
    strat = g[col].apply(lambda x: float(np.prod(1 + x) - 1))
    bask = g["basket"].apply(lambda x: float(np.prod(1 + x) - 1))
    return strat - bask


def newey_west_t(x, lag=3):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return float("nan"), float("nan")
    e = x - x.mean()
    s = np.sum(e * e) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        s += 2 * w * np.sum(e[k:] * e[:-k]) / n
    se = math.sqrt(s / n)
    return float(x.mean() / se) if se > 0 else float("nan"), se


# ------------------------------------------------------------------- run ----
def run(out_dir, *, returns, bars, events):
    """Execute the single authorized look.  Refuses without a matching authorization,
    refuses reserved-period input, and claims the look atomically before computing."""
    import os

    from research.panel.fullpanel import RESERVE_BOUNDARY

    out = Path(out_dir)
    auth = out / "authorization.json"
    digest = protocol_sha256()
    if not auth.exists() or json.loads(auth.read_text()).get("protocol_sha256") != digest:
        raise PermissionError(f"H-EAR-01 is not authorized for protocol {digest}")
    last_exit = pd.Timestamp(PROTOCOL["sample"]["last_exit_on_or_before"])
    for name, frame in (("returns", returns), ("bars", bars)):
        if pd.to_datetime(frame["date"]).max() >= pd.Timestamp(RESERVE_BOUNDARY):
            raise ValueError(f"{name} contains reserved-period rows (>= {RESERVE_BOUNDARY}); refusing")
    if pd.to_datetime(events["day0"]).max() >= pd.Timestamp(RESERVE_BOUNDARY):
        raise ValueError("events contain reserved-period dates; refusing")
    try:   # atomic, exclusive claim of the single look
        fd = os.open(out / "claim.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError:
        raise PermissionError("H-EAR-01 look already claimed or spent; result is immutable") from None
    os.write(fd, json.dumps({"protocol_sha256": digest, "pid": os.getpid()}).encode())
    os.close(fd)
    from research.harness import block_bootstrap_mean_ci, effective_sample_size

    R = returns.pivot(index="date", columns="symbol", values="ret")
    R = R.loc[:last_exit]
    G = returns.pivot(index="date", columns="symbol", values="gap_ret").reindex_like(R)
    I = returns.pivot(index="date", columns="symbol", values="intraday").reindex_like(R)
    S = returns.pivot(index="date", columns="symbol", values="status").reindex_like(R)
    T = bars.pivot(index="date", columns="symbol", values="turnover_lacs").reindex_like(R)
    ISIN = bars.pivot(index="date", columns="symbol", values="isin").reindex_like(R) if "isin" in bars else None
    ordeq = (bars.assign(v=bars["ordinary"] & (bars["series"] == "EQ"))
             .pivot(index="date", columns="symbol", values="v").reindex_like(R).fillna(False).astype(bool))
    elig = eligibility(R, ordeq, T)
    basket, coverage, bgap, bintra = basket_returns(R, elig, G, I)
    ears = measure_ears(events, R, elig, basket, ISIN)
    sel = select(ears)
    H = PROTOCOL["holding_sessions"]
    burn = PROTOCOL["sample"]["first_entry_after_burn_in_sessions"]
    sel["k_entry"] = sel["k_measured"] + 1
    ok_window = (sel["k_entry"] >= burn) & (sel["k_entry"] + H - 1 < len(R.index))
    j = {s: i for i, s in enumerate(R.columns)}
    Iv = I.to_numpy()
    traded = np.array([np.isfinite(Iv[int(k), j[s]]) if k < len(R.index) and s in j else False
                       for k, s in zip(sel["k_entry"], sel["symbol"])])
    sel["entry_status"] = np.where(~ok_window, "OUTSIDE_WINDOW", np.where(traded, "ENTERED", "NO_ENTRY"))
    sel["Index_id"] = np.arange(len(sel))
    chosen = sel[sel["selected"] & (sel["entry_status"] == "ENTERED")]
    allev = sel[sel["reference_ok"] & (sel["entry_status"] == "ENTERED")]
    sim = lambda pos, h, c, **kw: simulate(pos, G, I, S, basket, h, c, basket_gap=bgap, **kw).loc[R.index[burn]:]
    res = {"protocol_sha256": digest, "events": int(len(ears)),
           "unmeasured": ears["reason"].value_counts().to_dict(), "measured": int(ears["ear"].notna().sum()),
           "selected_entered": int(len(chosen)), "all_events_entered": int(len(allev)),
           "no_entry": int((sel["selected"] & (sel["entry_status"] == "NO_ENTRY")).sum()),
           "basket_mean_coverage": float(coverage.mean())}
    for label, cost in (("base", PROTOCOL["costs_bps_one_way"]["base"]),
                        ("stress", PROTOCOL["costs_bps_one_way"]["stress"])):
        d = sim(chosen, H, cost / 1e4)
        m = monthly(d, "net")
        boot = block_bootstrap_mean_ci(m.to_numpy(), n_boot=PROTOCOL["inference"]["n_boot"],
                                       alpha=2 * PROTOCOL["inference"]["alpha_one_sided"],
                                       seed=PROTOCOL["inference"]["seed"])
        t, se = newey_west_t(m.to_numpy())
        res[label] = {"months": int(len(m)), "mean_monthly_net_excess": float(m.mean()),
                      "one_sided_lower": boot["ci_lower"], "nw_t": t, "nw_se": se,
                      "n_eff": effective_sample_size(m.to_numpy()),
                      "mean_positions": float(d["n"].mean()), "days_without_positions": int((d["n"] == 0).sum()),
                      "days_below_10_positions": int((d["n"] < 10).sum()),
                      "mean_monthly_cost": float(d.groupby([d.index.year, d.index.month])["cost"].sum().mean()),
                      "yearly": {str(k): float(v) for k, v in m.groupby(level=0).mean().items()}}
    g_sel = monthly(sim(chosen, H, 0.0), "gross")
    g_all = monthly(sim(allev, H, 0.0), "gross")
    res["selected_minus_all_events_gross"] = float((g_sel - g_all).mean())
    bottom = sel[sel["bottom"] & (sel["entry_status"] == "ENTERED")]
    res["bottom_quintile_gross_excess"] = float(monthly(sim(bottom, H, 0.0), "gross").mean())
    res["by_release_bucket_gross_excess"] = {
        b: float(monthly(sim(chosen[chosen["bucket"] == b], H, 0.0), "gross").mean())
        for b in sorted(chosen["bucket"].dropna().unique())}
    base = PROTOCOL["costs_bps_one_way"]["base"] / 1e4
    for h2 in PROTOCOL["secondary_holding_sessions"]:
        res[f"secondary_h{h2}_net_excess"] = float(monthly(sim(chosen, h2, base), "net").mean())
    res["unresolved_minus_100pct"] = float(monthly(sim(chosen, H, base, unresolved_value=-1.0), "net").mean())
    res["exit_unavailable_minus_30pct"] = float(monthly(sim(chosen, H, base, exit_missing_value=-0.30), "net").mean())
    mom = momentum_monthly_excess(R, elig, basket)
    both = pd.concat([g_sel.rename("ear"), mom.rename("mom")], axis=1).dropna()
    res["corr_with_momentum_monthly"] = float(both.corr().iloc[0, 1]) if len(both) > 6 else None
    crit = [res["base"]["one_sided_lower"] > 0, res["stress"]["mean_monthly_net_excess"] > 0,
            res["selected_minus_all_events_gross"] > 0,
            res["base"]["months"] >= 48 and res["base"]["mean_positions"] >= 20]
    res["verdict"] = ("ADVANCE_TO_PROSPECTIVE_CONFIRMATION" if all(crit)
                      else "REJECTED" if res["base"]["mean_monthly_net_excess"] <= 0 else "INCONCLUSIVE")
    res["criteria"] = crit
    fd = os.open(out / "result.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(res, indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    return res
