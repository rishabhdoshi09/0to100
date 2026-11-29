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
    "basket": "equal-weight mean total return of names eligible at the prior close (available case)",
    "selection": {"quantile": 0.80, "reference_window_sessions": 250, "min_reference_events": 500,
                  "reference": "EARs measured strictly before the candidate's measurement close"},
    "entry": "open of day0+2 (bar-simulated); no trade that day = NO_ENTRY, excluded and counted",
    "holding_sessions": 50,
    "secondary_holding_sessions": [20],
    "weighting": "equal weight across open positions, rebalanced at each close; turnover measured exactly",
    "min_positions": 10, "below_min_positions": "hold the basket (excess 0) and count the days",
    "costs_bps_one_way": {"base": 16, "stress": 26},
    "unresolved_path": "position stops earning at the last valid mark; -100% sensitivity reported",
    "exit_unavailable": "last valid close; -30% sensitivity reported",
    "sample": {"first_entry_after_burn_in_sessions": 250, "last_exit_on_or_before": "2025-10-31"},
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


def basket_returns(R, elig):
    prior = elig.shift(1, fill_value=False)
    masked = R.where(prior)
    return masked.mean(axis=1), masked.notna().sum(axis=1)


def measure_ears(events, R, elig, basket):
    """EAR per event, known at the close of day0+1.  Unmeasurable events are kept with a reason."""
    pos = {d: i for i, d in enumerate(R.index)}
    cols = {s: j for j, s in enumerate(R.columns)}
    Rv, Ev, Bv = R.to_numpy(), elig.to_numpy(), basket.to_numpy()
    out = []
    for ev in events.itertuples(index=False):
        k0, j = pos.get(pd.Timestamp(ev.day0)), cols.get(ev.trading_symbol)
        rec = {"isin": ev.isin, "symbol": ev.trading_symbol, "day0": ev.day0, "bucket": ev.release_bucket,
               "ear": np.nan, "k_measured": None, "reason": None}
        if k0 is None or j is None:
            rec["reason"] = "NOT_IN_PANEL"
        elif k0 < 1 or k0 + 1 >= len(R.index):
            rec["reason"] = "OUTSIDE_SAMPLE"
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


def simulate(positions, R, I, S, basket, H, cost_one_way, *, unresolved_value=None):
    """Calendar-time EW portfolio.  positions: rows with symbol, k_entry.

    Returns a daily frame with gross, cost, net, basket, n_positions.
    ``S`` is the status matrix (NaN where the symbol did not trade).  A withheld
    status freezes the position (no further return); ``unresolved_value`` if set
    applies that terminal return at the freeze (sensitivity).
    """
    T = len(R.index)
    cols = {s: j for j, s in enumerate(R.columns)}
    Rv, Iv, Sv = R.to_numpy(), I.to_numpy(), S.to_numpy()
    by_day: dict[int, list[tuple[int, int]]] = {}
    for p in positions.itertuples(index=False):
        j = cols.get(p.symbol)
        if j is None or p.k_entry >= T:
            continue
        for t in range(p.k_entry, min(p.k_entry + H, T)):
            by_day.setdefault(t, []).append((p.Index_id, j))
    pid_entry = {int(p.Index_id): int(p.k_entry) for p in positions.itertuples(index=False)}
    frozen: set[int] = set()
    rows, prev_w = [], {}
    for t in range(T):
        live = by_day.get(t, [])
        rets = {}
        for pid, j in live:
            if pid in frozen:
                rets[pid] = 0.0
                continue
            if t == pid_entry[pid]:
                r = Iv[t, j]
            else:
                r = Rv[t, j]
                if not np.isfinite(r):
                    if isinstance(Sv[t, j], str) and Sv[t, j] != "OK":   # withheld: freeze
                        frozen.add(pid)
                        r = unresolved_value if unresolved_value is not None else 0.0
                    else:
                        r = 0.0                                          # did not trade today
            rets[pid] = float(r) if np.isfinite(r) else 0.0
        n = len(live)
        target = {pid: 1.0 / n for pid, _ in live} if n >= PROTOCOL["min_positions"] else {}
        turnover = sum(abs(target.get(pid, 0.0) - prev_w.get(pid, 0.0)) for pid in set(target) | set(prev_w))
        gross = float(np.mean([rets[pid] for pid in target])) if target else 0.0
        cost = turnover * cost_one_way
        b = basket.iloc[t]
        b = float(b) if np.isfinite(b) else 0.0
        if not target:
            gross_rel, net_rel = b, b - cost       # basket fallback: excess 0 before switching cost
        else:
            gross_rel, net_rel = gross, gross - cost
        rows.append({"date": R.index[t], "gross": gross_rel, "net": net_rel, "basket": b, "n": n,
                     "in_basket_fallback": not target, "cost": cost})
        # drift weights to the close
        if target:
            g = 1 + gross
            prev_w = {pid: target[pid] * (1 + rets[pid]) / g for pid in target}
        else:
            prev_w = {}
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
def run(out_dir, *, returns, bars, events, last_exit="2025-10-31"):
    """Execute the single authorized look.  Refuses without a matching authorization."""
    out = Path(out_dir)
    auth = out / "authorization.json"
    digest = protocol_sha256()
    if not auth.exists() or json.loads(auth.read_text()).get("protocol_sha256") != digest:
        raise PermissionError(f"H-EAR-01 is not authorized for protocol {digest}")
    if (out / "result.json").exists():
        raise PermissionError("H-EAR-01 look already spent; result is immutable")
    from research.harness import block_bootstrap_mean_ci, effective_sample_size

    R = returns.pivot(index="date", columns="symbol", values="ret")
    I = returns.pivot(index="date", columns="symbol", values="intraday").reindex_like(R)
    S = returns.pivot(index="date", columns="symbol", values="status").reindex_like(R)
    T = bars.pivot(index="date", columns="symbol", values="turnover_lacs").reindex_like(R)
    ordeq = (bars.assign(v=bars["ordinary"] & (bars["series"] == "EQ"))
             .pivot(index="date", columns="symbol", values="v").reindex_like(R).fillna(False).astype(bool))
    R = R.loc[: pd.Timestamp(last_exit)]
    I, S, T, ordeq = (x.loc[R.index] for x in (I, S, T, ordeq))
    elig = eligibility(R, ordeq, T)
    basket, coverage = basket_returns(R, elig)
    ears = measure_ears(events, R, elig, basket)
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
    res = {"protocol_sha256": digest, "events": int(len(ears)),
           "unmeasured": ears["reason"].value_counts().to_dict(), "measured": int(ears["ear"].notna().sum()),
           "selected_entered": int(len(chosen)), "all_events_entered": int(len(allev)),
           "no_entry": int((sel["selected"] & (sel["entry_status"] == "NO_ENTRY")).sum())}
    first_day = R.index[burn]
    for label, cost in (("base", 16), ("stress", 26)):
        d = simulate(chosen, R, I, S, basket, H, cost / 1e4).loc[first_day:]
        m = monthly(d, "net")
        boot = block_bootstrap_mean_ci(m.to_numpy(), n_boot=PROTOCOL["inference"]["n_boot"],
                                       alpha=2 * PROTOCOL["inference"]["alpha_one_sided"],
                                       seed=PROTOCOL["inference"]["seed"])
        t, se = newey_west_t(m.to_numpy())
        res[label] = {"months": int(len(m)), "mean_monthly_net_excess": float(m.mean()),
                      "one_sided_lower": boot["ci_lower"], "nw_t": t, "nw_se": se,
                      "n_eff": effective_sample_size(m.to_numpy()),
                      "mean_positions": float(d["n"].mean()), "fallback_days": int(d["in_basket_fallback"].sum()),
                      "yearly": {str(k): float(v) for k, v in m.groupby(level=0).mean().items()}}
    g_sel = monthly(simulate(chosen, R, I, S, basket, H, 0.0).loc[first_day:], "gross")
    g_all = monthly(simulate(allev, R, I, S, basket, H, 0.0).loc[first_day:], "gross")
    res["selected_minus_all_events_gross"] = float((g_sel - g_all).mean())
    bottom = sel[sel["bottom"] & (sel["entry_status"] == "ENTERED")]
    res["bottom_quintile_gross_excess"] = float(monthly(simulate(bottom, R, I, S, basket, H, 0.0)
                                                       .loc[first_day:], "gross").mean())
    res["by_release_bucket_gross_excess"] = {
        b: float(monthly(simulate(chosen[chosen["bucket"] == b], R, I, S, basket, H, 0.0).loc[first_day:],
                         "gross").mean())
        for b in sorted(chosen["bucket"].dropna().unique())}
    for h2 in PROTOCOL["secondary_holding_sessions"]:
        res[f"secondary_h{h2}_net_excess"] = float(monthly(simulate(chosen, R, I, S, basket, h2, 0.0016)
                                                           .loc[first_day:], "net").mean())
    mom = momentum_monthly_excess(R, elig, basket)
    both = pd.concat([g_sel.rename("ear"), mom.rename("mom")], axis=1).dropna()
    res["corr_with_momentum_monthly"] = float(both.corr().iloc[0, 1]) if len(both) > 6 else None
    for label, val in (("unresolved_minus_100pct", -1.0),):
        d = simulate(chosen, R, I, S, basket, H, 0.0016, unresolved_value=val).loc[first_day:]
        res[label] = float(monthly(d, "net").mean())
    crit = [res["base"]["one_sided_lower"] > 0, res["stress"]["mean_monthly_net_excess"] > 0,
            res["selected_minus_all_events_gross"] > 0,
            res["base"]["months"] >= 48 and res["base"]["mean_positions"] >= 20]
    res["verdict"] = ("ADVANCE_TO_PROSPECTIVE_CONFIRMATION" if all(crit)
                      else "REJECTED" if res["base"]["mean_monthly_net_excess"] <= 0 else "INCONCLUSIVE")
    res["criteria"] = crit
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res
