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
    "entry": ("open of the session after day0+1 on the official grid (bar-simulated); a valid open is required "
              "(a missing close is a valuation matter); a missing scheduled entry session, an invalid open or an "
              "issuer mismatch is NO_ENTRY, excluded and counted"),
    "holding_sessions": 50,
    "secondary_holding_sessions": [20],
    "weighting": ("value-based equal weight: holdings move by the price-only overnight gap; entrants are funded "
                  "at the open from tradeable capital only (locked holdings keep their marks); intraday applies "
                  "to stock value; cash dividends on prior-close value are reinvested at the close; exits are "
                  "sold at their mark on the scheduled official-session close; fees on executed notional"),
    "issuer_continuity": "dated ISIN issuer must match on day -1, day0, day0+1 and entry; a later break freezes the holding",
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
        elif Iv is not None and any(str(Iv[k, j])[:7] != str(ev.isin)[:7] for k in (k0 - 1, k0, k0 + 1)):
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


def simulate(positions, PG, ID, DY, S, basket, cost_one_way, *, basket_gap=None, open_ok=None,
             close_ok=None, unresolved_value=None, exit_missing_value=None):
    """Value-based calendar-time equal-weight portfolio; NAV is renormalised to 1 at each close.

    ``positions`` rows: ``Index_id``, ``symbol``, ``k_entry`` (row of the open
    buy), ``k_exit`` (row of the scheduled closing sale), ``k_break`` (first
    row where issuer continuity breaks; >= T when none).

    Day t, in order:
      1. Overnight: each held value moves by the PRICE-only gap ``PG`` (share
         factor included).  An unknown leg (no trade, market-wide missing
         session) leaves the mark unchanged.  A withheld status or an issuer
         break freezes the holding at its mark (``unresolved_value`` applies
         once at the freeze, sensitivity only).
      2. Open: if entrants exist, the capital of TRADEABLE incumbents (valid
         open, not frozen) plus any cash is re-equalised with the entrants;
         locked holdings keep their marks.  Fees on executed notional.
      3. Intraday ``ID`` on stock value only.
      4. Close: cash dividends ``DY`` x prior-close value are credited and
         reinvested in the paying stock (the basket's convention).  Scheduled
         exits are sold at their mark; proceeds re-equalise the remaining
         tradeable holdings, else stay in cash (earning nothing).
    ``exit_missing_value`` (sensitivity) applies when the scheduled exit day has
    no valid close.  With no holdings and no entrants the capital is in the
    basket for the day.  NAV reaching zero is an absorbing -100%.
    """
    T = len(PG.index)
    cols = {s: j for j, s in enumerate(PG.columns)}
    PGv, IDv, DYv, Sv = PG.to_numpy(), ID.to_numpy(), DY.to_numpy(), S.to_numpy()
    OOK = open_ok.to_numpy() if open_ok is not None else np.isfinite(IDv)
    COK = close_ok.to_numpy() if close_ok is not None else np.isfinite(IDv)
    bas = basket.to_numpy()
    bgap = basket_gap.to_numpy() if basket_gap is not None else np.zeros(T)
    starts: dict[int, list] = {}
    for p in positions.itertuples(index=False):
        j = cols.get(p.symbol)
        if j is None or int(p.k_entry) >= T:
            continue
        starts.setdefault(int(p.k_entry), []).append(
            (int(p.Index_id), j, int(p.k_exit), int(getattr(p, "k_break", T))))
    held: dict[int, list] = {}            # pid -> [value, j, k_exit, k_break, frozen]
    cash = 0.0
    c = cost_one_way
    rows = []
    for t in range(T):
        b = float(bas[t]) if np.isfinite(bas[t]) else 0.0
        entrants = starts.get(t, [])
        if not held and not entrants:
            rows.append({"date": PG.index[t], "net": b, "basket": b, "n": 0, "cost": 0.0})
            cash = 0.0
            continue
        fee = 0.0
        if held:
            nav_prev = sum(h[0] for h in held.values()) + cash
        else:                               # capital arrives from the basket overnight
            g = float(bgap[t]) if np.isfinite(bgap[t]) else 0.0
            nav_prev, cash = 1.0, 1.0 + g
        prior = {pid: h[0] for pid, h in held.items()}
        # 1. overnight
        for h in held.values():
            if h[4]:
                continue
            if t >= h[3]:
                h[4] = True                                  # issuer continuity broke
                continue
            g, st = PGv[t, h[1]], Sv[t, h[1]]
            if np.isfinite(g):
                h[0] *= 1 + g
            elif isinstance(st, str) and st not in ("OK", MARKET_GAP):
                h[4] = True
                if unresolved_value is not None:
                    h[0] *= 1 + unresolved_value
        # 2. open: fund entrants from tradeable capital only
        if entrants:
            tradeable = [pid for pid, h in held.items() if not h[4] and OOK[t, h[1]]]
            capital = sum(held[pid][0] for pid in tradeable) + cash
            if capital > 0:
                n_names = len(tradeable) + len(entrants)
                target = capital / n_names
                traded = sum(abs(target - held[pid][0]) for pid in tradeable) + target * len(entrants)
                fee += traded * c
                target = (capital - traded * c) / n_names
                for pid in tradeable:
                    held[pid][0] = target
                for pid, j, k_exit, k_break in entrants:
                    held[pid] = [target, j, k_exit, k_break, False]
                cash = 0.0
        # 3. intraday
        for h in held.values():
            if not h[4]:
                r = IDv[t, h[1]]
                if np.isfinite(r):
                    h[0] *= 1 + r
        # 4. close
        for pid, base in prior.items():
            h = held[pid]
            d = DYv[t, h[1]]
            if not h[4] and np.isfinite(d) and d:
                h[0] += base * d
        exits = [pid for pid, h in held.items() if h[2] == t or t == T - 1]
        for pid in exits:
            h = held.pop(pid)
            val = h[0]
            if exit_missing_value is not None and not COK[t, h[1]]:
                val *= 1 + exit_missing_value
            fee += val * c
            cash += val * (1 - c)
        if exits and held and cash > 0:
            tradeable = [pid for pid, h in held.items() if not h[4] and COK[t, h[1]]]
            if tradeable:
                pool = sum(held[pid][0] for pid in tradeable) + cash
                tgt = pool / len(tradeable)
                traded = sum(abs(tgt - held[pid][0]) for pid in tradeable)
                fee += traded * c
                tgt = (pool - traded * c) / len(tradeable)
                for pid in tradeable:
                    held[pid][0] = tgt
                cash = 0.0
        nav = sum(h[0] for h in held.values()) + cash
        n = len(held) + len(exits)
        if nav <= 0:
            rows.append({"date": PG.index[t], "net": -1.0, "basket": b, "n": n, "cost": fee / nav_prev})
            held, cash = {}, 0.0
            continue
        rows.append({"date": PG.index[t], "net": nav / nav_prev - 1, "basket": b, "n": n, "cost": fee / nav_prev})
        for h in held.values():
            h[0] /= nav
        cash /= nav
        if not held:
            cash = 0.0                       # fully in cash at the close: rejoins the basket tomorrow
    out = pd.DataFrame(rows).set_index("date")
    out["gross"] = out["net"]                # callers pass cost 0 for gross series
    return out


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
def _check_inputs(returns, bars, events):
    from research.panel.fullpanel import RESERVE_BOUNDARY
    for name, frame in (("returns", returns), ("bars", bars)):
        if pd.to_datetime(frame["date"]).max() >= pd.Timestamp(RESERVE_BOUNDARY):
            raise ValueError(f"{name} contains reserved-period rows (>= {RESERVE_BOUNDARY}); refusing")
    if pd.to_datetime(events["day0"]).max() >= pd.Timestamp(RESERVE_BOUNDARY):
        raise ValueError("events contain reserved-period dates; refusing")


def _prepare(returns, bars):
    """Outcome-free matrix construction shared by run() and preflight()."""
    last_exit = pd.Timestamp(PROTOCOL["sample"]["last_exit_on_or_before"])
    R = returns.pivot(index="date", columns="symbol", values="ret")
    R = R.loc[:last_exit]
    piv = lambda frame, col: frame.pivot(index="date", columns="symbol", values=col).reindex_like(R)
    G, I, S = piv(returns, "gap_ret"), piv(returns, "intraday"), piv(returns, "status")
    F, D = piv(returns, "factor"), piv(returns, "dividend")
    T = piv(bars, "turnover_lacs")
    ISIN = piv(bars, "isin") if "isin" in bars else None
    O, C = piv(bars, "open"), piv(bars, "close")
    ordeq = (bars.assign(v=bars["ordinary"] & (bars["series"] == "EQ"))
             .pivot(index="date", columns="symbol", values="v").reindex_like(R).fillna(False).astype(bool))
    # price-only overnight leg and dividend yield, both on the symbol's last traded close
    last_close = C.ffill().shift(1).where(C.notna() | O.notna())
    ok = S == "OK"
    PG = (F * O / last_close - 1).where(ok)
    DY = (D / last_close).where(ok)
    check = ((1 + PG) * (1 + I) + DY - (1 + R)).abs()
    if np.nanmax(check.to_numpy(), initial=0.0) > 1e-6:
        raise ValueError("gap/intraday/dividend legs do not reconcile with the panel's total return")
    open_ok, close_ok = (O > 0), (C > 0)
    # official session grid: each market-wide missing session shifts the count by one
    gap_day = (S == MARKET_GAP).sum(axis=1) > 0.5 * S.notna().sum(axis=1)
    official = np.arange(len(R.index)) + np.cumsum(gap_day.to_numpy().astype(int))
    return R, G, I, S, F, D, T, ISIN, O, C, ordeq, PG, DY, open_ok, close_ok, official


def preflight(returns, bars, events):
    """Run every input check of the look WITHOUT computing EARs, selections or outcomes.

    Writes nothing and claims nothing, so a data problem cannot burn the
    authorized look.  Returns counts only.
    """
    _check_inputs(returns, bars, events)
    R, G, I, S, F, D, T, ISIN, O, C, ordeq, PG, DY, open_ok, close_ok, official = _prepare(returns, bars)
    gaps = int(official[-1] - (len(R.index) - 1))
    mapped = events["trading_symbol"].isin(R.columns).sum()
    in_window = events["day0"].between(R.index[0], R.index[-1]).sum()
    return {"sessions": int(len(R.index)), "symbols": int(R.shape[1]), "market_gaps": gaps,
            "events": int(len(events)), "events_mapped_to_panel": int(mapped), "events_in_window": int(in_window),
            "leg_reconciliation": "OK", "protocol_sha256": protocol_sha256()}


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
    _check_inputs(returns, bars, events)
    try:   # atomic, exclusive claim of the single look
        fd = os.open(out / "claim.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError:
        raise PermissionError("H-EAR-01 look already claimed or spent; result is immutable") from None
    os.write(fd, json.dumps({"protocol_sha256": digest, "pid": os.getpid()}).encode())
    os.close(fd)
    from research.harness import block_bootstrap_mean_ci, effective_sample_size

    R, G, I, S, F, D, T, ISIN, O, C, ordeq, PG, DY, open_ok, close_ok, official = _prepare(returns, bars)
    elig = eligibility(R, ordeq, T)
    basket, coverage, bgap, bintra = basket_returns(R, elig, G, I)
    ears = measure_ears(events, R, elig, basket, ISIN)
    sel = select(ears)
    H = PROTOCOL["holding_sessions"]
    burn = PROTOCOL["sample"]["first_entry_after_burn_in_sessions"]
    n_rows = len(R.index)
    col = {s: i for i, s in enumerate(R.columns)}
    Ov, Iv_isin = open_ok.to_numpy(), (ISIN.to_numpy() if ISIN is not None else None)

    def schedule(k_measured, symbol, isin, h):
        k_entry = k_measured + 1
        if k_entry >= n_rows:
            return None, None, None, "OUTSIDE_WINDOW"
        if official[k_entry] != official[k_measured] + 1:
            return None, None, None, "ENTRY_SESSION_MISSING"
        target = official[k_entry] + h - 1
        k_exit = int(np.searchsorted(official, target, side="right") - 1)
        if k_entry < burn or official[-1] < target:
            return None, None, None, "OUTSIDE_WINDOW"
        j = col[symbol]
        if Iv_isin is not None and str(Iv_isin[k_entry, j])[:7] != str(isin)[:7]:
            return None, None, None, "ISSUER_MISMATCH_AT_ENTRY"
        if not Ov[k_entry, j]:
            return None, None, None, "NO_ENTRY"
        k_break = n_rows
        if Iv_isin is not None:
            for k in range(k_entry + 1, k_exit + 1):
                if str(Iv_isin[k, j])[:7] != str(isin)[:7]:
                    k_break = k
                    break
        return k_entry, k_exit, k_break, "ENTERED"

    def book(frame, h):
        rows = []
        for r in frame.itertuples(index=False):
            k_entry, k_exit, k_break, status = schedule(int(r.k_measured), r.symbol, r.isin, h)
            rows.append((k_entry, k_exit, k_break, status))
        out = frame.copy()
        out["k_entry"], out["k_exit"], out["k_break"], out["entry_status"] = zip(*rows) if rows else ([],) * 4
        return out

    sel = book(sel, H)
    sel["Index_id"] = np.arange(len(sel))
    entered = sel[sel["entry_status"] == "ENTERED"]
    chosen = entered[entered["selected"]]
    allev = entered                       # every measured, executable event (EAR-14)
    sim = lambda pos, c, **kw: simulate(pos, PG, I, DY, S, basket, c, basket_gap=bgap, open_ok=open_ok,
                                        close_ok=close_ok, **kw).loc[R.index[burn]:]
    res = {"protocol_sha256": digest, "events": int(len(ears)),
           "unmeasured": ears["reason"].value_counts().to_dict(), "measured": int(ears["ear"].notna().sum()),
           "selected_entered": int(len(chosen)), "all_events_entered": int(len(allev)),
           "selected_entry_status": sel.loc[sel["selected"], "entry_status"].value_counts().to_dict(),
           "basket_mean_coverage": float(coverage.mean())}
    for label, cost in (("base", PROTOCOL["costs_bps_one_way"]["base"]),
                        ("stress", PROTOCOL["costs_bps_one_way"]["stress"])):
        d = sim(chosen, cost / 1e4)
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
    g_sel = monthly(sim(chosen, 0.0), "gross")
    g_all = monthly(sim(allev, 0.0), "gross")
    res["selected_minus_all_events_gross"] = float((g_sel - g_all).mean())
    bottom = entered[entered["bottom"]]
    res["bottom_quintile_gross_excess"] = float(monthly(sim(bottom, 0.0), "gross").mean())
    res["by_release_bucket_gross_excess"] = {
        b: float(monthly(sim(chosen[chosen["bucket"] == b], 0.0), "gross").mean())
        for b in sorted(chosen["bucket"].dropna().unique())}
    base = PROTOCOL["costs_bps_one_way"]["base"] / 1e4
    for h2 in PROTOCOL["secondary_holding_sessions"]:
        alt = book(sel.drop(columns=["k_entry", "k_exit", "k_break", "entry_status"]), h2)
        alt = alt[(alt["entry_status"] == "ENTERED") & alt["selected"]]
        res[f"secondary_h{h2}_net_excess"] = float(monthly(sim(alt, base), "net").mean())
    res["unresolved_minus_100pct"] = float(monthly(sim(chosen, base, unresolved_value=-1.0), "net").mean())
    res["exit_unavailable_minus_30pct"] = float(monthly(sim(chosen, base, exit_missing_value=-0.30), "net").mean())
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
