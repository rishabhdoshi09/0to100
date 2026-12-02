"""Prospective portfolio-structure shadow (D9): does structure raise the economic value of a GENUINE signal?

A historical index model (D9 re-run, erratum 1) showed the approved structure's cash drag. This module runs the
same structures FORWARD, on the research ledger's real selections and the collector's real prices, so the
comparison involves a live signal and real execution prices, not a no-skill proxy.

**Structures (₹1 lakh, shadow only; the approved paper account, capital and limits are unchanged):**

| Key | Structure |
| --- | --- |
| S0 | approved: 5 active × ₹10k, the rest cash |
| S2 | 50% theoretical core (Nifty 50 ETF) + 5 active × ₹10k |
| S3 | 70% theoretical core + 3 active × ₹10k (the book's top 3) |
| P | passive benchmark: 100% core |
| S0R | S0 with slots re-based to 10% of equity at each formation |
| CASH | all cash |
| XM_<s> | **exposure-matched twin** of each structure with an active sleeve: the same slots, dates and amounts held in the core ETF instead of the selected stocks, with ETF costs |

**The answer it is built for:** ``NAV(s) − NAV(XM_s)`` is the value the signal added under structure ``s`` net of
its costs, with market exposure held equal; ``NAV(XM_s) − NAV(CASH)`` is what exposure alone earned. A structure
"helps the signal" only if the first is positive with an interval above zero; a rising market lifts the second.

**Execution (the registered rule):** a formation's book enters at the next session's open, is held to the close
of its horizon's last session, and the next formation used is the first one frozen on or after that exit
session (non-overlapping, as the ledger scores). Active round trip 45.6 bp per slot (half at each side); the core
pays ``allocation.ONE_WAY_COST_CORE`` each way and its tracking difference daily. A name with no return on a day
is held flat and counted. A session without an index reference bar holds the core flat and is counted in
``missing_index_bars`` (the next bar's return spans the gap, so nothing is lost); before this (independent review
M7, 2 Dec) a missing bar turned every later core NAV into NaN and silently truncated those structures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research import allocation as al

ACTIVE_RT = 0.00456
CORE_TD = 0.0021                       # Nifty 50 ETF tracking difference (as the D9 model)
STRUCTURES = {"S0": (0.0, 5, False), "S2": (0.5, 5, False), "S3": (0.7, 3, False), "P": (1.0, 0, False),
              "S0R": (0.0, 5, True), "CASH": (0.0, 0, False)}
LABEL = "SHADOW: prospective structure comparison; not the approved account; nothing traded"


def _ret(x) -> float | None:
    """A finite return, else None. (NaN is truthy, so ``float(x or 0.0)`` lets a missing bar through.)"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


@dataclass
class Inputs:
    sessions: list                     # ordered session dates (Timestamps)
    ret: pd.DataFrame                  # close-to-close returns, sessions x isin
    entry_ret: pd.DataFrame            # open-to-close return on a session (the entry day), sessions x isin
    index_ret: pd.Series               # core index close-to-close returns
    index_entry_ret: pd.Series         # core index open-to-close return
    books: dict                        # formation session -> ranked isins
    horizon: int


def schedule(inp: Inputs) -> list[dict]:
    """Non-overlapping holding periods: [entry session, exit session] and the book held."""
    pos = {s: i for i, s in enumerate(inp.sessions)}
    out, next_ok = [], None
    for f in sorted(inp.books):
        if f not in pos or (next_ok is not None and pos[f] < next_ok):
            continue
        i_entry, i_exit = pos[f] + 1, pos[f] + inp.horizon
        if i_entry >= len(inp.sessions):
            break
        out.append({"formation": f, "entry": i_entry, "exit": min(i_exit, len(inp.sessions) - 1),
                    "complete": i_exit < len(inp.sessions), "book": list(inp.books[f])})
        next_ok = i_exit
    return out


def simulate(inp: Inputs, key: str, *, matched: bool = False, capital: float = al.ACCOUNT,
             slot: float = al.SLOT) -> dict:
    core_w, n_active, rebase = STRUCTURES[key]
    periods = schedule(inp)
    n = len(inp.sessions)
    start = periods[0]["entry"] if periods else n
    cash, core = capital, 0.0
    held: dict[str, float] = {}
    nav = pd.Series(np.nan, index=inp.sessions)
    traded = costs = 0.0
    flat_days = missing_index = 0
    by_entry = {p["entry"]: p for p in periods}
    by_exit: dict[int, list] = {}
    for p in periods:
        by_exit.setdefault(p["exit"], []).append(p)
    for t in range(start, n):
        s = inp.sessions[t]
        if t == start and core_w > 0:                                  # the core enters once, at the first open
            amt = capital * core_w
            c = amt * al.ONE_WAY_COST_CORE
            cash -= amt + c
            costs += c
            traded += amt
            r0 = _ret(inp.index_entry_ret.get(s))
            if r0 is None:
                r0, missing_index = 0.0, missing_index + 1
            core = amt * (1 + r0)
        elif core > 0:
            r0 = _ret(inp.index_ret.get(s))
            if r0 is None:
                r0, missing_index = 0.0, missing_index + 1
            core *= 1 + r0 - CORE_TD / 252
        p = by_entry.get(t)
        if p is not None and n_active:
            names = p["book"][:n_active]
            equity = cash + core + sum(held.values())
            size = (equity * slot / capital) if rebase else slot
            size = min(size, cash / (len(names) * (1 + (al.ONE_WAY_COST_CORE if matched else ACTIVE_RT / 2))))
            for name in names:
                half = al.ONE_WAY_COST_CORE if matched else ACTIVE_RT / 2
                c = size * half
                cash -= size + c
                costs += c
                traded += size
                r = (inp.index_entry_ret.get(s, 0.0) if matched else inp.entry_ret.get(name, pd.Series()).get(s))
                if r is None or not np.isfinite(r):
                    r, flat_days = 0.0, flat_days + 1
                held[f"{p['formation']}|{name}"] = size * (1 + float(r))
        for k in list(held):
            if p is not None and k.startswith(f"{p['formation']}|"):
                continue                                               # entered today: already marked
            name = k.split("|", 1)[1]
            r = inp.index_ret.get(s, 0.0) - (CORE_TD / 252) if matched else inp.ret.get(name, pd.Series()).get(s)
            if r is None or not np.isfinite(r):
                r, flat_days = 0.0, flat_days + 1
            held[k] *= 1 + float(r)
        for q in by_exit.get(t, []):
            if not q["complete"]:
                continue
            for k in [k for k in held if k.startswith(f"{q['formation']}|")]:
                v = held.pop(k)
                half = al.ONE_WAY_COST_CORE if matched else ACTIVE_RT / 2
                costs += v * half
                traded += v
                cash += v * (1 - half)
        nav.iloc[t] = cash + core + sum(held.values())
    nav = nav.dropna()
    return {"key": ("XM_" if matched else "") + key, "nav": nav, "costs": costs, "traded": traded,
            "flat_name_days": flat_days, "missing_index_bars": missing_index, "periods": len(periods)}


def metrics(nav: pd.Series, capital: float = al.ACCOUNT) -> dict:
    if len(nav) < 2:
        return {"sessions": int(len(nav))}
    r = nav.pct_change().dropna()
    r.iloc[0] = nav.iloc[0] / capital - 1 if len(r) else 0.0
    dd = nav / nav.cummax() - 1
    years = len(nav) / 252
    q = r.quantile(0.05)
    return {"sessions": int(len(nav)), "total_return": float(nav.iloc[-1] / capital - 1),
            "annualised": float((nav.iloc[-1] / capital) ** (1 / years) - 1) if years >= 0.25 else None,
            "max_drawdown": float(dd.min()), "downside_deviation_annual": float(np.sqrt((np.minimum(r, 0) ** 2)
                                                                                     .mean() * 252)),
            "cvar_5_daily": float(r[r <= q].mean()) if (r <= q).any() else None}


def compare(inp: Inputs) -> dict:
    """Every structure, its exposure-matched twin, and the two differences that answer the D9 question."""
    runs = {k: simulate(inp, k) for k in STRUCTURES}
    for k in ("S0", "S2", "S3", "S0R"):
        runs[f"XM_{k}"] = simulate(inp, k, matched=True)
    out = {"label": LABEL, "periods": runs["S0"]["periods"], "structures": {}}
    for k, v in runs.items():
        years = max(len(v["nav"]) / 252, 1e-9)
        out["structures"][k] = {**metrics(v["nav"]), "costs": round(v["costs"], 2),
                                "turnover_annual": round(v["traded"] / al.ACCOUNT / years, 3) if len(v["nav"]) else None,
                                "flat_name_days": v["flat_name_days"], "missing_index_bars": v["missing_index_bars"]}
    windows = {k: (v["nav"].index[0], v["nav"].index[-1], len(v["nav"])) if len(v["nav"]) else None
               for k, v in runs.items()}
    if len(set(windows.values())) > 1:
        # structures over different windows are not comparable: report it, never difference them silently
        out["status"] = "WINDOW_MISMATCH"
        out["windows"] = {k: (None if w is None else [str(w[0].date()), str(w[1].date()), w[2]])
                          for k, w in windows.items()}
        return out
    out["status"] = "OK"
    for k in ("S0", "S2", "S3", "S0R"):
        a, b = runs[k]["nav"], runs[f"XM_{k}"]["nav"]
        common = a.index.intersection(b.index)
        if len(common):
            out["structures"][k]["signal_value_vs_exposure_matched"] = float((a[common].iloc[-1] - b[common].iloc[-1])
                                                                            / al.ACCOUNT)
            out["structures"][k]["exposure_value_vs_cash"] = float(b[common].iloc[-1] / al.ACCOUNT - 1)
    return out


# --------------------------------------------------------------------- runner --
def inputs_from_roots(collector_root, ledger_root, candidate: str = "R2_residual_momentum") -> Inputs:
    """Read-only assembly from the live roots: the ledger's books for ``candidate``, the collector's
    corporate-action-aware returns (the same pipeline as its freeze features) and the Nifty 50 reference bars."""
    import json
    from pathlib import Path
    from research.panel import fullpanel as fp
    from research.prospective import upstox_collector as X
    croot, lroot = Path(collector_root), Path(ledger_root)
    spec = json.loads((lroot / "SPEC.json").read_text())
    horizon = int(spec["spec"]["candidates"][candidate]["horizon"])
    books = {}
    for pf in sorted((lroot / "predictions").glob("*.json")):
        m = json.loads(pf.read_text())["models"].get(candidate) or {}
        if m.get("status") == "PREDICTED":
            ranked = sorted(m["rows"], key=lambda r: -r["rank"])
            books[pd.Timestamp(pf.stem)] = [r["isin"] for r in ranked if r.get("in_book")]
    store = X.UpstoxStore(croot)
    first = min(books) if books else None
    live = [s for s in store.sessions() if first is not None and pd.Timestamp(s) >= first]
    hist = [s for s in store.history_sessions() if first is not None and pd.Timestamp(s) >= first - pd.Timedelta(days=10)]
    if not live or len(hist) < 2:
        return Inputs([pd.Timestamp(s) for s in live], pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float),
                      pd.Series(dtype=float), books, horizon)
    panel = X._panel(store, hist)
    r = fp.daily_returns(panel, store.actions(), store.adjacency_frame(hist))
    r = r.astype({"ret": "float64", "intraday": "float64"})
    ret = r.pivot(index="date", columns="symbol", values="ret")
    entry = r.pivot(index="date", columns="symbol", values="intraday")
    bars = {}
    for s in live:
        rb = ((store.source_receipt(s) or {}).get("quotes") or {}).get("reference_bar") or {}
        if rb.get("open") and rb.get("close"):
            bars[pd.Timestamp(s)] = (float(rb["open"]), float(rb["close"]))
    ib = pd.DataFrame(bars, index=["open", "close"]).T.sort_index()
    idx_ret = ib["close"].pct_change() if len(ib) else pd.Series(dtype=float)
    idx_entry = (ib["close"] / ib["open"] - 1) if len(ib) else pd.Series(dtype=float)
    sessions = [pd.Timestamp(s) for s in live]
    return Inputs(sessions, ret.reindex(sessions), entry.reindex(sessions), idx_ret.reindex(sessions),
                  idx_entry.reindex(sessions), books, horizon)


def main(argv=None) -> int:
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m research.prospective.structure_shadow")
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--ledger-root", required=True)
    ap.add_argument("--out-root", required=True, help="PRIVATE: derived from licensed prices")
    ap.add_argument("--candidate", default="R2_residual_momentum")
    a = ap.parse_args(argv)
    inp = inputs_from_roots(a.collector_root, a.ledger_root, a.candidate)
    res = compare(inp) if inp.books and len(inp.sessions) > 1 else {"label": LABEL, "periods": 0,
                                                                   "note": "no holding period has started yet"}
    res.update({"candidate": a.candidate, "horizon": inp.horizon, "formations_available": len(inp.books),
                "sessions": [str(s.date()) for s in inp.sessions]})
    out = Path(a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.candidate}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "structures"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
