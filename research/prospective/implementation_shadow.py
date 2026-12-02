"""Implementation shadow: the SAME daily rankings traded under different rules, to see how much of an edge
survives implementation (prospective only; no account, capital or limit changes).

The registered rule (top 5, held to a fixed horizon, non-overlapping) is one implementation. Costs, timing luck
and turnover depend on the implementation, not on the signal, so they are compared here on identical inputs:

| Variant | Rule |
| --- | --- |
| FIXED_H | the registered selection: every h sessions the book becomes the current top k; names still in it are carried, the rest are sold and replaced |
| FIXED_2H | as FIXED_H with twice the holding period |
| BUFFERED | daily: keep a holding while its rank stays within the top ``buffer``; fill vacancies with the best names not held (rank buffer, pysystemtrade-style position inertia) |
| TOPK_DROPOUT | every ``every`` sessions: sell the ``n_drop`` worst-ranked holdings, buy the best names not held (Qlib ``TopkDropoutStrategy``, 54355232), minimum holding ``hold_min`` |
| TRANCHES | the book in ``tranches`` sleeves, all filled at the first ranking; every h/tranches sessions one sleeve (in turn) rolls into the best names the other sleeves do not hold, carrying names it already holds (gradual rebalancing; less timing luck) |

**Execution (independent review M6, L1, L2; 2 Dec):** a ranking is formed from day t's closes and frozen after
the close, so EVERY trade it decides, buy or sell, executes at the t+1 open: a sale earns or loses the overnight
gap close(t) -> open(t+1), as a purchase forgoes it. (Before, sales were booked at the day-t close: not
achievable for rank-driven sales, and the gap of every sold name was silently dropped.) An implementation nets:
a name in both the old and the new book is carried, never sold and re-bought (before, FIXED_H and TRANCHES paid
phantom round trips and overstated the benefit of buffering). Open positions are valued net of their exit cost,
and that cost is included in ``costs_pct_of_sleeve``. TOPK_DROPOUT checks ``hold_min`` before sizing buys, so it
never holds more than k names; Qlib checks it at order time and can briefly hold more (documented difference).

Each variant reports the sleeve's net return, cost (paid plus the exit cost of the open book), turnover (traded /
sleeve per year) and the number of trades. ``slot`` sets the cost rate through the repository's statutory model,
so "larger theoretical position sizes" is the same run with a larger slot (a theoretical account, not the
approved one).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.prospective.candidate_screen import round_trip_cost


@dataclass
class Rankings:
    sessions: list            # ordered session Timestamps
    ranked: dict              # session -> list of isins, best first (the ledger's daily prediction)
    ret: pd.DataFrame         # close-to-close returns, sessions x isin
    entry_ret: pd.DataFrame   # open-to-close return of a session (entry day)


class _Book:
    def __init__(self, slot: float, cost_half: float):
        self.slot, self.half = slot, cost_half
        self.held: dict[str, dict] = {}            # isin -> {"value", "entered"}
        self.cash_pnl = 0.0
        self.costs = 0.0
        self.traded = 0.0
        self.trades = 0

    def buy(self, isin: str, t: int, entry_r: float | None):
        c = self.slot * self.half
        self.costs += c
        self.traded += self.slot
        self.trades += 1
        r = entry_r if entry_r is not None and np.isfinite(entry_r) else 0.0
        self.held[isin] = {"value": self.slot * (1 + r), "entered": t, "cost": c}

    def sell(self, isin: str, gap: float = 0.0):
        """At the next open: the value marked at the previous close times (1 + overnight gap)."""
        h = self.held.pop(isin)
        h["value"] *= 1 + gap
        c = h["value"] * self.half
        self.costs += c
        self.traded += h["value"]
        self.trades += 1
        self.cash_pnl += h["value"] - self.slot - c - h["cost"]

    def mark(self, t: int, ret_row: pd.Series, skip: set):
        for isin, h in self.held.items():
            if isin in skip:
                continue
            r = ret_row.get(isin)
            h["value"] *= 1 + (float(r) if r is not None and np.isfinite(r) else 0.0)

    def open_pnl(self) -> float:
        return sum(h["value"] - self.slot - h["cost"] for h in self.held.values())

    def exit_cost(self) -> float:
        return sum(h["value"] * self.half for h in self.held.values())


def _gap(ret_close, ret_entry) -> float:
    """Overnight return close(t) -> open(t+1) from the close-to-close and open-to-close returns of t+1."""
    try:
        r, e = float(ret_close), float(ret_entry)
    except (TypeError, ValueError):
        return 0.0
    return (1 + r) / (1 + e) - 1 if np.isfinite(r) and np.isfinite(e) and e > -1 else 0.0


def run(R: Rankings, variant: str, *, k: int = 5, h: int = 60, slot: float = 10_000.0, buffer: int = 10,
        every: int = 20, n_drop: int = 1, hold_min: int = 5, tranches: int = 3) -> dict:
    half = round_trip_cost(slot) / 2
    B = _Book(slot, half)
    n = len(R.sessions)
    next_fixed = 0
    hold = 2 * h if variant == "FIXED_2H" else h
    tranche_of: dict[str, int] = {}
    per_tranche = [k // tranches + (1 if i < k % tranches else 0) for i in range(tranches)]
    step = max(h // tranches, 1)
    next_roll: list[int] | None = None
    for t in range(n - 1):
        s, nxt = R.sessions[t], R.sessions[t + 1]
        ranked = R.ranked.get(s) or []
        bought: set = set()
        entry_row = R.entry_ret.loc[nxt] if nxt in R.entry_ret.index else pd.Series(dtype=float)
        ret_row = R.ret.loc[nxt] if nxt in R.ret.index else pd.Series(dtype=float)

        def sell(isin):                                   # decided on day t's ranking: executes at the t+1 open
            B.sell(isin, _gap(ret_row.get(isin), entry_row.get(isin)))

        def buy(isin):
            B.buy(isin, t + 1, entry_row.get(isin))
            bought.add(isin)

        if variant in ("FIXED_H", "FIXED_2H") and ranked and t >= next_fixed:
            target = ranked[:k]
            for isin in [i for i in B.held if i not in target]:
                sell(isin)
            for isin in target:
                if isin not in B.held:
                    buy(isin)
            next_fixed = t + hold
        elif variant == "BUFFERED" and ranked:
            keep = set(ranked[:buffer])
            for isin in [i for i in B.held if i not in keep]:
                sell(isin)
            for isin in ranked:
                if len(B.held) >= k:
                    break
                if isin not in B.held:
                    buy(isin)
        elif variant == "TOPK_DROPOUT" and ranked and (t % every == 0 or not B.held):
            # Qlib TopkDropoutStrategy: candidates = the best names not held (n_drop + k - held of them); sell a
            # holding only if it is among the n_drop worst of (holdings + candidates); buy the best candidates.
            pos = {isin: j for j, isin in enumerate(ranked)}
            last = list(B.held)
            cands = [i for i in ranked if i not in B.held][: n_drop + k - len(last)]
            comb = sorted(last + cands, key=lambda i: pos.get(i, 10 ** 9))
            worst = set(comb[-n_drop:]) if n_drop else set()
            to_sell = [i for i in last if i in worst and t + 1 - B.held[i]["entered"] >= hold_min]
            for isin in to_sell:
                sell(isin)
            for isin in cands[: len(to_sell) + k - len(last)]:
                buy(isin)
        elif variant == "TRANCHES" and ranked:
            if next_roll is None:                         # first ranking: fill every sleeve, then roll one per step
                pool = iter(ranked)
                for j in range(tranches):
                    for _ in range(per_tranche[j]):
                        isin = next(pool, None)
                        if isin is not None:
                            buy(isin)
                            tranche_of[isin] = j
                next_roll = [t + (j + 1) * step for j in range(tranches)]
            else:
                for j in range(tranches):
                    if t < next_roll[j]:
                        continue
                    others = {i for i, tr in tranche_of.items() if tr != j}
                    target = [i for i in ranked if i not in others][: per_tranche[j]]
                    for isin in [i for i, tr in tranche_of.items() if tr == j and i not in target]:
                        sell(isin)
                        tranche_of.pop(isin)
                    for isin in target:
                        if isin not in B.held:
                            buy(isin)
                            tranche_of[isin] = j
                    next_roll[j] = t + tranches * step
        B.mark(t + 1, ret_row, skip=bought)
    sleeve = k * slot
    years = max((n - 1) / 252, 1e-9)
    exit_cost = B.exit_cost()
    pnl = B.cash_pnl + B.open_pnl() - exit_cost
    return {"variant": variant, "slot": slot, "round_trip": round(2 * half, 5), "sessions": n,
            "sleeve_net_return": pnl / sleeve, "costs_pct_of_sleeve": (B.costs + exit_cost) / sleeve,
            "open_book_exit_cost_pct_of_sleeve": exit_cost / sleeve,
            "turnover_per_year": B.traded / sleeve / years, "trades": B.trades}


VARIANTS = ("FIXED_H", "FIXED_2H", "BUFFERED", "TOPK_DROPOUT", "TRANCHES")


def compare(R: Rankings, *, slots=(10_000.0, 50_000.0), **kw) -> list[dict]:
    return [run(R, v, slot=s, **kw) for v in VARIANTS for s in slots]


def rankings_from_roots(collector_root, ledger_root, candidate: str = "R2_residual_momentum") -> Rankings:
    """Read-only: the ledger's DAILY full rankings for ``candidate`` and the collector's returns."""
    import json
    from pathlib import Path
    from research.prospective import structure_shadow as SS
    inp = SS.inputs_from_roots(collector_root, ledger_root, candidate)
    ranked = {}
    for pf in sorted((Path(ledger_root) / "predictions").glob("*.json")):
        m = json.loads(pf.read_text())["models"].get(candidate) or {}
        if m.get("status") == "PREDICTED":
            ranked[pd.Timestamp(pf.stem)] = [r["isin"] for r in sorted(m["rows"], key=lambda r: -r["rank"])]
    return Rankings(inp.sessions, ranked, inp.ret, inp.entry_ret)


def main(argv=None) -> int:
    """Descriptive and PRIVATE; reported only at the registered monthly diagnostics look, never used to tune."""
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m research.prospective.implementation_shadow")
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--ledger-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--candidate", default="R2_residual_momentum")
    a = ap.parse_args(argv)
    R = rankings_from_roots(a.collector_root, a.ledger_root, a.candidate)
    res = {"candidate": a.candidate, "sessions": len(R.sessions), "rankings": len(R.ranked),
           "variants": compare(R) if len(R.sessions) > 1 and R.ranked else "no session after a ranking yet"}
    out = Path(a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.candidate}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
