"""Implementation shadow: the SAME daily rankings traded under different rules, to see how much of an edge
survives implementation (prospective only; no account, capital or limit changes).

The registered rule (top 5, held to a fixed horizon, non-overlapping) is one implementation. Costs, timing luck
and turnover depend on the implementation, not on the signal, so they are compared here on identical inputs:

| Variant | Rule |
| --- | --- |
| FIXED_H | registered: top k at the next open, held h sessions, then the next formation's top k (non-overlapping) |
| FIXED_2H | as FIXED_H with twice the holding period |
| BUFFERED | daily: keep a holding while its rank stays within the top ``buffer``; fill vacancies with the best names not held (rank buffer, pysystemtrade-style position inertia) |
| TOPK_DROPOUT | every ``every`` sessions: sell the ``n_drop`` worst-ranked holdings, buy the best names not held (Qlib ``TopkDropoutStrategy``, 54355232), minimum holding ``hold_min`` |
| TRANCHES | the book in ``tranches`` staggered sleeves; every h/tranches sessions the oldest sleeve rolls into the current top names (gradual rebalancing; less timing luck) |

Each variant reports the sleeve's net return, cost paid, turnover (traded / sleeve per year) and the number of
trades. ``slot`` sets the cost rate through the repository's statutory model, so "larger theoretical position
sizes" is the same run with a larger slot (a theoretical account, not the approved one).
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

    def sell(self, isin: str):
        h = self.held.pop(isin)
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


def run(R: Rankings, variant: str, *, k: int = 5, h: int = 60, slot: float = 10_000.0, buffer: int = 10,
        every: int = 20, n_drop: int = 1, hold_min: int = 5, tranches: int = 3) -> dict:
    half = round_trip_cost(slot) / 2
    B = _Book(slot, half)
    n = len(R.sessions)
    next_fixed = 0
    hold = 2 * h if variant == "FIXED_2H" else h
    tranche_of: dict[str, int] = {}
    per_tranche = [k // tranches + (1 if i < k % tranches else 0) for i in range(tranches)]
    for t in range(n - 1):
        s, nxt = R.sessions[t], R.sessions[t + 1]
        ranked = R.ranked.get(s) or []
        bought: set = set()
        entry_row = R.entry_ret.loc[nxt] if nxt in R.entry_ret.index else pd.Series(dtype=float)
        if variant in ("FIXED_H", "FIXED_2H") and ranked and t >= next_fixed:
            for isin in list(B.held):
                B.sell(isin)
            for isin in ranked[:k]:
                B.buy(isin, t + 1, entry_row.get(isin))
                bought.add(isin)
            next_fixed = t + hold
        elif variant == "BUFFERED" and ranked:
            keep = set(ranked[:buffer])
            for isin in [i for i in B.held if i not in keep]:
                B.sell(isin)
            for isin in ranked:
                if len(B.held) >= k:
                    break
                if isin not in B.held:
                    B.buy(isin, t + 1, entry_row.get(isin))
                    bought.add(isin)
        elif variant == "TOPK_DROPOUT" and ranked and (t % every == 0 or not B.held):
            # Qlib TopkDropoutStrategy: candidates = the best names not held (n_drop + k - held of them); sell a
            # holding only if it is among the n_drop worst of (holdings + candidates); buy the best candidates.
            pos = {isin: j for j, isin in enumerate(ranked)}
            last = list(B.held)
            cands = [i for i in ranked if i not in B.held][: n_drop + k - len(last)]
            comb = sorted(last + cands, key=lambda i: pos.get(i, 10 ** 9))
            worst = set(comb[-n_drop:]) if n_drop else set()
            sell = [i for i in last if i in worst and t + 1 - B.held[i]["entered"] >= hold_min]
            for isin in sell:
                B.sell(isin)
            for isin in cands[: len(sell) + k - len(last)]:
                B.buy(isin, t + 1, entry_row.get(isin))
                bought.add(isin)
        elif variant == "TRANCHES" and ranked:
            step = max(h // tranches, 1)
            j = (t // step) % tranches
            if t % step == 0:
                for isin in [i for i, tr in tranche_of.items() if tr == j and i in B.held]:
                    B.sell(isin)
                    tranche_of.pop(isin, None)
                for isin in ranked:
                    if sum(1 for tr in tranche_of.values() if tr == j) >= per_tranche[j]:
                        break
                    if isin not in B.held:
                        B.buy(isin, t + 1, entry_row.get(isin))
                        tranche_of[isin] = j
                        bought.add(isin)
        B.mark(t + 1, R.ret.loc[nxt] if nxt in R.ret.index else pd.Series(dtype=float), skip=bought)
    sleeve = k * slot
    years = max((n - 1) / 252, 1e-9)
    pnl = B.cash_pnl + B.open_pnl()
    return {"variant": variant, "slot": slot, "round_trip": round(2 * half, 5), "sessions": n,
            "sleeve_net_return": pnl / sleeve, "costs_pct_of_sleeve": B.costs / sleeve,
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
