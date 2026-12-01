"""Economic profitability diagnostic: where a candidate's money is made or lost.

Postmortem G1–G5 (`docs/research/profitability_gap_2026-12-01.md`) showed the
losses are structural (idle cash, cost floors) and in construction (stops,
turnover), and that raw outperformance was market exposure. This module puts
every candidate through the same decomposition, per formation:

| Component | Definition (per formation, window return) |
| --- | --- |
| market opportunity | equal-weight basket return of the eligible universe |
| selection | mean held-to-window return of the selected names − basket |
| exposure-matched excess | selected return − (mean beta of the selected) × basket |
| timing (entry/exit rules) | realised trade return − held-to-window return, same names |
| cost drag | − round-trip cost × turnover share |
| allocation (cash drag) | deployed × (net selected) + (1 − deployed) × cash − net selected |
| final net account | deployed × (realised − cost) + (1 − deployed) × cash |

It always compares against:
- cash;
- the passive basket (or a supplied index);
- an exposure-matched benchmark;
- a random selection of the same size (a Monte Carlo percentile, with the
  same costs and deployment);
- an optional frozen strategy.

**Flags it raises, which past work fell into:**
- ``MARKET_EXPOSURE_NOT_SKILL``: the raw excess is positive, but the
  exposure-matched excess is not;
- ``HIGH_WIN_RATE_NEGATIVE_EV``: a win rate above 50% with negative expected
  net value;
- ``ACCURATE_BUT_UNPROFITABLE``: rank IC above 0 with negative net payoff;
- ``CASH_DRAG_DOMINATES``: the allocation loss exceeds the selection gain.

Uncertainty: per-formation series with block-bootstrap CIs from
``research.harness``.

Like ``evaluation.walk_forward``, results here are descriptive. Synthetic and
development inputs are never evidence; prospective evidence comes from the
shadow ledgers' pre-registered rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research import harness


@dataclass(frozen=True)
class FormationBook:
    """One formation: the eligible cross-section and what the candidate did with it."""
    session: str
    hold: pd.Series                      # name -> held-to-window gross return (entry at next open, exit at window end)
    selected: tuple[str, ...]            # names the candidate bought
    realised: pd.Series | None = None    # name -> gross return under the candidate's own entry/exit rules
    beta: pd.Series | None = None        # name -> beta to the basket (as of the freeze)
    score: pd.Series | None = None       # name -> the candidate's score (for rank IC)
    deployed: float = 1.0                # share of capital invested this formation
    turnover: float = 1.0                # share of the book traded (round trips) this formation
    cost: float = 0.0                    # round-trip cost as a return (e.g. 0.00376 for 37.6 bp)
    cash: float = 0.0                    # cash return over the window
    index: float | None = None           # passive index return over the window, if different from the basket
    extra: dict = field(default_factory=dict)


def decompose(f: FormationBook) -> dict:
    hold = f.hold.dropna()
    basket = float(hold.mean())
    sel = [n for n in f.selected if n in hold.index]
    if not sel:
        return {"session": f.session, "selected": 0, "basket": basket}
    held = float(hold[sel].mean())
    realised = float(f.realised.reindex(sel).fillna(hold[sel]).mean()) if f.realised is not None else held
    # A missing beta is UNMEASURED, never assumed to be 1 (review): exposure matching is then not computed.
    beta = float(f.beta.reindex(sel).mean()) if f.beta is not None and f.beta.reindex(sel).notna().any() else None
    cost = f.cost * f.turnover
    net_sel = realised - cost
    account = f.deployed * net_sel + (1 - f.deployed) * f.cash
    passive = f.index if f.index is not None else basket
    per_name = f.realised.reindex(sel).fillna(hold[sel]) if f.realised is not None else hold[sel]
    wins = per_name - cost                                  # the same cost basis as the account (cost x turnover)
    # Exposure-matched benchmark = cash + beta x (basket - cash): a zero-alpha low-beta book earns exactly that.
    matched = (held - (f.cash + beta * (basket - f.cash))) if beta is not None else None
    out = {"session": f.session, "selected": len(sel), "basket": basket, "market_opportunity": basket,
           "selection": held - basket, "exposure_matched_excess": matched, "selected_beta": beta,
           "held_account": f.deployed * (held - cost) + (1 - f.deployed) * f.cash,
           "timing": realised - held, "cost_drag": -cost, "net_selected": net_sel,
           "allocation": account - net_sel, "account": account, "vs_cash": account - f.cash,
           "vs_passive": account - passive, "win_rate": float((wins > 0).mean())}
    if f.score is not None:
        s = f.score.reindex(hold.index)
        ok = s.notna()
        if ok.sum() >= 10:
            out["rank_ic"] = float(s[ok].corr(hold[ok], method="spearman"))
    return out


def random_selection_percentile(books: list[FormationBook], *, draws: int = 500, seed: int = 0) -> dict:
    """Where the candidate's mean account return sits among random same-size selections (same costs, cash)."""
    rng = np.random.default_rng(seed)
    # Same holding rule on both sides: random names held to the window end vs the candidate's names held to the
    # window end (timing is reported separately and never credited as selection).
    decs = [decompose(b) for b in books]
    actual = float(np.mean([d["held_account"] for d in decs if "held_account" in d]))
    prepared = []
    for b in books:
        hold = b.hold.dropna()
        k = len([n for n in b.selected if n in hold.index])
        if k:
            prepared.append((hold.to_numpy(dtype=float), k, b.deployed, b.cost * b.turnover, b.cash))
    sims = np.empty(draws)
    for d in range(draws):
        vals = [dep * (arr[rng.choice(len(arr), size=k, replace=False)].mean() - c) + (1 - dep) * cash
                for arr, k, dep, c, cash in prepared]   # random names held to window end: no timing rules
        sims[d] = np.mean(vals) if vals else np.nan
    return {"actual_mean_account": actual, "random_mean": float(np.nanmean(sims)),
            "percentile": float((sims < actual).mean()), "draws": draws}


def diagnose(books: list[FormationBook], *, frozen: list[FormationBook] | None = None, data_kind: str = "SYNTHETIC",
             n_boot: int = 1000, seed: int = 0) -> dict:
    rows = [decompose(b) for b in books]
    rows = [r for r in rows if r.get("selected")]
    df = pd.DataFrame(rows)
    out = {"data_kind": data_kind, "evidence": False, "formations": len(df), "components": {}, "flags": []}
    if df.empty:
        return out
    for col in ("market_opportunity", "selection", "exposure_matched_excess", "timing", "cost_drag", "allocation",
                "account", "vs_cash", "vs_passive", "net_selected"):
        if col not in df or df[col].isna().all():
            out["components"][col] = None
            continue
        x = df[col].dropna().to_numpy(dtype=float)
        ci = harness.block_bootstrap_mean_ci(x, n_boot=n_boot, seed=seed) if len(x) >= 4 else {}
        out["components"][col] = {"mean": float(x.mean()), "ci_lower": ci.get("ci_lower"),
                                  "ci_upper": ci.get("ci_upper")}
    comp = out["components"]
    out["win_rate"] = float(df["win_rate"].mean())
    out["mean_rank_ic"] = float(df["rank_ic"].mean()) if "rank_ic" in df else None
    out["random_selection"] = random_selection_percentile(books, seed=seed)
    if frozen:
        fz = [decompose(b) for b in frozen]
        out["vs_frozen"] = comp["account"]["mean"] - float(np.mean([r["account"] for r in fz if r.get("selected")]))
    sel_raw = comp["selection"]["mean"]
    em = comp["exposure_matched_excess"]
    if em is None:
        out["flags"].append("BETA_UNMEASURED")             # exposure cannot be separated from skill
    elif sel_raw > 0 and (em["ci_lower"] if em["ci_lower"] is not None else -1) <= 0 and em["mean"] < sel_raw / 2:
        out["flags"].append("MARKET_EXPOSURE_NOT_SKILL")
    if out["win_rate"] > 0.5 and comp["net_selected"]["mean"] < 0:
        out["flags"].append("HIGH_WIN_RATE_NEGATIVE_EV")    # expected value judged against zero, not cash
    if out["mean_rank_ic"] is not None and out["mean_rank_ic"] > 0 and comp["vs_cash"]["mean"] < 0:
        out["flags"].append("ACCURATE_BUT_UNPROFITABLE")
    alloc = comp["allocation"]["mean"]
    if alloc < 0 and abs(alloc) > max(abs(sel_raw), 0.001):     # a MATERIAL drag larger than selection's effect
        out["flags"].append("CASH_DRAG_DOMINATES")
    out["label"] = ("ENGINEERING_ONLY: descriptive decomposition, never evidence of market effectiveness"
                    if data_kind != "PROSPECTIVE" else
                    "DESCRIPTIVE: the shadow ledger's pre-registered rule decides any claim")
    return out
