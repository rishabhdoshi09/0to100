"""MAX as an EXCLUSION FILTER, measured as an after-cost portfolio against an identical baseline (17 Dec 2026).

Pre-registration: ``research/preregistered/pr_2026_12_17_max5_exclusion_legacy.json``. One frozen look:
``run()`` refuses when a frozen file changed, when the settled-idea gate refuses, or when the look was
already spent. The registry row is written BEFORE any data is read.

Books, formed on every 10th session (non-overlapping) from the decision close, bought at the next open,
held to the close of the 10th session (the frozen executable label ``research.factor_eval.forward_returns``):

- universe U: point-in-time eligible names (``primitives.eligible``) with a MAX value;
- BASELINE: equal weight over U;
- FILTERED: equal weight over U minus the top ``exclude_share`` of U by MAX (``primitives`` ``max5_of_21``:
  the highest recent maximum daily returns), ties broken by symbol so the book is deterministic.

A name in a book with no measurable outcome takes the formation's worst measured gross (both books, the
v5 rule). Costs are charged on drift-adjusted weight changes (continuing holdings are not re-traded), at
``one_way_cost`` per unit traded; the first formation pays a full entry in both books.

Secondary, never decisive: the same exclusion applied to a 12-1 momentum top-30 book (the v5 N1 overlay),
and cost sensitivities. Nothing here creates a BUY, changes capital or touches production.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PROGRAMME = "max-exclusion-v1"


class Refused(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ books --
def momentum_12_1(ret: pd.DataFrame) -> pd.DataFrame:
    """Sum of log returns over sessions t-251..t-21 (12-1); at least 200 OK returns, else NaN."""
    lr = np.log1p(ret)
    full = lr.rolling(231, min_periods=200).sum()
    return full.shift(21)


def _equal(names) -> dict:
    return {s: 1.0 / len(names) for s in names} if len(names) else {}


def _turnover(new: dict, held: dict) -> float:
    keys = set(new) | set(held)
    return float(sum(abs(new.get(k, 0.0) - held.get(k, 0.0)) for k in keys))


def _drift(weights: dict, gross: dict) -> dict:
    grown = {s: w * (1.0 + gross[s]) for s, w in weights.items()}
    tot = sum(grown.values())
    return {s: v / tot for s, v in grown.items()} if tot > 0 else {}


def build_books(maxv: pd.DataFrame, elig: pd.DataFrame, fwd: pd.DataFrame, decisions, *,
                exclude_share: float = 0.2, one_way_cost: float = 0.00228, mom: pd.DataFrame | None = None,
                top_n: int = 30, min_names: int = 50) -> pd.DataFrame:
    """One row per decision with gross, turnover, cost and net for every book. ``fwd`` is the wide forward
    return (rows = decision dates)."""
    books = ("base", "filt") + (("mom", "mom_filt") if mom is not None else ())
    held = {b: {} for b in books}
    rows = []
    for d in decisions:
        u_mask = elig.loc[d].fillna(False).astype(bool) & maxv.loc[d].notna()
        U = sorted(u_mask.index[u_mask.to_numpy()])
        if len(U) < min_names:
            rows.append({"date": d, "skipped": f"fewer than {min_names} eligible names ({len(U)})"})
            continue
        mx = maxv.loc[d, U]
        order = sorted(U, key=lambda s: (-float(mx[s]), s))             # highest MAX first, ties by symbol
        k = int(math.ceil(exclude_share * len(U)))
        excluded = set(order[:k])
        sets = {"base": U, "filt": [s for s in U if s not in excluded]}
        if mom is not None:
            m = mom.loc[d, U].dropna()
            rank = sorted(m.index, key=lambda s: (-float(m[s]), s))
            sets["mom"] = rank[:top_n]
            sets["mom_filt"] = [s for s in rank if s not in excluded][:top_n]
        g = fwd.loc[d, U]
        measured = g.dropna()
        worst = float(measured.min()) if len(measured) else np.nan
        gross_all = g.fillna(worst).to_dict()
        row = {"date": d, "n_universe": len(U), "n_excluded": k, "missing_outcomes": int(g.isna().sum())}
        for b in books:
            names = sets[b]
            if not names:
                row[f"{b}_gross"] = np.nan
                continue
            w = _equal(names)
            turn = _turnover(w, held[b]) if held[b] else 1.0
            gross = float(np.mean([gross_all[s] for s in names]))
            cost = turn * one_way_cost
            row.update({f"{b}_gross": gross, f"{b}_turnover": turn, f"{b}_cost": cost, f"{b}_net": gross - cost,
                        f"{b}_n": len(names)})
            held[b] = _drift(w, {s: gross_all[s] for s in names})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ statistics --
def stationary_bootstrap_p(d: np.ndarray, *, mean_block: float = 3.0, n_boot: int = 10_000, seed: int = 20261217) -> dict:
    """One-sided p for mean(d) > 0: the share of centred stationary-bootstrap means at least the observed mean."""
    from research.harness import _stationary_bootstrap_indices
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 8:
        return {"mean": float(np.mean(d)) if len(d) else None, "p_one_sided": None, "n": int(len(d))}
    rng = np.random.default_rng(seed)
    m = float(np.mean(d))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = d[_stationary_bootstrap_indices(len(d), mean_block, rng)].mean()
    centred = boots - m
    return {"mean": m, "p_one_sided": float((np.sum(centred >= m) + 1) / (n_boot + 1)),
            "ci95": [float(m - np.quantile(centred, 0.975)), float(m - np.quantile(centred, 0.025))],
            "n": int(len(d)), "mean_block": mean_block, "n_boot": n_boot, "seed": seed}


def _curve_stats(net: pd.Series, periods_per_year: float) -> dict:
    x = net.dropna().to_numpy(dtype=float)
    if not len(x):
        return {}
    curve = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(curve)
    years = len(x) / periods_per_year
    return {"cagr": float(curve[-1] ** (1 / years) - 1) if years > 0 else None,
            "max_drawdown": float(np.min(curve / peak - 1.0)),
            "vol_annual": float(np.std(x, ddof=1) * math.sqrt(periods_per_year)) if len(x) > 1 else None,
            "sharpe_rf0": float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(periods_per_year))
            if len(x) > 1 and np.std(x, ddof=1) > 0 else None,
            "final_wealth": float(curve[-1])}


def summarise(t: pd.DataFrame, *, periods_per_year: float, alpha: float = 0.05) -> dict:
    ok = t[t["base_net"].notna() & t["filt_net"].notna()] if "base_net" in t else t.iloc[0:0]
    d = (ok["filt_net"] - ok["base_net"]).to_numpy(dtype=float)
    primary = stationary_bootstrap_p(d)
    passed = int(bool(primary.get("p_one_sided") is not None and primary["mean"] > 0
                      and primary["p_one_sided"] < alpha))
    verdict = "PASS" if passed else ("INCONCLUSIVE" if (primary.get("mean") or 0) > 0 else "NEGATIVE")
    diff_curve = np.cumprod(1.0 + ok["filt_net"].to_numpy()) / np.cumprod(1.0 + ok["base_net"].to_numpy())
    out = {"passed": passed, "verdict": verdict, "alpha": alpha, "periods": int(len(ok)),
           "skipped": int(t["skipped"].notna().sum()) if "skipped" in t else 0,
           "primary_mean_net_difference_per_period": primary.get("mean"), "primary": primary,
           "incremental_net_per_year": float(np.mean(d) * periods_per_year) if len(d) else None,
           "hit_rate": float(np.mean(d > 0)) if len(d) else None,
           "relative_curve_max_drawdown": float(np.min(diff_curve / np.maximum.accumulate(diff_curve) - 1.0))
           if len(d) else None,
           "first_decision": str(ok["date"].min())[:10] if len(ok) else None,
           "last_decision": str(ok["date"].max())[:10] if len(ok) else None,
           "mean_universe": float(ok["n_universe"].mean()) if len(ok) else None,
           "missing_outcomes_total": int(ok["missing_outcomes"].sum()) if len(ok) else 0}
    for b in ("base", "filt", "mom", "mom_filt"):
        if f"{b}_net" not in ok:
            continue
        s = ok[f"{b}_net"]
        out[b] = {**_curve_stats(s, periods_per_year),
                  "mean_gross_per_period": float(ok[f"{b}_gross"].mean()),
                  "mean_net_per_period": float(s.mean()),
                  "turnover_per_rebalance": float(ok[f"{b}_turnover"].iloc[1:].mean()) if len(ok) > 1 else None,
                  "cost_drag_per_year": float(ok[f"{b}_cost"].iloc[1:].mean() * periods_per_year) if len(ok) > 1 else None}
    if "mom_filt_net" in ok:
        dm = (ok["mom_filt_net"] - ok["mom_net"]).dropna().to_numpy(dtype=float)
        out["secondary_momentum_overlay"] = stationary_bootstrap_p(dm)
    years = pd.to_datetime(ok["date"]).dt.year
    out["by_year_mean_difference"] = {int(y): float(v) for y, v in
                                      pd.Series(d, index=years.to_numpy()).groupby(level=0).mean().items()}
    return out


def cost_sensitivity(t: pd.DataFrame, base_cost: float, costs=(0.0015, 0.0050)) -> dict:
    out = {}
    for c in costs:
        f = t["filt_gross"] - t["filt_turnover"] * c
        b = t["base_gross"] - t["base_turnover"] * c
        dd = (f - b).dropna().to_numpy(dtype=float)
        out[f"{c:.4f}"] = {"mean_difference_per_period": float(np.mean(dd)) if len(dd) else None}
    return out


# ------------------------------------------------------------------ the one look --
def run(prereg_path, panel_dir, *, freeze_commit: str = "", _load=None) -> dict:
    from research import registry
    from research import scientific_memory as SM
    from research.knowledge_ledger import gate as G

    prereg_path = Path(prereg_path)
    pre = json.loads(prereg_path.read_text())
    for rel, want in pre["code_sha256"].items():
        if _sha(REPO / rel) != want:
            raise Refused(f"definition drift: {rel} changed since the freeze")
    s = pre["sample"]
    first, last, reserve = s["first_outcome_on_or_after"], s["last_outcome_on_or_before"], s["reserve_boundary"]
    if not (first <= last < reserve <= G.RESERVED_HOLDOUT[0]):
        raise Refused("invalid registered window")
    proposal = G.Proposal(signature=pre["signature"], stage=G.CONFIRMATORY, dataset_id=Path(panel_dir).name,
                          start=first, end=last, definition_hash=pre["definition_hash"],
                          related=tuple(pre.get("related") or ()))
    own = [r for r in registry.list_experiments()
           if json.loads(r.get("data_window") or "{}").get("preregistration") == pre["id"]]
    if own:
        raise Refused(f"look already spent ({own[0]['hypothesis_id']}, {own[0].get('status')}): one look only")
    decision = G.check(proposal)
    if not decision.allowed:
        raise Refused(f"gate: {decision.code}: " + "; ".join(decision.reasons))
    window = {"stage": "CONFIRMATORY", "gate": proposal.as_dict(), "preregistration": pre["id"],
              "preregistration_sha256": _sha(prereg_path), "freeze_commit": freeze_commit,
              "programme": PROGRAMME, "mechanism": "M-VOL-MAX", "kind": "portfolio_exclusion"}
    hid = registry.register_hypothesis(f"Exclusion · {pre['id']}", {"passed": {"==": 1}}, window,
                                       description=pre["hypothesis"], code_hash=pre["definition_hash"])
    registry.start_confirmatory(hid)
    # ── only now is data read ──
    rule = pre["rule"]
    if _load is None:
        from research.factor_eval import forward_returns
        from research.native_discovery import panel_io
        from research.native_discovery import primitives as PR
        returns, wide = panel_io.load_panel_light(panel_dir, last, "max5_of_21")
        maxv = PR.compute("max5_of_21", wide)
        elig = PR.eligible(wide)
        fw = forward_returns(returns, int(rule["horizon"]))
        fw = fw[fw["exit_date"] < pd.Timestamp(reserve)]
        fwd = fw.pivot(index="date", columns="symbol", values="fwd")
        ret = wide["ret"]
    else:
        maxv, elig, fwd, ret = _load()
    dates = sorted(ret.index)
    start = max(d for d in dates if str(d)[:10] < first)
    valid = [d for d in dates if d >= start and d in fwd.index and fwd.loc[d].notna().any()]
    decisions = valid[::int(rule["horizon"])]
    t = build_books(maxv.reindex(columns=fwd.columns), elig.reindex(columns=fwd.columns, fill_value=False),
                    fwd, decisions, exclude_share=float(rule["exclude_share"]),
                    one_way_cost=float(rule["one_way_cost"]), mom=momentum_12_1(ret).reindex(columns=fwd.columns),
                    top_n=int(rule["secondary_momentum_top_n"]), min_names=int(rule["min_names"]))
    ppy = 250.0 / int(rule["horizon"])
    summary = summarise(t, periods_per_year=ppy, alpha=float(pre["decision_rule"]["alpha"]))
    summary["cost_sensitivity"] = cost_sensitivity(t[t["base_net"].notna()] if "base_net" in t else t,
                                                   float(rule["one_way_cost"]))
    summary["gate"], summary["disclosures"] = decision.code, decision.disclosures
    out = registry.record_result(hid, {k: v for k, v in summary.items()})
    statement = f"{pre['hypothesis']} ({first}..{last})"
    if summary["passed"]:
        SM.record_belief(statement, pre["signature"] + ":passed", status=SM.ACTIVE, confidence="LOW",
                         hypothesis_id=hid, drift_status="",
                         notes=f"{pre['id']}: one frozen look; a paper-trial candidate filter, not a BUY")
    else:
        SM.record_negative(statement, pre["signature"] + ":passed", hypothesis_id=hid,
                           notes=f"{pre['id']}: {summary['verdict']} on its one frozen look")
    return {"hypothesis_id": hid, "status": out.get("status"), "table": t, **summary}
