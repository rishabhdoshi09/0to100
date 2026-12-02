"""Intermediate diagnostics for the prospective research ledger: early, statistically controlled, never authority.

The registered advance/reject rules (spec v3) judge a 5-name book over non-overlapping formations, which has
almost no power for years (``docs/research/r1_r5_candidate_review_2026-12-02.md``). These diagnostics measure
something answerable sooner: whether each candidate's **ranking of the whole cross-section** carries
information, on **every daily formation**, with inference that respects the overlap of horizons.

Per candidate and horizon (1, 5, 20, 60 sessions), over admissible daily formations only (registered spec and
code, published before the window's first open, verified chained formation, no outcome present at prediction):

1. **Ranking quality:** Spearman rank IC per formation (predicted rank vs realised gross, >= 30 names),
   its mean with a stationary-block-bootstrap CI (block = the horizon, so overlapping windows are not counted as
   independent) and the effective number of formations.
2. **Long-only information:** top-quintile minus basket, per formation.
3. **Cost-adjusted payoff:** the registered 5-name book's gross minus 45.6 bp minus the basket, per formation.
4. **Calibration:** the registered ``p_beat`` against the realised frequency of beating the basket, in bins,
   with the Brier score against the climatological base rate.
5. **Risk-adjusted IC:** the IC after the outcomes are cross-sectionally neutralised against beta, volatility
   and liquidity (the available proxies for sector and size; Upstox-only data carry no sector map).
6. **Persistence:** day-to-day rank correlation of each candidate's scores and the daily turnover of its book.
7. **Deterioration:** the most recent third of formations against the earlier two thirds.
8. **Uncertainty everywhere:** every mean has a dependence-aware interval; nothing is reported as a point alone.

**Statistical control:**
- every metric of every candidate is reported at every look (no selection);
- the rank-IC tests of a look are adjusted together (Benjamini–Hochberg across candidates × horizons);
- looks are **scheduled** (the first look of each calendar month) and each one is appended to a look ledger
  with the hash of its output; an unscheduled look needs a written reason and is counted;
- a monitoring boundary (O'Brien–Fleming style over the planned number of looks) is shown next to each
  interval, so an early wide excursion is not read as evidence.

**Use:** these numbers can only (a) reveal data or construction faults, (b) show that a ranking carries no
information or the wrong sign, and (c) inform the owner. They never change a registered candidate, never
advance or reject one (the registered rules do that), and never create a BUY.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research import harness
from research.prospective import shadow as base
from research.prospective import shadow_upstox as su

SCHEMA = "prospective-diagnostics/1"
HORIZONS = (1, 5, 20, 60)
MIN_NAMES = 30
ROUND_TRIP = 0.00456
PLANNED_LOOKS = 24                      # monthly for two years
LOOK_ALPHA = 0.05
P_BINS = (0.40, 0.44, 0.48, 0.52, 0.56, 0.601)
AUTHORITY = "none: diagnostics inform; registered rules alone advance or reject; nothing here creates a BUY"


def _spearman(a: pd.Series, b: pd.Series) -> float | None:
    v = a.corr(b, method="spearman")
    return float(v) if v is not None and np.isfinite(v) else None


def _neutralise(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    """Cross-sectional OLS residual of y on X (with intercept): what is left after known exposures."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(d) < X.shape[1] + 10:
        return pd.Series(dtype=float)
    A = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    coef, *_ = np.linalg.lstsq(A, d["y"].to_numpy(float), rcond=None)
    return pd.Series(d["y"].to_numpy(float) - A @ coef, index=d.index)


def _ci(x, block: int) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) < 4:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "ci_lower": None, "ci_upper": None}
    r = harness.block_bootstrap_mean_ci(x, n_boot=1000, block=float(max(block, 1)), seed=0)
    out = {"n": int(len(x)), "mean": float(x.mean()), "ci_lower": r.get("ci_lower"), "ci_upper": r.get("ci_upper"),
           "interval": "DESCRIPTIVE ONLY: a stationary block bootstrap over overlapping daily formations gave 21% "
                       "false positives at a nominal 5% (power study, 2 Dec); inference uses block_means",
           "n_eff_formations": round(len(x) / max(block, 1), 1)}
    if out["ci_lower"] is not None and out["ci_upper"] is not None and out["ci_upper"] > out["ci_lower"]:
        se = (out["ci_upper"] - out["ci_lower"]) / (2 * 1.959964)
        z = out["mean"] / se if se > 0 else 0.0
        from scipy.stats import norm
        out["z"], out["p_two_sided"] = round(float(z), 3), float(2 * (1 - norm.cdf(abs(z))))
    return out


def block_means_test(x, block: int) -> dict:
    """Calibrated inference for an OVERLAPPING daily series (power study, 2 Dec: Newey-West and the stationary
    block bootstrap over overlapping daily ICs gave 15-21% false positives at a nominal 5%). Means of ALTERNATE
    blocks of ``block`` formations: each used block is separated from the next by a full block, so with an
    overlap of at most ``block`` - 1 sessions the block means are independent; one-sided t-test across them."""
    from scipy import stats
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    starts = range(0, len(x) - block + 1, 2 * max(block, 1))
    bm = np.array([x[s:s + block].mean() for s in starts])
    nb = len(bm)
    if nb < 3:
        return {"blocks": int(nb), "t": None, "p_one_sided": None}
    t = float(bm.mean() / (bm.std(ddof=1) / np.sqrt(nb)))
    return {"blocks": int(nb), "mean": float(bm.mean()), "t": round(t, 3),
            "p_one_sided": float(1 - stats.t.cdf(t, nb - 1))}


def sequential_bound(x, block: int, alpha: float = 0.05, rho: float = 0.05) -> dict:
    """Always-valid one-sided test on the block means (Robbins normal mixture; Howard et al. 2021): its error stays
    below ``alpha`` however often it is looked at, so a monthly look schedule cannot inflate it."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    nb = len(x) // max(block, 1)
    if nb < 2:
        return {"blocks": int(nb), "crossed": False}
    bm = x[: nb * block].reshape(nb, block).mean(axis=1)
    sigma = float(bm.std(ddof=1)) or 1e-9
    S = np.cumsum(bm)
    V = np.arange(1, nb + 1) * sigma ** 2
    bound = np.sqrt((V + rho ** 2) * (2 * np.log(1 / alpha) + np.log((V + rho ** 2) / rho ** 2)))
    return {"blocks": int(nb), "crossed": bool(np.any(S > bound)), "margin_last": float(S[-1] - bound[-1])}


def statistical_sectors(ret: pd.DataFrame, session: str, k: int = 10, window: int = 252) -> pd.DataFrame:
    """Top-k principal components of the trailing ``window`` sessions of daily returns ENDING at ``session``
    (past prices only, known when the freeze is made). They stand in for sector and style factors, which the
    Upstox-only data do not label; neutralising outcomes against them removes common factor shocks, the dominant
    noise in a rank IC (power study, 2 Dec)."""
    W = ret.loc[:pd.Timestamp(session)].iloc[-window:]
    cols = W.columns[W.notna().sum() >= int(0.9 * window)]
    X = W[cols].fillna(0.0)
    X = X - X.mean()
    if X.shape[0] < k + 5 or X.shape[1] < 2 * k:
        return pd.DataFrame()
    _, _, Vt = np.linalg.svd(X.to_numpy(), full_matrices=False)
    return pd.DataFrame(Vt[:k].T, index=cols, columns=[f"pc{i}" for i in range(k)])


def admissible_formations(collector_root, ledger_root) -> list[dict]:
    """Every (prediction, horizon, outcome) triple the registered evidence discipline admits."""
    croot, oroot = Path(collector_root), Path(ledger_root)
    reg = json.loads((oroot / "SPEC.json").read_text())
    if su._rehearsal(croot):
        return []
    out = []
    for pf in sorted((oroot / "predictions").glob("*.json")):
        pred = json.loads(pf.read_text())
        if pred.get("spec_sha256") != reg.get("spec_sha256") or pred.get("code_sha256") != reg.get("code_sha256"):
            continue
        published = base._published_at(oroot, pf)
        session = pred["freeze_session"]
        for h in HORIZONS:
            of = croot / "outcomes" / session / f"h{h:02d}.json"
            if not of.exists() or h in pred.get("outcomes_present_at_prediction", []):
                continue
            res = json.loads(of.read_text())
            window = res.get("window") or []
            if (not window or published is None or published >= base._cutoff(window[0])
                    or res.get("freeze_sha256") != pred["freeze_sha256"]
                    or not su._verified_formation(croot, session, pred["freeze_sha256"], window, h)):
                continue
            out.append({"session": session, "h": h, "pred": pred, "res": res})
    return out


def _freeze_features(croot: Path, session: str) -> pd.DataFrame:
    fz = json.loads((croot / "freezes" / f"{session}.json").read_bytes())
    return pd.DataFrame({r["isin"]: r["features"] for r in fz["rows"] if r.get("eligible")}).T \
        .apply(pd.to_numeric, errors="coerce")


def compute(collector_root, ledger_root, *, returns: pd.DataFrame | None = None) -> dict:
    """``returns``: the collector's daily returns (``redundancy.load``) to add factor-neutral ICs; optional."""
    croot = Path(collector_root)
    pcs_cache: dict[str, pd.DataFrame] = {}
    forms = admissible_formations(collector_root, ledger_root)
    cands = sorted({c for f in forms for c, m in f["pred"]["models"].items() if m.get("status") == "PREDICTED"})
    out: dict = {"schema": SCHEMA, "authority": AUTHORITY, "formations_admitted": len(forms), "candidates": {}}
    feats_cache: dict[str, pd.DataFrame] = {}
    for cid in cands:
        per_h = {}
        for h in HORIZONS:
            rows = []
            for f in (x for x in forms if x["h"] == h):
                m = f["pred"]["models"].get(cid) or {}
                if m.get("status") != "PREDICTED":
                    continue
                gross = pd.Series({r["isin"]: r["gross"] for r in f["res"]["rows"] if r.get("gross") is not None},
                                  dtype=float)
                rank = pd.Series({r["isin"]: r["rank"] for r in m.get("rows") or []}, dtype=float)
                pbeat = pd.Series({r["isin"]: r["p_beat"] for r in m.get("rows") or []}, dtype=float)
                common = rank.index.intersection(gross.index)
                basket = f["res"].get("basket_gross")
                if len(common) < MIN_NAMES or basket is None:
                    continue
                g, rk = gross[common], rank[common]
                if f["session"] not in feats_cache:
                    feats_cache[f["session"]] = _freeze_features(croot, f["session"])
                F = feats_cache[f["session"]].reindex(common)
                X = pd.DataFrame({"beta": F.get("beta_60"), "vol": F.get("vol_60"),
                                  "liq": np.log(F.get("turnover_med_20_lacs").clip(lower=1e-6))
                                  if "turnover_med_20_lacs" in F else None}).dropna(axis=1, how="all")
                resid = _neutralise(g, X) if len(X.columns) else pd.Series(dtype=float)
                ic_fn = None
                if returns is not None:
                    if f["session"] not in pcs_cache:
                        pcs_cache[f["session"]] = statistical_sectors(returns, f["session"])
                    L = pcs_cache[f["session"]].reindex(common)
                    if len(L.columns):
                        XN = pd.concat([X, L], axis=1).dropna(axis=1, how="all")
                        rn = _neutralise(g, XN)
                        ic_fn = _spearman(rk.reindex(rn.index), rn) if len(rn) >= MIN_NAMES else None
                q = rk.rank(pct=True)
                book = [i for i in (m.get("book") or [])]
                book_g = float(np.mean([gross.get(i, g.min()) for i in book])) if book else None
                rows.append({"session": f["session"], "ic": _spearman(rk, g),
                             "ic_risk_adj": _spearman(rk.reindex(resid.index), resid) if len(resid) >= MIN_NAMES
                             else None, "ic_factor_neutral": ic_fn,
                             "top_q_minus_basket": float(g[q >= 0.8].mean() - basket),
                             "book_net_minus_basket": (book_g - ROUND_TRIP - basket) if book_g is not None else None,
                             "beat": [(float(pbeat[i]), float(g[i] > basket)) for i in common if i in pbeat.index]})
            if not rows:
                continue
            rows.sort(key=lambda r: r["session"])
            ic = [r["ic"] for r in rows]
            third = max(1, len(rows) // 3)
            pairs = [p for r in rows for p in r["beat"]]
            p = np.array([a for a, _ in pairs]); y = np.array([b for _, b in pairs])
            base_rate = float(y.mean()) if len(y) else None
            cal = []
            for lo, hi in zip(P_BINS[:-1], P_BINS[1:]):
                sel = (p >= lo) & (p < hi)
                if sel.sum():
                    cal.append({"bin": [lo, hi], "n": int(sel.sum()), "mean_p": round(float(p[sel].mean()), 4),
                                "realised": round(float(y[sel].mean()), 4)})
            per_h[str(h)] = {
                "formations": len(rows), "first": rows[0]["session"], "last": rows[-1]["session"],
                "rank_ic": {**_ci(ic, h), "block_means": block_means_test(ic, h),
                            "sequential": sequential_bound(ic, h)},
                "rank_ic_risk_adjusted": _ci([r["ic_risk_adj"] for r in rows], h),
                "rank_ic_factor_neutral": ({**_ci([r["ic_factor_neutral"] for r in rows], h),
                                            "block_means": block_means_test([r["ic_factor_neutral"] for r in rows], h)}
                                           if any(r["ic_factor_neutral"] is not None for r in rows) else None),
                "top_quintile_minus_basket": {**_ci([r["top_q_minus_basket"] for r in rows], h),
                                              "block_means": block_means_test([r["top_q_minus_basket"] for r in rows],
                                                                              h)},
                "book_net_minus_basket": {**_ci([r["book_net_minus_basket"] for r in rows], h),
                                          "block_means": block_means_test([r["book_net_minus_basket"] for r in rows],
                                                                          h)},
                "calibration": {"bins": cal, "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
                                "brier_climatology": float(np.mean((base_rate - y) ** 2)) if len(y) else None,
                                "base_rate": base_rate},
                "deterioration": {"early": _ci(ic[:-third], h), "recent": _ci(ic[-third:], h)},
            }
        out["candidates"][cid] = {"horizons": per_h, "persistence": persistence(ledger_root, cid)}
    # one family per look: BH over every candidate x horizon rank-IC test that has a p-value
    # the family uses the CALIBRATED block-means p-values (one-sided: does the ranking carry information?)
    tests = [(c, h, v["rank_ic"]["block_means"].get("p_one_sided")) for c, d in out["candidates"].items()
             for h, v in d["horizons"].items() if v["rank_ic"]["block_means"].get("p_one_sided") is not None]
    if tests:
        bh = harness.benjamini_hochberg([t[2] for t in tests], alpha=LOOK_ALPHA)
        for (c, h, _), q in zip(tests, bh["qvalues"]):
            out["candidates"][c]["horizons"][h]["rank_ic"]["bh_q"] = float(q)
    return out


def persistence(ledger_root, cid: str) -> dict:
    """Day-to-day stability of a candidate's ranking and book (no outcomes involved)."""
    preds = []
    for pf in sorted((Path(ledger_root) / "predictions").glob("*.json")):
        m = json.loads(pf.read_text())["models"].get(cid) or {}
        if m.get("status") == "PREDICTED":
            preds.append((pf.stem, pd.Series({r["isin"]: r["rank"] for r in m["rows"]}, dtype=float),
                          set(m.get("book") or [])))
    rc, turn = [], []
    for (_, a, ba), (_, b, bb) in zip(preds, preds[1:]):
        common = a.index.intersection(b.index)
        if len(common) >= MIN_NAMES:
            rc.append(_spearman(a[common], b[common]))
        if ba and bb:
            turn.append(1 - len(ba & bb) / max(len(ba), len(bb)))
    return {"pairs": len(rc), "rank_autocorrelation_mean": float(np.mean(rc)) if rc else None,
            "book_daily_turnover_mean": float(np.mean(turn)) if turn else None}


def boundary_z(k: int, planned: int = PLANNED_LOOKS, alpha: float = LOOK_ALPHA) -> float:
    """O'Brien–Fleming-type monitoring boundary at look k of ``planned``: wide early, ~1.96 at the end."""
    from scipy.stats import norm
    return float(norm.ppf(1 - alpha / 2) * np.sqrt(planned / max(k, 1)))


def look(collector_root, ledger_root, looks_root, *, now: datetime | None = None, reason: str | None = None,
         store_root=None) -> dict:
    """A scheduled look: at most one per calendar month (IST); an unscheduled one needs a written reason and is
    counted. The output and its hash are appended to the look ledger before they are returned."""
    now = now or datetime.now(base.IST)
    lr = Path(looks_root)
    lr.mkdir(parents=True, exist_ok=True)
    ledger = lr / "looks.jsonl"
    past = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []
    month = now.strftime("%Y-%m")
    scheduled = not any(p["month"] == month and p["scheduled"] for p in past)
    if not scheduled and not reason:
        raise ValueError(f"a scheduled look already happened in {month}; an unscheduled look needs a reason")
    k = len(past) + 1
    returns = None
    if store_root is not None:
        from research.prospective import redundancy
        returns, _ = redundancy.load(store_root)
    result = compute(collector_root, ledger_root, returns=returns)
    result["look"] = {"k": k, "planned": PLANNED_LOOKS, "boundary_z": round(boundary_z(k), 3),
                      "scheduled": scheduled, "reason": reason, "at": now.isoformat()}
    text = json.dumps(result, sort_keys=True, default=str)
    sha = hashlib.sha256(text.encode()).hexdigest()
    (lr / f"look-{k:03d}.json").write_text(text)
    with ledger.open("a") as fh:
        fh.write(json.dumps({"k": k, "month": month, "scheduled": scheduled, "reason": reason, "at": now.isoformat(),
                             "output_sha256": sha}) + "\n")
    return result


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.diagnostics")
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--ledger-root", required=True)
    ap.add_argument("--looks-root", required=True)
    ap.add_argument("--reason", default=None, help="required for an unscheduled look")
    ap.add_argument("--store-root", default=None, help="the collector root, for factor-neutral ICs (past prices only)")
    a = ap.parse_args(argv)
    print(json.dumps(look(a.collector_root, a.ledger_root, a.looks_root, reason=a.reason, store_root=a.store_root),
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
