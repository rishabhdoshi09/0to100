"""Research candidates, spec v4: successors from the R1–R5 review (2 Dec 2026), registered separately from v3.

v3 (``shadow_research``, spec ``440ae98d…``) is untouched and keeps running. v4 is a separate ledger root, its
own frozen checkout and its own identity. It is never pooled with v3.

**R2c — information-diffusion momentum ("frog in the pan").** Da, Gurun & Warachka (2014): investors
under-react more to information that arrives continuously in small pieces than to salient jumps. Over sessions
t−251…t−21 of the collector's corporate-action-aware daily returns, PRET = the compounded return and
ID = sign(PRET) × (share of negative days − share of positive days); a low ID is continuous information.
Score = pct-rank(mom_12_1) + pct-rank(−ID), among eligible names with at least ``min_window_returns`` returns
in the window; 50% coverage gate; top 5 held 60 sessions.

**Registration rule (review M1, mutual correlation):** on the first freeze it predicts, R2c's Spearman
correlation with v3's R2 formula must be at most ``max_rank_corr_with_r2``; otherwise registration is refused
and nothing is written. The measured value is stored in SPEC.json. (Measured 1 Dec from past returns: 0.40.
BHM residual momentum measured 0.981 and was never registered.)

R4b and R5b (fundamentals) are NOT in v4: their inputs' real shapes are validated at the fundamentals gate
first, and their outcomes cannot exist before about March 2027, so they are registered later, still before any
relevant outcome.

Evidence discipline, executable rule, cost and authority are v3's: on-time publication receipts, chained
verified formations, non-overlapping formations, top 5 at the next open in ₹10k slots, 45.6 bp round trip,
no stops, no authority.
"""
from __future__ import annotations

import gzip  # noqa: F401  (kept for parity with v3's readers)
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.prospective import code_identity as ci
from research.prospective import shadow as base
from research.prospective import shadow_research as v3
from research.prospective import shadow_upstox as su

ENTRY = "research.prospective.shadow_research_v4"
SPEC = {
    "schema": "research.prospective.shadow-research/4",
    "collector_schema": "prospective-eod-upstox/1",
    "first_session": "2026-12-02",
    "top_k": 5, "round_trip_cost": 0.00456, "min_coverage": 0.5, "min_window_returns": 200,
    "max_rank_corr_with_r2": 0.9,
    "window": "sessions t-251..t-21 of the freeze's history (the 12-1 month window of mom_12_1)",
    "executable_rule": v3.SPEC["executable_rule"],
    "book_missing_outcome": v3.SPEC["book_missing_outcome"],
    "advance_rule": v3.SPEC["advance_rule"].replace("the baseline book", "each baseline book"),
    "reject_rule": v3.SPEC["reject_rule"],
    "information_rule": v3.SPEC["information_rule"],
    "candidates": {
        "R2c_information_diffusion": {
            "score": "pct_rank(mom_12_1) + pct_rank(-ID), ID = sign(PRET) x (share negative - share positive days) "
                     "over the window; among eligible names with >= min_window_returns returns",
            "features": ["mom_12_1", "daily_returns_window"], "availability": "FREEZE+STORE_AS_OF_FREEZE",
            "horizon": 60, "baselines": ["B1_mom_12_1", "R2_formula"],
            "prior": "DGW 2014 continuous-minus-discrete winner spread; shrunk ~25% (publication bias) and halved "
                     "(long-only top 5); India untested. As an IC: 0.012 [-0.01, 0.03]",
            "prior_ic": [-0.01, 0.012, 0.03],
            "expected_gross_excess_per_formation": [-0.005, 0.006, 0.015],
            "advance": {"min_formations": 12}, "reject": {"min_formations": 6}},
    },
    "authority": v3.SPEC["authority"],
}


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return ci.sha256(ENTRY)


# ------------------------------------------------------------------- features --
def returns_window(store_root: Path, session: str, isins: list[str]) -> pd.DataFrame:
    """Daily returns (sessions x isin) over the window, from the collector's own pipeline, as of the session."""
    from research.panel import fullpanel as fp
    from research.prospective import collector as c
    from research.prospective import upstox_collector as X
    store = X.UpstoxStore(Path(store_root))
    d = date.fromisoformat(session)
    hist = [s for s in store.history_sessions() if s <= d][-(c.HISTORY_SESSIONS + 1):]
    if len(hist) < 253:
        return pd.DataFrame()
    panel = X._panel(store, hist)
    r = fp.daily_returns(panel, store.actions(), store.adjacency_frame(hist)).astype({"ret": "float64"})
    wide = panel.merge(r[["date", "symbol", "ret"]], on=["date", "symbol"]).pivot(index="date", columns="symbol",
                                                                                  values="ret").astype("float64")
    return wide.iloc[len(wide) - 252: len(wide) - 21].reindex(columns=isins)


def information_discreteness(window: pd.DataFrame, min_returns: int) -> pd.Series:
    n = window.notna().sum()
    w = window.loc[:, n >= min_returns]
    pret = (1 + w.fillna(0)).prod() - 1
    pos, neg = (w > 0).sum() / w.notna().sum(), (w < 0).sum() / w.notna().sum()
    return np.sign(pret) * (neg - pos)


def r2_formula(feats: pd.DataFrame) -> pd.Series:
    m = feats["mom_12_1"]
    return m - feats["beta_60"] * m.median()


def candidate_scores(freeze: dict, store_root: Path) -> tuple[dict, dict]:
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    feats = pd.DataFrame({r["isin"]: r["features"] for r in rows}).T.apply(pd.to_numeric, errors="coerce") \
        if rows else pd.DataFrame()
    out: dict = {}
    info: dict = {}
    if len(feats) and "mom_12_1" in feats:
        ID = information_discreteness(returns_window(store_root, freeze["session"], list(feats.index)),
                                      SPEC["min_window_returns"])
        mom = feats["mom_12_1"].reindex(ID.index)
        score = (base._rank01(mom) + base._rank01(-ID)).dropna()
        need = max(SPEC["top_k"], int(SPEC["min_coverage"] * len(rows)))
        if len(score) >= need:
            out["R2c_information_diffusion"] = base._rank01(score)
            if {"beta_60"} <= set(feats):
                r2 = r2_formula(feats).reindex(score.index)
                v = score.corr(r2, method="spearman")
                info["rank_corr_with_r2"] = float(v) if np.isfinite(v) else None
    for cid in SPEC["candidates"]:
        out.setdefault(cid, "FEATURES_UNAVAILABLE")
    return out, info


def predict(freeze: dict, freeze_sha: str, *, now: datetime, store_root: Path, outcomes_present: list[int]) -> dict:
    scores, info = candidate_scores(freeze, store_root)
    models = {}
    for cid, s in scores.items():
        if isinstance(s, str):
            models[cid] = {"status": s, "predicted": 0, "rows": []}
            continue
        ok = s.dropna()
        top = set(ok.sort_values(ascending=False).index[:SPEC["top_k"]])
        models[cid] = {"status": "PREDICTED", "predicted": int(len(ok)), "book": sorted(top),
                       "rows": [{"isin": i, "rank": round(float(ok[i]), 6), "in_book": i in top} for i in ok.index]}
    return {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "environment": ci.environment(), "freeze_session": freeze["session"], "freeze_sha256": freeze_sha,
            "computed_at": now.isoformat(), "features_as_of": freeze.get("committed_at"),
            "outcomes_present_at_prediction": sorted(outcomes_present),
            "eligible": sum(1 for r in freeze["rows"] if r.get("eligible")), "models": models,
            "distinctness": info}


def run(collector_root, out_root, *, store_root=None, now: datetime | None = None) -> dict:
    """Predict every not-yet-predicted freeze. ``collector_root`` may be the supervisor's on-time view;
    ``store_root`` is the real collector root (bars and corporate actions are read there, never written)."""
    croot, oroot = Path(collector_root), Path(out_root)
    sroot = Path(store_root) if store_root is not None else croot
    if base._inside(oroot, croot) or base._inside(croot, oroot) or base._inside(oroot, sroot):
        raise ValueError("the research ledger must live outside the collector root")
    cfg = json.loads((croot / "CONFIG.json").read_bytes())
    if cfg.get("schema") != SPEC["collector_schema"]:
        raise ValueError("this ledger reads the Upstox series only")
    clock = (lambda: now) if now is not None else (lambda: datetime.now(timezone.utc))
    spec_path = oroot / "SPEC.json"
    registered = spec_path.exists()
    if registered:
        reg = json.loads(spec_path.read_text())
        if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
            raise ValueError("this ledger was registered under a different spec or code; start a new ledger root")
    report = {"written": [], "already": [], "before_spec": [], "statuses": {}}
    pdir, rdir = oroot / "predictions", oroot / "receipts"
    for f in sorted((croot / "freezes").glob("*.json")):
        session = f.name[:10]
        if session < SPEC["first_session"]:
            report["before_spec"].append(session)
            continue
        if (pdir / f"{session}.json").exists():
            report["already"].append(session)
            continue
        raw = f.read_bytes()
        freeze = json.loads(raw)
        present = [h for h in (1, 5, 10, 20, 60) if (croot / "outcomes" / session / f"h{h:02d}.json").exists()]
        pred = predict(freeze, hashlib.sha256(raw).hexdigest(), now=clock(), store_root=sroot,
                       outcomes_present=present)
        if not registered:
            rho = pred["distinctness"].get("rank_corr_with_r2")
            if pred["models"]["R2c_information_diffusion"]["status"] != "PREDICTED" or rho is None:
                raise ValueError("registration needs a predicted first freeze with a measurable distinctness")
            if rho > SPEC["max_rank_corr_with_r2"]:
                raise ValueError(f"R2c is not distinct from R2 on {session} (Spearman {rho:.3f} > "
                                 f"{SPEC['max_rank_corr_with_r2']}): not registered")
            for d in (pdir, rdir):
                d.mkdir(parents=True, exist_ok=True)
            spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
                                             "code_closure": ci.closure(ENTRY), "environment": ci.environment(),
                                             "registration_distinctness": {"session": session,
                                                                           "rank_corr_with_r2": rho}},
                                            indent=1, sort_keys=True))
            registered = True
        text = json.dumps(pred, sort_keys=True)
        base._write_once(pdir, f"{session}.json", text)
        base._write_once(rdir, f"{session}.json", json.dumps({"session": session, "prediction_sha256":
                                                              hashlib.sha256(text.encode()).hexdigest(),
                                                              "published_at": clock().isoformat()}, sort_keys=True))
        report["written"].append(session)
        report["statuses"][session] = {c: m["status"] for c, m in pred["models"].items()}
    return report


# ------------------------------------------------------------------ evaluate --
def evaluate(collector_root, out_root) -> dict:
    """v3's registered rules, per v4 candidate, with each of its baselines (B1, and the R2 formula)."""
    from research import harness
    croot, oroot = Path(collector_root), Path(out_root)
    reg = json.loads((oroot / "SPEC.json").read_text())
    if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
        raise ValueError("evaluate under the registered spec and code only")
    rehearsal = su._rehearsal(croot)
    out = {"spec_sha256": spec_sha256(), "rehearsal": rehearsal, "candidates": {}, "authority": SPEC["authority"]}
    preds = sorted((oroot / "predictions").glob("*.json"))
    for cid, cand in SPEC["candidates"].items():
        h = cand["horizon"]
        per, last_end = [], ""
        skipped = {"unavailable": 0, "immature": 0, "inadmissible": 0, "overlap": 0, "rehearsal": 0,
                   "foreign_spec_or_code": 0, "no_basket": 0}
        for pf in preds:
            pred = json.loads(pf.read_text())
            if pred.get("spec_sha256") != reg["spec_sha256"] or pred.get("code_sha256") != reg["code_sha256"]:
                skipped["foreign_spec_or_code"] += 1
                continue
            m = pred["models"].get(cid, {})
            if m.get("status") != "PREDICTED":
                skipped["unavailable"] += 1
                continue
            session = pred["freeze_session"]
            of = croot / "outcomes" / session / f"h{h:02d}.json"
            if not of.exists() or h in pred["outcomes_present_at_prediction"]:
                skipped["immature"] += 1
                continue
            if rehearsal:
                skipped["rehearsal"] += 1
                continue
            res = json.loads(of.read_text())
            published = base._published_at(oroot, pf)
            if (res.get("freeze_sha256") != pred["freeze_sha256"] or published is None
                    or not su._verified_formation(croot, session, pred["freeze_sha256"], res.get("window") or [], h)
                    or published >= base._cutoff(res["window"][0])):
                skipped["inadmissible"] += 1
                continue
            if session <= last_end:
                skipped["overlap"] += 1
                continue
            gross = {r["isin"]: r["gross"] for r in res["rows"] if r.get("gross") is not None}
            basket = res.get("basket_gross")
            if basket is None or len(gross) < 10:
                skipped["no_basket"] += 1
                continue
            last_end = res["window"][-1]
            worst = min(gross.values())
            freeze = json.loads((croot / "freezes" / f"{session}.json").read_bytes())
            feats = pd.DataFrame({r["isin"]: r["features"] for r in freeze["rows"] if r.get("eligible")}).T \
                .apply(pd.to_numeric, errors="coerce")
            book = list(m["book"])
            book_gross, missing = v3._book_gross(book, gross, worst)
            beta = float(feats["beta_60"].reindex(book).mean()) if "beta_60" in feats else float("nan")
            base_books = {"B1_mom_12_1": feats["mom_12_1"].dropna().sort_values(ascending=False).index[:5],
                          "R2_formula": r2_formula(feats).dropna().sort_values(ascending=False).index[:5]}
            vs = {b: book_gross - v3._book_gross(list(ix), gross, worst)[0] for b, ix in base_books.items()}
            ranks = {r["isin"]: r["rank"] for r in m.get("rows") or []}
            common = [i for i in ranks if i in gross]
            ic = None
            if len(common) >= 10:
                v = pd.Series([ranks[i] for i in common]).corr(pd.Series([gross[i] for i in common]), method="spearman")
                ic = float(v) if np.isfinite(v) else None
            per.append({"session": session, "book_gross": book_gross, "book_missing_outcome": missing,
                        "basket_gross": basket, "book_beta": beta,
                        "exposure_matched_net_excess": (book_gross - SPEC["round_trip_cost"] - beta * basket)
                        if np.isfinite(beta) else None, "vs_baselines": vs, "rank_ic": ic})
        em = np.array([r["exposure_matched_net_excess"] for r in per if r["exposure_matched_net_excess"] is not None])
        ics = np.array([r["rank_ic"] for r in per if r["rank_ic"] is not None])
        ci_em = harness.block_bootstrap_mean_ci(em, n_boot=1000, seed=0) if len(em) >= 4 else {}
        ci_ic = harness.block_bootstrap_mean_ci(ics, n_boot=1000, seed=0) if len(ics) >= 4 else {}
        ci_vb = {b: (harness.block_bootstrap_mean_ci(np.array([r["vs_baselines"][b] for r in per]), n_boot=1000,
                                                     seed=0) if len(per) >= 4 else {}) for b in cand["baselines"]}
        n = len(per)
        status = "COLLECTING"
        if n >= cand["reject"]["min_formations"] and ((ci_em.get("ci_upper") is not None and ci_em["ci_upper"] < 0)
                                                      or (ci_ic.get("ci_upper") is not None and ci_ic["ci_upper"] < 0)):
            status = "REJECTED"
        elif (n >= cand["advance"]["min_formations"] and (ci_em.get("ci_lower") or 0) > 0
              and all((ci_vb[b].get("ci_lower") or 0) > 0 for b in ci_vb) and (ci_ic.get("ci_lower") or 0) > 0):
            status = "ADVANCEMENT_CANDIDATE (owner review required; no authority)"
        out["candidates"][cid] = {"horizon": h, "formations": per, "skipped": skipped, "status": status,
                                  "exposure_matched_net_excess": {"mean": float(em.mean()) if len(em) else None,
                                                                  "ci_lower": ci_em.get("ci_lower"),
                                                                  "ci_upper": ci_em.get("ci_upper")},
                                  "vs_baselines": {b: {"ci_lower": v.get("ci_lower"), "mean": v.get("mean")}
                                                   for b, v in ci_vb.items()},
                                  "rank_ic": {"mean": float(ics.mean()) if len(ics) else None,
                                              "ci_lower": ci_ic.get("ci_lower"), "ci_upper": ci_ic.get("ci_upper")},
                                  "registered_prior_ic": cand["prior_ic"]}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.shadow_research_v4")
    ap.add_argument("cmd", choices=("run", "evaluate"))
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--store-root", default=None, help="the real collector root when --collector-root is a view")
    a = ap.parse_args(argv)
    out = run(a.collector_root, a.out_root, store_root=a.store_root) if a.cmd == "run" else \
        evaluate(a.collector_root, a.out_root)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
