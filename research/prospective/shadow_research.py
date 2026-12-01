"""Research candidates for prospective shadow evaluation, registered before their data exist (roadmap Track 2).

A separate ledger and spec from ``shadow_upstox`` (whose spec is frozen in the
deployed collector), on the same Upstox series. It is never pooled with the
NSE ledger.

It reuses ``shadow_upstox``'s evidence discipline:
- rehearsal roots are never evidence;
- a scored formation needs a chained FREEZE, an on-time publication receipt
  and a verified outcome window;
- predictions are scored only if published before 09:15 IST of the window's
  first session;
- formations are non-overlapping.

**Every candidate is immutable.** Its identity is the spec hash, and it fixes:
- the score definition and its features (with their availability classes);
- the horizon;
- the executable rule: the top 5 at the next open, equal ₹10k slots, held to
  the horizon, no stops;
- the cost: 45.6 bp per round trip (the ₹10k statutory + DP floor of 37.6 bp,
  plus 4 bp per side slippage);
- an a-priori expected payoff with an uncertainty range;
- advancement and rejection criteria.

A candidate whose features cover under half the eligible names predicts
nothing that day and records ``FEATURES_UNAVAILABLE``. Nothing is ever
imputed into a decision.

**Rules:**
- **No candidate is chosen after the fact:** all five are tracked and
  reported, failures included.
- **Advancement creates no authority.** It creates a recommendation for an
  owner-approved paper-trading trial.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.prospective import shadow as base
from research.prospective import shadow_upstox as su

ROUND_TRIP_COST = 0.00456
SPEC = {
    "schema": "research.prospective.shadow-research/1",
    "collector_schema": "prospective-eod-upstox/1",
    "first_session": "2026-12-01",
    "executable_rule": "top 5 by score among eligible names with the score; buy at next session open in equal ₹10k "
                       "slots; hold to the horizon's last session close; no stops; 45.6 bp round trip",
    "candidates": {
        "R1_value_profitability": {
            "score": "rank(1 / P/E) + rank(ROCE), key ratios AS OBSERVED at or before the freeze",
            "features": ["key_ratio:P/E", "key_ratio:ROCE"], "availability": "AS_OBSERVED", "horizon": 20,
            "prior": "India HML +6.6%/yr long-short (IIMA); OSAP B/M t 5.7, gross profitability t 2.5",
            "expected_gross_excess_per_formation": [0.000, 0.003, 0.006],
            "advance": {"min_formations": 24, "rule": "exposure-matched net excess CI lower > 0 AND random-selection "
                                                      "percentile >= 0.90 AND beats B2 net"},
            "reject": {"min_formations": 12, "rule": "net excess CI upper < 0, OR realised cost > 2x registered"}},
        "R2_residual_momentum": {
            "score": "rank(mom_12_1 - beta_60 * median(mom_12_1)) among eligible names (beta-adjusted momentum)",
            "features": ["mom_12_1", "beta_60"], "availability": "FREEZE", "horizon": 20,
            "prior": "India WML +10.7%/yr long-short (IIMA); OSAP residual momentum t 8.2; QuantTerm 12-1 long-only "
                     "alpha was beta (G5), which this score removes",
            "expected_gross_excess_per_formation": [-0.002, 0.003, 0.008],
            "advance": {"min_formations": 24, "rule": "as R1, AND beats B1 (raw 12-1) net"},
            "reject": {"min_formations": 12, "rule": "as R1"}},
        "R3_promoter_increase": {
            "score": "rank(promoter % change, latest vs previous observed quarter); names with an increase only",
            "features": ["promoter_change"], "availability": "AS_OBSERVED", "horizon": 60,
            "prior": "Insider/promoter buying: H-INS-01 information +0.25 pp/mo, H-INS-02 +0.41/+0.56 (INSUFFICIENT)",
            "expected_gross_excess_per_formation": [0.000, 0.006, 0.015],
            "advance": {"min_formations": 8, "rule": "as R1 (event-driven, fewer formations)"},
            "reject": {"min_formations": 6, "rule": "as R1"}},
        "R4_fundamental_acceleration": {
            "score": "rank(revenue q/q) among names whose new quarter was FIRST OBSERVED within 5 days",
            "features": ["rev_qoq", "results_seen_5d"], "availability": "AS_OBSERVED", "horizon": 20,
            "prior": "OSAP revenue surprise / fundamental momentum (US); India untested",
            "expected_gross_excess_per_formation": [-0.002, 0.004, 0.010],
            "advance": {"min_formations": 16, "rule": "as R1"}, "reject": {"min_formations": 8, "rule": "as R1"}},
        "R5_results_reaction": {
            "score": "rank(gap_ret_0 + intraday_0) among names whose new quarter was first observed within 5 days",
            "features": ["gap_ret_0", "intraday_0", "results_seen_5d"], "availability": "FREEZE+AS_OBSERVED",
            "horizon": 20,
            "prior": "H-EAR-01: top-reaction announcers beat all announcers by +0.58 pp/mo gross (secondary, INSUFF.); "
                     "OSAP announcement return t 9.3",
            "expected_gross_excess_per_formation": [-0.003, 0.004, 0.012],
            "advance": {"min_formations": 16, "rule": "as R1"}, "reject": {"min_formations": 8, "rule": "as R1"}},
    },
    "authority": "none: advancement recommends an owner-approved paper trial; it never creates a BUY",
}
MIN_COVERAGE = 0.5
TOP_K = 5


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# --------------------------------------------------------------- as observed --
def key_ratios(intel_root: Path | None, isins: list[str], as_of: datetime) -> pd.DataFrame:
    """P/E and ROCE from key-ratio snapshots observed at or before ``as_of`` (never later)."""
    out = {}
    if intel_root is None or not (Path(intel_root) / "fundamentals" / "observations.jsonl").exists():
        return pd.DataFrame(columns=["P/E", "ROCE"])
    from research.sources.upstox_fundamentals import SnapshotStore
    st = SnapshotStore(Path(intel_root) / "fundamentals")
    latest = {}
    for r in st.observations():
        if r["kind"] == "key-ratios" and datetime.fromisoformat(r["observed_at"]) <= as_of:
            latest[r["isin"]] = r
    for isin in isins:
        rec = latest.get(isin)
        if not rec:
            continue
        data = json.loads(gzip.decompress((st.root / "raw" / f"{rec['raw_sha256']}.json.gz").read_bytes()))["data"]
        vals = {}
        for item in data if isinstance(data, list) else []:
            name, v = str(item.get("name")), str(item.get("company_value", "")).replace("%", "").replace(",", "")
            try:
                vals[name] = float(v)
            except ValueError:
                pass
        out[isin] = {"P/E": vals.get("P/E"), "ROCE": vals.get("ROCE")}
    return pd.DataFrame(out).T


def candidate_scores(freeze: dict, as_of: datetime, intel_root: Path | None) -> dict[str, pd.Series | str]:
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    isins = [r["isin"] for r in rows]
    feats = pd.DataFrame({r["isin"]: r["features"] for r in rows}).T.apply(pd.to_numeric, errors="coerce") \
        if rows else pd.DataFrame()
    out: dict[str, pd.Series | str] = {}
    # R2 (freeze features)
    if len(feats) and {"mom_12_1", "beta_60"} <= set(feats):
        m, b = feats["mom_12_1"], feats["beta_60"]
        out["R2_residual_momentum"] = base._rank01(m - b * m.median())
    # as-observed fundamentals
    ratios = key_ratios(intel_root, isins, as_of)
    if len(ratios):
        pe = pd.to_numeric(ratios["P/E"], errors="coerce")
        ey = (1.0 / pe).where(pe > 0)
        out["R1_value_profitability"] = base._rank01(base._rank01(ey) + base._rank01(
            pd.to_numeric(ratios["ROCE"], errors="coerce")))
    if intel_root is not None and (Path(intel_root) / "fundamentals" / "observations.jsonl").exists():
        from research.learning.features import fundamental_features
        ff = fundamental_features(Path(intel_root) / "fundamentals", isins, as_of)
        pc = pd.to_numeric(ff["promoter_change"], errors="coerce")
        out["R3_promoter_increase"] = base._rank01(pc.where(pc > 0))
        seen = ff["results_seen_5d"] == 1.0
        out["R4_fundamental_acceleration"] = base._rank01(pd.to_numeric(ff["rev_qoq"], errors="coerce").where(seen))
        if len(feats) and {"gap_ret_0", "intraday_0"} <= set(feats):
            react = (feats["gap_ret_0"] + feats["intraday_0"]).reindex(ff.index)
            out["R5_results_reaction"] = base._rank01(react.where(seen))
    cross_sectional = ("R1_value_profitability", "R2_residual_momentum")
    for cid in SPEC["candidates"]:
        s = out.get(cid)
        if not isinstance(s, pd.Series):
            out[cid] = "FEATURES_UNAVAILABLE"
            continue
        have = int(s.notna().sum())
        need = max(TOP_K, int(MIN_COVERAGE * len(rows))) if cid in cross_sectional else TOP_K
        if have < need:                                  # never imputed: too little coverage, no prediction
            out[cid] = "FEATURES_UNAVAILABLE"
    return out


def predict(freeze: dict, freeze_sha: str, *, now: datetime, as_of: datetime, intel_root: Path | None,
            outcomes_present: list[int]) -> dict:
    scores = candidate_scores(freeze, as_of, intel_root)
    models = {}
    for cid, s in scores.items():
        if isinstance(s, str):
            models[cid] = {"status": s, "predicted": 0, "rows": []}
            continue
        ok = s.dropna()
        top = set(ok.sort_values(ascending=False).index[:TOP_K])
        models[cid] = {"status": "PREDICTED", "predicted": int(len(ok)), "book": sorted(top),
                       "rows": [{"isin": i, "rank": round(float(ok[i]), 6), "p_beat": round(0.5 + 0.2 * (ok[i] - 0.5), 6),
                                 "in_book": i in top} for i in ok.index]}
    return {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "freeze_session": freeze["session"], "freeze_sha256": freeze_sha, "computed_at": now.isoformat(),
            "features_as_of": as_of.isoformat(), "outcomes_present_at_prediction": sorted(outcomes_present),
            "eligible": sum(1 for r in freeze["rows"] if r.get("eligible")), "models": models}


def run(collector_root, out_root, *, intel_root=None, now: datetime | None = None) -> dict:
    croot, oroot = Path(collector_root), Path(out_root)
    if base._inside(oroot, croot) or base._inside(croot, oroot):
        raise ValueError("the research ledger must live outside the collector root")
    cfg = json.loads((croot / "CONFIG.json").read_bytes())
    if cfg.get("schema") != SPEC["collector_schema"]:
        raise ValueError("this ledger reads the Upstox series only; the series are never pooled")
    clock = (lambda: now) if now is not None else (lambda: datetime.now(timezone.utc))
    pdir, rdir = oroot / "predictions", oroot / "receipts"
    for d in (pdir, rdir):
        d.mkdir(parents=True, exist_ok=True)
    spec_path = oroot / "SPEC.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256()}, indent=1, sort_keys=True))
    elif json.loads(spec_path.read_text()).get("spec_sha256") != spec_sha256():
        raise ValueError("this ledger was registered under a different spec; start a new ledger root")
    report = {"written": [], "already": [], "before_spec": [], "statuses": {}}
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
        # Features are read as of the freeze's commit time: nothing observed later can enter.
        as_of = datetime.fromisoformat(freeze.get("committed_at") or clock().isoformat())
        present = [h for h in (1, 5, 10, 20, 60) if (croot / "outcomes" / session / f"h{h:02d}.json").exists()]
        pred = predict(freeze, hashlib.sha256(raw).hexdigest(), now=clock(), as_of=as_of,
                       intel_root=Path(intel_root) if intel_root else None, outcomes_present=present)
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
    """Per candidate, on its own horizon: book net excess, rank IC, advancement/rejection status. All reported."""
    croot, oroot = Path(collector_root), Path(out_root)
    if json.loads((oroot / "SPEC.json").read_text()).get("spec_sha256") != spec_sha256():
        raise ValueError("evaluate under the registered spec only")
    rehearsal = su._rehearsal(croot)
    out = {"spec_sha256": spec_sha256(), "rehearsal": rehearsal, "candidates": {},
           "authority": SPEC["authority"]}
    preds = sorted((oroot / "predictions").glob("*.json"))
    for cid, cand in SPEC["candidates"].items():
        h = cand["horizon"]
        per, skipped, last_end = [], {"unavailable": 0, "immature": 0, "inadmissible": 0, "overlap": 0,
                                       "rehearsal": 0}, ""
        for pf in preds:
            pred = json.loads(pf.read_text())
            m = pred["models"].get(cid, {})
            if m.get("status") != "PREDICTED":
                skipped["unavailable"] += 1
                continue
            session = pred["freeze_session"]
            of = croot / "outcomes" / session / f"h{h:02d}.json"
            if not of.exists() or h in pred["outcomes_present_at_prediction"]:
                skipped["immature"] += 1
                continue
            res = json.loads(of.read_text())
            if rehearsal:
                skipped["rehearsal"] += 1
                continue
            published = base._published_at(oroot, pf)
            if (res.get("freeze_sha256") != pred["freeze_sha256"] or published is None
                    or not su._verified_formation(croot, session, pred["freeze_sha256"], res.get("window") or [], h)
                    or published >= base._cutoff(res["window"][0])):
                skipped["inadmissible"] += 1
                continue
            if session <= last_end:
                skipped["overlap"] += 1
                continue
            last_end = res["window"][-1]
            ex = {r["isin"]: r.get("excess") for r in res["rows"] if r.get("excess") is not None}
            gross = {r["isin"]: r.get("gross") for r in res["rows"] if r.get("gross") is not None}
            book = [i for i in m["book"] if i in gross]
            ranks = pd.Series({r["isin"]: r["rank"] for r in m["rows"]})
            y = pd.Series(ex)
            common = ranks.index.intersection(y.index)
            per.append({"session": session, "book_n": len(book),
                        "book_net_excess": float(np.mean([ex[i] for i in book]) - ROUND_TRIP_COST) if book else None,
                        "book_net": float(np.mean([gross[i] for i in book]) - ROUND_TRIP_COST) if book else None,
                        "rank_ic": float(ranks[common].corr(y[common], method="spearman")) if len(common) >= 10
                        else None})
        xs = np.array([r["book_net_excess"] for r in per if r["book_net_excess"] is not None], dtype=float)
        status = "COLLECTING"
        if len(xs) >= 4:
            from research import harness
            ci = harness.block_bootstrap_mean_ci(xs, n_boot=1000, seed=0)
            if len(xs) >= cand["reject"]["min_formations"] and (ci["ci_upper"] or 0) < 0:
                status = "REJECTED"
            elif len(xs) >= cand["advance"]["min_formations"] and (ci["ci_lower"] or 0) > 0:
                status = "ADVANCEMENT_CANDIDATE (economic diagnostic and owner review required)"
        else:
            ci = {}
        out["candidates"][cid] = {"horizon": h, "formations": per, "skipped": skipped, "status": status,
                                  "mean_book_net_excess": float(xs.mean()) if len(xs) else None,
                                  "ci_lower": ci.get("ci_lower"), "ci_upper": ci.get("ci_upper"),
                                  "registered_expectation": cand["expected_gross_excess_per_formation"]}
    return out
