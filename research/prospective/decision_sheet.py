"""Shadow trade-decision sheet: one auditable page per session of what each research candidate would select and
why, with economics stated only as far as the evidence allows. RESEARCH-ONLY: it never creates a BUY.

For every candidate and every selected name: stock, economic thesis, information source, expected gross return,
expected transaction cost, expected net return, downside estimate, forecast uncertainty, holding period and the
reason for selection. For names not selected: the reason (below the top k, ineligible and why, features
unavailable).

**No invented numbers.** An expected gross (and so net) return and its uncertainty are shown only when the
registered diagnostics have CALIBRATED the candidate's ranking at that horizon: at least ``MIN_EFF_FORMATIONS``
effective formations and a rank-IC lower bound above zero. Then the expectation is the fundamental-law
translation ``IC x cross-sectional dispersion x expected z of the top k`` with the IC's interval. Otherwise the
sheet says NOT ESTIMATED and shows the registered prior separately, labelled as a prior. Costs are known and
always shown. The downside is a statistic of trailing volatility, labelled as such, never a forecast.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.prospective import company_review, shadow
from core.atomic_io import atomic_write_text

SCHEMA = "shadow-decision-sheet/1"
LABEL = "RESEARCH-ONLY SHADOW: not a recommendation, not a BUY, no order may be placed from this sheet"
SLOT_RS = 10_000
ROUND_TRIP = 0.00456                       # registered: statutory + DP floor 37.6 bp + 4 bp slippage per side
MIN_EFF_FORMATIONS = 24
DOWNSIDE_Z = 1.645                         # one-sided 95%

# The economic mechanism and information source of each registered candidate (spec v3), stated once.
THESES = {
    "R1_value_profitability": ("Cheap and profitable firms are mispriced by investors who extrapolate (value + "
                               "quality premium)", "Upstox key ratios (P/E, ROCE) as observed before the freeze"),
    "R2_residual_momentum": ("Past 12-1 month winners keep outperforming (momentum; under-reaction). Note: R2 is "
                             "numerically plain momentum (review F1)", "Upstox EOD prices: 12-1 month return, "
                             "60-session beta, from the frozen session"),
    "R3_promoter_increase": ("Promoters raising their stake signal private information. Note: % changes include "
                             "buybacks and allotments (review F4)", "Upstox share-holding pattern, as observed"),
    "R4_fundamental_acceleration": ("Revenue growth surprises drift into prices (post-announcement drift). Note: "
                                    "q/q is seasonal (review F5)", "Upstox quarterly income statement, first "
                                    "observed within 5 days"),
    "R5_results_reaction": ("The market's reaction to results under-reacts and continues. Note: the window is "
                            "misaligned (review F7)", "Upstox prices on the freeze day + statement first observed "
                            "within 5 days"),
}


def _calibrated(diag: dict | None, cid: str, h: int) -> dict | None:
    hz = (((diag or {}).get("candidates") or {}).get(cid) or {}).get("horizons", {}).get(str(h)) or {}
    ic = hz.get("rank_ic") or {}
    if (ic.get("n_eff_formations") or 0) < MIN_EFF_FORMATIONS or ic.get("ci_lower") is None or ic["ci_lower"] <= 0:
        return None
    return {"ic": ic["mean"], "ic_lower": ic["ci_lower"], "ic_upper": ic["ci_upper"],
            "n_eff_formations": ic["n_eff_formations"]}


def _expected_top_z(n: int, k: int) -> float:
    from scipy.stats import norm
    return float(np.mean([norm.ppf(1 - (j - 0.375) / (n + 0.25)) for j in range(1, k + 1)]))


def _ordered(model, eligible, k):
    """Keep recorded membership across ties, including ranks rounded on export."""
    rows = model["rows"]
    ids = {r["isin"] for r in rows}
    book = set(model["book"])
    if (len(ids) != len(rows) or not ids <= eligible or not book <= ids
            or len(book) != len(model["book"]) or len(book) != min(k, len(ids))
            or any(not np.isfinite(r["rank"]) or r["in_book"] != (r["isin"] in book) for r in rows)):
        raise ValueError("invalid frozen portfolio")
    ordered = sorted(rows, key=lambda r: (not r["in_book"], -r["rank"], r["isin"]))
    if len(rows) > k and ordered[k-1]["rank"] < ordered[k]["rank"]:
        raise ValueError("frozen book contradicts ranking")
    return ordered


def build(freeze: dict, prediction: dict, spec: dict, *, diagnostics: dict | None = None,
          ineligible_detail: bool = True, fundamentals_root=None) -> dict:
    rows = {r["isin"]: r for r in freeze["rows"]}
    if len(rows) != len(freeze["rows"]) or prediction["freeze_session"] != freeze["session"]:
        raise ValueError("duplicate identity or session mismatch")
    eligible = [r for r in freeze["rows"] if r.get("eligible")]
    feats = pd.DataFrame({r["isin"]: r["features"] for r in eligible}).T.apply(pd.to_numeric, errors="coerce")
    k = int(spec["top_k"])
    out = {"schema": SCHEMA, "label": LABEL, "session": freeze["session"], "freeze_committed_at":
           freeze.get("committed_at"), "prediction_spec_sha256": prediction.get("spec_sha256"),
           "cost_model": {"round_trip": ROUND_TRIP, "per_slot_rs": round(SLOT_RS * ROUND_TRIP, 2), "slot_rs": SLOT_RS},
           "universe": {"rows": len(freeze["rows"]), "eligible": len(eligible),
                        "ineligible_by_reason": pd.Series([x for r in freeze["rows"] if not r.get("eligible")
                                                           for x in (r.get("reasons") or ["?"])]).value_counts()
                        .to_dict() if ineligible_detail else None},
           "candidates": {}}
    disp = {h: float(feats[f"ret_{h}"].std()) if f"ret_{h}" in feats else None for h in (5, 20, 60)}
    for cid, cand in spec["candidates"].items():
        m = prediction["models"].get(cid) or {}
        thesis, source = THESES.get(cid, ("(not described)", "(not described)"))
        h = int(cand["horizon"])
        entry = {"thesis": thesis, "information_source": source, "horizon_sessions": h,
                 "status": m.get("status", "ABSENT"), "registered_prior_per_formation_UNCALIBRATED":
                 cand.get("expected_gross_excess_per_formation"), "selected": [], "not_selected_next": []}
        if m.get("status") != "PREDICTED":
            entry["reason"] = ("features cover too few names (fundamentals not yet collected, or under the "
                               "coverage gate); no prediction, nothing imputed")
            out["candidates"][cid] = entry
            continue
        ranked = _ordered(m, {r["isin"] for r in eligible}, k)
        n = len(ranked)
        cal = _calibrated(diagnostics, cid, h)
        sigma = disp.get(h) if h in disp else (disp.get(60) if h >= 60 else disp.get(20))
        exp = None
        if cal and sigma:
            z = _expected_top_z(n, k)
            exp = {"gross": cal["ic"] * sigma * z, "gross_range": [cal["ic_lower"] * sigma * z,
                                                                   cal["ic_upper"] * sigma * z],
                   "basis": f"fundamental law: IC {cal['ic']:.3f} x dispersion {sigma:.3f} x top-{k} z {z:.2f}; "
                            f"{cal['n_eff_formations']} effective formations"}
        for pos, r in enumerate(ranked[:k], 1):
            f = feats.loc[r["isin"]] if r["isin"] in feats.index else pd.Series(dtype=float)
            vol = f.get("vol_60")
            downside = (float(np.expm1(-DOWNSIDE_Z * vol * np.sqrt(h))) if vol is not None and np.isfinite(vol)
                        else None)
            entry["selected"].append({
                "stock": rows[r["isin"]].get("symbol"), "isin": r["isin"], "rank_position": pos, "of": n,
                "score_percentile": r["rank"],
                "expected_gross": exp["gross"] if exp else "NOT ESTIMATED: ranking not calibrated (registered "
                                                            "diagnostics have not established its information)",
                "expected_cost_round_trip": ROUND_TRIP,
                "expected_net": (exp["gross"] - ROUND_TRIP) if exp else "NOT ESTIMATED",
                "forecast_uncertainty": ({"gross_range": exp["gross_range"], "basis": exp["basis"]} if exp else
                                         "UNMEASURED: no admitted evidence yet; see the registered prior (a prior, "
                                         "not a forecast)"),
                "downside_statistic": {"value": downside, "what": f"5th percentile of a {h}-session return under "
                                       "zero drift and the trailing 60-session volatility; a statistic, not a "
                                       "forecast"} if downside is not None else None,
                "holding_period_sessions": h,
                "reason": f"rank {pos} of {n} by the registered {cid.split('_')[0]} score; top {k} selected"})
        for pos, r in enumerate(ranked[k:2 * k], k + 1):
            entry["not_selected_next"].append({"stock": rows[r["isin"]].get("symbol"), "rank_position": pos,
                                               "reason": f"below the top {k}"})
        out["candidates"][cid] = entry
    names = {x["isin"] for c in out["candidates"].values() for x in c["selected"]}
    as_of = prediction["features_as_of"]
    if fundamentals_root is not None:
        t = company_review.clock(as_of)
        if (not freeze.get("committed_at") or t != company_review.clock(freeze["committed_at"])
                or t > company_review.clock(prediction["computed_at"])
                or t.date().isoformat() != freeze["session"]):
            raise ValueError("unverified financial cutoff")
    out["review_schema"] = company_review.SCHEMA
    out["features_as_of"] = as_of
    out["company_reviews"] = company_review.reviews(
        {i: rows[i]["features"] for i in names}, as_of, fundamentals_root)
    return out


def to_markdown(sheet: dict) -> str:
    lines = [f"# Shadow decision sheet, {sheet['session']}", "", f"**{sheet['label']}**", "",
             f"Universe: {sheet['universe']['rows']} names, {sheet['universe']['eligible']} eligible. Cost: "
             f"₹{sheet['cost_model']['per_slot_rs']} per ₹{sheet['cost_model']['slot_rs']:,} slot round trip.", ""]
    pct = (lambda x: f"{100 * x:+.2f}%" if isinstance(x, (int, float)) else str(x))
    for cid, c in sheet["candidates"].items():
        lines += [f"## {cid} ({c['status']})", "", f"- **Thesis:** {c['thesis']}",
                  f"- **Information:** {c['information_source']}",
                  f"- **Holding period:** {c['horizon_sessions']} sessions",
                  f"- **Registered prior per formation (uncalibrated, a prior):** "
                  f"{c['registered_prior_per_formation_UNCALIBRATED']}", ""]
        if c["status"] != "PREDICTED":
            lines += [f"No selection: {c.get('reason')}", ""]
            continue
        lines += ["| # | Stock | Expected gross | Cost | Expected net | Downside (statistic) | Uncertainty | Reason |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s in c["selected"]:
            ds = s["downside_statistic"]["value"] if s["downside_statistic"] else None
            unc = s["forecast_uncertainty"] if isinstance(s["forecast_uncertainty"], str) else \
                f"{pct(s['forecast_uncertainty']['gross_range'][0])} to {pct(s['forecast_uncertainty']['gross_range'][1])}"
            lines.append(f"| {s['rank_position']} | {s['stock']} | {pct(s['expected_gross'])} | "
                         f"{pct(s['expected_cost_round_trip'])} | {pct(s['expected_net'])} | {pct(ds)} | {unc} | "
                         f"{s['reason']} |")
        if c["not_selected_next"]:
            lines += ["", "Not selected: " + ", ".join(f"{x['stock']} (rank {x['rank_position']}, {x['reason']})"
                                                       for x in c["not_selected_next"])]
        lines.append("")
    if sheet.get("company_reviews"):
        lines += ["## Company evidence", "", f"Observed through {sheet['features_as_of']}. "
                  "These checks do not change the frozen selections or forecast returns.", ""]
        for isin, review in sheet["company_reviews"].items():
            name = next(x["stock"] for c in sheet["candidates"].values() for x in c["selected"] if x["isin"] == isin)
            lines += [f"### {name} ({isin}) · {review['state']}", ""]
            for key, label in (("support", "Support"), ("concerns", "Concern"),
                               ("next_checks", "Check"), ("gaps", "Missing")):
                lines.extend(f"- **{label}** — {v}" for v in review[key])
            lines.append("")
    return "\n".join(lines)


def _inputs(croot, lroot, session):
    if date.fromisoformat(session).isoformat() != session:
        raise ValueError("invalid session")
    raw = (croot / "freezes" / f"{session}.json").read_bytes()
    pf = lroot / "predictions" / f"{session}.json"
    payload = pf.read_bytes()
    freeze, pred = json.loads(raw), json.loads(payload)
    reg = json.loads((lroot / "SPEC.json").read_text())
    spec_hash = hashlib.sha256(json.dumps(reg["spec"], sort_keys=True).encode()).hexdigest()
    published = shadow._published_at(lroot, pf)
    if (freeze["session"] != session or pred["freeze_session"] != session
            or pred["freeze_sha256"] != hashlib.sha256(raw).hexdigest()
            or pred["spec_sha256"] != spec_hash or reg["spec_sha256"] != spec_hash
            or pred["code_sha256"] != reg["code_sha256"] or published is None
            or pf.read_bytes() != payload):
        raise ValueError("unverified shadow inputs")
    return freeze, pred, reg["spec"], hashlib.sha256(payload).hexdigest(), published


def verify_review(folder, session):
    raw = (folder / f"{session}.json").read_bytes()
    receipt = json.loads((folder / "receipts" / f"{session}.json").read_bytes())
    if receipt["review_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("review digest mismatch")
    return json.loads(raw), company_review.clock(receipt["published_at"])


def write(collector_root, ledger_root, out_root, session: str, *, diagnostics_path=None, intel_root=None) -> Path:
    """Save private derived reports. Optional company observations are sealed once per session."""
    croot, lroot, oroot = Path(collector_root), Path(ledger_root), Path(out_root)
    if any(shadow._inside(oroot, p) for p in (croot, lroot)):
        raise ValueError("choose a separate output directory")
    freeze, pred, spec, digest, published = _inputs(croot, lroot, session)
    diag = json.loads(Path(diagnostics_path).read_text()) if diagnostics_path else None
    root = None
    if intel_root is not None:
        from research.sources.upstox_history import inside_checkout
        if inside_checkout(oroot):
            raise ValueError("company reports must remain outside git")
        root = Path(intel_root) / "fundamentals"
        if not (root / "observations.jsonl").is_file():
            raise ValueError("fundamentals store missing")
    sheet = build(freeze, pred, spec, diagnostics=diag, fundamentals_root=root)
    sheet["prediction_sha256"] = digest
    oroot.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root is not None:
        record = {k: sheet[k] for k in ("review_schema", "session", "features_as_of", "prediction_sha256",
                                        "company_reviews")}
        folder = oroot / "reviews"
        folder.mkdir(exist_ok=True, mode=0o700)
        if folder.is_symlink():
            raise ValueError("review directory is a symlink")
        target = folder / f"{session}.json"
        now = datetime.now(timezone.utc)
        if published > now:
            raise ValueError("future prediction")
        try:
            shadow._write_once(folder, target.name, json.dumps(
                dict(record, recorded_at=now.isoformat()), sort_keys=True, allow_nan=False))
        except FileExistsError:
            previous = json.loads(target.read_bytes())
            previous.pop("recorded_at")
            if previous != record:
                raise ValueError("review changed since first recording")
        else:
            receipts = folder / "receipts"
            receipts.mkdir(exist_ok=True, mode=0o700)
            if receipts.is_symlink():
                raise ValueError("review receipts directory is a symlink")
            shadow._write_once(receipts, target.name, json.dumps({
                "review_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "published_at": datetime.now(timezone.utc).isoformat()}))
        verify_review(folder, session)
    elif (oroot / "reviews" / f"{session}.json").exists():
        raise ValueError("use the original intel root for this session")
    atomic_write_text(oroot / f"{session}.json", json.dumps(sheet, indent=1, default=str))
    atomic_write_text(oroot / f"{session}.md", to_markdown(sheet))
    return oroot / f"{session}.md"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.decision_sheet")
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--ledger-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--session", default=str(date.today()))
    ap.add_argument("--intel-root", help="Private collector intelligence root containing fundamentals/")
    ap.add_argument("--diagnostics", default=None, help="a look-NNN.json from the diagnostics look ledger")
    a = ap.parse_args(argv)
    print(write(a.collector_root, a.ledger_root, a.out_root, a.session, diagnostics_path=a.diagnostics, intel_root=a.intel_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
