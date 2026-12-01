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

import ast
import functools
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.prospective import shadow as base
from research.prospective import shadow_upstox as su

SPEC = {
    "schema": "research.prospective.shadow-research/3",
    "collector_schema": "prospective-eod-upstox/1",
    "first_session": "2026-12-01",
    # Every constant a decision depends on is INSIDE the hashed spec (review): changing any of them is a new spec.
    "top_k": 5, "round_trip_cost": 0.00456, "min_coverage": 0.5,
    "p_beat_map": "p = 0.5 + 0.2 * (rank - 0.5)",
    "executable_rule": "top 5 by score among eligible names with the score; buy at next session open in equal ₹10k "
                       "slots; hold to the horizon's last session close; no stops; 45.6 bp round trip",
    "book_missing_outcome": "a book name without a usable outcome takes the formation's WORST gross (conservative, "
                            "never dropped); counted per formation",
    "advance_rule": "formations >= advance.min AND one-sided 95% block-bootstrap lower bound of exposure-matched "
                    "net excess (book gross - cost - beta_book x basket gross) > 0 AND random 5-name selection "
                    "percentile (same names' gross, same rule) >= 0.90 AND paired net difference vs the baseline "
                    "book has a lower bound > 0 AND the lower bound of the mean cross-sectional rank IC > 0",
    "reject_rule": "formations >= reject.min AND (upper bound of exposure-matched net excess < 0 OR upper bound of "
                   "the mean cross-sectional rank IC < 0). Realised cost is not measurable in shadow (no fills): it "
                   "is checked in any later paper trial",
    "information_rule": "per formation, the Spearman rank IC between the PREDICTED rank (every predicted name, as "
                        "stored at prediction time) and the outcome's gross over names with a usable outcome (>= 10); "
                        "block-bootstrap CI of the mean over formations. information_evidence is SUPPORTED / "
                        "CONTRADICTED / INCONCLUSIVE from advance.min formations: intermediate evidence about the "
                        "ranking, never about tradable profit, and no authority",
    "candidates": {
        "R1_value_profitability": {
            "score": "rank(1 / P/E) + rank(ROCE), key ratios AS OBSERVED at or before the freeze",
            "features": ["key_ratio:P/E", "key_ratio:ROCE"], "availability": "AS_OBSERVED", "horizon": 60,
            "baseline": "B2_dist_52wh",
            "prior": "India HML +6.6%/yr long-short (IIMA); OSAP B/M t 5.7, gross profitability t 2.5. At 45.6 bp "
                     "a round trip, a 20-session hold costs about 5.5 pp/yr, above the plausible premium; 60 "
                     "sessions costs about 1.8 pp/yr",
            "expected_gross_excess_per_formation": [-0.005, 0.009, 0.02],
            "advance": {"min_formations": 12}, "reject": {"min_formations": 6}},
        "R2_residual_momentum": {
            "score": "rank(mom_12_1 - beta_60 * median(mom_12_1)) among eligible names (beta-adjusted momentum)",
            "features": ["mom_12_1", "beta_60"], "availability": "FREEZE", "horizon": 60,
            "baseline": "B1_mom_12_1",
            "prior": "India WML +10.7%/yr long-short (IIMA); OSAP residual momentum t 8.2; NSE Momentum-30 index "
                     "+4.5%/yr vs Nifty 500 over 2005-26 (largely backfilled) but negative in 2021-25",
            "expected_gross_excess_per_formation": [-0.01, 0.009, 0.025],
            "advance": {"min_formations": 12}, "reject": {"min_formations": 6}},
        "R3_promoter_increase": {
            "score": "rank(promoter % change, latest vs previous observed quarter); names with an increase only",
            "features": ["promoter_change"], "availability": "AS_OBSERVED", "horizon": 60,
            "baseline": "B2_dist_52wh",
            "prior": "WEAK: in H-INS-01 promoter/group information was +0.22 pp/mo vs +1.24 for director/KMP-only; "
                     "H-INS-02 family B (+0.56) excluded promoters. Quarterly holdings are coarser than trades",
            "expected_gross_excess_per_formation": [-0.01, 0.0, 0.012],
            "advance": {"min_formations": 8}, "reject": {"min_formations": 6}},
        "R4_fundamental_acceleration": {
            "score": "rank(revenue q/q) among names whose new quarter was first observed within 5 days (an earlier "
                     "snapshot of the same series lacked it)",
            "features": ["rev_qoq", "results_seen_5d"], "availability": "AS_OBSERVED", "horizon": 20,
            "baseline": "B2_dist_52wh",
            "prior": "OSAP revenue surprise / fundamental momentum (US); India untested. At most about 2 non-"
                     "overlapping formations per results season",
            "expected_gross_excess_per_formation": [-0.005, 0.006, 0.015],
            "advance": {"min_formations": 8}, "reject": {"min_formations": 6}},
        "R5_results_reaction": {
            "score": "rank(gap_ret_0 + intraday_0) among names whose new quarter was first observed within 5 days",
            "features": ["gap_ret_0", "intraday_0", "results_seen_5d"], "availability": "FREEZE+AS_OBSERVED",
            "horizon": 20, "baseline": "B2_dist_52wh",
            "prior": "H-EAR-01: top-reaction announcers beat all announcers by +0.58 pp/mo gross (secondary only; the "
                     "primary was +0.014); OSAP announcement return t 9.3",
            "expected_gross_excess_per_formation": [-0.005, 0.006, 0.015],
            "advance": {"min_formations": 8}, "reject": {"min_formations": 6}},
    },
    "baselines": {"B1_mom_12_1": "top 5 by mom_12_1", "B2_dist_52wh": "top 5 by dist_52wh"},
    "authority": "none: advancement recommends an owner-approved paper trial; it never creates a BUY",
}
# Read through SPEC at every use, so no decision can change without changing spec_sha256 (review).
RANDOM_DRAWS = 500


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


_REPO = Path(__file__).resolve().parents[2]


def _module_file(root: Path, name: str) -> Path | None:
    p = root.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").is_file() else None


@functools.lru_cache(maxsize=8192)
def _imports(path: str, mtime_ns: int, ctime_ns: int, size: int) -> tuple:
    """``(level, module, names)`` of every import statement in one file. Memoized on the file's stat, so an
    unchanged file is parsed once per process and a changed one is always re-parsed (the closure is ~540
    files once parent packages are followed; parsing them on every hash cost ~4 s)."""
    out = []
    for node in ast.walk(ast.parse(Path(path).read_bytes())):
        if isinstance(node, ast.ImportFrom):
            out.append((node.level, node.module or "", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Import):
            out.extend((0, a.name, ()) for a in node.names)
    return tuple(out)


def _prefixes(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


def code_closure(root: Path | None = None) -> list[str]:
    """Every first-party module the ledger process can execute: the transitive imports of this module,
    read from the SOURCE (``ast``), each resolved to a file under the repository root. Third-party packages
    do not resolve there and are excluded. Mechanical, so no dependency can be left out by judgment.

    Importing ``a.b.c`` executes ``a/__init__.py`` and ``a/b/__init__.py`` too, so every dotted prefix is
    followed; relative imports are resolved against the importing module's package (review 1 Dec).
    ``test_code_identity_covers_every_module_actually_loaded`` checks the result against ``sys.modules``."""
    root = Path(root) if root is not None else _REPO
    seen: dict[str, None] = {}
    todo = _prefixes("research.prospective.shadow_research")
    while todo:
        name = todo.pop()
        f = _module_file(root, name)
        if f is None or str(f) in seen:
            continue
        seen[str(f)] = None
        package = name if f.name == "__init__.py" else name.rpartition(".")[0]
        st = f.stat()
        for level, module, names in _imports(str(f), st.st_mtime_ns, st.st_ctime_ns, st.st_size):
            if level:
                parts = package.split(".") if package else []
                mod = ".".join(parts[:len(parts) - (level - 1)] + ([module] if module else []))
            else:
                mod = module
            if mod:
                todo += _prefixes(mod) + [f"{mod}.{n}" for n in names]
    return sorted(str(Path(f).relative_to(root)) for f in seen)


def environment() -> dict:
    """Interpreter and numerical-library versions, RECORDED (not hashed): a venv change is visible in audit."""
    import platform
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except ImportError:
        env["scipy"] = None
    return env


def code_sha256(root: Path | None = None) -> str:
    """Identity of the registered CODE: every file of ``code_closure`` (path and bytes), not this file alone.
    A change to a feature builder, the fundamentals parser or the statistics changes the identity (review
    1 Dec: the earlier hash covered shadow_research.py only)."""
    root = Path(root) if root is not None else _REPO
    h = hashlib.sha256()
    for rel in code_closure(root):
        h.update(rel.encode() + b"\0" + (root / rel).read_bytes() + b"\0")
    return h.hexdigest()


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
        need = max(SPEC["top_k"], int(SPEC["min_coverage"] * len(rows))) if cid in cross_sectional else SPEC["top_k"]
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
        top = set(ok.sort_values(ascending=False).index[:SPEC["top_k"]])
        models[cid] = {"status": "PREDICTED", "predicted": int(len(ok)), "book": sorted(top),
                       "rows": [{"isin": i, "rank": round(float(ok[i]), 6), "p_beat": round(0.5 + 0.2 * (ok[i] - 0.5), 6),
                                 "in_book": i in top} for i in ok.index]}
    return {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "environment": environment(), "freeze_session": freeze["session"], "freeze_sha256": freeze_sha, "computed_at": now.isoformat(),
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
        if d.is_symlink():
            raise ValueError(f"the {d.name} directory must not be a symlink")
        d.mkdir(parents=True, exist_ok=True)
    if base._inside(pdir, croot) or base._inside(rdir, croot) or base._inside(oroot.resolve(), croot):
        raise ValueError("the research ledger must live outside the collector root")
    spec_path = oroot / "SPEC.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
                                         "code_closure": code_closure(), "environment": environment()},
                                        indent=1, sort_keys=True))
    else:
        reg = json.loads(spec_path.read_text())
        if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
            raise ValueError("this ledger was registered under a different spec or code; start a new ledger root")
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
def _book_gross(names, gross: dict, worst: float) -> tuple[float, int]:
    """Mean gross of a book; a name without an outcome takes the formation's worst gross (never dropped)."""
    vals = [gross.get(i, worst) for i in names]
    return float(np.mean(vals)), sum(1 for i in names if i not in gross)


def evaluate(collector_root, out_root) -> dict:
    """Per candidate, on its own horizon, against its REGISTERED rule. Every candidate is reported."""
    from research import harness
    croot, oroot = Path(collector_root), Path(out_root)
    reg = json.loads((oroot / "SPEC.json").read_text())
    if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
        raise ValueError("evaluate under the registered spec and code only")
    rehearsal = su._rehearsal(croot)
    out = {"spec_sha256": spec_sha256(), "rehearsal": rehearsal, "candidates": {}, "authority": SPEC["authority"]}
    preds = sorted((oroot / "predictions").glob("*.json"))
    rng = np.random.default_rng(0)
    for cid, cand in SPEC["candidates"].items():
        h = cand["horizon"]
        per, last_end = [], ""
        skipped = {"unavailable": 0, "immature": 0, "inadmissible": 0, "overlap": 0, "rehearsal": 0,
                   "foreign_spec_or_code": 0, "no_basket": 0}
        random_means = []
        for pf in preds:
            pred = json.loads(pf.read_text())
            if pred.get("spec_sha256") != reg["spec_sha256"] or pred.get("code_sha256") != reg["code_sha256"]:
                skipped["foreign_spec_or_code"] += 1          # never pooled across spec or code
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
            gross = {r["isin"]: r["gross"] for r in res["rows"] if r.get("gross") is not None}
            basket = res.get("basket_gross")
            if basket is None or len(gross) < 10:
                skipped["no_basket"] += 1                    # the collector withheld the basket (coverage)
                continue
            last_end = res["window"][-1]
            worst = min(gross.values())
            freeze = json.loads((croot / "freezes" / f"{session}.json").read_bytes())
            feats = pd.DataFrame({r["isin"]: r["features"] for r in freeze["rows"] if r.get("eligible")}).T \
                .apply(pd.to_numeric, errors="coerce")
            book = list(m["book"])
            book_gross, missing = _book_gross(book, gross, worst)
            beta = float(feats["beta_60"].reindex(book).mean()) if "beta_60" in feats else float("nan")
            base_feat = {"B1_mom_12_1": "mom_12_1", "B2_dist_52wh": "dist_52wh"}[cand["baseline"]]
            base_book = list(feats[base_feat].dropna().sort_values(ascending=False).index[:SPEC["top_k"]]) \
                if base_feat in feats else []
            base_gross, _ = _book_gross(base_book, gross, worst) if base_book else (float("nan"), 0)
            names = np.array(list(gross.values()), dtype=float)
            random_means.append(names)
            ranks = {r["isin"]: r["rank"] for r in m.get("rows") or []}
            common = [i for i in ranks if i in gross]
            ic = None
            if len(common) >= 10:
                v = pd.Series([ranks[i] for i in common]).corr(pd.Series([gross[i] for i in common]), method="spearman")
                ic = float(v) if np.isfinite(v) else None
            per.append({"session": session, "book_n": len(book), "book_missing_outcome": missing,
                        "book_gross": book_gross, "basket_gross": basket, "book_beta": beta,
                        "exposure_matched_net_excess": (book_gross - SPEC["round_trip_cost"] - beta * basket)
                        if np.isfinite(beta) else None,
                        "vs_baseline_net": book_gross - base_gross if np.isfinite(base_gross) else None,
                        "rank_ic": ic, "ic_n": len(common)})
        em = np.array([r["exposure_matched_net_excess"] for r in per if r["exposure_matched_net_excess"] is not None])
        vb = np.array([r["vs_baseline_net"] for r in per if r["vs_baseline_net"] is not None])
        ci_em = harness.block_bootstrap_mean_ci(em, n_boot=1000, seed=0) if len(em) >= 4 else {}
        ci_vb = harness.block_bootstrap_mean_ci(vb, n_boot=1000, seed=0) if len(vb) >= 4 else {}
        ics = np.array([r["rank_ic"] for r in per if r["rank_ic"] is not None])
        ci_ic = harness.block_bootstrap_mean_ci(ics, n_boot=1000, seed=0) if len(ics) >= 4 else {}
        pct = None
        if per:
            actual = np.mean([r["book_gross"] for r in per])
            sims = [np.mean([rng.choice(x, size=min(SPEC["top_k"], len(x)), replace=False).mean() for x in random_means])
                    for _ in range(RANDOM_DRAWS)]
            pct = float(np.mean(np.array(sims) < actual))
        n = len(per)
        status = "COLLECTING"
        ic_up, ic_lo = ci_ic.get("ci_upper"), ci_ic.get("ci_lower")
        if n >= cand["reject"]["min_formations"] and (
                (ci_em.get("ci_upper") is not None and ci_em["ci_upper"] < 0) or (ic_up is not None and ic_up < 0)):
            status = "REJECTED"
        elif (n >= cand["advance"]["min_formations"] and (ci_em.get("ci_lower") or 0) > 0 and (pct or 0) >= 0.90
              and (ci_vb.get("ci_lower") or 0) > 0 and (ic_lo or 0) > 0):
            status = "ADVANCEMENT_CANDIDATE (owner review required; no authority)"
        info = "COLLECTING"
        if len(ics) >= cand["advance"]["min_formations"]:
            info = ("SUPPORTED" if (ic_lo or 0) > 0 else "CONTRADICTED" if (ic_up is not None and ic_up < 0)
                    else "INCONCLUSIVE")
        out["candidates"][cid] = {"horizon": h, "formations": per, "skipped": skipped, "status": status,
                                  "exposure_matched_net_excess": {"mean": float(em.mean()) if len(em) else None,
                                                                  "ci_lower": ci_em.get("ci_lower"),
                                                                  "ci_upper": ci_em.get("ci_upper")},
                                  "vs_baseline": {"baseline": cand["baseline"],
                                                  "mean": float(vb.mean()) if len(vb) else None,
                                                  "ci_lower": ci_vb.get("ci_lower")},
                                  "random_selection_percentile": pct,
                                  "rank_ic": {"mean": float(ics.mean()) if len(ics) else None,
                                              "ci_lower": ic_lo, "ci_upper": ic_up, "formations": int(len(ics))},
                                  "information_evidence": info,
                                  "registered_expectation": cand["expected_gross_excess_per_formation"]}
    return out


def main(argv=None) -> int:
    """``run`` after each freeze and before 09:15 IST; ``evaluate`` any time. Research only: no authority."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.shadow_research")
    ap.add_argument("cmd", choices=("run", "evaluate"))
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--intel-root", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = run(a.collector_root, a.out_root, intel_root=a.intel_root)
    else:
        out = evaluate(a.collector_root, a.out_root)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
