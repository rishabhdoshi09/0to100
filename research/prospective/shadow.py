"""Frozen shadow predictions from fixed baselines on the collector's frozen features.

**What it is.** A prediction ledger, not a learning engine and not a strategy:

* it reads the collector's immutable freezes and outcomes and never writes
  into the collector root;
* fixed, pre-registered baselines turn each freeze's frozen features into a
  cross-sectional rank and an a-priori probability of beating the equal-weight
  eligible basket;
* one write-once file is produced per freeze, carrying the spec hash, the code
  hash, the freeze hash and the time it was made;
* a prediction is admissible for an outcome only if it was PUBLISHED before
  the OPEN (09:15 IST) of that outcome's first window session, the moment the
  return starts. File existence is not the test: a collector tick could publish
  an outcome while a prediction is being written (review QT-C5-04). The
  publication time is taken from the clock AFTER the prediction is linked into
  place and is kept in a write-once receipt (``receipts/<session>.json``) bound
  to the prediction's SHA-256; a prediction without a matching receipt is not
  scored (review QT-01). Each prediction also records the horizons that had
  already matured when it was made.
* a learning claim is never granted here. The spec's claim needs a refit
  learner AND paired lower bounds against B1 and B2; this ledger holds the
  fixed baselines only. It reports whether the sample of SCOREABLE
  formations (B1 and B2 both scored) would suffice, and the claim status
  (review QT-02).

Nothing here is fitted. The probability map is fixed in ``SHADOW_SPEC`` and
deliberately modest (p in [0.4, 0.6]). Calibration is judged against the
no-skill baseline (p = 0.5), and information against the a-priori null band of
a per-freeze rank IC.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SHADOW_SPEC = {
    "schema": "research.prospective.shadow/1",
    # Freezes whose session is earlier than this are refused: the spec did not exist yet.
    "first_session": "2026-11-30",
    # B0-B2 are the baselines named in docs/research/prospective_learning_spec.md (29 Nov);
    # B3-B4 are additional fixed single-feature baselines, reported, never refit.
    "models": {
        "B0_no_skill": {"feature": None, "sign": 0},
        "B1_mom_12_1": {"feature": "mom_12_1", "sign": 1},
        "B2_dist_52wh": {"feature": "dist_52wh", "sign": 1},
        "B3_low_vol_60": {"feature": "vol_60", "sign": -1},
        "B4_reversal_5": {"feature": "ret_5", "sign": -1},
    },
    "rank": "average rank of sign*feature among eligible names with the feature, scaled to [0, 1]",
    "probability_map": "p_beat_basket = 0.5 + 0.2 * (rank - 0.5); B0: 0.5 for every name",
    "target": "collector outcome 'excess' (gross minus the equal-weight eligible basket), per horizon",
    "horizons": [1, 5, 20, 60],
    "metrics": {
        "rank_ic": "Spearman(rank, excess) per freeze; null band +-1.96/sqrt(n-1)",
        "quintile_spread": "mean excess of top minus bottom rank quintile per freeze",
        "brier": "mean (p - 1[excess > 0])^2; skill = 1 - brier / brier(B0)",
        "aggregation": "non-overlapping formations per horizon (a freeze is used only after the previous used one matured)",
    },
}


#: Minimum non-overlapping formations before ANY learning claim (docs/research/prospective_learning_spec.md).
#: Evaluation-side only: not part of the registered prediction spec.
MIN_FORMATIONS_FOR_CLAIM = {5: 36, 20: 24}
#: The claim compares a learner with BOTH of these; a formation counts toward the sample only if both are scored.
PAIRED_BASELINES = ("B1_mom_12_1", "B2_dist_52wh")
#: No learner is registered in this ledger, so no learning claim can be made from it.
LEARNER_REGISTERED = False


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SHADOW_SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _rank01(x: pd.Series) -> pd.Series:
    r = x.rank(method="average")
    n = int(r.notna().sum())
    return (r - 1) / (n - 1) if n > 1 else r * np.nan


def predict(freeze: dict, freeze_sha256: str, *, outcomes_present: list[int], now: datetime) -> dict:
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    feats = pd.DataFrame({r["symbol"]: r["features"] for r in rows}).T if rows else pd.DataFrame()
    models = {}
    for mid, m in SHADOW_SPEC["models"].items():
        if m["feature"] is None:
            ranks = pd.Series(0.5, index=feats.index)
            p = pd.Series(0.5, index=feats.index)
        else:
            col = pd.to_numeric(feats.get(m["feature"]), errors="coerce") if len(feats) else pd.Series(dtype=float)
            ranks = _rank01(m["sign"] * col)
            p = 0.5 + 0.2 * (ranks - 0.5)
        ok = ranks.notna()
        models[mid] = {"predicted": int(ok.sum()), "missing_feature": int((~ok).sum()),
                       "rows": [{"symbol": s, "rank": round(float(ranks[s]), 6), "p_beat": round(float(p[s]), 6)}
                                for s in ranks.index[ok]]}
    return {"schema": SHADOW_SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "freeze_session": freeze["session"], "freeze_sha256": freeze_sha256, "eligible": len(rows),
            "computed_at": now.isoformat(), "outcomes_present_at_prediction": sorted(outcomes_present),
            "models": models}


IST = timezone(timedelta(hours=5, minutes=30))
ENTRY_OPEN = time(9, 15)


def _cutoff(window_first: str) -> datetime:
    return datetime.combine(date.fromisoformat(window_first), ENTRY_OPEN, tzinfo=IST)


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _write_once(directory: Path, name: str, text: str) -> None:
    """Atomic, write-once publication: a complete temporary file is linked into place."""
    tmp = directory / f".{name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, directory / name)
    finally:
        os.unlink(tmp)


def run(collector_root, out_root, *, now: datetime | None = None) -> dict:
    """Write predictions for every not-yet-predicted freeze on/after ``first_session``. Read-only on the collector.

    ``now`` fixes the clock (tests). Otherwise the wall clock is read twice:
    before the prediction is computed (``computed_at``) and again AFTER it is
    linked into place (``published_at`` in the receipt)."""
    croot, oroot = Path(collector_root), Path(out_root)
    if _inside(oroot, croot) or _inside(croot, oroot):
        raise ValueError("the shadow ledger must live outside the collector root")
    clock = (lambda: now) if now is not None else (lambda: datetime.now(timezone.utc))
    first = date.fromisoformat(SHADOW_SPEC["first_session"])
    pdir, rdir = oroot / "predictions", oroot / "receipts"
    for d in (pdir, rdir):
        if d.is_symlink():
            raise ValueError(f"the {d.name} directory must not be a symlink")
        d.mkdir(parents=True, exist_ok=True)
    if (_inside(pdir, croot) or _inside(rdir, croot)
            or _inside(oroot.resolve(), croot)):                      # resolved: no symlink route in (QT-C5-13)
        raise ValueError("the shadow ledger must live outside the collector root")
    spec_path = oroot / "SPEC.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"spec": SHADOW_SPEC, "spec_sha256": spec_sha256()}, indent=1, sort_keys=True))
    elif json.loads(spec_path.read_text()).get("spec_sha256") != spec_sha256():
        raise ValueError("this ledger was registered under a different spec; start a new ledger root")
    report = {"written": [], "already": [], "before_spec": [], "unreceipted": []}
    for f in sorted((croot / "freezes").glob("*.json")):
        session = f.name[:10]
        if date.fromisoformat(session) < first:
            report["before_spec"].append(session)
            continue
        target = pdir / f"{session}.json"
        if target.exists():
            report["already"].append(session)
            if not (rdir / f"{session}.json").exists():
                report["unreceipted"].append(session)     # never receipted later: such a prediction stays unscored
            continue
        raw = f.read_bytes()
        present = [h for h in SHADOW_SPEC["horizons"] if (croot / "outcomes" / session / f"h{h:02d}.json").exists()]
        pred = predict(json.loads(raw), hashlib.sha256(raw).hexdigest(), outcomes_present=present, now=clock())
        text = json.dumps(pred, sort_keys=True)
        _write_once(pdir, f"{session}.json", text)
        # The receipt's time is read only after the prediction is visible: an
        # upper bound on the moment of commitment (QT-01).
        receipt = {"session": session, "prediction_sha256": hashlib.sha256(text.encode()).hexdigest(),
                   "published_at": clock().isoformat()}
        _write_once(rdir, f"{session}.json", json.dumps(receipt, sort_keys=True))
        report["written"].append(session)
    return report


def _published_at(oroot: Path, pf: Path) -> datetime | None:
    """The receipted publication time, only if the receipt is bound to these exact prediction bytes."""
    rf = oroot / "receipts" / pf.name
    try:
        receipt = json.loads(rf.read_text())
        if receipt.get("prediction_sha256") != hashlib.sha256(pf.read_bytes()).hexdigest():
            return None
        t = datetime.fromisoformat(receipt["published_at"])
        return t if t.tzinfo is not None else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def evaluate(collector_root, out_root) -> dict:
    """Score only (freeze, horizon) pairs whose prediction existed before the outcome."""
    croot, oroot = Path(collector_root), Path(out_root)
    registered = json.loads((oroot / "SPEC.json").read_text()).get("spec_sha256")
    if registered != spec_sha256():
        raise ValueError("ledger spec differs from the current spec: evaluate under the registered spec only")
    out = {"spec_sha256": spec_sha256(), "horizons": {},
           "promotion": "none: this ledger grants no selection, paper or live authority"}
    preds = sorted((oroot / "predictions").glob("*.json"))
    for h in SHADOW_SPEC["horizons"]:
        per = []
        last_matured = date.min
        skipped = {"outcome_before_prediction": 0, "committed_after_window_open": 0, "immature": 0,
                   "overlap": 0, "binding": 0, "publication_unverified": 0, "unscoreable": 0}
        for pf in preds:
            pred = json.loads(pf.read_text())
            if pred.get("spec_sha256") != registered:
                raise ValueError(f"prediction {pf.name} was made under a different spec")
            session = pred["freeze_session"]
            of = croot / "outcomes" / session / f"h{h:02d}.json"
            if h in pred["outcomes_present_at_prediction"]:
                skipped["outcome_before_prediction"] += 1
                continue
            if not of.exists():
                skipped["immature"] += 1
                continue
            res = json.loads(of.read_text())
            fz = croot / "freezes" / f"{session}.json"
            actual = hashlib.sha256(fz.read_bytes()).hexdigest() if fz.exists() else None
            if not (res.get("freeze_sha256") == pred["freeze_sha256"] == actual) or not res.get("window"):
                skipped["binding"] += 1
                continue
            published = _published_at(oroot, pf)
            if published is None:
                skipped["publication_unverified"] += 1        # no bound receipt: the commit time is unknown
                continue
            cutoff = _cutoff(res["window"][0])
            if datetime.fromisoformat(pred["computed_at"]) >= cutoff or published >= cutoff:
                skipped["committed_after_window_open"] += 1   # a late or manual run: never backdated
                continue
            day = date.fromisoformat(session)
            if day <= last_matured:
                skipped["overlap"] += 1
                continue
            last_matured = date.fromisoformat(res["window"][-1])
            ex = {r["symbol"]: r["excess"] for r in res["rows"] if r.get("excess") is not None}
            # The full eligible denominator is kept: names without a usable outcome
            # (NO_ENTRY, unresolved, exit unavailable) are counted, never scored as zero.
            row = {"session": session, "eligible": pred.get("eligible"),
                   "outcome_rows": len(res.get("rows") or []), "with_excess": len(ex),
                   "outcome_status_counts": res.get("counts") or {}}
            b0 = None
            for mid, m in pred["models"].items():
                d = pd.DataFrame(m["rows"])
                if d.empty:
                    continue
                d["excess"] = d["symbol"].map(ex)
                d = d.dropna(subset=["excess"])
                if len(d) < 10:
                    continue
                hit = (d["excess"] > 0).astype(float)
                brier = float(((d["p_beat"] - hit) ** 2).mean())
                if mid == "B0_no_skill":
                    b0 = brier
                    row[mid] = {"n": len(d), "brier": brier}
                    continue
                ic = float(d["rank"].corr(d["excess"], method="spearman"))
                q = pd.qcut(d["rank"].rank(method="first"), 5, labels=False)
                spread = float(d.loc[q == 4, "excess"].mean() - d.loc[q == 0, "excess"].mean())
                row[mid] = {"n": len(d), "rank_ic": ic, "null_band": 1.96 / np.sqrt(len(d) - 1),
                            "quintile_spread": spread, "brier": brier}
            for mid, v in row.items():
                if mid in SHADOW_SPEC["models"] and mid != "B0_no_skill" and isinstance(v, dict) and b0:
                    v["brier_skill"] = 1 - v["brier"] / b0
            row["scoreable"] = all(b in row for b in PAIRED_BASELINES)
            if not row["scoreable"]:
                skipped["unscoreable"] += 1                   # kept for coverage, never counted toward a claim
            per.append(row)
        summ = {}
        for mid in SHADOW_SPEC["models"]:
            if mid == "B0_no_skill":
                continue
            vals = [r[mid] for r in per if mid in r]
            if vals:
                ics = np.array([v["rank_ic"] for v in vals], dtype=float)
                summ[mid] = {"formations": len(vals), "mean_rank_ic": float(np.nanmean(ics)),
                             "ic_t": float(np.nanmean(ics) / (np.nanstd(ics, ddof=1) / np.sqrt(len(ics))))
                             if len(ics) > 2 else None,
                             "mean_quintile_spread": float(np.mean([v["quintile_spread"] for v in vals])),
                             "mean_brier_skill": float(np.nanmean([v.get("brier_skill", np.nan) for v in vals]))}
        need = MIN_FORMATIONS_FOR_CLAIM.get(h)
        n_scoreable = sum(1 for r in per if r["scoreable"])
        sufficient = bool(need) and n_scoreable >= need
        if not need:
            status = "NOT_PRESPECIFIED"
        elif not sufficient:
            status = "INSUFFICIENT"
        else:
            status = "NO_LEARNER_REGISTERED" if not LEARNER_REGISTERED else "COMPARISON_NOT_RUN"
        out["horizons"][str(h)] = {
            "formations": per, "summary": summ, "skipped": skipped,
            "scoreable_formations": n_scoreable,
            "sample_sufficient": sufficient,
            "claim_status": status,
            # Never granted here: the claim needs a learner and paired lower bounds vs B1 AND B2 (spec, rule 2).
            "learning_claim_allowed": False,
            "learning_claim_rule": (f"at least {need} non-overlapping SCOREABLE formations (B1 and B2 both scored), a "
                                    "registered learner, and one-sided 95% block-bootstrap lower bounds of "
                                    "mean(IC_learner - IC_B1) > 0 and mean(IC_learner - IC_B2) > 0 "
                                    "(prospective_learning_spec.md)"
                                    if need else "no claim is pre-specified at this horizon"),
        }
    return out
