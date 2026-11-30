"""Shadow predictions on the Upstox evidence series (prospective-eod-upstox/1). Registered before any outcome.

A separate ledger and spec from ``research.prospective.shadow`` (the NSE series,
spec ``1e5b0032…``): the two series are never pooled. The discipline is the same:
- write-once predictions outside the collector root;
- a publication receipt read after the prediction is linked into place;
- only predictions published before 09:15 IST of the outcome's first window
  session are scored;
- non-overlapping formations per horizon;
- the full eligible denominator is kept.

What this ledger adds, as the owner asked (30 Nov):

* **Model identity and feature availability**: each prediction records the spec
  and code hashes, the freeze hash, ``computed_at`` and, per model, how many
  eligible names had the feature. The learner's fitted coefficients are
  write-once files named by their own hash.
* **Measures**, per horizon:
  - ranking (rank IC and its null band; quintile spread);
  - calibration (Brier and skill against no-skill; reliability bins);
  - expected-return accuracy (MSE skill of a fixed a-priori map against the
    zero forecast);
  - downside (AUC for a bottom-decile outcome; Brier of D1 against the base
    rate);
  - net payoff (top quintile and top 5 after the collector's cost, against the
    basket);
  - missing-outcome coverage.
* **Frozen against adaptive**: B0–B4 and D1 are fixed rules, never refit. The
  learner L1 (ridge on cross-sectional ranks) is registered now and predicts
  only once at least 36 non-overlapping h=5 formations have matured,
  pre-specified in ``docs/research/prospective_learning_spec.md``. Before that
  its status is INACTIVE.

A learning claim needs paired one-sided 95% block-bootstrap lower bounds above
zero against B1 AND B2 on at least the pre-specified number of scoreable
formations. Fixed baselines alone never produce one. Nothing here grants
selection, paper or live authority.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.prospective import shadow as base

LEARNER_FEATURES = ("ret_1", "ret_5", "ret_20", "ret_60", "mom_12_1", "dist_52wh", "vol_20", "vol_60", "max_ret_20",
                    "turnover_med_20_lacs", "turnover_ratio_5_20", "gap_ret_0", "intraday_0", "amihud_20", "beta_60")

SPEC = {
    "schema": "research.prospective.shadow-upstox/1",
    "collector_schema": "prospective-eod-upstox/1",
    "id_field": "isin",
    "first_session": "2026-12-01",
    "models": {
        "B0_no_skill": {"feature": None, "sign": 0},
        "B1_mom_12_1": {"feature": "mom_12_1", "sign": 1},
        "B2_dist_52wh": {"feature": "dist_52wh", "sign": 1},
        "B3_low_vol_60": {"feature": "vol_60", "sign": -1},
        "B4_reversal_5": {"feature": "ret_5", "sign": -1},
        "D1_downside_vol_60": {"feature": "vol_60", "sign": 1, "role": "downside"},
    },
    "learner": {"L1_ridge_ranks": {
        "kind": "ridge regression of the centred h=5 excess rank on centred cross-sectional feature ranks",
        "features": list(LEARNER_FEATURES), "alpha": 10.0, "missing_rank": 0.5,
        "train_on": "h=5 outcomes matured strictly before the freeze session being predicted, bound to their freezes",
        "refit": "at the first prediction of each calendar month; coefficients written once, named by hash",
        "min_nonoverlapping_formations": 36}},
    "rank": "average rank of sign*feature among eligible names with the feature, scaled to [0, 1]",
    "probability_map": "p_beat = 0.5 + 0.2 * (rank - 0.5); B0: 0.5",
    "expected_excess_map": "e_h = 0.005 * sqrt(h) * (2 * rank - 1); B0: 0 (a-priori scale, never fitted)",
    "downside": {"event": "excess at or below the 10th percentile of the formation's eligible outcomes",
                 "D1": "p_down = 0.05 + 0.10 * rank (rank of vol_60)", "others": "score = 1 - rank",
                 "B0": "p_down = 0.10"},
    "target": "collector outcome 'excess' (gross minus the equal-weight eligible basket); payoff uses 'net'",
    "horizons": [1, 5, 20, 60],
}
MIN_FORMATIONS_FOR_CLAIM = {5: 36, 20: 24}
PAIRED_BASELINES = ("B1_mom_12_1", "B2_dist_52wh")
LEARNER_ID = "L1_ridge_ranks"
DOWNSIDE_Q = 0.10
CAL_BINS = (0.40, 0.44, 0.48, 0.52, 0.56, 0.601)


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _e_map(rank: pd.Series, h: int) -> pd.Series:
    return 0.005 * np.sqrt(h) * (2 * rank - 1)


# ------------------------------------------------------------------- learner --
def _rank_matrix(rows: list[dict]) -> pd.DataFrame:
    feats = pd.DataFrame({r["isin"]: r["features"] for r in rows}).T
    X = pd.DataFrame(index=feats.index)
    for f in LEARNER_FEATURES:
        col = pd.to_numeric(feats.get(f), errors="coerce") if f in feats else pd.Series(np.nan, index=feats.index)
        X[f] = base._rank01(col).fillna(SPEC["learner"][LEARNER_ID]["missing_rank"]) - 0.5
    return X


def training_set(croot: Path, before: str) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """(sessions, X, y, non-overlapping count) from h=5 outcomes whose window ended before ``before``."""
    sessions, xs, ys = [], [], []
    last_end = ""
    nonoverlap = 0
    for fz in sorted((croot / "freezes").glob("*.json")):
        session = fz.name[:10]
        of = croot / "outcomes" / session / "h05.json"
        if session >= before or not of.exists():
            continue
        res = json.loads(of.read_bytes())
        raw = fz.read_bytes()
        if res.get("status") != "MATURED" or res.get("freeze_sha256") != hashlib.sha256(raw).hexdigest():
            continue
        if not res.get("window") or res["window"][-1] >= before:
            continue
        ex = {r["isin"]: r["excess"] for r in res["rows"] if r.get("excess") is not None}
        freeze = json.loads(raw)
        eligible = [r for r in freeze["rows"] if r.get("eligible")]
        known = [r["isin"] for r in eligible if r["isin"] in ex]
        if len(known) < 10:
            continue
        X = _rank_matrix(eligible).loc[known]      # ranks over the full freeze, as predict() sees it (F04)
        y = base._rank01(pd.Series({i: ex[i] for i in X.index})) - 0.5
        sessions.append(session)
        xs.append(X.to_numpy())
        ys.append(y.to_numpy())
        if session > last_end:
            nonoverlap += 1
            last_end = res["window"][-1]
    if not xs:
        return [], np.zeros((0, len(LEARNER_FEATURES))), np.zeros(0), 0
    return sessions, np.vstack(xs), np.concatenate(ys), nonoverlap


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    k = X.shape[1]
    return np.linalg.solve(X.T @ X + alpha * np.eye(k), X.T @ y)


def learner_for(croot: Path, oroot: Path, session: str) -> dict:
    """The month's fitted learner (write-once, by hash), or its INACTIVE status. Never uses later outcomes."""
    cfg = SPEC["learner"][LEARNER_ID]
    month = session[:7]
    if _rehearsal(croot):
        return {"status": "INACTIVE", "reason": "REHEARSAL_ROOT"}
    ldir = oroot / "learners"
    ldir.mkdir(parents=True, exist_ok=True)
    held = sorted(ldir.glob(f"{LEARNER_ID}-{month}-*.json"))
    if held:
        return json.loads(held[0].read_text())
    # Cheap pre-check: fewer h=5 outcome files than the minimum means INACTIVE without parsing any freeze.
    possible = sum(1 for f in (croot / "outcomes").glob("*/h05.json") if f.parent.name < f"{month}-01")
    if possible < cfg["min_nonoverlapping_formations"]:
        return {"status": "INACTIVE", "nonoverlapping_h5_formations_at_most": possible,
                "needed": cfg["min_nonoverlapping_formations"]}
    sessions, X, y, nonoverlap = training_set(croot, before=f"{month}-01")
    if nonoverlap < cfg["min_nonoverlapping_formations"]:
        return {"status": "INACTIVE", "nonoverlapping_h5_formations": nonoverlap,
                "needed": cfg["min_nonoverlapping_formations"]}
    beta = fit_ridge(X, y, cfg["alpha"])
    model = {"status": "ACTIVE", "model": LEARNER_ID, "month": month, "trained_on": sessions,
             "nonoverlapping_h5_formations": nonoverlap, "features": list(LEARNER_FEATURES),
             "beta": [round(float(b), 10) for b in beta], "spec_sha256": spec_sha256()}
    text = json.dumps(model, sort_keys=True)
    model_sha = hashlib.sha256(text.encode()).hexdigest()
    base._write_once(ldir, f"{LEARNER_ID}-{month}-{model_sha[:16]}.json", text)
    return model


def _rehearsal(croot: Path) -> bool:
    return bool(json.loads((croot / "CONFIG.json").read_bytes()).get("ephemeral_test"))


def _verified_formation(croot: Path, session: str, freeze_sha: str, window: list, h: int) -> bool:
    """Evidence needs a chained, on-time freeze and an outcome window equal to the collector's own next h
    sessions (review F01); the outcome's self-declared window is never trusted alone."""
    chain = croot / "chain.jsonl"
    entries = [json.loads(x) for x in chain.read_text().splitlines() if x.strip()] if chain.exists() else []
    if not any(e.get("kind") == "FREEZE" and e.get("session") == session and e.get("sha256") == freeze_sha
               for e in entries):
        return False
    pub = croot / "receipts" / "publish" / f"{session}.json"
    try:
        p = json.loads(pub.read_bytes())
    except (OSError, ValueError):
        return False
    if p.get("on_time") is not True or p.get("freeze_sha256") != freeze_sha:
        return False
    sessions = []
    for f in sorted((croot / "receipts" / "source").glob("*.json")):
        try:
            if json.loads(f.read_bytes()).get("status") == "SESSION":
                sessions.append(f.name[:10])
        except (OSError, ValueError):
            return False
    after = [d for d in sessions if d > session][:h]
    return len(after) == h and list(window) == after


# ------------------------------------------------------------------- predict --
def predict(freeze: dict, freeze_sha256: str, *, outcomes_present: list[int], now: datetime,
            learner: dict | None = None) -> dict:
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    feats = pd.DataFrame({r["isin"]: r["features"] for r in rows}).T if rows else pd.DataFrame()
    availability = {f: int(pd.to_numeric(feats[f], errors="coerce").notna().sum()) if f in feats else 0
                    for f in LEARNER_FEATURES}
    models = {}
    for mid, m in SPEC["models"].items():
        if m["feature"] is None:
            ranks = pd.Series(0.5, index=feats.index)
        else:
            col = pd.to_numeric(feats.get(m["feature"]), errors="coerce") if len(feats) else pd.Series(dtype=float)
            ranks = base._rank01(m["sign"] * col)
        models[mid] = _model_rows(ranks, downside=m.get("role") == "downside", no_skill=m["feature"] is None)
    if learner and learner.get("status") == "ACTIVE" and len(rows) >= 10:
        X = _rank_matrix(rows)
        score = pd.Series(X.to_numpy() @ np.array(learner["beta"]), index=X.index)
        models[LEARNER_ID] = {**_model_rows(base._rank01(score), downside=False, no_skill=False),
                              "model_sha256": hashlib.sha256(json.dumps(learner, sort_keys=True).encode()).hexdigest()}
    else:
        models[LEARNER_ID] = {"status": (learner or {}).get("status", "INACTIVE"), "predicted": 0,
                              "nonoverlapping_h5_formations": (learner or {}).get("nonoverlapping_h5_formations", 0),
                              "rows": []}
    return {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "freeze_session": freeze["session"], "freeze_sha256": freeze_sha256, "eligible": len(rows),
            "feature_availability": availability, "computed_at": now.isoformat(),
            "outcomes_present_at_prediction": sorted(outcomes_present), "models": models}


def _model_rows(ranks: pd.Series, *, downside: bool, no_skill: bool) -> dict:
    ok = ranks.notna()
    out = []
    for s in ranks.index[ok]:
        r = float(ranks[s])
        row = {"isin": s, "rank": round(r, 6), "p_beat": 0.5 if no_skill else round(0.5 + 0.2 * (r - 0.5), 6)}
        if downside:
            row["p_down"] = round(0.05 + 0.10 * r, 6)
        out.append(row)
    return {"predicted": int(ok.sum()), "missing_feature": int((~ok).sum()), "rows": out}


# ----------------------------------------------------------------------- run --
def run(collector_root, out_root, *, now: datetime | None = None) -> dict:
    croot, oroot = Path(collector_root), Path(out_root)
    if base._inside(oroot, croot) or base._inside(croot, oroot):
        raise ValueError("the shadow ledger must live outside the collector root")
    cfg = json.loads((croot / "CONFIG.json").read_bytes())
    if cfg.get("schema") != SPEC["collector_schema"]:
        raise ValueError("this ledger reads the Upstox series only; the series are never pooled")
    clock = (lambda: now) if now is not None else (lambda: datetime.now(timezone.utc))
    first = SPEC["first_session"]
    pdir, rdir = oroot / "predictions", oroot / "receipts"
    for d in (pdir, rdir):
        if d.is_symlink():
            raise ValueError(f"the {d.name} directory must not be a symlink")
        d.mkdir(parents=True, exist_ok=True)
    if base._inside(pdir, croot) or base._inside(rdir, croot) or base._inside(oroot.resolve(), croot):
        raise ValueError("the shadow ledger must live outside the collector root")
    spec_path = oroot / "SPEC.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256(),
                                         "collector_config_sha256": hashlib.sha256(
                                             (croot / "CONFIG.json").read_bytes()).hexdigest()},
                                        indent=1, sort_keys=True))
    elif json.loads(spec_path.read_text()).get("spec_sha256") != spec_sha256():
        raise ValueError("this ledger was registered under a different spec; start a new ledger root")
    report = {"written": [], "already": [], "before_spec": [], "unreceipted": [], "learner": None}
    for f in sorted((croot / "freezes").glob("*.json")):
        session = f.name[:10]
        if session < first:
            report["before_spec"].append(session)
            continue
        target = pdir / f"{session}.json"
        if target.exists():
            report["already"].append(session)
            if not (rdir / f"{session}.json").exists():
                report["unreceipted"].append(session)
            continue
        raw = f.read_bytes()
        present = [h for h in SPEC["horizons"] if (croot / "outcomes" / session / f"h{h:02d}.json").exists()]
        learner = learner_for(croot, oroot, session)
        report["learner"] = learner.get("status")
        pred = predict(json.loads(raw), hashlib.sha256(raw).hexdigest(), outcomes_present=present, now=clock(),
                       learner=learner)
        text = json.dumps(pred, sort_keys=True)
        base._write_once(pdir, f"{session}.json", text)
        receipt = {"session": session, "prediction_sha256": hashlib.sha256(text.encode()).hexdigest(),
                   "published_at": clock().isoformat()}
        base._write_once(rdir, f"{session}.json", json.dumps(receipt, sort_keys=True))
        report["written"].append(session)
    return report


# ------------------------------------------------------------------ evaluate --
def _auc(score: np.ndarray, event: np.ndarray) -> float | None:
    pos, neg = score[event], score[~event]
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _block_bootstrap_lower(diffs: np.ndarray, *, block: int = 3, reps: int = 2000, seed: int = 7) -> float:
    """One-sided 95% lower bound of the mean of a serially dependent series (moving-block bootstrap)."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n < 2 * block:
        return float("nan")
    starts = np.arange(n - block + 1)
    means = []
    for _ in range(reps):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, size=int(np.ceil(n / block)))])[:n]
        means.append(diffs[idx].mean())
    return float(np.quantile(means, 0.05))


def evaluate(collector_root, out_root) -> dict:
    croot, oroot = Path(collector_root), Path(out_root)
    registered = json.loads((oroot / "SPEC.json").read_text()).get("spec_sha256")
    if registered != spec_sha256():
        raise ValueError("ledger spec differs from the current spec: evaluate under the registered spec only")
    cost = json.loads((croot / "CONFIG.json").read_bytes())["cost_bps_round_trip"] / 1e4
    rehearsal = _rehearsal(croot)
    out = {"spec_sha256": spec_sha256(), "series": SPEC["collector_schema"], "horizons": {}, "rehearsal": rehearsal,
           "promotion": "none: this ledger grants no selection, paper or live authority"}
    preds = sorted((oroot / "predictions").glob("*.json"))
    all_models = list(SPEC["models"]) + [LEARNER_ID]
    for h in SPEC["horizons"]:
        per = []
        cal: dict[str, list] = {m: [] for m in all_models}
        last_matured = date.min
        skipped = {"outcome_before_prediction": 0, "committed_after_window_open": 0, "immature": 0, "overlap": 0,
                   "binding": 0, "publication_unverified": 0, "unscoreable": 0, "rehearsal": 0,
                   "unverified_freeze_or_window": 0}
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
            if rehearsal:
                skipped["rehearsal"] += 1                  # a test root is plumbing, never evidence (F01)
                continue
            if not _verified_formation(croot, session, actual, res["window"], h):
                skipped["unverified_freeze_or_window"] += 1
                continue
            published = base._published_at(oroot, pf)
            if published is None:
                skipped["publication_unverified"] += 1
                continue
            cutoff = base._cutoff(res["window"][0])
            if datetime.fromisoformat(pred["computed_at"]) >= cutoff or published >= cutoff:
                skipped["committed_after_window_open"] += 1
                continue
            day = date.fromisoformat(session)
            if day <= last_matured:
                skipped["overlap"] += 1
                continue
            last_matured = date.fromisoformat(res["window"][-1])
            per.append(_score_formation(pred, res, h, cost, cal))
            if not per[-1]["scoreable"]:
                skipped["unscoreable"] += 1
        summary = _summarize(per, all_models)
        calibration = {m: _calibration(pairs) for m, pairs in cal.items() if pairs}
        need = MIN_FORMATIONS_FOR_CLAIM.get(h)
        scoreable = [r for r in per if r["scoreable"]]
        comparison, claim = _frozen_vs_adaptive(scoreable, need)
        out["horizons"][str(h)] = {
            "formations": per, "summary": summary, "calibration_bins": calibration, "skipped": skipped,
            "scoreable_formations": len(scoreable), "frozen_vs_adaptive": comparison, "claim_status": claim,
            "learning_claim_allowed": claim == "LEARNING_ADDS_INFORMATION",
            "learning_claim_rule": (f"at least {need} non-overlapping scoreable formations, an ACTIVE learner, and "
                                    "one-sided 95% block-bootstrap lower bounds of mean(IC_L1 - IC_B1) > 0 and "
                                    "mean(IC_L1 - IC_B2) > 0" if need else "no claim is pre-specified at this horizon")}
    return out


def _score_formation(pred: dict, res: dict, h: int, cost: float, cal: dict) -> dict:
    ex = {r["isin"]: r["excess"] for r in res["rows"] if r.get("excess") is not None}
    net = {r["isin"]: r["net"] for r in res["rows"] if r.get("net") is not None}
    statuses = res.get("counts") or {}
    row = {"session": pred["freeze_session"], "eligible": pred.get("eligible"), "outcome_rows": len(res["rows"]),
           "with_excess": len(ex), "missing_outcome_share": round(1 - len(ex) / pred["eligible"], 6)
           if pred.get("eligible") else None, "outcome_status_counts": statuses,
           "basket_gross": res.get("basket_gross"), "cost": cost}
    excess_all = np.array(list(ex.values()), dtype=float)
    floor = float(np.quantile(excess_all, DOWNSIDE_Q)) if len(excess_all) >= 10 else None
    b0_brier = b0_mse = b0_down = None
    for mid, m in pred["models"].items():
        d = pd.DataFrame(m.get("rows") or [])
        if d.empty:
            continue
        d["excess"] = d["isin"].map(ex)
        d["net"] = d["isin"].map(net)
        d = d.dropna(subset=["excess"])
        if len(d) < 10:
            continue
        hit = (d["excess"] > 0).astype(float)
        brier = float(((d["p_beat"] - hit) ** 2).mean())
        cal[mid] += list(zip(d["p_beat"].round(6), hit))
        e = pd.Series(0.0, index=d.index) if mid == "B0_no_skill" else _e_map(d["rank"], h)
        mse = float(((e - d["excess"]) ** 2).mean())
        down = (d["excess"] <= floor).to_numpy() if floor is not None else None
        if mid == "B0_no_skill":
            b0_brier, b0_mse = brier, mse
            b0_down = float(((0.10 - down.astype(float)) ** 2).mean()) if down is not None else None
            row[mid] = {"n": len(d), "brier": brier, "mse_expected_excess": mse}
            continue
        ic = float(d["rank"].corr(d["excess"], method="spearman"))
        q = pd.qcut(d["rank"].rank(method="first"), 5, labels=False)
        top = d[q == 4]
        top5 = d.nlargest(5, "rank")
        v = {"n": len(d), "rank_ic": ic, "null_band": 1.96 / np.sqrt(len(d) - 1),
             "quintile_spread": float(top["excess"].mean() - d.loc[q == 0, "excess"].mean()),
             "brier": brier, "mse_expected_excess": mse,
             "top_quintile_net": float(top["net"].mean()) if top["net"].notna().any() else None,
             "top_quintile_net_excess": float(top["excess"].mean() - cost),
             "top5_net": float(top5["net"].mean()) if top5["net"].notna().any() else None}
        if down is not None:
            score = d["p_down"].to_numpy() if "p_down" in d else (1 - d["rank"]).to_numpy()
            v["downside_auc"] = _auc(score, down)
            if "p_down" in d:
                v["downside_brier"] = float(((d["p_down"] - down.astype(float)) ** 2).mean())
        row[mid] = v
    for mid, v in row.items():
        if isinstance(v, dict) and mid in pred["models"] and mid != "B0_no_skill":
            if b0_brier:
                v["brier_skill"] = 1 - v["brier"] / b0_brier
            if b0_mse:
                v["expected_excess_skill"] = 1 - v["mse_expected_excess"] / b0_mse
            if b0_down and "downside_brier" in v:
                v["downside_brier_skill"] = 1 - v["downside_brier"] / b0_down
    # Paired comparison on the SAME realised names (F02): the learner's IC and each baseline's IC are computed on
    # the names both scored, and only with adequate shared coverage.
    lrows = {r["isin"]: r["rank"] for r in (pred["models"].get(LEARNER_ID) or {}).get("rows") or []}
    if isinstance(row.get(LEARNER_ID), dict):
        paired = {}
        for b in PAIRED_BASELINES:
            brows = {r["isin"]: r["rank"] for r in (pred["models"].get(b) or {}).get("rows") or []}
            shared = [i for i in lrows if i in brows and i in ex]
            need = max(10, int(0.8 * min(len([i for i in lrows if i in ex]), len([i for i in brows if i in ex]))))
            if len(shared) >= need:
                yv = pd.Series({i: ex[i] for i in shared})
                paired[b] = {"n": len(shared),
                             "ic_learner": float(pd.Series({i: lrows[i] for i in shared}).corr(yv, method="spearman")),
                             "ic_baseline": float(pd.Series({i: brows[i] for i in shared}).corr(yv, method="spearman"))}
        row[LEARNER_ID]["paired"] = paired
    row["scoreable"] = all(b in row for b in PAIRED_BASELINES)
    return row


def _summarize(per: list[dict], models: list[str]) -> dict:
    out = {}
    for mid in models:
        if mid == "B0_no_skill":
            continue
        vals = [r[mid] for r in per if isinstance(r.get(mid), dict)]
        if not vals:
            continue
        ics = np.array([v["rank_ic"] for v in vals], dtype=float)

        def mean(k):
            xs = [v[k] for v in vals if v.get(k) is not None]
            return float(np.mean(xs)) if xs else None
        out[mid] = {"formations": len(vals), "mean_rank_ic": float(np.nanmean(ics)),
                    "ic_t": float(np.nanmean(ics) / (np.nanstd(ics, ddof=1) / np.sqrt(len(ics))))
                    if len(ics) > 2 and np.nanstd(ics, ddof=1) > 0 else None,
                    "mean_quintile_spread": mean("quintile_spread"), "mean_brier_skill": mean("brier_skill"),
                    "mean_expected_excess_skill": mean("expected_excess_skill"),
                    "mean_downside_auc": mean("downside_auc"), "mean_top_quintile_net": mean("top_quintile_net"),
                    "mean_top_quintile_net_excess": mean("top_quintile_net_excess"), "mean_top5_net": mean("top5_net"),
                    "positive_net_excess_share": float(np.mean([v["top_quintile_net_excess"] > 0 for v in vals]))}
    shares = [r["missing_outcome_share"] for r in per if r.get("missing_outcome_share") is not None]
    out["coverage"] = {"formations": len(per), "mean_missing_outcome_share": float(np.mean(shares)) if shares else None}
    return out


def _calibration(pairs: list) -> list[dict]:
    p = np.array([x[0] for x in pairs], dtype=float)
    y = np.array([x[1] for x in pairs], dtype=float)
    out = []
    for lo, hi in zip(CAL_BINS, CAL_BINS[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"bin": [lo, round(hi, 2)], "n": int(m.sum()), "mean_p": round(float(p[m].mean()), 4),
                        "observed": round(float(y[m].mean()), 4)})
    return out


def _frozen_vs_adaptive(scoreable: list[dict], need: int | None) -> tuple[dict, str]:
    paired = [r for r in scoreable if isinstance(r.get(LEARNER_ID), dict)
              and all(b in (r[LEARNER_ID].get("paired") or {}) for b in PAIRED_BASELINES)]
    comp = {"paired_formations": len(paired), "needed": need}
    if not need:
        return comp, "NOT_PRESPECIFIED"
    if len(paired) < need:
        return comp, "NO_ACTIVE_LEARNER" if not paired else "INSUFFICIENT"
    bounds = {}
    for b in PAIRED_BASELINES:
        diffs = np.array([r[LEARNER_ID]["paired"][b]["ic_learner"] - r[LEARNER_ID]["paired"][b]["ic_baseline"]
                          for r in paired], dtype=float)
        bounds[b] = {"mean_ic_difference": float(diffs.mean()), "lower_95": _block_bootstrap_lower(diffs)}
    comp["bounds"] = bounds
    ok = all(v["lower_95"] > 0 for v in bounds.values())
    return comp, "LEARNING_ADDS_INFORMATION" if ok else "NO_IMPROVEMENT"
