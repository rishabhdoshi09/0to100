"""Research candidates, spec v5: prospective experimental lanes for the four native-discovery leads (14 Dec 2026).

Native discovery cycle 1 (``docs/research/native_discovery_cycle1_2026-12-14.md``, development window only)
found four PROMISING leads under LORD++. They are LEADS, not evidence. Their earlier windows are consumed or
disclosed (prior-use audit, 13–14 Dec), so their test must be PROSPECTIVE: definitions and evaluation rules
frozen here, before any outcome of a session they predict exists.

| Lane | Primitive (``research.native_discovery.primitives``, frozen bytes) | Discovery IC | Role |
| --- | --- | --- | --- |
| N1 | ``max5_of_21``: mean of the 5 largest daily returns in 21 sessions | −0.046 | AVOID (score = −value) |
| N2 | ``overnight_mean_21``: mean close→next-open gap return over 21 sessions | −0.033 | AVOID (score = −value) |
| N3 | ``delivery_z_60``: z-score of delivery share against the prior 60 sessions | +0.035 | LONG |
| N4 | ``reversal_5``: minus the 5-session log return | +0.027 | LONG |

**Data availability (validated, not assumed).** The ledger reads the permitted Upstox collector series only
(``prospective-eod-upstox/1``). It has OHLC, so N1, N2 and N4 are computable. It has NO delivery data (removed
from its feature set), and automated NSE collection is not permitted (D2 covers held-archive research only),
so N3 is frozen here but records ``DATA_UNAVAILABLE`` every session. It can only become testable through a new,
separately registered spec on a validated, permitted delivery source. Nothing is ever imputed.

**Executable rule, identical for every lane and every baseline:** formed from session t's close and published
before 09:15 IST of t+1. Buy at the t+1 open in equal ₹10k slots; hold to the close of the 10th window
session (the collector's official exit close); no stops; 45.6 bp round trip (v3's cost: ₹10k statutory + DP
floor plus 4 bp a side). A book name with no usable outcome takes the formation's worst gross (never dropped).
Fills are the collector's bar-simulated next-open entries. ``NO_ENTRY`` means no fill and is counted.

**Comparisons, per lane and independently (never pooled):**
- B1, plain 12-1 momentum: the top 5 by the freeze's ``mom_12_1``, same rule and cost. The paired difference
  is a net difference because both books pay one full round trip per formation.
- Exposure-matched: book gross − cost − beta_book × basket gross (``beta_60`` from the freeze), as in v3.
- Equal-weight eligible basket: book gross − cost − basket gross.
- Information: the Spearman rank IC of the signed score against the outcome gross. The INCREMENTAL IC is the
  same after removing the score's linear dependence on the momentum rank (value beyond 12-1 momentum).
- AVOID lanes are also run as a momentum OVERLAY: B1 chosen only among names outside the signed score's
  worst quintile, paired against plain B1. The names the filter dropped are tracked against their replacements
  (missed winners vs correct exclusions).

**Decisions happen only at registered checkpoints** (12, 24, 36 and 48 non-overlapping formations, about 6 to
24 months). Each look uses a two-sided 2.5% block-bootstrap interval: a one-sided 1.25% bound, Bonferroni
across the four looks. Between checkpoints the status does not change, and the daily operational report never
moves it. Interim numbers are operational, not statistical confirmation. Power is low: at the discovery
effect sizes a lane may well finish INCONCLUSIVE after 48 formations, and that is a valid outcome.

**Authority: none.** A lane that passes is a recommendation for an owner-approved paper trial. It never
creates a BUY, never reaches the desk's validated recommendations, and never changes capital or limits.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.native_discovery import primitives as PR
from research.prospective import code_identity as ci
from research.prospective import shadow as base
from research.prospective import shadow_research as v3
from research.prospective import shadow_upstox as su

ENTRY = "research.prospective.shadow_research_v5"
HORIZON = 10
SPEC = {
    "schema": "research.prospective.shadow-research/5",
    "collector_schema": "prospective-eod-upstox/1",
    "first_session": "2026-12-15",
    "registered_note": "frozen 14 Dec 2026 before any outcome of a session on or after first_session exists",
    "horizon": HORIZON, "top_k": 5, "round_trip_cost": 0.00456, "min_coverage": 0.5, "avoid_quantile": 0.2,
    "slot_rupees": 10000,
    "primitives_sha256": "be889f080a1c2cfb4a49246dd0f765007cf31329adc995df40ec865427b8c520",
    "universe": "the collector's eligible names (20-session median turnover >= Rs 10 crore). Discovery used >= Rs 1 "
                "crore: a disclosed difference (larger, more liquid names only)",
    "executable_rule": "top 5 by the lane's signed score among eligible names with the score; buy at the next "
                       "session open in equal Rs 10k slots; hold to the close of the 10th window session (official "
                       "exit close); no stops; 45.6 bp round trip. Baselines use the identical rule and cost",
    "book_missing_outcome": v3.SPEC["book_missing_outcome"],
    "formations": "non-overlapping: a formation is scored only if it starts after the previous scored formation's "
                  "window ended; admissibility as v3 (chained freeze, on-time receipt, verified window)",
    "checkpoints": [12, 24, 36, 48],
    "look_alpha_two_sided": 0.025,
    "bootstrap": {"n_boot": 2000, "seed": 0},
    "comparisons": {
        "B1_mom_12_1": "paired: lane book gross minus the top 5 by mom_12_1 (same rule, same cost)",
        "exposure_matched": "book gross - cost - beta_book x basket gross (beta_60 from the freeze)",
        "equal_weight": "book gross - cost - basket gross",
        "rank_ic": "Spearman(signed score, outcome gross) over names with a usable outcome (>= 10)",
        "incremental_ic": "Spearman(residual of rank(signed score) on rank(mom_12_1), outcome gross)",
        "overlay": "AVOID lanes: top 5 by mom_12_1 among names outside the signed score's worst avoid_quantile, "
                   "paired against plain B1; dropped names tracked against their replacements",
    },
    "decision_rule": {
        "when": "only when the number of scored formations reaches a checkpoint; never between checkpoints",
        "REJECTED": "at a checkpoint: upper bound of the primary economic statistic < 0 OR upper bound of the mean "
                    "rank IC < 0",
        "PASSED_FOR_OWNER_REVIEW": "at a checkpoint >= 24: lower bounds > 0 for the primary economic statistic "
                                   "(a paired net difference vs B1 in both roles), the mean incremental IC and, "
                                   "for LONG lanes, the exposure-matched net excess",
        "INCONCLUSIVE": "after the last checkpoint with neither; the lane closes",
        "primary_economic_statistic": {"LONG": "paired net difference vs B1",
                                       "AVOID": "overlay paired net difference vs B1"},
        "interim": "COLLECTING before the first checkpoint; HELD_AT_<n> between checkpoints (last decision kept)",
    },
    "lanes": {
        "N1_max_avoid": {
            "primitive": "max5_of_21", "definition_hash": "901e34f934f1b761", "mechanism": "M-VOL-MAX",
            "direction": -1, "role": "AVOID", "data": "OHLC (Upstox): available",
            "discovery": {"rank_ic": -0.046, "se": 0.010, "p_two_sided": 9.6e-6, "lord_level": 3.1e-3,
                          "window": "development, outcomes <= 2024-10-31"},
            "prior_use": "no recorded prior look in 2024-11..2025-10; a separate frozen historical validation "
                         "(PR-2026-12-14-MAX5-VALIDATION) is independent of this prospective lane"},
        "N2_overnight_avoid": {
            "primitive": "overnight_mean_21", "definition_hash": "e561086061e77647", "mechanism": "M-MS-OVERNIGHT",
            "direction": -1, "role": "AVOID", "data": "OHLC (Upstox): available",
            "discovery": {"rank_ic": -0.033, "se": 0.008, "p_two_sided": 2.4e-5, "lord_level": 2.9e-4,
                          "window": "development, outcomes <= 2024-10-31"},
            "prior_use": "27-28 Nov Gauntlet overnight-vs-intraday formation looked at 2024-08..2025-10: validation "
                         "consumed, so prospective only"},
        "N3_delivery_long": {
            "primitive": "delivery_z_60", "definition_hash": "729bcb72ad6057ea", "mechanism": "M-MS-DELIVERY",
            "direction": 1, "role": "LONG",
            "data": "UNAVAILABLE: the Upstox series has no delivery data and automated NSE collection is not "
                    "permitted; testable only under a new spec on a validated permitted source",
            "discovery": {"rank_ic": 0.035, "se": 0.005, "p_two_sided": 1.9e-9, "lord_level": 5.0e-4,
                          "window": "development, outcomes <= 2024-10-31"},
            "prior_use": "27-28 Nov Gauntlet 3-session delivery participation looked at 2024-08..2025-10: "
                         "validation consumed, so prospective only"},
        "N4_reversal_long": {
            "primitive": "reversal_5", "definition_hash": "e3414f2ff4bca6a2", "mechanism": "M-RV-STR",
            "direction": 1, "role": "LONG", "data": "OHLC (Upstox): available",
            "discovery": {"rank_ic": 0.027, "se": 0.009, "p_two_sided": 0.002, "lord_level": 3.6e-3,
                          "window": "development, outcomes <= 2024-10-31"},
            "prior_use": "27-28 Nov Gauntlet 20-session liquid reversal looked at 2024-08..2025-10: validation "
                         "consumed, so prospective only"},
    },
    "authority": "none: a PASSED lane recommends an owner-approved paper trial; it never creates a BUY, never "
                 "enters validated recommendations, never changes capital or limits",
}
DATA_UNAVAILABLE = "DATA_UNAVAILABLE"


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return ci.sha256(ENTRY)


# ------------------------------------------------------------------- features --
def wide_frames(store_root: Path, session: str, isins: list[str]) -> dict:
    """The primitives' input frames (sessions x isin) from the collector's own pipeline, as of ``session``:
    ``ret``, ``gap_ret`` and ``intraday`` (status not OK -> NaN, as in ``primitives.load_panel``). No
    ``deliv_pct``: the Upstox series has none."""
    from research.panel import fullpanel as fp
    from research.prospective import collector as c
    from research.prospective import upstox_collector as X
    store = X.UpstoxStore(Path(store_root))
    d = date.fromisoformat(session)
    hist = [s for s in store.history_sessions() if s <= d][-(c.HISTORY_SESSIONS + 1):]
    if len(hist) < 30:
        return {}
    panel = X._panel(store, hist)
    r = fp.daily_returns(panel, store.actions(), store.adjacency_frame(hist))
    r = r.astype({"ret": "float64", "gap_ret": "float64", "intraday": "float64"})
    ok = r["status"].eq("OK")
    out = {}
    for col in ("ret", "gap_ret", "intraday"):
        out[col] = r.assign(v=r[col].where(ok)).pivot(index="date", columns="symbol", values="v") \
            .sort_index().reindex(columns=isins).astype("float64")
    return out


def lane_scores(freeze: dict, wide: dict) -> dict:
    """Signed score per lane (higher = better), or a status string. Coverage below min_coverage predicts nothing."""
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    need = max(SPEC["top_k"], int(SPEC["min_coverage"] * len(rows)))
    out = {}
    for lid, lane in SPEC["lanes"].items():
        name = lane["primitive"]
        if name == "delivery_z_60" and "deliv_pct" not in wide:
            out[lid] = DATA_UNAVAILABLE
            continue
        if not wide or "ret" not in wide or not len(wide["ret"]):
            out[lid] = "FEATURES_UNAVAILABLE"
            continue
        v = PR.compute(name, wide)
        s = (lane["direction"] * v.iloc[-1]).astype("float64")
        s = s[np.isfinite(s)]
        out[lid] = s if len(s) >= need else "FEATURES_UNAVAILABLE"
    return out


def _momentum(freeze: dict) -> pd.Series:
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    return pd.Series({r["isin"]: r["features"].get("mom_12_1") for r in rows}, dtype="float64").dropna()


def _top(score: pd.Series, k: int) -> list:
    """Top k, ties broken by ISIN (neutral, declared order)."""
    s = score.dropna()
    return list(pd.DataFrame({"s": s, "i": s.index}).sort_values(["s", "i"], ascending=[False, True])["i"][:k])


def predict(freeze: dict, freeze_sha: str, *, now: datetime, wide: dict, outcomes_present: list[int]) -> dict:
    scores = lane_scores(freeze, wide)
    mom = _momentum(freeze)
    k = SPEC["top_k"]
    lanes = {}
    for lid, s in scores.items():
        if isinstance(s, str):
            lanes[lid] = {"status": s, "scored": 0, "book": [], "rows": []}
            continue
        book = _top(s, k)
        entry = {"status": "PREDICTED", "scored": int(len(s)), "book": sorted(book),
                 "rows": [{"isin": i, "score": round(float(s[i]), 8)} for i in sorted(s.index)]}
        if SPEC["lanes"][lid]["role"] == "AVOID":
            cut = s.quantile(SPEC["avoid_quantile"])
            avoided = sorted(s.index[s <= cut])
            entry["avoided"] = avoided
            entry["overlay_book"] = sorted(_top(mom.drop(index=avoided, errors="ignore"), k))
        lanes[lid] = entry
    return {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
            "environment": ci.environment(), "freeze_session": freeze["session"], "freeze_sha256": freeze_sha,
            "computed_at": now.isoformat(), "features_as_of": freeze.get("committed_at"),
            "outcomes_present_at_prediction": sorted(outcomes_present),
            "eligible": sum(1 for r in freeze["rows"] if r.get("eligible")),
            "baseline_book_B1": sorted(_top(mom, k)), "lanes": lanes}


def run(collector_root, out_root, *, store_root=None, now: datetime | None = None) -> dict:
    """Predict every not-yet-predicted freeze on or after ``first_session``. Registration (SPEC.json with the
    spec and code identity) happens at the first prediction, which must precede any outcome of its session."""
    croot, oroot = Path(collector_root), Path(out_root)
    sroot = Path(store_root) if store_root is not None else croot
    if base._inside(oroot, croot) or base._inside(croot, oroot) or base._inside(oroot, sroot):
        raise ValueError("the research ledger must live outside the collector root")
    cfg = json.loads((croot / "CONFIG.json").read_bytes())
    if cfg.get("schema") != SPEC["collector_schema"]:
        raise ValueError("this ledger reads the Upstox series only; the series are never pooled")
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
        eligible = [r["isin"] for r in freeze["rows"] if r.get("eligible")]
        pred = predict(freeze, hashlib.sha256(raw).hexdigest(), now=clock(),
                       wide=wide_frames(sroot, session, eligible), outcomes_present=present)
        if not registered:
            if present:
                raise ValueError(f"registration refused: an outcome of {session} already exists")
            for d in (pdir, rdir):
                d.mkdir(parents=True, exist_ok=True)
            spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
                                             "code_closure": ci.closure(ENTRY), "environment": ci.environment(),
                                             "registered_at": clock().isoformat(), "first_prediction": session},
                                            indent=1, sort_keys=True))
            registered = True
        text = json.dumps(pred, sort_keys=True)
        base._write_once(pdir, f"{session}.json", text)
        base._write_once(rdir, f"{session}.json", json.dumps({"session": session, "prediction_sha256":
                                                              hashlib.sha256(text.encode()).hexdigest(),
                                                              "published_at": clock().isoformat()}, sort_keys=True))
        report["written"].append(session)
        report["statuses"][session] = {lid: m["status"] for lid, m in pred["lanes"].items()}
    return report


# ------------------------------------------------------------------ evaluate --
def _spearman(a, b) -> float | None:
    if len(a) < 10:
        return None
    v = pd.Series(a, dtype="float64").corr(pd.Series(b, dtype="float64"), method="spearman")
    return float(v) if np.isfinite(v) else None


def _incremental_ic(score: pd.Series, mom: pd.Series, gross: dict) -> float | None:
    names = [i for i in score.index if i in gross and i in mom.index]
    if len(names) < 10:
        return None
    rs, rm = score[names].rank().to_numpy(), mom[names].rank().to_numpy()
    X = np.column_stack([np.ones(len(rm)), rm])
    resid = rs - X @ np.linalg.lstsq(X, rs, rcond=None)[0]
    return _spearman(resid, [gross[i] for i in names])


def _formation(pred: dict, lid: str, res: dict, freeze: dict) -> dict | None:
    """One lane's measured formation, or None when the outcome cannot score it (no basket, < 10 outcomes)."""
    m = pred["lanes"][lid]
    gross = {r["isin"]: r["gross"] for r in res["rows"] if r.get("gross") is not None}
    basket = res.get("basket_gross")
    if basket is None or len(gross) < 10:
        return None
    worst = min(gross.values())
    cost = SPEC["round_trip_cost"]
    feats = pd.DataFrame({r["isin"]: r["features"] for r in freeze["rows"] if r.get("eligible")}).T \
        .apply(pd.to_numeric, errors="coerce")
    book = list(m["book"])
    g, missing = v3._book_gross(book, gross, worst)
    b1 = list(pred["baseline_book_B1"])
    g_b1, _ = v3._book_gross(b1, gross, worst)
    beta = float(feats["beta_60"].reindex(book).mean()) if "beta_60" in feats else float("nan")
    status = {r["isin"]: r.get("status") for r in res["rows"]}
    score = pd.Series({r["isin"]: r["score"] for r in m["rows"]}, dtype="float64")
    mom = _momentum(freeze)
    common = [i for i in score.index if i in gross]
    out = {"session": pred["freeze_session"], "window": res["window"], "book_gross": g,
           "book_net": g - cost, "book_missing_outcome": missing,
           "fills": {"filled": sum(1 for i in book if status.get(i) not in (None, "NO_ENTRY")),
                     "no_entry": sum(1 for i in book if status.get(i) == "NO_ENTRY"), "book": len(book)},
           "b1_gross": g_b1, "b1_net": g_b1 - cost, "basket_gross": basket, "book_beta": beta,
           "vs_b1_net": g - g_b1, "equal_weight_net_excess": g - cost - basket,
           "exposure_matched_net_excess": (g - cost - beta * basket) if np.isfinite(beta) else None,
           "rank_ic": _spearman([score[i] for i in common], [gross[i] for i in common]),
           "incremental_ic": _incremental_ic(score, mom, gross)}
    if "overlay_book" in m:
        ov = list(m["overlay_book"])
        g_ov, _ = v3._book_gross(ov, gross, worst)
        dropped = [i for i in b1 if i not in ov]
        added = [i for i in ov if i not in b1]
        out["overlay"] = {"gross": g_ov, "net": g_ov - cost, "vs_b1_net": g_ov - g_b1,
                          "dropped": len(dropped), "dropped_mean_gross":
                              float(np.mean([gross.get(i, worst) for i in dropped])) if dropped else None,
                          "replacement_mean_gross":
                              float(np.mean([gross.get(i, worst) for i in added])) if added else None,
                          "avoided_n": len(m.get("avoided") or []),
                          "avoided_mean_gross": float(np.mean([gross[i] for i in m.get("avoided") or []
                                                               if i in gross]))
                          if any(i in gross for i in m.get("avoided") or []) else None}
    return out


def _ci(x) -> dict:
    from research import harness
    a = np.array([v for v in x if v is not None], dtype=float)
    if len(a) < 4:
        return {"n": int(len(a)), "mean": float(a.mean()) if len(a) else None}
    r = harness.block_bootstrap_mean_ci(a, n_boot=SPEC["bootstrap"]["n_boot"], seed=SPEC["bootstrap"]["seed"],
                                        alpha=SPEC["look_alpha_two_sided"])
    return {"n": int(len(a)), "mean": float(a.mean()), "ci_lower": r.get("ci_lower"), "ci_upper": r.get("ci_upper")}


def decide(role: str, per: list[dict]) -> tuple[str, dict]:
    """The registered rule, applied only at checkpoints, on the first ``checkpoint`` formations only."""
    n = len(per)
    reached = [c for c in SPEC["checkpoints"] if c <= n]
    if not reached:
        return "COLLECTING", {}
    looks = {}
    for c in reached:
        sub = per[:c]
        primary = _ci([(r["overlay"]["vs_b1_net"] if role == "AVOID" else r["vs_b1_net"]) for r in sub])
        ic, inc = _ci([r["rank_ic"] for r in sub]), _ci([r["incremental_ic"] for r in sub])
        vs_b1, em = _ci([r["vs_b1_net"] for r in sub]), _ci([r["exposure_matched_net_excess"] for r in sub])
        look = {"primary": primary, "rank_ic": ic, "incremental_ic": inc, "vs_b1": vs_b1, "exposure_matched": em}
        looks[c] = look
        up = lambda d: d.get("ci_upper")                                        # noqa: E731
        lo = lambda d: d.get("ci_lower")                                        # noqa: E731
        if (up(primary) is not None and up(primary) < 0) or (up(ic) is not None and up(ic) < 0):
            return f"REJECTED_AT_{c}", looks
        need = [primary, inc] + ([em] if role == "LONG" else [])
        if c >= 24 and all((lo(d) or 0) > 0 for d in need):
            return f"PASSED_FOR_OWNER_REVIEW_AT_{c} (no authority)", looks
    last = reached[-1]
    if last == SPEC["checkpoints"][-1]:
        return "INCONCLUSIVE (closed)", looks
    return f"HELD_AT_{last}", looks


def _scored(croot: Path, oroot: Path, lid: str, h: int) -> tuple[list, dict]:
    reg = json.loads((oroot / "SPEC.json").read_text())
    rehearsal = su._rehearsal(croot)
    per, last_end = [], ""
    skipped = {"unavailable": 0, "immature": 0, "inadmissible": 0, "overlap": 0, "rehearsal": 0,
               "foreign_spec_or_code": 0, "no_basket": 0}
    for pf in sorted((oroot / "predictions").glob("*.json")):
        pred = json.loads(pf.read_text())
        if pred.get("spec_sha256") != reg["spec_sha256"] or pred.get("code_sha256") != reg["code_sha256"]:
            skipped["foreign_spec_or_code"] += 1
            continue
        if pred["lanes"].get(lid, {}).get("status") != "PREDICTED":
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
        freeze = json.loads((croot / "freezes" / f"{session}.json").read_bytes())
        row = _formation(pred, lid, res, freeze)
        if row is None:
            skipped["no_basket"] += 1
            continue
        last_end = res["window"][-1]
        per.append(row)
    return per, skipped


def _curve(nets: list[float]) -> dict:
    """Compounded equity over non-overlapping formations and its maximum drawdown (fraction of the peak)."""
    if not nets:
        return {"formations": 0, "cumulative_net": None, "max_drawdown": None}
    eq = np.cumprod(1 + np.array(nets, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return {"formations": len(nets), "cumulative_net": float(eq[-1] - 1),
            "max_drawdown": float(np.max(1 - eq / peak))}


def evaluate(collector_root, out_root) -> dict:
    """Every lane, its registered status, and the operational curves (book, B1, overlay). No authority."""
    croot, oroot = Path(collector_root), Path(out_root)
    reg = json.loads((oroot / "SPEC.json").read_text())
    if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
        raise ValueError("evaluate under the registered spec and code only")
    out = {"spec_sha256": spec_sha256(), "authority": SPEC["authority"], "lanes": {}}
    for lid, lane in SPEC["lanes"].items():
        per, skipped = _scored(croot, oroot, lid, HORIZON)
        status, looks = decide(lane["role"], per)
        curves = {"book": _curve([r["book_net"] for r in per]), "B1_mom_12_1": _curve([r["b1_net"] for r in per])}
        if lane["role"] == "AVOID":
            curves["overlay"] = _curve([r["overlay"]["net"] for r in per])
        out["lanes"][lid] = {"role": lane["role"], "primitive": lane["primitive"], "status": status,
                             "checkpoint_looks": looks, "formations": per, "skipped": skipped, "curves": curves}
    return out


# -------------------------------------------------------------- daily report --
def daily_report(collector_root, out_root, *, today: str | None = None) -> dict:
    """Operational, per session: opportunities, books, avoided names, simulated fills, interim returns and
    drawdown. NOT statistical confirmation: the status shown is the registered one, which moves only at
    checkpoints."""
    croot, oroot = Path(collector_root), Path(out_root)
    if not (oroot / "SPEC.json").exists():
        return {"schema": SPEC["schema"] + "/daily-report", "status": "NOT_REGISTERED",
                "note": "no prediction has been made yet; registration happens at the first on-time prediction"}
    preds = sorted((oroot / "predictions").glob("*.json"))
    latest = json.loads(preds[-1].read_text()) if preds else None
    ev = evaluate(croot, oroot)
    lanes = {}
    for lid, lane in SPEC["lanes"].items():
        e = ev["lanes"][lid]
        today_lane = (latest or {}).get("lanes", {}).get(lid, {})
        fills = {"filled": 0, "no_entry": 0, "book": 0}
        for pf in preds[-5:]:                                     # the last five predictions' next-open fills
            p = json.loads(pf.read_text())
            h1 = croot / "outcomes" / p["freeze_session"] / "h01.json"
            if p["lanes"].get(lid, {}).get("status") == "PREDICTED" and h1.exists():
                st = {r["isin"]: r.get("status") for r in json.loads(h1.read_text())["rows"]}
                for i in p["lanes"][lid]["book"]:
                    fills["book"] += 1
                    if st.get(i) == "NO_ENTRY":
                        fills["no_entry"] += 1
                    elif st.get(i) is not None:
                        fills["filled"] += 1
        per = e["formations"]
        lanes[lid] = {
            "role": lane["role"], "status_registered": e["status"],
            "today": {"session": (latest or {}).get("freeze_session"), "prediction": today_lane.get("status"),
                      "eligible": (latest or {}).get("eligible"), "scored": today_lane.get("scored", 0),
                      "book_size": len(today_lane.get("book") or []),
                      "avoided": len(today_lane.get("avoided") or []) if lane["role"] == "AVOID" else None},
            "recent_fills_next_open": fills,
            "interim": {"scored_formations": len(per), "skipped": e["skipped"], "curves": e["curves"],
                        "mean_vs_b1_net": float(np.mean([r["vs_b1_net"] for r in per])) if per else None,
                        "mean_rank_ic": float(np.mean([r["rank_ic"] for r in per if r["rank_ic"] is not None]))
                        if any(r["rank_ic"] is not None for r in per) else None,
                        "mean_incremental_ic": float(np.mean([r["incremental_ic"] for r in per
                                                              if r["incremental_ic"] is not None]))
                        if any(r["incremental_ic"] is not None for r in per) else None,
                        "overlay_dropped_vs_replacement": [
                            {"session": r["session"], "dropped_mean_gross": r["overlay"]["dropped_mean_gross"],
                             "replacement_mean_gross": r["overlay"]["replacement_mean_gross"]}
                            for r in per if "overlay" in r and r["overlay"]["dropped"]]},
        }
    rep = {"schema": SPEC["schema"] + "/daily-report", "spec_sha256": spec_sha256(),
           "as_of": today or datetime.now(timezone.utc).date().isoformat(),
           "label": "OPERATIONAL INTERIM RESULTS - not statistical confirmation; statuses change only at the "
                    "registered checkpoints (12, 24, 36, 48 formations); no authority",
           "lanes": lanes}
    from core.atomic_io import atomic_write_text
    (oroot / "reports").mkdir(exist_ok=True)
    atomic_write_text(oroot / "reports" / f"{rep['as_of']}.json", json.dumps(rep, indent=1, sort_keys=True,
                                                                             default=str))
    return rep


# ------------------------------------------------------------------- learning --
def learn(evaluation: dict, discovery_root) -> list[dict]:
    """Feed checkpoint verdicts (only REJECTED / PASSED / INCONCLUSIVE-closed) back to native discovery: the
    mechanism posterior (``native_discovery.learning``) and a Scientific Memory record. Idempotent per
    (lane, checkpoint). Interim statuses (COLLECTING, HELD) teach nothing and are never recorded."""
    from research import scientific_memory as SM
    from research.native_discovery import catalogue as CAT
    from research.native_discovery.learning import Learner
    learner = Learner(Path(discovery_root) / "mechanisms.json", CAT.priors(CAT.load()))
    done = []
    for lid, e in evaluation["lanes"].items():
        status = e["status"]
        if not (status.startswith("REJECTED") or status.startswith("PASSED") or status.startswith("INCONCLUSIVE")):
            continue
        lane = SPEC["lanes"][lid]
        test_id = f"prospective-v5:{spec_sha256()[:12]}:{lid}:{status.split(' ')[0]}"
        learner.record(lane["mechanism"], test_id, status.startswith("PASSED"))
        statement = (f"{lane['primitive']} ({lane['mechanism']}), prospective lane {lid}: {status} on "
                     f"{len(e['formations'])} non-overlapping 10-session formations")
        if status.startswith("PASSED"):
            SM.record_belief(statement, f"prospective:{lane['primitive']}:h{HORIZON}", status=SM.WATCH,
                             confidence="MEDIUM", hypothesis_id=test_id, drift_status="",
                             notes="passed its registered prospective rule; owner review for a paper trial only")
        else:
            SM.record_negative(statement, f"prospective:{lane['primitive']}:h{HORIZON}", hypothesis_id=test_id,
                               notes=f"prospective v5 verdict {status}")
        done.append({"lane": lid, "test_id": test_id, "status": status})
    learner.save()
    return done


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.shadow_research_v5")
    ap.add_argument("cmd", choices=("run", "evaluate", "daily-report", "learn"))
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--store-root", default=None, help="the real collector root when --collector-root is a view")
    ap.add_argument("--discovery-root", default=None, help="native discovery state root (learn only)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = run(a.collector_root, a.out_root, store_root=a.store_root)
    elif a.cmd == "evaluate":
        out = evaluate(a.collector_root, a.out_root)
    elif a.cmd == "daily-report":
        out = daily_report(a.collector_root, a.out_root)
    else:
        if not a.discovery_root:
            raise SystemExit("learn needs --discovery-root")
        out = learn(evaluate(a.collector_root, a.out_root), a.discovery_root)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
