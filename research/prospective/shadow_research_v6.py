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

ENTRY = "research.prospective.shadow_research_v6"
HORIZON = 10
SPEC = {
    "schema": "research.prospective.shadow-research/6",
    "collector_schema": "prospective-eod-upstox/1",
    "first_session": "2026-12-18",
    "registered_note": "frozen 18 Dec 2026 before any outcome of a session on or after first_session exists",
    "delivery_root": "/Users/apple/QuantTermResearch/delivery-forward",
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
        "D1_delivery_long": {
            "kind": "primitive", "primitive": "delivery_z_60", "definition_hash": "729bcb72ad6057ea",
            "mechanism": "M-MS-DELIVERY", "direction": 1, "role": "LONG", "universe": "delivery",
            "input_lag_sessions": 1,
            "data": "DalalOS delivery % (forward feed, top 200 by liquidity; 60-session warm-up seeded from the same "
                    "source); the score at session t uses delivery through t-1 only (certainly published before the "
                    "prediction): a disclosed variant of the discovery's same-day definition",
            "discovery": {"rank_ic": 0.035, "se": 0.005, "window": "development, outcomes <= 2024-10-31"},
            "prior_use": "validation consumed by the Gauntlet (2024-08..2025-10); historical confirmation on "
                         "2017-04..2019-07 is PR-2026-12-18-DELIV60-LEGACY (separate, never pooled)"},
        "X1_gp_delivery_avoid": {
            "kind": "expr", "expr": "ratio(ts_std(logvol, 21), deliv)", "mechanism": "X-GP", "direction": -1,
            "role": "AVOID", "universe": "delivery", "input_lag_sessions": 1,
            "data": "Upstox volume and DalalOS delivery % (lagged one session, as D1)",
            "discovery": {"rank_ic": -0.048, "se": 0.009, "p_two_sided": 8e-6, "lord_level": 0.004,
                          "window": "native expression search seed 7, part B 2023-01..2024-10",
                          "hypothesis_id": "83fbd224adb4aa0e"},
            "prior_use": "its validation-window confirmation was refused (variant of delivery and MAX looks on a "
                         "consumed window): forward data is its only admissible confirmation route"},
        "M1_nse_momentum_score_long": {
            "kind": "nse_momentum", "mechanism": "M-MO-XS", "direction": 1, "role": "LONG", "universe": "eligible",
            "definition": "NSE Nifty200 Momentum 30 style score: z(6-month return / annualised 1-year volatility) and "
                          "z(12-month return / annualised 1-year volatility), averaged; 126 and 252 sessions of log "
                          "returns, volatility from 252 daily log returns; z across the lane's eligible names",
            "data": "Upstox OHLC: available",
            "discovery": {"source": "NSE Indices methodology (published index rule), not a QuantTerm discovery"},
            "prior_use": "the momentum family is consumed historically (IIMA lead, E3, XS8; Momentum30 index "
                         "post-launch alpha 0.00%/month); this lane is a forward benchmark against plain 12-1 (B1)"},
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
def delivery_frame(session: str, sym_by_isin: dict, root: Path | None = None) -> pd.DataFrame:
    """DalalOS delivery % (sessions x isin) from the forward feed's accepted session files and the warm-up seed,
    through ``session``. Missing values stay NaN (never imputed)."""
    import json as _json
    root = Path(root or SPEC["delivery_root"])
    isin_by_sym = {str(s).upper(): i for i, s in sym_by_isin.items()}
    vals = {}
    for f in sorted((root / "seed" / "rows").glob("*.json")):
        d = _json.loads(f.read_text())
        i = isin_by_sym.get(str(d.get("symbol", "")).upper())
        for r in d.get("rows") or []:
            if i and r.get("series") == "EQ" and r.get("deliv_pct") is not None and str(r["trade_date"])[:10] <= session:
                vals[(str(r["trade_date"])[:10], i)] = float(r["deliv_pct"])
    for f in sorted((root / "sessions").glob("*.json")):
        if f.stem > session:
            continue
        d = _json.loads(f.read_text())
        for sym, r in (d.get("rows") or {}).items():
            i = isin_by_sym.get(str(sym).upper())
            if i and r.get("deliv_pct") is not None:
                vals[(f.stem, i)] = float(r["deliv_pct"])            # the accepted forward value wins
    if not vals:
        return pd.DataFrame()
    ser = pd.Series(vals)
    ser.index = pd.MultiIndex.from_tuples(ser.index, names=["date", "isin"])
    out = ser.unstack("isin")
    out.index = pd.to_datetime(out.index)
    return out.sort_index().astype("float64")


def wide_frames(store_root: Path, session: str, isins: list[str], sym_by_isin: dict | None = None) -> dict:
    """The lanes' input frames (sessions x isin) as of ``session``: ``ret``, ``gap_ret``, ``intraday``, ``volume``
    from the collector's own pipeline (status not OK -> NaN) and ``deliv_pct`` from DalalOS (``delivery_frame``)."""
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
    vol = panel.pivot(index="date", columns="symbol", values="volume").sort_index()
    vol.index = pd.to_datetime(vol.index)
    out["volume"] = vol.reindex(index=pd.to_datetime(out["ret"].index), columns=isins).astype("float64")
    out["volume"].index = out["ret"].index
    if sym_by_isin:
        dl = delivery_frame(session, sym_by_isin)
        if len(dl):
            dl = dl.reindex(index=pd.to_datetime(out["ret"].index), columns=isins)
            dl.index = out["ret"].index
            out["deliv_pct"] = dl
    return out


def nse_momentum_score(ret: pd.DataFrame) -> pd.Series:
    """The NSE Momentum 30 style score at the last row (see SPEC lane M1)."""
    lr = np.log1p(ret)
    r6, r12 = lr.iloc[-126:].sum(min_count=110), lr.iloc[-252:].sum(min_count=220)
    sigma = lr.iloc[-252:].std(ddof=1) * np.sqrt(252)
    a, b = (r6 / sigma).replace([np.inf, -np.inf], np.nan), (r12 / sigma).replace([np.inf, -np.inf], np.nan)
    z = lambda x: (x - x.mean()) / x.std(ddof=1)
    return ((z(a) + z(b)) / 2.0).dropna()


def _lagged(wide: dict, lag: int) -> dict:
    return {k: (v.shift(lag) if isinstance(v, pd.DataFrame) else v) for k, v in wide.items()}


def lane_scores(freeze: dict, wide: dict) -> dict:
    """Signed score per lane (higher = better), or a status string. Coverage below min_coverage of the lane's universe
    (all eligible names, or the eligible names with DalalOS delivery) predicts nothing."""
    from research.native_discovery import search as SR
    rows = [r for r in freeze["rows"] if r.get("eligible")]
    out = {}
    for lid, lane in SPEC["lanes"].items():
        if not wide or "ret" not in wide or not len(wide["ret"]):
            out[lid] = "FEATURES_UNAVAILABLE"
            continue
        base = len(rows)
        if lane["universe"] == "delivery":
            if "deliv_pct" not in wide:
                out[lid] = DATA_UNAVAILABLE
                continue
            have = wide["deliv_pct"].iloc[-61:].notna().any()
            base = int(sum(1 for r in rows if have.get(r["isin"], False)))
        need = max(SPEC["top_k"], int(SPEC["min_coverage"] * base))
        w = _lagged(wide, int(lane.get("input_lag_sessions") or 0))
        if lane["kind"] == "primitive":
            v = PR.compute(lane["primitive"], w).iloc[-1]
        elif lane["kind"] == "expr":
            v = SR.evaluate(SR.parse(lane["expr"]), SR.grammar_inputs(w)).iloc[-1]
        else:
            v = nse_momentum_score(w["ret"])
        s = (lane["direction"] * v).astype("float64")
        s = s[np.isfinite(s)]
        out[lid] = s if len(s) >= need and base >= SPEC["top_k"] else "FEATURES_UNAVAILABLE"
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
                       wide=wide_frames(sroot, session, eligible,
                                        {r["isin"]: r["symbol"] for r in freeze["rows"] if r.get("eligible")}),
                       outcomes_present=present)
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
    if len(b1) < SPEC["top_k"]:
        return None                       # no plain-momentum comparison possible (12-1 history too short)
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
            skipped["no_basket"] += 1               # no basket, < 10 outcomes, or no momentum benchmark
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
REPORT_LABEL = ("OPERATIONAL INTERIM RESULTS - experimental shadow research, not statistical confirmation and not a "
                "recommendation. Statuses change only at the registered checkpoints (12, 24, 36, 48 formations). "
                "No authority: nothing here is a BUY, a validated recommendation or an allocation")


def _lane_reason(lane: dict, raw: float, rank: int, n: int) -> str:
    what = {"max5_of_21": "mean of the 5 largest daily returns in 21 sessions",
            "overnight_mean_21": "mean overnight (close to next open) return over 21 sessions",
            "delivery_z_60": "delivery-share z-score vs the prior 60 sessions",
            "reversal_5": "minus the 5-session log return"}[lane["primitive"]]
    side = "lowest" if lane["direction"] < 0 else "highest"
    return (f"{lane['primitive']} = {raw:+.4f} ({what}); rank {rank} of {n} by the signed score, i.e. among the 5 "
            f"{side} values of the eligible names")


def _ops_chain(preds: list[dict], lid: str, sessions: list[str]) -> list[dict]:
    """The operational formation chain: same non-overlap rule as the evaluation (a new formation starts only after
    the previous one's 10-session window has ended), built from predictions and the store's session calendar."""
    chain, last_end = [], ""
    for p in preds:
        s = p["freeze_session"]
        if p["lanes"].get(lid, {}).get("status") != "PREDICTED" or s <= last_end:
            continue
        after = [x for x in sessions if x > s][:HORIZON]
        end = after[-1] if len(after) == HORIZON else "9999-12-31"
        chain.append({"prediction": p, "window": after, "complete": len(after) == HORIZON})
        last_end = end
    return chain


def _marks(wide: dict, names: list, entry: str) -> dict:
    """Corporate-action-aware gross return to date from the entry OPEN: (1 + intraday on the entry session) x
    product of (1 + ret) afterwards, from the collector's own return pipeline. None when unknown."""
    out = {}
    if not wide or "ret" not in wide or pd.Timestamp(entry) not in wide["ret"].index:
        return {i: None for i in names}
    ret, intra = wide["ret"], wide["intraday"]
    e = pd.Timestamp(entry)
    for i in names:
        if i not in ret.columns or not np.isfinite(intra.loc[e, i]):
            out[i] = None
            continue
        path = ret.loc[ret.index > e, i]
        out[i] = None if path.isna().any() else float((1 + intra.loc[e, i]) * float((1 + path).prod()) - 1)
    return out


def _rupees(gross: float | None, slots: int) -> float | None:
    if gross is None:
        return None
    return round(slots * SPEC["slot_rupees"] * (gross - SPEC["round_trip_cost"]), 2)


def session_calendar(store_root) -> list[str]:
    """The collector's receipted sessions (the calendar the formation windows are counted on)."""
    from research.prospective import upstox_collector as X
    return [str(s) for s in X.UpstoxStore(Path(store_root)).sessions()]


def daily_report(collector_root, out_root, *, store_root=None, today: str | None = None) -> dict:
    """Operational daily report (private, host only): per lane, today's picks with names and selection reasoning,
    the avoid filter's drops, the open formation's next-open entry prices, fills, refusals and marks, completed
    formations with Rs P&L on Rs 10k slots, and the comparisons against plain 12-1 momentum, the eligible basket
    and the beta-matched basket. Interim, never confirmation; the registered status moves only at checkpoints."""
    from research.prospective import upstox_collector as X
    croot, oroot = Path(collector_root), Path(out_root)
    sroot = Path(store_root) if store_root is not None else croot
    if not (oroot / "SPEC.json").exists():
        return {"schema": SPEC["schema"] + "/daily-report", "status": "NOT_REGISTERED",
                "note": "no prediction has been made yet; registration happens at the first on-time prediction"}
    preds = [json.loads(p.read_text()) for p in sorted((oroot / "predictions").glob("*.json"))]
    latest = preds[-1] if preds else None
    ev = evaluate(croot, oroot)
    store = X.UpstoxStore(sroot)
    sessions = session_calendar(sroot)
    last_session = sessions[-1] if sessions else None
    freezes = {}

    def freeze_of(s):
        if s not in freezes:
            freezes[s] = json.loads((croot / "freezes" / f"{s}.json").read_bytes())
        return freezes[s]

    def symbols(s):
        return {r["isin"]: r.get("symbol") or r["isin"] for r in freeze_of(s)["rows"]}

    def entry_opens(entry):
        try:
            b = store.bars(date.fromisoformat(entry))
            return {r.isin: float(r.open) for r in b.itertuples() if pd.notna(r.open)}
        except (OSError, KeyError, ValueError):          # no bars for that session yet
            return {}

    lanes = {}
    for lid, lane in SPEC["lanes"].items():
        e = ev["lanes"][lid]
        rep = {"role": lane["role"], "primitive": lane["primitive"], "data": lane["data"],
               "status_registered": e["status"]}
        # -- today's prediction: names and reasoning
        if latest is not None:
            m = latest["lanes"].get(lid, {})
            s = latest["freeze_session"]
            today_rep = {"session": s, "enter_at": "next session open", "prediction": m.get("status"),
                         "eligible": latest.get("eligible"), "scored": m.get("scored", 0)}
            if m.get("status") == "PREDICTED":
                sym = symbols(s)
                score = pd.Series({r["isin"]: r["score"] for r in m["rows"]}, dtype="float64")
                order = _top(score, len(score))
                rank = {i: k + 1 for k, i in enumerate(order)}
                mom = _momentum(freeze_of(s))
                mom_pct = (mom.rank(pct=True) * 100).round(1)
                today_rep["picks"] = [{"symbol": sym.get(i, i), "isin": i,
                                       "value": round(lane["direction"] * float(score[i]), 6),
                                       "rank": rank[i], "of": len(score),
                                       "momentum_percentile": float(mom_pct.get(i, np.nan)) if i in mom_pct else None,
                                       "reason": _lane_reason(lane, lane["direction"] * float(score[i]), rank[i],
                                                              len(score))}
                                      for i in sorted(m["book"], key=lambda x: rank[x])]
                b1 = list(latest["baseline_book_B1"])
                if len(b1) < SPEC["top_k"]:
                    today_rep["benchmark_note"] = ("plain 12-1 momentum unavailable: too few names with 12-1 "
                                                   "history; this formation cannot be compared or scored")
                today_rep["benchmark_B1_mom_12_1"] = [{"symbol": sym.get(i, i), "isin": i,
                                                       "mom_12_1": float(mom[i]) if i in mom else None} for i in b1]
                if lane["role"] == "AVOID":
                    cut = score.quantile(SPEC["avoid_quantile"])
                    avoided = set(m.get("avoided") or [])
                    today_rep["overlay"] = {
                        "rule": f"plain 12-1 momentum top 5 among names outside the worst "
                                f"{int(SPEC['avoid_quantile'] * 100)}% by the signed score "
                                f"({lane['primitive']} above {lane['direction'] * cut:+.4f} is avoided)",
                        "avoided_count": len(avoided),
                        "book": [sym.get(i, i) for i in m["overlay_book"]],
                        "dropped_from_momentum": [{"symbol": sym.get(i, i), "isin": i,
                                                   "value": round(lane["direction"] * float(score[i]), 6),
                                                   "reason": f"{lane['primitive']} {lane['direction'] * float(score[i]):+.4f}"
                                                             f" is in the avoided worst quintile"}
                                                  for i in b1 if i in avoided],
                        "added_instead": [sym.get(i, i) for i in m["overlay_book"] if i not in b1]}
            else:
                today_rep["reason"] = (lane["data"] if m.get("status") == DATA_UNAVAILABLE else
                                       "fewer than half the eligible names have the feature: nothing predicted, "
                                       "nothing imputed")
            rep["today"] = today_rep
        # -- the operational chain: the open formation and completed ones
        chain = _ops_chain(preds, lid, sessions)
        open_f, done = [], []
        for f in chain:
            p, s = f["prediction"], f["prediction"]["freeze_session"]
            sym = symbols(s)
            m = p["lanes"][lid]
            books = {"lane": list(m["book"]), "B1_mom_12_1": list(p["baseline_book_B1"])}
            if "overlay_book" in m:
                books["overlay"] = list(m["overlay_book"])
            entry = f["window"][0] if f["window"] else None
            opens = entry_opens(entry) if entry else {}
            h1f = croot / "outcomes" / s / "h01.json"
            h1 = {r["isin"]: r.get("status") for r in json.loads(h1f.read_text())["rows"]} if h1f.exists() else {}
            positions = []
            for i in books["lane"]:
                st = h1.get(i) or ("PENDING_ENTRY" if entry is None or entry not in sessions else "AWAITING_CONFIRMATION")
                positions.append({"symbol": sym.get(i, i), "isin": i, "entry_session": entry,
                                  "simulated_entry_price": opens.get(i), "fill": "FILLED" if st == "OK" else st})
            hf = croot / "outcomes" / s / f"h{HORIZON:02d}.json"
            if f["complete"] and hf.exists():
                res = json.loads(hf.read_text())
                gross = {r["isin"]: r.get("gross") for r in res["rows"]}
                stat = {r["isin"]: r.get("status") for r in res["rows"]}
                for pos in positions:
                    g = gross.get(pos["isin"])
                    pos.update({"exit_status": stat.get(pos["isin"]), "gross": g,
                                "net_rupees": _rupees(g, 1) if g is not None else None,
                                "refusal": None if stat.get(pos["isin"]) == "OK" else
                                "no usable outcome: scored at the formation's worst gross (registered rule)"})
                row = next((r for r in e["formations"] if r["session"] == s), None)
                done.append({"formed": s, "window": [f["window"][0], f["window"][-1]], "positions": positions,
                             "scored_in_evaluation": row is not None,
                             **({"book_net_pct": round(100 * row["book_net"], 3),
                                 "book_net_rupees": _rupees(row["book_gross"], len(books["lane"])),
                                 "B1_net_pct": round(100 * row["b1_net"], 3),
                                 "vs_B1_pct": round(100 * row["vs_b1_net"], 3),
                                 "vs_basket_pct": round(100 * row["equal_weight_net_excess"], 3),
                                 "vs_beta_matched_pct": None if row["exposure_matched_net_excess"] is None else
                                 round(100 * row["exposure_matched_net_excess"], 3),
                                 **({"overlay_net_pct": round(100 * row["overlay"]["net"], 3),
                                     "overlay_vs_B1_pct": round(100 * row["overlay"]["vs_b1_net"], 3)}
                                    if "overlay" in row else {})} if row else
                                {"note": "matured but not admissible for scoring (see skipped counts)"})})
            else:
                marks_at = last_session if (entry and last_session and entry <= last_session) else None
                marks = {}
                if marks_at:
                    all_names = sorted({*books["lane"], *books["B1_mom_12_1"], *books.get("overlay", []),
                                        *[r["isin"] for r in freeze_of(s)["rows"] if r.get("eligible")]})
                    marks = _marks(wide_frames(sroot, marks_at, all_names), all_names, entry)
                for pos in positions:
                    pos["mark_gross_to_date"] = marks.get(pos["isin"])

                def book_mark(names):
                    v = [marks.get(i) for i in names]
                    return None if not v or any(x is None for x in v) else round(100 * float(np.mean(v)), 3)
                elig = [r["isin"] for r in freeze_of(s)["rows"] if r.get("eligible")]
                basket = [marks.get(i) for i in elig if marks.get(i) is not None]
                open_f.append({"formed": s, "entry_session": entry,
                               "sessions_held": len([x for x in f["window"] if x <= (last_session or "")]),
                               "of": HORIZON, "marked_at": marks_at, "positions": positions,
                               "unrealised_gross_pct": {k: book_mark(v) for k, v in books.items()} |
                               {"eligible_basket": round(100 * float(np.mean(basket)), 3) if basket else None},
                               "note": "gross mark to the latest close (corporate-action aware), before the exit "
                                       "cost; the registered result is the official exit close of session 10"})
        per = e["formations"]
        rep["open_formation"] = open_f[-1] if open_f else None
        rep["completed_formations"] = done
        rep["portfolio"] = {
            "capital_per_formation_rupees": SPEC["top_k"] * SPEC["slot_rupees"],
            "scored_formations": len(per), "skipped": e["skipped"],
            "realised_net_rupees": round(sum(_rupees(r["book_gross"], SPEC["top_k"]) for r in per), 2) if per else 0.0,
            "B1_realised_net_rupees": round(sum(_rupees(r["b1_gross"], SPEC["top_k"]) for r in per), 2) if per else 0.0,
            "curves": e["curves"],
            "mean_vs_B1_pct": round(100 * float(np.mean([r["vs_b1_net"] for r in per])), 3) if per else None,
            "mean_rank_ic": float(np.mean([r["rank_ic"] for r in per if r["rank_ic"] is not None]))
            if any(r["rank_ic"] is not None for r in per) else None,
            "mean_incremental_ic": float(np.mean([r["incremental_ic"] for r in per if r["incremental_ic"] is not None]))
            if any(r["incremental_ic"] is not None for r in per) else None,
            "next_checkpoint": next((c for c in SPEC["checkpoints"] if c > len(per)), None)}
        lanes[lid] = rep
    out = {"schema": SPEC["schema"] + "/daily-report", "spec_sha256": spec_sha256(),
           "as_of": today or (last_session or datetime.now(timezone.utc).date().isoformat()),
           "label": REPORT_LABEL, "lanes": lanes}
    from core.atomic_io import atomic_write_text
    (oroot / "reports").mkdir(exist_ok=True)
    atomic_write_text(oroot / "reports" / f"{out['as_of']}.json", json.dumps(out, indent=1, sort_keys=True,
                                                                             default=str))
    atomic_write_text(oroot / "reports" / f"{out['as_of']}.md", render_markdown(out))
    return out


def _fmt(x, nd=2, pct=False):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}%" if pct else (f"{x:,.{nd}f}" if isinstance(x, float) else str(x))


def render_markdown(rep: dict) -> str:
    """The daily report for a person: one section per lane."""
    out = [f"# v5 experimental lanes, {rep['as_of']}", "", f"> {rep['label']}", ""]
    for lid, L in rep["lanes"].items():
        out += [f"## {lid} ({L['role']}, `{L['primitive']}`): {L['status_registered']}", ""]
        t = L.get("today") or {}
        if t:
            out.append(f"**Session {t['session']}:** {t['prediction']}; {t['scored']} of {t['eligible']} eligible "
                       f"names scored; enter at the {t['enter_at']}.")
            if t.get("reason"):
                out.append(f"Reason: {t['reason']}.")
            if t.get("picks"):
                out += ["", "| Pick | Value | Rank | Momentum pct | Why |", "| --- | --- | --- | --- | --- |"]
                out += [f"| {p['symbol']} | {p['value']:+.4f} | {p['rank']}/{p['of']} | "
                        f"{_fmt(p['momentum_percentile'], 1)} | {p['reason']} |" for p in t["picks"]]
                out.append("")
                out.append("Plain 12-1 momentum benchmark: " + (", ".join(b["symbol"] for b in t["benchmark_B1_mom_12_1"])
                                                                  or t.get("benchmark_note", "-")))
            if t.get("overlay"):
                ov = t["overlay"]
                out += ["", f"Momentum overlay: {ov['rule']}. Book: {', '.join(ov['book'])}."]
                for d in ov["dropped_from_momentum"]:
                    out.append(f"- dropped {d['symbol']}: {d['reason']}")
                if ov["added_instead"]:
                    out.append(f"- added instead: {', '.join(ov['added_instead'])}")
            out.append("")
        o = L.get("open_formation")
        if o:
            out += [f"**Open formation** (formed {o['formed']}, entered {o['entry_session']}, day "
                    f"{o['sessions_held']}/{o['of']}, marked {o['marked_at']}):", "",
                    "| Name | Entry price | Fill | Mark (gross) |", "| --- | --- | --- | --- |"]
            out += [f"| {p['symbol']} | {_fmt(p['simulated_entry_price'])} | {p['fill']} | "
                    f"{_fmt(None if p.get('mark_gross_to_date') is None else 100 * p['mark_gross_to_date'], 2, True)} |"
                    for p in o["positions"]]
            u = o["unrealised_gross_pct"]
            out += ["", "Unrealised gross: " + "; ".join(f"{k} {_fmt(v, 2, True)}" for k, v in u.items()) + ".",
                    f"_{o['note']}_", ""]
        P = L["portfolio"]
        out += [f"**Portfolio:** {P['scored_formations']} scored formations of Rs "
                f"{P['capital_per_formation_rupees']:,}; realised net Rs {P['realised_net_rupees']:,.2f} "
                f"(plain momentum Rs {P['B1_realised_net_rupees']:,.2f}); max drawdown "
                f"{_fmt(None if P['curves']['book']['max_drawdown'] is None else 100 * P['curves']['book']['max_drawdown'], 2, True)}; "
                f"mean vs momentum {_fmt(P['mean_vs_B1_pct'], 3, True)}; next checkpoint at {P['next_checkpoint']} "
                f"formations.", ""]
        if L["completed_formations"]:
            out += ["| Formed | Book net | Rs | vs momentum | vs basket | vs beta-matched | Refusals |",
                    "| --- | --- | --- | --- | --- | --- | --- |"]
            for f in L["completed_formations"]:
                ref = sum(1 for p in f["positions"] if p.get("refusal"))
                out.append(f"| {f['formed']} | {_fmt(f.get('book_net_pct'), 3, True)} | {_fmt(f.get('book_net_rupees'))} | "
                           f"{_fmt(f.get('vs_B1_pct'), 3, True)} | {_fmt(f.get('vs_basket_pct'), 3, True)} | "
                           f"{_fmt(f.get('vs_beta_matched_pct'), 3, True)} | {ref} |")
            out.append("")
    return "\n".join(out) + "\n"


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
    ap = argparse.ArgumentParser(prog="python -m research.prospective.shadow_research_v6")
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
        out = daily_report(a.collector_root, a.out_root, store_root=a.store_root)
    else:
        if not a.discovery_root:
            raise SystemExit("learn needs --discovery-root")
        out = learn(evaluate(a.collector_root, a.out_root), a.discovery_root)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
