"""Independent daily conditional-strategy discovery (22 Dec 2026, directive phases 5, 7 and 10).

The frozen native lifecycle runs ONE expression search a week (SEARCH_EVERY_DAYS = 7, pre-registered) and is left
untouched. This is a separate, bounded daily process with its own hypothesis space and its own trial ledger, so
research capacity is not idle between weekly searches.

Hypothesis space (not tested before: the release memory holds unconditional exits, single price/volume factors and
intraday patterns, all FAILED): CONDITIONAL selection inside the desk's own top-20 candidate pool. A hypothesis is one or
two point-in-time conditions (a candidate attribute tercile within the session, the desk rank bucket, the candidate's
decision state, or the session's market state). Its strategy takes the pool names that satisfy it; its effect is the
session-clustered mean of (their outcome minus the whole pool's outcome on the same session). Positive = a selection
lead (candidate generation / ranking); negative = an avoid filter.

Outcome of every candidate: the desk's buy-stop (fill next session if the high reaches the entry, at max(open, entry)),
the production rulebook (stop first, target, ten sessions), 0.32% round-trip costs, and the desk's sizing (1% risk,
10% of capital per name) expressed as R of the risk budget. A buy-stop never triggered over a complete window = 0R; an
incomplete window or a corporate action inside it = UNKNOWN (excluded, never zero).

Discipline:
  * discovery window ends DISCOVERY_END; the validation window (to VALIDATION_END, before the Nov 2025 holdout) is
    used ONCE per hypothesis, only after it survives discovery;
  * every hypothesis evaluated is a trial in the ledger; Benjamini-Hochberg at FDR_Q runs over ALL trials so far;
  * Newey-West standard errors (lag = holding period) for overlapping holds; floors MIN_DECISIONS / MIN_SESSIONS;
  * at most `budget` hypotheses and `time_budget_s` seconds a run; nothing is ever re-tested (fingerprints);
  * a validated survivor is a LEAD for prospective shadow tracking only: never a trade, never VALIDATED.
Evidence class: HISTORICAL SIMULATION · consumed history = discovery evidence only.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

DISCOVERY_END = "2024-06-30"
VALIDATION_END = "2025-10-31"
FDR_Q, MIN_DECISIONS, MIN_SESSIONS, HORIZON = 0.10, 60, 30, 10
RISK_PCT, NAME_CAP_PCT, COST_PCT = 1.0, 10.0, 0.32
NUMERIC = ("mom20", "mom120", "dist52", "atrp", "volr", "clv", "gap", "contraction", "deliv", "risk_frac")
EVIDENCE = "HISTORICAL SIMULATION · consumed history = discovery evidence only · leads go to prospective shadow"


# ----------------------------------------------------------------------------------------- features and outcome --
def candidate_features(hist: pd.DataFrame) -> dict[str, float]:
    """Point-in-time attributes from bars up to and including the decision session (last row of ``hist``)."""
    c, h, l, o, v = (hist[k].to_numpy(dtype=float) for k in ("close", "high", "low", "open", "volume"))
    out = {k: float("nan") for k in NUMERIC if k != "risk_frac"}
    n = len(c)
    if n >= 121:
        out["mom120"] = c[-1] / c[-121] - 1
    if n >= 21:
        out["mom20"] = c[-1] / c[-21] - 1
        out["volr"] = v[-1] / max(np.mean(v[-21:-1]), 1.0)
    out["dist52"] = c[-1] / np.max(h[-252:]) - 1 if n else float("nan")
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1]) if n > 1 else np.array([])
    if len(tr) >= 20:
        out["atrp"] = float(np.mean(tr[-14:]) / c[-1])
        out["contraction"] = float(np.mean(tr[-5:]) / max(np.mean(tr[-20:]), 1e-12))
    rng = h[-1] - l[-1]
    out["clv"] = float((c[-1] - l[-1]) / rng) if rng > 0 else 0.5
    out["gap"] = float(o[-1] / c[-2] - 1) if n > 1 else float("nan")
    if "deliv_per" in hist:
        d = hist["deliv_per"].to_numpy(dtype=float)
        out["deliv"] = float(d[-1]) if len(d) and np.isfinite(d[-1]) else float("nan")
    return out


def buy_stop_outcome(fwd: pd.DataFrame, entry: float, stop: float, target: float) -> float:
    """Capped effective R of the desk's buy-stop over the exact next HORIZON sessions; NaN when unknown."""
    if not (0 < stop < entry < target) or len(fwd) < HORIZON + 1:
        return float("nan")
    o, h, l, c = (fwd[k].to_numpy(dtype=float)[: HORIZON + 1] for k in ("open", "high", "low", "close"))
    if not (np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(l).all() and np.isfinite(c).all()):
        return float("nan")
    if h[0] < entry:
        return 0.0                                               # never triggered over a complete window: a real 0R
    fill = max(o[0], entry)
    risk = fill - stop
    if risk <= 0:
        return float("nan")
    exit_px = c[HORIZON - 1]
    for k in range(HORIZON):
        if k > 0 and o[k] <= stop:
            exit_px = o[k]; break                                 # gap through the stop: the open, not the stop
        if l[k] <= stop:
            exit_px = stop; break
        if h[k] >= target:
            exit_px = target if (k > 0 or o[k] < target) else o[k]; break
    per_budget = min(1.0 / risk, (NAME_CAP_PCT / RISK_PCT) / fill)
    return float(per_budget * ((exit_px - fill) - fill * COST_PCT / 100.0))


def build_table(frames_dir: str | Path, candidates_path: str | Path) -> pd.DataFrame:
    """One row per (session, top-20 candidate): attributes known at the session and the outcome after it."""
    rows = []
    for line in Path(candidates_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        s = rec["session"]
        fp = Path(frames_dir) / f"{s}.parquet"
        if not fp.exists():
            continue
        fr = pd.read_parquet(fp)
        fr["date"] = pd.to_datetime(fr["date"])
        for c in rec.get("top20") or []:
            sym = c.get("symbol")
            g = fr[fr["symbol"] == sym].sort_values("date")
            if g.empty:
                continue
            hist, fwd = g[g["date"] <= pd.Timestamp(s)], g[g["date"] > pd.Timestamp(s)]
            if hist.empty or str(hist["date"].iloc[-1].date()) != s:
                continue
            try:
                e, st, tg = float(c["entry"]), float(c["stop"]), float(c["target"])
            except (TypeError, ValueError, KeyError):
                continue
            row = {"session": s, "symbol": sym, "rank": int(c.get("rank") or 0), "state": str(c.get("state") or ""),
                   "risk_frac": (e - st) / e if e > 0 else float("nan"),
                   "y": float("nan") if c.get("ca_in_window") else buy_stop_outcome(fwd, e, st, tg)}
            row.update(candidate_features(hist))
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["rank_bucket"] = np.where(df["rank"] <= 5, "R1_5", np.where(df["rank"] <= 10, "R6_10", "R11_20"))
    for k in NUMERIC:                                            # terciles within the session (point in time)
        pct = df.groupby("session")[k].rank(pct=True)
        df[f"{k}_t"] = np.where(pct.isna(), "", np.where(pct <= 1 / 3, "LOW", np.where(pct <= 2 / 3, "MID", "HIGH")))
    sess = df.groupby("session").agg(pool_mom=("mom20", "median"), pool_atr=("atrp", "median"))
    sess["market_trend"] = np.where(sess["pool_mom"] > 0, "UP", "DOWN")
    sess["market_vol"] = np.where(sess["pool_atr"] > sess["pool_atr"].expanding().median(), "HIGH", "LOW")   # past only
    return df.merge(sess[["market_trend", "market_vol"]], left_on="session", right_index=True, how="left")


# --------------------------------------------------------------------------------------------------- hypotheses --
def conditions(table: pd.DataFrame) -> list[tuple[str, str]]:
    cols = [f"{k}_t" for k in NUMERIC] + ["rank_bucket", "state", "market_trend", "market_vol"]
    out = []
    for col in cols:
        if col in table:
            out += [(col, v) for v in sorted(table[col].dropna().astype(str).unique()) if v]
    return out


def hypotheses(table: pd.DataFrame) -> list[tuple[tuple[str, str], ...]]:
    singles = conditions(table)
    pairs = [(a, b) for a, b in itertools.combinations(singles, 2) if a[0] != b[0]]
    return [(c,) for c in singles] + pairs


def fingerprint(conds: Sequence[tuple[str, str]]) -> str:
    return hashlib.sha256(json.dumps(sorted(conds)).encode()).hexdigest()[:16]


def _nw_t(x: np.ndarray, lag: int = HORIZON) -> tuple[float, float]:
    n = len(x)
    if n < 3:
        return 0.0, 1.0
    m = float(x.mean())
    xc = x - m
    g0 = float(xc @ xc) / n
    L = min(lag, n // 3)
    var = g0 + 2 * sum((1 - k / (L + 1)) * float(xc[k:] @ xc[:-k]) / n for k in range(1, L + 1))
    se = math.sqrt(max(var, 0.25 * g0) / n)
    t = m / se if se > 0 else 0.0
    return t, float(math.erfc(abs(t) / math.sqrt(2)))


def effect(table: pd.DataFrame, conds: Sequence[tuple[str, str]], lo: str | None, hi: str) -> dict[str, Any] | None:
    known = table[np.isfinite(table["y"])]
    known = known[(known["session"] <= hi) & ((known["session"] >= lo) if lo else True)]
    if known.empty:
        return None
    mask = np.ones(len(known), dtype=bool)
    for col, val in conds:
        mask &= (known[col].astype(str) == val).to_numpy()
    sub = known[mask]
    if len(sub) < MIN_DECISIONS:
        return None
    pool = known.groupby("session")["y"].mean()
    part = sub.groupby("session")["y"].mean()
    diff = (part - pool.reindex(part.index)).dropna().sort_index()
    if len(diff) < MIN_SESSIONS:
        return None
    t, p = _nw_t(diff.to_numpy())
    return {"decisions": int(len(sub)), "sessions": int(len(diff)), "mean_diff_r": round(float(diff.mean()), 4),
            "subgroup_mean_r": round(float(sub["y"].mean()), 4), "t": round(t, 3), "p": p}


# ------------------------------------------------------------------------------------------------------ the run --
def _read_jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except OSError:
        return []


def _append(path: Path, row: dict) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def bh_survivors(trials: list[dict], q: float = FDR_Q) -> set[str]:
    tested = sorted((r for r in trials if r.get("p") is not None), key=lambda r: r["p"])
    m, cut = len(tested), 0
    for i, r in enumerate(tested, 1):
        if r["p"] <= q * i / m:
            cut = i
    return {r["fingerprint"] for r in tested[:cut]}


def daily_run(state: str | Path, table: pd.DataFrame, *, budget: int = 60, time_budget_s: float = 900.0,
              now: datetime | None = None) -> dict[str, Any]:
    """Evaluate the next `budget` untested hypotheses, re-apply BH over every trial so far, validate new survivors once."""
    state = Path(state)
    now = now or datetime.now(timezone.utc)
    ledger = state / "trials.jsonl"
    trials = _read_jsonl(ledger)
    done = {r["fingerprint"] for r in trials}
    t0, evaluated = time.monotonic(), 0
    for conds in hypotheses(table):
        if evaluated >= budget or time.monotonic() - t0 > time_budget_s:
            break
        fp = fingerprint(conds)
        if fp in done:
            continue
        e = effect(table, conds, None, DISCOVERY_END)
        row = {"at": now.isoformat(), "fingerprint": fp, "conditions": [list(c) for c in conds],
               "window": ["start", DISCOVERY_END], **(e or {"p": None, "note": "below support floor"})}
        _append(ledger, row)
        trials.append(row)
        done.add(fp)
        evaluated += 1
    survivors = bh_survivors(trials)
    validations = {r["fingerprint"]: r for r in _read_jsonl(state / "validations.jsonl")}
    new_leads = []
    for r in trials:
        fp = r["fingerprint"]
        if fp not in survivors or fp in validations:
            continue                                              # the validation window is used once per hypothesis
        conds = [tuple(c) for c in r["conditions"]]
        v = effect(table, conds, "2024-07-01", VALIDATION_END)
        sign = 1 if r["mean_diff_r"] > 0 else -1
        passed = bool(v and (v["mean_diff_r"] * sign) > 0 and abs(v["t"]) >= 2.0)
        vrow = {"at": now.isoformat(), "fingerprint": fp, "conditions": r["conditions"], "discovery": {k: r.get(k) for k in
                ("decisions", "sessions", "mean_diff_r", "t", "p")}, "validation": v, "passed": passed,
                "direction": "SELECT" if sign > 0 else "AVOID"}
        _append(state / "validations.jsonl", vrow)
        validations[fp] = vrow
        if passed:
            new_leads.append(vrow)
    leads = [v for v in validations.values() if v["passed"]]
    remaining = sum(1 for c in hypotheses(table) if fingerprint(c) not in done)
    summary = {"evidence": EVIDENCE, "run_at": now.isoformat(), "evaluated_today": evaluated, "trials_total": len(trials),
               "bh_survivors": len(survivors), "validated_total": len(validations), "leads": leads, "new_leads": new_leads,
               "remaining_hypotheses": remaining, "status": "EXHAUSTED" if remaining == 0 else "SEARCHING",
               "rules": {"fdr_q": FDR_Q, "min_decisions": MIN_DECISIONS, "min_sessions": MIN_SESSIONS,
                         "discovery_end": DISCOVERY_END, "validation_end": VALIDATION_END, "budget": budget}}
    (state / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    # Validated leads, in the form product.discovered_strategies reads (type "conditions"): only these ever reach the desk.
    (state / "leads.json").write_text(json.dumps({"schema": "daily-discovery-leads/1", "evidence": EVIDENCE, "leads": [
        {"id": f"DD-{v['fingerprint']}", "conditions": v["conditions"], "direction": v["direction"],
         "validation": v["validation"], "discovery": v["discovery"]} for v in leads]}, indent=1, default=str), encoding="utf-8")
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--time-budget", type=float, default=900.0)
    a = ap.parse_args(list(argv) if argv is not None else None)
    state = Path(a.state)
    state.mkdir(parents=True, exist_ok=True)
    cache = state / "table.parquet"
    src = Path(a.candidates)
    key = f"{src.stat().st_size}:{src.stat().st_mtime_ns}"
    meta = state / "table.key"
    if cache.exists() and meta.exists() and meta.read_text() == key:
        table = pd.read_parquet(cache)
    else:
        table = build_table(a.frames, a.candidates)
        table.to_parquet(cache, index=False)
        meta.write_text(key)
    s = daily_run(state, table, budget=a.budget, time_budget_s=a.time_budget)
    print(json.dumps({k: s[k] for k in ("evaluated_today", "trials_total", "bh_survivors", "validated_total",
                                        "remaining_hypotheses", "status")}), flush=True)
    for lead in s["new_leads"]:
        print("NEW LEAD", lead["direction"], lead["conditions"], lead["validation"], flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
