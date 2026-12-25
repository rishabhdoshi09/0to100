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

Label window (method daily-discovery/2, 25 Dec 2026): exactly the ten CONFIRMED exchange sessions after the decision
session (product.adaptive.service window_sessions/bars_window semantics: a missing candle = MISSING_DATA, never
stretched into the eleventh session; two bars for one session = INVALID_DATA). The window's last session is stored as
``label_end``; a label whose window ends after its fold's cutoff (DISCOVERY_END / VALIDATION_END) is BEYOND_FOLD and its
future rows are never read (frames are truncated on load). Decisions after VALIDATION_END are never labelled.
Inference (daily-discovery/2): duplicate (session, symbol) decisions are collapsed (conflicting copies dropped), the
statistic is one value per session, and a session series with ~zero variance or too few sessions is INSUFFICIENT
(p = None), never a p-value. Trials of the pre-fix method stay untouched in trials.jsonl and still count toward BH's m.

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
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from core.atomic_io import atomic_write_bytes, atomic_write_json, atomic_write_text, quarantine_torn_jsonl_tail
from product.adaptive.service import INCOMPLETE_HORIZON, bars_window, window_sessions
from product.discovery_features import NUMERIC, candidate_features

DISCOVERY_END = "2024-06-30"
VALIDATION_START = "2024-07-01"
VALIDATION_END = "2025-10-31"
FDR_Q, MIN_DECISIONS, MIN_SESSIONS, HORIZON = 0.10, 60, 30, 10
RISK_PCT, NAME_CAP_PCT, COST_PCT = 1.0, 10.0, 0.32
MIN_SESSION_SD = 1e-9                     # session-level sd at or below this (relative to |mean| >= 1) = no inference
METHOD = "daily-discovery/2"              # exact ten confirmed sessions + label_end + fold bound; dedup + session clusters
LEDGER, VALIDATIONS, LEGACY_LEDGER = "trials.v2.jsonl", "validations.v2.jsonl", "trials.jsonl"
EVIDENCE = "HISTORICAL SIMULATION · consumed history = discovery evidence only · leads go to prospective shadow"


# ----------------------------------------------------------------------------------------- features and outcome --
def fold_cutoff(session: str) -> str | None:
    """The last session a label of a decision on ``session`` may read; None = never labelled (holdout and later)."""
    if session <= DISCOVERY_END:
        return DISCOVERY_END
    if VALIDATION_START <= session <= VALIDATION_END:
        return VALIDATION_END
    return None


def session_calendar(frames_dir: str | Path, *, holidays: set | None = None, covered: set | None = None) -> list[str]:
    """Confirmed exchange sessions: one per official-archive session frame on disk; for any year the verified NSE
    calendar covers, its sessions are added (a missing one then reads MISSING_DATA) and its closed days removed."""
    days: set[str] = set()
    for fp in Path(frames_dir).glob("*.parquet"):
        try:
            days.add(date.fromisoformat(fp.stem).isoformat())
        except ValueError:
            continue
    if not days:
        return []
    try:
        from research.intelligence.data import nse_calendar as CAL
        hol = CAL.load_holidays() if holidays is None else holidays
        cov = CAL.covered_years(hol) if covered is None else covered
    except Exception:                                            # no verified calendar: the archives alone
        return sorted(days)
    d, last = date.fromisoformat(min(days)), date.fromisoformat(max(days))
    while d <= last:
        if d.year in cov:
            (days.add if CAL.is_session(d, hol) else days.discard)(d.isoformat())
        d += timedelta(days=1)
    return sorted(days)


def buy_stop_outcome(bars: Any, entry: float, stop: float, target: float) -> float:
    """Capped effective R of the desk's buy-stop over EXACTLY ``HORIZON`` session bars; NaN when unknown.

    ``bars`` (a frame or a mapping of open/high/low/close) must hold the ten window sessions and nothing else: the
    caller selects them by date (``label_outcome``). Any other length is unknown, never truncated or padded."""
    if not (0 < stop < entry < target):
        return float("nan")
    try:
        o, h, l, c = (np.asarray(bars[k], dtype=float) for k in ("open", "high", "low", "close"))
    except (KeyError, TypeError, ValueError):
        return float("nan")
    if not all(x.ndim == 1 and len(x) == HORIZON for x in (o, h, l, c)):
        return float("nan")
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


def label_outcome(frame: pd.DataFrame | None, session: str, calendar: Sequence[str], entry: float, stop: float,
                  target: float, cutoff: str | None) -> tuple[float, str, str | None]:
    """(y, status, label_end) from the ten confirmed sessions after ``session``; bars are read only when the whole
    window ends on or before ``cutoff`` (the fold's last session). ``frame`` is indexed by date."""
    window = window_sessions(calendar, session, HORIZON)
    if window is None:
        return float("nan"), INCOMPLETE_HORIZON, None
    label_end = window[-1]
    if cutoff is None:
        return float("nan"), "HOLDOUT", label_end
    if label_end > cutoff:
        return float("nan"), "BEYOND_FOLD", label_end
    bars, status = bars_window(frame, session, window)
    if status != "COMPLETE":
        return float("nan"), status, label_end
    y = buy_stop_outcome(bars, entry, stop, target)
    return y, ("COMPLETE" if np.isfinite(y) else "INVALID_PLAN"), label_end


def _read_frame(fp: Path, limit: str) -> pd.DataFrame:
    """A session frame with only the rows dated on or before ``limit`` (rows after it are not loaded)."""
    upto = pd.Timestamp(limit) + pd.Timedelta(days=1)
    try:
        fr = pd.read_parquet(fp, filters=[("date", "<", upto)])
    except Exception:                                            # e.g. dates stored as text: load, then truncate
        fr = pd.read_parquet(fp)
    fr["date"] = pd.to_datetime(fr["date"])
    if getattr(fr["date"].dt, "tz", None) is not None:
        fr["date"] = fr["date"].dt.tz_localize(None)
    return fr[fr["date"] < upto]


def dedupe_decisions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, symbol): identical copies collapse to one; copies that disagree in anything are dropped
    (which one is real is unknown)."""
    key = ["session", "symbol"]
    if df.empty or not set(key) <= set(df.columns):
        return df
    dup = df.duplicated(key, keep=False)
    if not dup.any():
        return df
    variants = df[dup].drop_duplicates().groupby(key).size()
    clash = set(variants[variants > 1].index)
    out = df.drop_duplicates(key, keep="first")
    if clash:
        out = out[[k not in clash for k in zip(out["session"], out["symbol"])]]
    return out


def build_table(frames_dir: str | Path, candidates_path: str | Path, calendar: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per (session, top-20 candidate): attributes known at the session and the outcome after it.

    Each label covers exactly the ten confirmed sessions after its decision and carries ``label_end``; a window that
    ends after the decision's fold cutoff is BEYOND_FOLD and no row after the decision session is loaded for it."""
    cal = sorted({str(d)[:10] for d in calendar}) if calendar is not None else session_calendar(frames_dir)
    rows = []
    for line in Path(candidates_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        s = str(rec.get("session") or "")[:10]
        cutoff = fold_cutoff(s)
        if not s or cutoff is None:
            continue                                              # holdout and later: never labelled, never read
        fp = Path(frames_dir) / f"{s}.parquet"
        if not fp.exists():
            continue
        window = window_sessions(cal, s, HORIZON)
        readable = window is not None and window[-1] <= cutoff
        fr = _read_frame(fp, window[-1] if readable else s)
        day = pd.Timestamp(s)
        for c in rec.get("top20") or []:
            sym = c.get("symbol")
            g = fr[fr["symbol"] == sym].sort_values("date", kind="stable")
            if g.empty:
                continue
            hist = g[g["date"] <= day]
            if hist.empty or str(hist["date"].iloc[-1].date()) != s or int((hist["date"] == day).sum()) != 1:
                continue
            try:
                e, st, tg = float(c["entry"]), float(c["stop"]), float(c["target"])
            except (TypeError, ValueError, KeyError):
                continue
            if c.get("ca_in_window"):
                y, status, label_end = float("nan"), "CORPORATE_ACTION", (window[-1] if window else None)
            else:
                y, status, label_end = label_outcome(g.set_index("date"), s, cal, e, st, tg, cutoff)
            row = {"session": s, "symbol": sym, "rank": int(c.get("rank") or 0), "state": str(c.get("state") or ""),
                   "risk_frac": (e - st) / e if e > 0 else float("nan"), "y": y,
                   "label_end": label_end, "label_status": status, "fold_cutoff": cutoff}
            row.update(candidate_features(hist))
            rows.append(row)
    df = dedupe_decisions(pd.DataFrame(rows))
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


def _insufficient(reason: str, **extra: Any) -> dict[str, Any]:
    return {"status": "INSUFFICIENT", "reason": reason, "p": None, **extra}


def effect(table: pd.DataFrame, conds: Sequence[tuple[str, str]], lo: str | None, hi: str) -> dict[str, Any]:
    """Session-clustered mean of (subgroup outcome - pool outcome) over decisions in [lo, hi] whose label window
    ends on or before ``hi``. Always a dict; ``p`` is None (status INSUFFICIENT) whenever inference is not possible."""
    if "label_end" not in table or "y" not in table:
        return _insufficient("NO_LABEL_END")
    known = dedupe_decisions(table)
    known = known[np.isfinite(known["y"].astype(float))]
    known = known[(known["session"] <= hi) & ((known["session"] >= lo) if lo else True)]
    known = known[known["label_end"].notna() & (known["label_end"].astype(str) <= hi)]    # never past the cutoff
    if known.empty:
        return _insufficient("NO_KNOWN_LABELS", decisions=0, sessions=0)
    mask = np.ones(len(known), dtype=bool)
    for col, val in conds:
        if col not in known:
            return _insufficient("UNKNOWN_ATTRIBUTE", decisions=0, sessions=0)
        mask &= (known[col].astype(str) == val).to_numpy()
    sub = known[mask]
    pool = known.groupby("session")["y"].mean()
    part = sub.groupby("session")["y"].mean()
    diff = (part - pool.reindex(part.index)).dropna().sort_index()            # one value per session (the cluster)
    size = {"decisions": int(len(sub)), "sessions": int(len(diff))}
    if len(sub) < MIN_DECISIONS:
        return _insufficient("BELOW_MIN_DECISIONS", **size)
    if len(diff) < MIN_SESSIONS:
        return _insufficient("BELOW_MIN_SESSIONS", **size)
    x = diff.to_numpy(dtype=float)
    sd = float(np.std(x, ddof=1))
    if not math.isfinite(sd) or sd <= MIN_SESSION_SD * max(1.0, abs(float(x.mean()))):
        return _insufficient("ZERO_SESSION_VARIANCE", mean_diff_r=round(float(x.mean()), 4), **size)
    t, p = _nw_t(x)
    return {"status": "TESTED", **size, "mean_diff_r": round(float(diff.mean()), 4),
            "subgroup_mean_r": round(float(sub["y"].mean()), 4), "t": round(t, 3), "p": p}


# ------------------------------------------------------------------------------------------------------ the run --
def _read_jsonl(path: Path) -> list[dict]:
    """Every row of a ledger this run owns (a torn last line from a crash is quarantined first; corruption raises)."""
    quarantine_torn_jsonl_tail(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def _legacy_tested(path: Path) -> int:
    """Trials of the pre-fix method that produced a p-value (read only, never modified): they stay in BH's m."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return 0
    n = 0
    for x in text.splitlines():
        try:
            n += json.loads(x).get("p") is not None
        except (ValueError, AttributeError):
            continue
    return n


def _append(path: Path, row: dict) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def bh_survivors(trials: list[dict], q: float = FDR_Q, *, extra_m: int = 0) -> set[str]:
    """Benjamini-Hochberg over ALL tested trials; ``extra_m`` adds earlier tested trials (of a superseded method) to m
    without letting them survive."""
    tested = sorted((r for r in trials if r.get("p") is not None), key=lambda r: r["p"])
    m, cut = len(tested) + max(int(extra_m), 0), 0
    for i, r in enumerate(tested, 1):
        if r["p"] <= q * i / m:
            cut = i
    return {r["fingerprint"] for r in tested[:cut]}


def daily_run(state: str | Path, table: pd.DataFrame, *, budget: int = 60, time_budget_s: float = 900.0,
              now: datetime | None = None) -> dict[str, Any]:
    """Evaluate the next `budget` untested hypotheses, re-apply BH over every trial so far, validate new survivors once."""
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    ledger = state / LEDGER
    trials = _read_jsonl(ledger)
    legacy = _legacy_tested(state / LEGACY_LEDGER)
    done = {r["fingerprint"] for r in trials}
    t0, evaluated = time.monotonic(), 0
    for conds in hypotheses(table):
        if evaluated >= budget or time.monotonic() - t0 > time_budget_s:
            break
        fp = fingerprint(conds)
        if fp in done:
            continue
        e = effect(table, conds, None, DISCOVERY_END)
        row = {"at": now.isoformat(), "method": METHOD, "fingerprint": fp, "conditions": [list(c) for c in conds],
               "window": ["start", DISCOVERY_END], **e}
        _append(ledger, row)
        trials.append(row)
        done.add(fp)
        evaluated += 1
    survivors = bh_survivors(trials, extra_m=legacy)
    validations = {r["fingerprint"]: r for r in _read_jsonl(state / VALIDATIONS)}
    new_leads = []
    for r in trials:
        fp = r["fingerprint"]
        if fp not in survivors or fp in validations:
            continue                                              # the validation window is used once per hypothesis
        conds = [tuple(c) for c in r["conditions"]]
        v = effect(table, conds, VALIDATION_START, VALIDATION_END)
        sign = 1 if r["mean_diff_r"] > 0 else -1
        passed = bool(v.get("p") is not None and (v["mean_diff_r"] * sign) > 0 and abs(v["t"]) >= 2.0)
        vrow = {"at": now.isoformat(), "method": METHOD, "fingerprint": fp, "conditions": r["conditions"],
                "discovery": {k: r.get(k) for k in ("decisions", "sessions", "mean_diff_r", "t", "p")},
                "validation": v, "passed": passed, "direction": "SELECT" if sign > 0 else "AVOID"}
        _append(state / VALIDATIONS, vrow)
        validations[fp] = vrow
        if passed:
            new_leads.append(vrow)
    leads = [v for v in validations.values() if v["passed"]]
    remaining = sum(1 for c in hypotheses(table) if fingerprint(c) not in done)
    summary = {"evidence": EVIDENCE, "method": METHOD, "run_at": now.isoformat(), "evaluated_today": evaluated,
               "trials_total": len(trials), "legacy_trials_counted": legacy, "bh_survivors": len(survivors),
               "validated_total": len(validations), "leads": leads, "new_leads": new_leads,
               "remaining_hypotheses": remaining, "status": "EXHAUSTED" if remaining == 0 else "SEARCHING",
               "rules": {"fdr_q": FDR_Q, "min_decisions": MIN_DECISIONS, "min_sessions": MIN_SESSIONS,
                         "min_session_sd": MIN_SESSION_SD, "horizon_sessions": HORIZON,
                         "discovery_end": DISCOVERY_END, "validation_start": VALIDATION_START,
                         "validation_end": VALIDATION_END, "budget": budget}}
    atomic_write_json(state / "summary.json", summary, indent=1)
    # Validated leads, in the form product.discovered_strategies reads (type "conditions"): only these ever reach the desk.
    atomic_write_json(state / "leads.json", {"schema": "daily-discovery-leads/1", "method": METHOD, "evidence": EVIDENCE,
                                             "leads": [{"id": f"DD-{v['fingerprint']}", "conditions": v["conditions"],
                                                        "direction": v["direction"], "validation": v["validation"],
                                                        "discovery": v["discovery"]} for v in leads]}, indent=1)
    return summary


def _table_key(frames_dir: Path, candidates: Path, calendar: Sequence[str]) -> str:
    """Cache key of the derived table: the label method, the inputs and the calendar (any change rebuilds it)."""
    frames = sorted(frames_dir.glob("*.parquet"))
    newest = max((f.stat().st_mtime_ns for f in frames), default=0)
    st = candidates.stat()
    return json.dumps({"method": METHOD, "candidates": f"{st.st_size}:{st.st_mtime_ns}",
                       "frames": f"{len(frames)}:{newest}",
                       "calendar": hashlib.sha256("\n".join(calendar).encode()).hexdigest()}, sort_keys=True)


def main(argv: Iterable[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--calendar", help="JSON list of confirmed exchange sessions (default: session frames on disk)")
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--time-budget", type=float, default=900.0)
    a = ap.parse_args(list(argv) if argv is not None else None)
    state = Path(a.state)
    state.mkdir(parents=True, exist_ok=True)
    frames, src = Path(a.frames), Path(a.candidates)
    if a.calendar:
        calendar = sorted({str(d)[:10] for d in json.loads(Path(a.calendar).read_text(encoding="utf-8"))})
    else:
        calendar = session_calendar(frames)
    cache, meta = state / "table.parquet", state / "table.key"
    key = _table_key(frames, src, calendar)
    try:
        cached = meta.read_text(encoding="utf-8") == key and cache.exists()
    except OSError:
        cached = False
    if cached:
        table = pd.read_parquet(cache)
    else:                                                         # a stale table (other method or inputs) is rebuilt
        table = build_table(frames, src, calendar)
        atomic_write_bytes(cache, table.to_parquet(index=False))
        atomic_write_text(meta, key)
    s = daily_run(state, table, budget=a.budget, time_budget_s=a.time_budget)
    print(json.dumps({k: s[k] for k in ("method", "evaluated_today", "trials_total", "legacy_trials_counted",
                                        "bh_survivors", "validated_total", "remaining_hypotheses", "status")}), flush=True)
    for lead in s["new_leads"]:
        print("NEW LEAD", lead["direction"], lead["conditions"], lead["validation"], flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
