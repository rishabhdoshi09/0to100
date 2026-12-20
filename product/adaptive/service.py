"""The adaptive exploration lane in the running product.

    freeze(scan)   after a completed scan: rank the session's exploration cohort once, with the adaptive learner
                   and the fixed benchmark side by side, and keep the cohort so it can be settled later.
    settle()       after the close: every cohort whose 10-session window has ended is settled from the official
                   bars with the production rulebook; the outcomes teach the learners, drive the graded
                   rollback and the strategy monitor, and extend the forward record.
    lane(session)  the order the exploration lane uses (read-only): the adaptive order, minus candidates whose
                   every setup is suspended; empty while the lane itself is suspended.
    summary()      what the desk shows: state, reasons, what changed, adaptive against the benchmark.

The learner only orders exploration candidates. It never changes a size, a limit or a label, never touches the
VALIDATED or frozen prospective lanes, and any failure here leaves the fixed benchmark ordering in control.
Cold start uses product/adaptive/seed_state.json, statistics learned on the historical replay (admissible
history up to October 2025; the reserved holdout is not in it). The forward record below is FORWARD SHADOW
evidence: real sessions settled from official bars, no capital. It is kept apart from replay and synthetic results.
"""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from product.adaptive import features as FX
from product.adaptive.monitor import StrategyMonitor
from product.adaptive.ranker import AdaptiveRanker, Config, evidence

HORIZON = 10
TOP = 5
LANE = "EXPLORATION_LANE"
RISK_PCT = 0.5
NAME_CAP_PCT = 10.0
FORWARD = "FORWARD SHADOW · real sessions settled from official bars · no capital"
HERE = Path(__file__).resolve().parent
SEED, FILL_MODEL, LEAD = HERE / "seed_state.json", HERE / "fill_model.json", HERE / "lead_ALR-L1.json"
_lock = threading.RLock()


def root() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "adaptive"                    # under logs so that release backup and rollback carry the learning


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _read(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _repair_torn_tail(path: Path) -> None:
    """Quarantine an incomplete final fragment (no trailing newline) left by a power cut mid-append.

    A committed row always ends with a newline (written and fsynced as one line). Without this, the next append
    lands on the fragment's line and turns BOTH into one unparseable row, blocking forward evidence for good (the
    owner's Mac lost power mid-write repeatedly on 20 Dec 2026). The fragment's cohort was never marked settled,
    so it is re-appended whole; the fragment itself is kept in ``<name>.torn`` for audit."""
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size == 0:
        return
    with path.open("rb+") as fh:
        fh.seek(size - 1)
        if fh.read(1) == b"\n":
            return
        fh.seek(0)
        data = fh.read()
        keep = data.rfind(b"\n") + 1
        with path.with_name(path.name + ".torn").open("ab") as q:
            q.write(data[keep:] + b"\n")
            q.flush()
            os.fsync(q.fileno())
        fh.truncate(keep)
        fh.flush()
        os.fsync(fh.fileno())


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_torn_tail(path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=_plain) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _forward_sessions(path: Path):
    """One settled cohort per signal session. Never skip a damaged checkpoint."""
    seen = {}
    try:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
    except FileNotFoundError:
        return [], None
    except (OSError, UnicodeError):
        return [], "UNREADABLE_LEDGER"
    if lines and not text.endswith("\n"):
        lines = lines[:-1]                     # an incomplete final append was never committed (see _append)
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            session, arms = row["session"], row["arms"]
            if not isinstance(session, str) or not session.strip() or not isinstance(arms, dict):
                raise ValueError
            if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in arms.values()):
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            return [], "INVALID_FORWARD_ROW"
        if session in seen and seen[session] != row:
            return [], "CONFLICTING_SESSION"
        seen[session] = row
    return list(seen.values()), None


def eff_r(fill: float, exit_px: float, stop: float, cost_pct: float) -> float:
    """Rupee result over the risk budget with the desk's sizing: risk budget / stop distance, capped at 10% of capital."""
    risk = fill - stop
    if not (risk > 0 and fill > 0):
        return 0.0
    per_budget = min(1.0 / risk, (NAME_CAP_PCT / RISK_PCT) / fill)
    return float(per_budget * ((exit_px - fill) - fill * cost_pct / 100.0))


def settle_plan(plan: Sequence[float], bars: Mapping[str, Sequence[float]] | None, *, stop_mult: float = 1.0,
                breakeven: bool = True) -> dict:
    """One candidate under the production rulebook (or the registered lead's variant). No bars: it never traded."""
    from core.costs import round_trip_cost_pct
    from core.evaluation_spec import simulate_trade
    entry, stop, target = (float(x) for x in plan)
    if not bars or not len(bars.get("close", [])) or not (stop < entry < target):
        return {"filled": False, "y": 0.0, "bars": 0}
    used_stop = entry - stop_mult * (entry - stop)
    res = simulate_trade(entry, used_stop, target, bars["high"], bars["low"], bars["close"], opens=bars["open"],
                         be_pct=None if breakeven else 0.0)
    if not res.filled:
        return {"filled": False, "y": 0.0, "bars": len(bars["close"])}
    return {"filled": True, "y": eff_r(res.fill_price, res.exit_price, used_stop, round_trip_cost_pct("CNC")), "outcome": res.outcome,
            "bars": len(bars["close"])}


def bars_after(frame, session: str, n: int = HORIZON) -> dict | None:
    if frame is None or not len(frame):
        return None
    keep = [str(i)[:10] > session for i in frame.index]
    f = frame[keep].head(n)
    if not len(f):
        return None
    return {k: f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")}


def market_regime(frames: Sequence[Any], session: str) -> tuple[str, dict]:
    """UP/DOWN and CALM/VOLATILE from the equal-weight return of the cohort's own names, as the replay defines them."""
    import pandas as pd
    cols = {}
    for i, f in enumerate(frames):
        if f is None or not len(f):
            continue
        s = pd.Series(f["close"].to_numpy(dtype=float), index=[str(x)[:10] for x in f.index])
        cols[i] = s[s.index <= session].tail(470)
    if len(cols) < 20:
        return "", {}
    m = pd.DataFrame(cols).sort_index().pct_change(fill_method=None).mean(axis=1, skipna=True).dropna()
    if len(m) < 170:
        return "", {}
    lvl = (1 + m).cumprod()
    vol = m.rolling(21, min_periods=15).std().dropna()
    med = float(vol.tail(252).median())
    up = bool(lvl.iloc[-1] > lvl.tail(200).mean())
    calm = bool(vol.iloc[-1] < med)
    return ("UP" if up else "DOWN") + ("_CALM" if calm else "_VOLATILE"), {"abnormal_volatility": bool(med > 0 and vol.iloc[-1] > 2.0 * med)}


class Service:
    def __init__(self, base: Path | None = None):
        self.base = Path(base) if base else root()
        self.ranker: AdaptiveRanker | None = None
        self.monitor: StrategyMonitor | None = None
        self.meta: dict = {}

    # ------------------------------------------------------------------ state --
    def _cohort_path(self, session: str) -> Path:
        return self.base / "cohorts" / f"{session}.json"

    def load(self) -> "Service":
        raw = _read(self.base / "state.json")
        if not (raw and raw.get("ranker")):
            raw = _read(self.base / "state.bak.json")                 # the save before last: a torn or missing file loses one session, not the learning
            if raw and raw.get("ranker"):
                raw.setdefault("meta", {})["recovered_from_backup_utc"] = datetime.now(timezone.utc).isoformat()
        if raw and raw.get("ranker"):
            self.ranker = AdaptiveRanker.from_state(raw["ranker"])
            self.monitor = StrategyMonitor.from_state(raw["monitor"])
            self.meta = dict(raw.get("meta") or {})
            return self
        seed = _read(SEED)
        if seed and seed.get("ranker") and list(seed["ranker"].get("features") or []) == list(FX.LIVE_FEATURES):
            self.ranker = AdaptiveRanker.from_state(seed["ranker"])
            self.ranker.pending.clear()
            self.ranker.window_start = len(self.ranker.history)        # the forward comparison starts on forward evidence
            self.meta = {"warm_start": {k: seed.get(k) for k in ("built_utc", "window", "sessions", "evidence_class", "cohorts_learned")},
                         "started_utc": datetime.now(timezone.utc).isoformat()}
            self.ranker._log("warm-start", "WARM_START", f"learners start from {seed.get('cohorts_learned')} historical cohorts "
                             f"({(seed.get('window') or ['?', '?'])[0]} to {(seed.get('window') or ['?', '?'])[1]}, historical simulation); "
                             "the comparison with the benchmark restarts on forward sessions")
        else:
            self.ranker = AdaptiveRanker(list(FX.LIVE_FEATURES), Config(horizon=HORIZON))
            self.meta = {"warm_start": None, "started_utc": datetime.now(timezone.utc).isoformat()}
        self.monitor = StrategyMonitor()                                # suspensions are earned on forward evidence only
        return self

    def save(self) -> None:
        cur = self.base / "state.json"
        if _read(cur):
            os.replace(cur, self.base / "state.bak.json")
        _write(cur, {"schema": "adaptive-service/1", "saved_utc": datetime.now(timezone.utc).isoformat(),
                                          "meta": self.meta, "ranker": self.ranker.to_state(), "monitor": self.monitor.to_state()})

    # ----------------------------------------------------------------- freeze --
    def freeze(self, scan: Mapping[str, Any] | None, *, history: Callable[[str], Any] | None = None,
               context: Mapping[str, Any] | None = None) -> dict:
        """Rank the session's exploration cohort once. A second call for the same session returns the frozen decision."""
        from product import daily_desk
        scan = dict(scan or {})
        session = str((scan.get("provenance") or {}).get("market_session_date") or scan.get("as_of_session") or "")[:10]
        records = [r for r in scan.get("records") or [] if isinstance(r, Mapping)]
        if not session or not records:
            return {"frozen": False, "reason": "NO_COMPLETED_SCAN"}
        with _lock:
            path = self._cohort_path(session)
            if path.exists():
                return {"frozen": False, "reason": "ALREADY_FROZEN", "session": session}
            self.load()
            frames: dict[str, Any] = {}

            def hist(sym: str):
                if history is None:
                    return None
                if sym not in frames:
                    try:
                        frames[sym] = history(sym)
                    except Exception:
                        frames[sym] = None
                return frames[sym]
            co = FX.cohort(records, session, rank=daily_desk.exploration_rank,
                           ready=lambda r: daily_desk._state(r)[0] in ("ENTER NOW", "RESEARCH ONLY"), history=hist)
            n = len(co["symbols"])
            if n == 0:
                return {"frozen": False, "reason": "NO_ELIGIBLE_CANDIDATE", "session": session}
            regime, flags = market_regime([frames.get(s) for s in co["symbols"]], session)
            ctx = dict(flags)
            ctx.update(context or {})
            if co["missing_share"] > 0.2:
                ctx["data_integrity_failed"] = True
            out = self.ranker.decide(session, co["symbols"], co["X"], co["bench"], regime=regime, context=ctx)
            order = [int(i) for i in out["order"]]
            lane_ok = self.monitor.weight(LANE) > 0.0
            blocked = {co["symbols"][i]: "every setup it carries is suspended by the strategy monitor; tracked in shadow"
                       for i in order if self.monitor.blocked(co["setups"][i])}
            lane = [i for i in order if co["symbols"][i] not in blocked][:TOP] if lane_ok else []
            mom = [(-(m if m is not None else -1e9), co["symbols"][i], i) for i, m in enumerate(co["mom_12_1"]) if m is not None]
            fill_p = fill_probability(co["X"])
            snap = {"schema": "adaptive-cohort/1", "session": session, "decided_utc": datetime.now(timezone.utc).isoformat(),
                    "symbols": co["symbols"], "plans": co["plans"], "setups": co["setups"], "bench": co["bench"], "final": out["final"],
                    "order": order, "regime": regime, "state": out["state"], "influence": out["influence"], "champion": out["champion"],
                    "missing_share": co["missing_share"], "crowding": out["crowding"], "abnormal": out["abnormal"],
                    "lane_suspended": not lane_ok, "blocked": blocked, "mom_12_1": co["mom_12_1"], "fill_p": fill_p,
                    "picks": {"benchmark": [int(i) for i in np.argsort(-co["bench"], kind="mergesort")[:TOP]], "adaptive": order[:TOP],
                              "lane": lane, "lead": [i for _, _, i in sorted(mom)[:TOP]]},
                    "settled": False}
            _write(path, snap)
            self.save()
            return {"frozen": True, "session": session, "candidates": n, "state": out["state"], "influence": out["influence"],
                    "champion": out["champion"], "lane": [co["symbols"][i] for i in lane]}

    # ----------------------------------------------------------------- settle --
    def settle(self, *, history: Callable[[str], Any], calendar: Sequence[str]) -> dict:
        """Settle every cohort whose window has ended, oldest first. Safe to call any number of times."""
        days = sorted({str(d)[:10] for d in calendar})
        pos = {d: i for i, d in enumerate(days)}
        done = []
        with _lock:
            files = sorted((self.base / "cohorts").glob("*.json")) if (self.base / "cohorts").exists() else []
            due = []
            for p in files:
                snap = _read(p)
                if not snap or snap.get("settled") or snap["session"] not in pos or pos[snap["session"]] + HORIZON >= len(days):
                    continue
                due.append((p, snap))
            if not due:
                return {"settled": 0, "pending": sum(1 for p in files if not (_read(p) or {}).get("settled"))}
            self.load()
            for p, snap in due:
                session = snap["session"]
                now = days[pos[session] + HORIZON]
                res, wide, missing = [], {}, 0
                for i, sym in enumerate(snap["symbols"]):
                    try:
                        bars = bars_after(history(sym), session)
                    except Exception:
                        bars = None
                    missing += bars is None
                    res.append(settle_plan(snap["plans"][i], bars))
                    if i in snap["picks"]["lead"]:
                        wide[i] = settle_plan(snap["plans"][i], bars, stop_mult=1.5, breakeven=False)
                y = np.asarray([r["y"] for r in res], dtype=float)
                filled = np.asarray([r["filled"] for r in res], dtype=bool)
                arms = {k: float(y[v].sum() / TOP) if len(v) else 0.0 for k, v in snap["picks"].items() if k != "lead"}
                arms["equal_weight"] = float(y.mean())
                arms["lead"] = float(sum(wide[i]["y"] for i in snap["picks"]["lead"]) / TOP) if snap["picks"]["lead"] else None
                self.ranker.feedback(session, y, now=now)
                per = {}
                for j, s in enumerate(FX.SIGNALS):
                    sel = np.asarray([s in st for st in snap["setups"]], dtype=bool)
                    if sel.any():
                        per[s] = (float(y[sel].mean()), int(sel.sum()))
                per[LANE] = (arms["adaptive"], TOP)
                self.monitor.feedback(per, now=now)
                row = {"session": session, "settled_on": now, "candidates": len(y), "fill_rate": float(filled.mean()), "arms": arms,
                       "state": snap["state"], "influence": snap["influence"], "regime": snap["regime"], "without_bars": int(missing),
                       "evidence": FORWARD}
                if snap.get("fill_p"):
                    p_fill = np.asarray(snap["fill_p"], dtype=float)
                    base = float((_read(FILL_MODEL) or {}).get("base_rate") or 0.64)
                    row["fill_brier"] = {"model": float(((p_fill - filled) ** 2).mean()), "base_rate": float(((base - filled) ** 2).mean())}
                _append(self.base / "forward.jsonl", row)
                snap.update({"settled": True, "settled_on": now, "y": [round(float(v), 5) for v in y], "filled": [bool(v) for v in filled]})
                _write(p, snap)
                done.append(session)
            self.save()
        return {"settled": len(done), "sessions": done}

    # ------------------------------------------------------------------- read --
    def lane(self, session: str) -> dict:
        snap = _read(self._cohort_path(session))
        if not snap:
            return {"available": False, "session": session}
        sym = snap["symbols"]
        return {"available": True, "session": session, "state": snap["state"], "influence": snap["influence"], "champion": snap["champion"],
                "lane_suspended": bool(snap.get("lane_suspended")), "blocked": dict(snap.get("blocked") or {}),
                "order": [sym[i] for i in snap["order"]], "lane": [sym[i] for i in snap["picks"]["lane"]],
                "benchmark": [sym[i] for i in snap["picks"]["benchmark"]], "adaptive": [sym[i] for i in snap["picks"]["adaptive"]],
                "fill_p": {sym[i]: p for i, p in enumerate(snap.get("fill_p") or [])}, "regime": snap.get("regime") or "",
                "candidates": len(sym)}

    def forward(self) -> dict:
        rows, error = _forward_sessions(self.base / "forward.jsonl")
        if error:
            return {"evidence": FORWARD, "sessions_settled": 0, "available": False, "error": error,
                    "text": "Forward evidence needs reconciliation. Statistics withheld."}
        out = {"evidence": FORWARD, "sessions_settled": len(rows)}
        if not rows:
            out["text"] = "No forward session has settled yet: each needs ten sessions after its scan."
            return out
        def series(a, b=None):
            return [r["arms"][a] - (r["arms"][b] if b else 0.0) for r in rows if r["arms"].get(a) is not None and (b is None or r["arms"].get(b) is not None)]
        out["r_per_slot"] = {a: evidence(series(a), HORIZON) for a in ("benchmark", "adaptive", "lane", "equal_weight")}
        out["adaptive_minus_benchmark"] = evidence(series("adaptive", "benchmark"), HORIZON)
        out["lane_minus_equal_weight"] = evidence(series("lane", "equal_weight"), HORIZON)
        fb = [r["fill_brier"] for r in rows if r.get("fill_brier")]
        if fb:
            m, b = float(np.mean([x["model"] for x in fb])), float(np.mean([x["base_rate"] for x in fb]))
            out["fill_probability"] = {"sessions": len(fb), "brier": m, "brier_base_rate": b, "skill": 1 - m / b if b > 0 else None}
        out["last"] = rows[-5:]
        return out

    def lead_status(self) -> dict:
        spec = _read(LEAD)
        if not spec:
            return {"registered": False}
        rows, error = _forward_sessions(self.base / "forward.jsonl")
        if error:
            return {"registered": True, "id": spec["id"], "lane": "SHADOW", "verdict": "BLOCKED",
                    "error": error, "evidence": FORWARD, "sessions_settled": 0}
        x = [r["arms"]["lead"] for r in rows if r["arms"].get("lead") is not None]
        ev = evidence(x, HORIZON)
        t = ev["mean"] / ev["se"] if ev.get("se") else None
        out = {"registered": True, "id": spec["id"], "name": spec["name"], "lane": "SHADOW", "sha256": spec.get("sha256"),
               "sessions_settled": len(x), "checkpoints": spec["test"]["checkpoints"], "verdict": "PENDING", "evidence": FORWARD}
        for cp in spec["test"]["checkpoints"]:
            if len(x) >= cp["sessions"]:
                e = evidence(x[: cp["sessions"]], HORIZON)
                tt = e["mean"] / e["se"] if e.get("se") else 0.0
                out.setdefault("reached", []).append({"sessions": cp["sessions"], "t": tt, "mean_r_per_slot": e["mean"], "bar": cp["t_min"],
                                                      "passed": bool(tt >= cp["t_min"])})
                if tt >= cp["t_min"]:
                    out["verdict"] = "PASSED ITS REGISTERED FORWARD TEST"
                elif cp is spec["test"]["checkpoints"][-1]:
                    out["verdict"] = "FAILED ITS REGISTERED FORWARD TEST"
        if out["verdict"] == "PENDING":
            nxt = next((c["sessions"] for c in spec["test"]["checkpoints"] if len(x) < c["sessions"]), None)
            out["text"] = f"{len(x)} of {nxt} sessions settled; no verdict before a registered checkpoint." if nxt else ""
            _ = t
        return out

    def summary(self, session: str = "") -> dict:
        with _lock:
            self.load()
            r, m = self.ranker.summary(60), self.monitor.summary()
        files = sorted(p.stem for p in (self.base / "cohorts").glob("*.json")) if (self.base / "cohorts").exists() else []
        session = session or (files[-1] if files else "")
        today = self.lane(session) if session else {"available": False}
        prev = self.lane(files[files.index(session) - 1]) if session in files and files.index(session) > 0 else {"available": False}
        changed = {}
        if today.get("available"):
            changed["against_benchmark"] = {"added": [s for s in today["lane"] if s not in today["benchmark"]],
                                            "dropped": [s for s in today["benchmark"] if s not in today["lane"]]}
            if prev.get("available"):
                changed["against_previous_session"] = {"previous": prev["session"], "new": [s for s in today["lane"] if s not in prev["lane"]],
                                                       "gone": [s for s in prev["lane"] if s not in today["lane"]]}
        learned = [e for e in r["journal"] if e["action"] in ("WARM_START", "REPLACE", "REGIME_CHANGE", "RELEARN", "TRUST", "REDUCE", "ROLLBACK", "SAFETY_STOP")][-8:]
        stopped = [{"strategy": k, **v} for k, v in m["strategies"].items() if v["state"] != "TRUST"]
        text = {"COLD_START": "The learner has too few settled outcomes to rank; the fixed benchmark ordering is in control.",
                "TRUST": "The adaptive ranking orders the exploration lane.",
                "REDUCE": "The adaptive ranking trails the benchmark, not conclusively; it has half its influence.",
                "ROLLED_BACK": "The adaptive ranking trailed the benchmark conclusively; the benchmark ordering is in control.",
                "SAFETY_STOP": f"Safety stop: {r['stop_reason']}. The benchmark ordering is in control."}[r["state"]]
        return {"available": True, "session": session, "state": r["state"], "influence": r["influence"], "champion": r["champion"],
                "champion_text": r["learners"].get(r["champion"], ""), "text": text, "cohorts_learned": r["cohorts_learned"],
                "warm_start": self.meta.get("warm_start"), "today": today, "changed": changed, "learned": learned[::-1],
                "stopped_working": stopped, "strategy_events": m["journal"][-8:][::-1], "strategy_counts": m["counts"],
                "forward": self.forward(), "lead": self.lead_status(), "fill_model": fill_model_card(),
                "authority": "Orders exploration candidates only. It cannot raise a size or a limit, label anything VALIDATED, "
                             "or touch a frozen prospective lane. No external AI model runs here."}


def fill_probability(X: np.ndarray) -> list[float] | None:
    """Calibrated chance that the buy-stop fills within ten sessions (fitted on the historical replay). None without a model."""
    model = _read(FILL_MODEL)
    if not model or list(model.get("features") or []) != list(FX.LIVE_FEATURES) or not len(X):
        return None
    z = np.asarray(X, dtype=float) @ np.asarray(model["coef"], dtype=float) + float(model["intercept"])
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.interp(p, model["calibration"]["x"], model["calibration"]["y"])
    return [round(float(v), 4) for v in np.clip(p, 0.01, 0.99)]


def fill_model_card() -> dict:
    model = _read(FILL_MODEL) or {}
    if not model:
        return {}
    wf = {k: (model.get("walk_forward") or {}).get(k) for k in ("rows", "brier_skill", "skill_t", "calibration_gap", "years", "embargo_sessions")}
    return {"evidence_class": model.get("evidence_class"), "target": model.get("target"), "base_rate": model.get("base_rate"),
            "built_utc": model.get("built_utc"), "window": model.get("window"), "walk_forward": wf,
            "text": (f"Fill chance: {model.get('target')}. Fitted on the historical replay and scored walk-forward on "
                     f"{int(wf.get('rows') or 0):,} replayed candidates (Brier skill {float(wf.get('brier_skill') or 0):.2f}, "
                     f"calibration gap {100 * float(wf.get('calibration_gap') or 0):.1f} points). Not yet calibrated on forward sessions. "
                     "It is not a chance of profit: no model predicted profit better than the base rate.")}


# ------------------------------------------------------------ product entry points --
def _store():
    from data import bhavcopy_store as store
    return store


def _calendar(store) -> list[str]:
    longest: list[str] = []
    for sym in list(store.store_symbols())[:40]:
        frame = store.get_ohlcv(sym, tradable_only=False)
        if frame is not None and len(frame) > len(longest):
            longest = [str(i)[:10] for i in frame.index]
    return longest


def on_scan(scan: Mapping[str, Any] | None) -> dict:
    """Never raises: a failure leaves the benchmark ordering in control."""
    try:
        store = _store()
        return Service().freeze(scan, history=lambda s: store.get_ohlcv(s, tradable_only=False))
    except Exception as exc:
        return {"frozen": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def on_close() -> dict:
    try:
        store = _store()
        cal = _calendar(store)
        if not cal:
            return {"settled": 0, "reason": "NO_OFFICIAL_HISTORY"}
        return Service().settle(history=lambda s: store.get_ohlcv(s, tradable_only=False), calendar=cal)
    except Exception as exc:
        return {"settled": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}


def lane_for(session: str) -> dict:
    try:
        return Service().lane(session)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def desk_summary(session: str = "") -> dict:
    try:
        return Service().summary(session)
    except Exception as exc:
        return {"available": False, "text": f"Adaptive lane unavailable ({type(exc).__name__}); the benchmark ordering is in control."}


if __name__ == "__main__":
    s = desk_summary()
    print(json.dumps({k: s.get(k) for k in ("available", "session", "state", "influence", "champion", "text", "cohorts_learned", "warm_start")}, indent=1, default=str))
    _ = math
