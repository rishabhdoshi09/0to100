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
    """Atomic and durable: the data is fsynced before the rename and the directory after it, so a power cut leaves
    either the old file or the new one, never an empty or torn one (the host loses power repeatedly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, default=_plain))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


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


def _forward_sessions(path: Path, contract_id: str | None = None, *, legacy_ok: bool = True):
    """One settled cohort per signal session. Never skip a damaged checkpoint.

    ``contract_id`` (26 Dec 2026): the trade contract whose labels this ledger may hold. A row of another contract
    refuses the whole ledger (FOREIGN_CONTRACT_ROW): labels of different contracts never form one population. A row
    without a contract_id predates the tag and was produced by the incumbent rulebook labels; it is accepted only when
    ``legacy_ok`` (the incumbent service)."""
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
        if contract_id is not None and not _same_contract(row.get("contract_id"), contract_id, legacy_ok):
            return [], "FOREIGN_CONTRACT_ROW"
        if session in seen and seen[session] != row:
            return [], "CONFLICTING_SESSION"
        seen[session] = row
    return list(seen.values()), None


class ContractMismatch(RuntimeError):
    """Persisted learning state of one trade contract was offered to a service of another (never pooled)."""


def _same_contract(row_id, want: str, legacy_ok: bool) -> bool:
    """Does a stored row belong to the population of contract ``want``? An untagged (pre-26 Dec) row is the incumbent's."""
    if row_id is None:
        return bool(legacy_ok)
    return str(row_id) == str(want)


def eff_r(fill: float, exit_px: float, stop: float, cost_pct: float) -> float:
    """Rupee result over the risk budget with the desk's sizing: risk budget / stop distance, capped at 10% of capital."""
    risk = fill - stop
    if not (risk > 0 and fill > 0):
        return 0.0
    per_budget = min(1.0 / risk, (NAME_CAP_PCT / RISK_PCT) / fill)
    return float(per_budget * ((exit_px - fill) - fill * cost_pct / 100.0))


#: Outcome classes (22 Dec 2026). Only VALID_FILL and VALID_NO_FILL are labels: a buy-stop that was never triggered over
#: a complete, valid window is a real zero-R outcome; anything else is UNKNOWN and must never teach a learner. Before
#: this, a candidate with no bars (or an invalid plan) settled as an unfilled 0R and was fed to the ranker as a label.
VALID_FILL, VALID_NO_FILL = "VALID_FILL", "VALID_NO_FILL"
MISSING_DATA, INVALID_DATA = "MISSING_DATA", "INVALID_DATA"
INCOMPLETE_HORIZON, PENDING_SETTLEMENT = "INCOMPLETE_HORIZON", "PENDING_SETTLEMENT"
LABELLED = (VALID_FILL, VALID_NO_FILL)
OUTCOME_CLASSES = (VALID_FILL, VALID_NO_FILL, MISSING_DATA, INVALID_DATA, INCOMPLETE_HORIZON, PENDING_SETTLEMENT)
#: A cohort with more unknown outcomes than this teaches nothing (mirrors the freeze-time data-integrity bar).
MAX_UNKNOWN_SHARE = 0.2
_LOCAL_KEYS = ("statuses", "y", "filled", "_filled")          # kept in the cohort and the commit log, not in forward.jsonl


def settle_plan(plan: Sequence[float], bars: Mapping[str, Sequence[float]] | None, *, stop_mult: float = 1.0,
                breakeven: bool = True, status: str | None = None) -> dict:
    """One candidate under the production rulebook (or the registered lead's variant).

    ``status`` is the window status from :func:`bars_window`; anything but COMPLETE is an UNKNOWN outcome (y is NaN),
    never an unfilled zero."""
    from core.costs import round_trip_cost_pct
    from core.evaluation_spec import simulate_trade
    try:
        entry, stop, target = (float(x) for x in plan)
    except (TypeError, ValueError):
        return {"filled": False, "y": float("nan"), "bars": 0, "status": INVALID_DATA, "why": "unreadable plan"}
    if not all(math.isfinite(v) for v in (entry, stop, target)) or not (0 < stop < entry < target):
        return {"filled": False, "y": float("nan"), "bars": 0, "status": INVALID_DATA, "why": "plan is not stop < entry < target"}
    if status is None:                                         # legacy callers: judge the bars themselves
        status = "COMPLETE" if bars and len(bars.get("close", [])) >= HORIZON else (MISSING_DATA if not bars else INCOMPLETE_HORIZON)
    if status != "COMPLETE" or not bars:
        return {"filled": False, "y": float("nan"), "bars": len((bars or {}).get("close", []) or []),
                "status": status if status != "COMPLETE" else MISSING_DATA}
    used_stop = entry - stop_mult * (entry - stop)
    res = simulate_trade(entry, used_stop, target, bars["high"], bars["low"], bars["close"], opens=bars["open"],
                         be_pct=None if breakeven else 0.0)
    if not res.filled:
        return {"filled": False, "y": 0.0, "bars": len(bars["close"]), "status": VALID_NO_FILL}
    return {"filled": True, "y": eff_r(res.fill_price, res.exit_price, used_stop, round_trip_cost_pct("CNC")), "outcome": res.outcome,
            "bars": len(bars["close"]), "status": VALID_FILL}


def label_contract_id(stop_mult: float = 1.0, breakeven: bool = True) -> str:
    """Which trade contract produced a label (product.trade_contract). The learner's labels are the
    RULEBOOK_COUNTERFACTUAL_10D contract: a buy-stop resting ten sessions, held to the tenth session after the
    signal; NOT the paper execution contract. Variants (registered lead stop multiple / no trail) are tagged as
    such so they are never pooled with the base contract. (settle_plan's output is pinned and unchanged; readers that
    pool labels compare this id.)"""
    from product.trade_contract import RULEBOOK_COUNTERFACTUAL_10D as C
    if float(stop_mult) == 1.0 and breakeven:
        return C.contract_id
    return C.derive(name="RULEBOOK_COUNTERFACTUAL_10D_VARIANT",
                    breakeven_trigger_pct=C.breakeven_trigger_pct if breakeven else None,
                    note=f"stop_mult={float(stop_mult)}").contract_id


def settle_contract(contract, plan: Sequence[float], bars: Mapping[str, Sequence[float]] | None, *,
                    status: str | None = None) -> dict:
    """One candidate under an explicit trade contract (opt-in challenger labels; ``settle_plan`` is unchanged).

    ``status`` is the window status from :func:`bars_window` over ``contract.required_sessions`` sessions. Anything but
    COMPLETE, or a contract outcome that is not a label (MISSING_DATA / INVALID_DATA / INVALID_PLAN), is an UNKNOWN
    outcome (y NaN). A valid no-fill (NOT_TRIGGERED, EXPIRED, GAPPED_*) is a real 0 and a label."""
    from product import trade_contract as TC
    close = bars.get("close") if isinstance(bars, Mapping) else None
    n = len(close) if close is not None else 0
    if status is not None and status != "COMPLETE":
        return {"filled": False, "y": float("nan"), "bars": n, "status": status, "contract_status": status}
    out = TC.settle(contract, plan, bars)
    if out.status in TC.FILLED_STATUSES:
        cls = VALID_FILL
    elif out.status in TC.NO_FILL_STATUSES:
        cls = VALID_NO_FILL
    elif out.status == TC.MISSING_DATA:
        cls = MISSING_DATA
    else:
        cls = INVALID_DATA
    y = float(out.y) if out.is_label else float("nan")
    res = {"filled": bool(out.filled), "y": y, "bars": n, "status": cls, "contract_status": out.status}
    if out.filled:
        res.update(outcome=out.status, r=float(out.r))
    return res


def _widen(plan: Sequence[float], stop_mult: float) -> tuple:
    try:
        entry, stop, target = (float(x) for x in plan)
    except (TypeError, ValueError):
        return tuple(plan) if isinstance(plan, (list, tuple)) else (plan,)
    return entry, entry - stop_mult * (entry - stop), target


def window_sessions(calendar: Sequence[str], session: str, n: int = HORIZON) -> list[str] | None:
    """The exact ``n`` exchange sessions after ``session`` (None until all of them have happened)."""
    days = sorted({str(d)[:10] for d in calendar})
    if session not in days:
        return None
    i = days.index(session)
    win = days[i + 1:i + 1 + n]
    return win if len(win) == n else None


def bars_window(frame, session: str, window: Sequence[str] | None) -> tuple[dict | None, str]:
    """Bars for exactly the exchange sessions in ``window``, with a status.

    A missing candle inside the window is MISSING_DATA: the window is never stretched into the session after its end
    (the old ``head(n)`` read session eleven whenever one bar was absent), and it is never shortened either."""
    if not window:
        return None, INCOMPLETE_HORIZON
    if frame is None or not len(frame):
        return None, MISSING_DATA
    by_day, dup = {}, set()
    for pos, ix in enumerate(frame.index):
        d = str(ix)[:10]
        if d in by_day:
            dup.add(d)
        by_day.setdefault(d, pos)
    if dup & set(window):                                      # two bars for one session: which one is real is unknown
        return None, INVALID_DATA
    rows = [by_day.get(d) for d in window]
    if any(r is None for r in rows):
        return None, MISSING_DATA
    f = frame.iloc[rows]
    try:
        out = {k: f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")}
    except (KeyError, TypeError, ValueError):
        return None, INVALID_DATA
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(c)) and np.all(np.isfinite(o))):
        return None, MISSING_DATA
    if np.any(l <= 0) or np.any(h < l) or np.any(c > h * (1 + 1e-9)) or np.any(c < l * (1 - 1e-9)):
        return None, INVALID_DATA
    return out, "COMPLETE"


def bars_after(frame, session: str, n: int = HORIZON, *, calendar: Sequence[str] | None = None) -> dict | None:
    """Compatibility wrapper: the bars of the exact ``n`` calendar sessions after ``session`` (None if any is missing).

    Without a calendar the frame's own dates are the calendar, which cannot detect a missing candle; settlement always
    passes the exchange calendar."""
    if frame is None or not len(frame):
        return None
    cal = calendar if calendar is not None else [str(i)[:10] for i in frame.index]
    bars, status = bars_window(frame, session, window_sessions(cal, session, n))
    return bars if status == "COMPLETE" else None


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
    def __init__(self, base: Path | None = None, *, contract=None, warm_start: bool = True):
        """``contract`` (opt-in, 26 Dec 2026): a ``product.trade_contract.TradeContract`` whose settlement labels the
        cohorts (e.g. PAPER_PRODUCTION_EOD for the contract challenger). None = the incumbent: ``settle_plan`` over the
        ten sessions after the signal, exactly as before. A contract service keeps its own state root, waits for
        ``contract.required_sessions`` confirmed sessions, never warm-starts from the incumbent's seed and refuses any
        persisted row of another contract. ``warm_start=False`` cold-starts the incumbent too (laboratory pairing)."""
        self.contract = contract
        self.contract_id = contract.contract_id if contract is not None else label_contract_id()
        self.horizon = int(contract.required_sessions) if contract is not None else HORIZON
        self.warm_start = bool(warm_start) and contract is None
        if base:
            self.base = Path(base)
        elif contract is not None:
            self.base = root().parent / f"adaptive_{contract.name.lower()}"
        else:
            self.base = root()
        self.ranker: AdaptiveRanker | None = None
        self.monitor: StrategyMonitor | None = None
        self.meta: dict = {}

    def _owns(self, row_id) -> bool:
        return _same_contract(row_id, self.contract_id, self.contract is None)

    def _check_state(self, raw: Mapping[str, Any] | None, name: str) -> None:
        if raw and raw.get("ranker") and not self._owns(raw.get("contract_id")):
            raise ContractMismatch(f"{name} holds labels of contract {raw.get('contract_id') or 'untagged (incumbent)'}; "
                                   f"this service learns {self.contract_id}; populations are never pooled")

    # ------------------------------------------------------------------ state --
    def _cohort_path(self, session: str) -> Path:
        return self.base / "cohorts" / f"{session}.json"

    def load(self) -> "Service":
        raw = _read(self.base / "state.json")
        self._check_state(raw, "state.json")
        if not (raw and raw.get("ranker")):
            raw = _read(self.base / "state.bak.json")                 # the save before last: a torn or missing file loses one session, not the learning
            self._check_state(raw, "state.bak.json")
            if raw and raw.get("ranker"):
                raw.setdefault("meta", {})["recovered_from_backup_utc"] = datetime.now(timezone.utc).isoformat()
        if raw and raw.get("ranker"):
            self.ranker = AdaptiveRanker.from_state(raw["ranker"])
            self.monitor = StrategyMonitor.from_state(raw["monitor"])
            self.meta = dict(raw.get("meta") or {})
            return self
        seed = _read(SEED) if self.warm_start else None              # the seed holds incumbent labels only
        if seed and seed.get("ranker") and list(seed["ranker"].get("features") or []) == list(FX.LIVE_FEATURES):
            self.ranker = AdaptiveRanker.from_state(seed["ranker"])
            self.ranker.pending.clear()
            self.ranker.window_start = len(self.ranker.history)        # the forward comparison starts on forward evidence
            warm = {k: seed.get(k) for k in ("built_utc", "window", "sessions", "evidence_class", "cohorts_learned")}
            # Seeds built before 22 Dec 2026 counted a replay window with a missing bar as an unfilled 0R; such a seed
            # carries no label_integrity and is shown as unverified (it is a warm start only, never forward evidence).
            warm["label_integrity"] = seed.get("label_integrity") or (
                "UNVERIFIED: built before unknown outcomes were separated; windows with missing bars may count as 0R")
            self.meta = {"warm_start": warm, "started_utc": datetime.now(timezone.utc).isoformat()}
            self.ranker._log("warm-start", "WARM_START", f"learners start from {seed.get('cohorts_learned')} historical cohorts "
                             f"({(seed.get('window') or ['?', '?'])[0]} to {(seed.get('window') or ['?', '?'])[1]}, historical simulation); "
                             "the comparison with the benchmark restarts on forward sessions")
        else:
            self.ranker = AdaptiveRanker(list(FX.LIVE_FEATURES), Config(horizon=self.horizon))
            self.meta = {"warm_start": None, "started_utc": datetime.now(timezone.utc).isoformat()}
            if self.contract is not None:
                self.meta["warm_start_refused"] = ("the seed was learned on incumbent rulebook labels; a "
                                                   f"{self.contract.name} learner starts cold")
        self.monitor = StrategyMonitor()                                # suspensions are earned on forward evidence only
        return self

    def save(self) -> None:
        cur = self.base / "state.json"
        if _read(cur):
            os.replace(cur, self.base / "state.bak.json")
        _write(cur, {"schema": "adaptive-service/1", "contract_id": self.contract_id, "saved_utc": datetime.now(timezone.utc).isoformat(),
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
            fill_p = fill_probability(co["X"]) if self.contract is None else None   # its target is the 10-session resting fill
            snap = {"schema": "adaptive-cohort/1", "contract_id": self.contract_id, "session": session, "decided_utc": datetime.now(timezone.utc).isoformat(),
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
        """Settle every cohort whose window has ended, oldest first. Safe to call any number of times.

        Exactly-once learning (22 Dec 2026): per cohort the learner state is committed FIRST (state.json, fsynced, with the
        settled session and its forward row in ``meta.settle_log``), then the forward row is appended (idempotently), then
        the cohort file is marked settled. A crash between any two steps is repaired on the next call from the committed
        state: the learners are never fed a session twice and never lose one (before, a crash after the cohort was marked
        settled but before the final save silently dropped that session's learning)."""
        days = sorted({str(d)[:10] for d in calendar})
        done, recovered = [], []
        with _lock:
            files = sorted((self.base / "cohorts").glob("*.json")) if (self.base / "cohorts").exists() else []
            due, pending, refused = [], 0, []
            for p in files:
                snap = _read(p)
                if not snap or snap.get("settled"):
                    continue
                if not self._owns(snap.get("contract_id")):
                    refused.append({"session": snap.get("session"), "contract_id": snap.get("contract_id"),
                                    "reason": "FOREIGN_CONTRACT_COHORT"})
                    continue
                win = window_sessions(days, snap["session"], self.horizon)
                if win is None:
                    pending += 1                                       # PENDING_SETTLEMENT: its ten sessions have not all happened
                    continue
                due.append((p, snap, win))
            if not due:
                return {"settled": 0, "pending": pending, **({"refused": refused} if refused else {})}
            self.load()
            log = self.meta.setdefault("settle_log", {})
            for p, snap, win in due:
                session = snap["session"]
                if session in log and not self._owns(log[session].get("contract_id")):
                    refused.append({"session": session, "contract_id": log[session].get("contract_id"),
                                    "reason": "FOREIGN_CONTRACT_SETTLE_LOG"})
                    continue
                if session in log:                                     # learning already committed: finish the interrupted steps only
                    row = log[session]
                    self._append_forward(row)
                    self._mark_settled(p, snap, row)
                    recovered.append(session)
                    continue
                row, y, statuses = self._outcomes(snap, win, history)
                if row["admissible"]:
                    self.ranker.feedback(session, y, now=row["settled_on"])
                    per = {}
                    known = np.isfinite(y)
                    for s in FX.SIGNALS:
                        sel = np.asarray([s in st for st in snap["setups"]], dtype=bool) & known
                        if sel.any():
                            per[s] = (float(y[sel].mean()), int(sel.sum()))
                    if row["arms"].get("adaptive") is not None:
                        per[LANE] = (row["arms"]["adaptive"], TOP)
                    self.monitor.feedback(per, now=row["settled_on"])
                else:
                    self.ranker.pending.pop(session, None)              # unknown outcomes teach nothing; the decision is closed
                    self.ranker._log(row["settled_on"], "NO_LEARNING", f"session {session}: {row['unknown']} of {row['candidates']} "
                                     "outcomes unknown (missing or invalid data); nothing was learned from it")
                row["statuses"] = statuses
                row["y"] = [round(float(v), 5) if math.isfinite(v) else None for v in y]
                row["filled"] = [bool(v) for v in row.pop("_filled")]
                log[session] = row
                for old in sorted(log)[:-120]:                         # bounded: only the recent commits are needed for recovery
                    log.pop(old, None)
                self.save()                                            # commit point
                self._append_forward(row)
                self._mark_settled(p, snap, row)
                done.append(session)
        out = {"settled": len(done), "sessions": done, "recovered": recovered, "pending": pending}
        if refused:
            out["refused"] = refused
        return out

    def _outcomes(self, snap: Mapping[str, Any], win: Sequence[str], history: Callable[[str], Any]) -> tuple[dict, np.ndarray, list[str]]:
        session, now = snap["session"], win[-1]
        res, wide = [], {}
        for i, sym in enumerate(snap["symbols"]):
            try:
                bars, status = bars_window(history(sym), session, win)
            except Exception:
                bars, status = None, MISSING_DATA
            if self.contract is None:
                res.append(settle_plan(snap["plans"][i], bars, status=status))
                if i in snap["picks"]["lead"]:
                    wide[i] = settle_plan(snap["plans"][i], bars, stop_mult=1.5, breakeven=False, status=status)
                continue
            res.append(settle_contract(self.contract, snap["plans"][i], bars, status=status))
            if i in snap["picks"]["lead"]:
                wide[i] = settle_contract(self.contract.derive(breakeven_trigger_pct=None), _widen(snap["plans"][i], 1.5),
                                          bars, status=status)
        statuses = [r["status"] for r in res]
        y = np.asarray([r["y"] for r in res], dtype=float)
        known = np.isfinite(y)
        filled = np.asarray([r["filled"] for r in res], dtype=bool)
        unknown = int((~known).sum())
        admissible = bool(len(y)) and unknown <= MAX_UNKNOWN_SHARE * len(y) and int(known.sum()) >= 5

        def arm(idx) -> float | None:
            # R per slot over the slots whose outcome is known: an empty slot or a valid no-fill is a real 0R, an unknown
            # outcome leaves the slot out (never counted as zero). Identical to the old sum/TOP when nothing is unknown.
            idx = list(idx)
            k = sum(1 for i in idx if not known[i])
            slots = TOP - k
            return float(sum(y[i] for i in idx if known[i]) / slots) if slots > 0 else None
        arms = {k: (arm(v) if admissible else None) for k, v in snap["picks"].items() if k != "lead"}
        arms["equal_weight"] = float(y[known].mean()) if admissible and known.any() else None
        lead = snap["picks"]["lead"]
        lead_known = [i for i in lead if math.isfinite(wide[i]["y"])]
        lead_slots = TOP - (len(lead) - len(lead_known))
        arms["lead"] = float(sum(wide[i]["y"] for i in lead_known) / lead_slots) if admissible and lead and lead_slots > 0 else None
        counts = {c: statuses.count(c) for c in OUTCOME_CLASSES if statuses.count(c)}
        row = {"session": session, "settled_on": now, "window": [win[0], win[-1]], "candidates": len(y),
               "fill_rate": float(filled[known].mean()) if known.any() else None, "arms": arms,
               "state": snap["state"], "influence": snap["influence"], "regime": snap["regime"],
               "without_bars": int(statuses.count(MISSING_DATA)), "unknown": unknown, "outcomes": counts,
               "admissible": admissible, "evidence": FORWARD, "contract_id": self.contract_id, "_filled": filled.tolist()}
        if snap.get("fill_p") and admissible:
            p_fill = np.asarray(snap["fill_p"], dtype=float)[known]
            base = float((_read(FILL_MODEL) or {}).get("base_rate") or 0.64)
            f = filled[known]
            row["fill_brier"] = {"model": float(((p_fill - f) ** 2).mean()), "base_rate": float(((base - f) ** 2).mean())}
        return row, y, statuses

    def _append_forward(self, row: Mapping[str, Any]) -> None:
        """Append one settled row unless that exact row is already committed (idempotent recovery)."""
        path = self.base / "forward.jsonl"
        rows, _ = _forward_sessions(path)                     # idempotency check only; readers enforce the contract
        clean = {k: v for k, v in row.items() if k not in _LOCAL_KEYS}
        if any(r.get("session") == clean["session"] for r in rows):
            return
        _append(path, clean)

    def _mark_settled(self, path: Path, snap: dict, row: Mapping[str, Any]) -> None:
        snap = dict(snap)
        snap.update({"settled": True, "settled_on": row["settled_on"], "window": row.get("window"), "y": row.get("y"),
                     "filled": row.get("filled"), "statuses": row.get("statuses"), "admissible": row.get("admissible")})
        _write(path, snap)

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
        rows, error = _forward_sessions(self.base / "forward.jsonl", self.contract_id, legacy_ok=self.contract is None)
        if error:
            return {"evidence": FORWARD, "sessions_settled": 0, "available": False, "error": error,
                    "text": "Forward evidence needs reconciliation. Statistics withheld."}
        out = {"evidence": FORWARD, "sessions_settled": len(rows)}
        if not rows:
            out["text"] = "No forward session has settled yet: each needs ten sessions after its scan."
            return out
        def series(a, b=None):
            return [r["arms"][a] - (r["arms"][b] if b else 0.0) for r in rows if r["arms"].get(a) is not None and (b is None or r["arms"].get(b) is not None)]
        out["r_per_slot"] = {a: evidence(series(a), self.horizon) for a in ("benchmark", "adaptive", "lane", "equal_weight")}
        out["adaptive_minus_benchmark"] = evidence(series("adaptive", "benchmark"), self.horizon)
        out["lane_minus_equal_weight"] = evidence(series("lane", "equal_weight"), self.horizon)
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
        rows, error = _forward_sessions(self.base / "forward.jsonl", self.contract_id, legacy_ok=self.contract is None)
        if error:
            return {"registered": True, "id": spec["id"], "lane": "SHADOW", "verdict": "BLOCKED",
                    "error": error, "evidence": FORWARD, "sessions_settled": 0}
        x = [r["arms"]["lead"] for r in rows if r["arms"].get("lead") is not None]
        ev = evidence(x, self.horizon)
        t = ev["mean"] / ev["se"] if ev.get("se") else None
        out = {"registered": True, "id": spec["id"], "name": spec["name"], "lane": "SHADOW", "sha256": spec.get("sha256"),
               "sessions_settled": len(x), "checkpoints": spec["test"]["checkpoints"], "verdict": "PENDING", "evidence": FORWARD}
        for cp in spec["test"]["checkpoints"]:
            if len(x) >= cp["sessions"]:
                e = evidence(x[: cp["sessions"]], self.horizon)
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
        return {"available": True, "session": session, "settlement": settlement_status(self.base), "state": r["state"], "influence": r["influence"], "champion": r["champion"],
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
    """The exchange sessions that actually happened: the validated official archives on disk (holidays excluded).

    Falls back to the longest stored frame only when the archive list is unavailable; that fallback cannot see a
    session every sampled name missed, so the archive list is preferred."""
    try:
        official = [d.isoformat() for d in store._dates_on_disk()]
    except Exception:
        official = []
    if len(official) > HORIZON:
        return official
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


def settlement_calendar(store, *, today=None, logs=None, level=None) -> tuple[list[str], set[str], dict]:
    """(calendar, unconfirmed, diagnostics) for settlement: VERIFIED exchange sessions whose prices are CONFIRMED.

    25 Dec 2026: the observed calendar came from official archives on disk only, so with nse_web refused (vendor EOD
    sessions live in logs/bhav_vendor) it froze at the last official file and adaptive learning stalled silently; and a
    session missing from the data could never appear in the calendar, so a window could stretch over it.
    Now:
    - sessions come from the verified exchange calendar (research nse_calendar) and stop at the first UNVERIFIED year,
      so windows into it stay pending, like every other evaluation path;
    - a session counts once its prices are confirmed (OFFICIAL archive or VENDOR_FINAL); the calendar ends before the
      first trailing unconfirmed session, so a provisional close never settles a window (it waits for finalisation);
    - an older verified session that never became confirmed stays IN the calendar and is returned in ``unconfirmed``:
      its bars are withheld, so a window through it is MISSING_DATA (teaches nothing) and is never stretched."""
    from datetime import date as _date, timedelta as _td
    from research.intelligence.data import nse_calendar as CAL
    official = sorted(d.isoformat() for d in store._dates_on_disk())
    if not official:
        return [], set(), {"reason": "NO_OFFICIAL_HISTORY"}
    hol = CAL.load_holidays()
    covered = CAL.covered_years(hol)
    if level is None:
        level = _confirmed_vendor_level(logs, store=store)
    from core.market_clock import today_ist
    end = today or today_ist()
    off = set(official)
    holds_vendor = getattr(store, "vendor_merged_sha", None)

    def _official_held(x) -> bool:                   # official on disk AND this store holds its rows (review A-M1)
        return x.isoformat() in off and not (callable(holds_vendor) and holds_vendor(x))
    if not covered:
        # No verified year (e.g. a holiday amendment broke the digest): STALL. Review R4-M1: an "official files only"
        # calendar drops vendor-served and not-yet-re-merged sessions, so windows silently stretch. Waiting is safe;
        # settle_log keeps every cohort pending until a verified calendar returns.
        return [], set(), {"reason": "EXCHANGE_CALENDAR_UNAVAILABLE: no VERIFIED_COMPLETE calendar year",
                           "calendar_end": None, "pending_tail": 0, "unconfirmed_interior": [], "awaiting_repair": [],
                           "first_uncovered_year": None, "stalled": True}
    first_cov = min(covered)
    # Years before the first verified year: the official archives themselves are the sessions (each file proves one).
    prefix = [_date.fromisoformat(x) for x in official if _date.fromisoformat(x).year < first_cov]
    sessions, uncovered = list(prefix), None
    d = max(_date(first_cov, 1, 1), _date.fromisoformat(official[0]))
    while d <= end:
        if d.year not in covered:                                      # an unverified year after the verified span
            uncovered = d.year
            break
        if CAL.is_session(d, hol):
            sessions.append(d)
        d += _td(days=1)
    confirmed = [_official_held(x) or (x.year >= first_cov and level(x) in ("OFFICIAL", "VENDOR_FINAL"))
                 for x in sessions]
    last = max((i for i, c in enumerate(confirmed) if c), default=-1)
    # Repair grace (review M2): an unconfirmed session within REPAIR_HORIZON sessions of the last confirmed one may still
    # be finalised (one late name keeps a whole session provisional), so the calendar WAITS before it instead of
    # withholding it; only older unconfirmed sessions are treated as permanent gaps (bars withheld, never stretched).
    young = [i for i in range(max(0, last - REPAIR_HORIZON + 1), last + 1) if not confirmed[i]]
    end_i = (min(young) - 1) if young else last
    while end_i >= 0 and not confirmed[end_i]:                       # never end the calendar on a withheld session
        end_i -= 1
    cal = [x.isoformat() for x in sessions[:end_i + 1]]
    unconfirmed = {x.isoformat() for x, c in zip(sessions[:end_i + 1], confirmed[:end_i + 1]) if not c}
    return cal, unconfirmed, {"verified_sessions": len(sessions), "calendar_end": cal[-1] if cal else None,
                              "pending_tail": len(sessions) - len(cal), "unconfirmed_interior": sorted(unconfirmed),
                              "awaiting_repair": [sessions[i].isoformat() for i in young],
                              "first_uncovered_year": uncovered}


def _repair_horizon() -> int:
    """Grace = the vendor repair window + 1 (review N-M3: a session finalised on any repair retry must not have closed
    its cohorts as NO_LEARNING first)."""
    try:
        from data.eod_failover import REPAIR_LOOKBACK_SESSIONS
        return int(REPAIR_LOOKBACK_SESSIONS) + 1
    except Exception:
        return 11


REPAIR_HORIZON = _repair_horizon()


def _confirmed_vendor_level(logs=None, store=None):
    """Level function for settlement (review M1): a vendor session counts as VENDOR_FINAL only when failover is on AND the
    store has merged exactly the current final file (eod_failover.applied sha256 == file sha256, level VENDOR_FINAL).
    Otherwise the bars the settling process reads may be missing or still provisional, so the session is unconfirmed."""
    from data import eod_failover as EF
    from core.runtime_paths import logs_dir
    lg = logs or logs_dir()
    enabled = EF.vendor_enabled()
    held = EF.applied(lg) if enabled else {}

    def level(d):
        lv = EF.session_level(lg, d)
        mine = getattr(store, "vendor_merged_sha", None)
        if lv == "OFFICIAL":                       # review A-M1: the store may still hold the earlier vendor rows
            return "UNCONFIRMED" if (callable(mine) and mine(d)) else lv
        if lv != "VENDOR_FINAL" or not enabled:
            return "UNCONFIRMED" if lv == "VENDOR_FINAL" else lv
        path = EF.vendor_day_file(lg, d)
        if path is None:
            return "UNCONFIRMED"
        current = EF._csv_sha(path)
        if callable(mine):                         # review N-M1: what THIS process's store merged, not applied.json
            ok = mine(d) == current
        else:                                      # no per-store record available: the shared record (weaker)
            rec = held.get(d.isoformat()) or {}
            ok = rec.get("level") == "VENDOR_FINAL" and rec.get("sha256") == current
        return "VENDOR_FINAL" if ok else "UNCONFIRMED"
    return level


def _withhold(frame, days: set[str]):
    if frame is None or not days or not len(frame):
        return frame
    keep = [str(ix)[:10] not in days for ix in frame.index]
    return frame[keep]


def _record_settlement_status(base, out: Mapping[str, Any], diag: Mapping[str, Any]) -> None:
    """Persist why cohorts are (not) settling (review M3: the job discarded on_close's result), for the desk/summary."""
    try:
        from core.atomic_io import atomic_write_text
        why = []
        if diag.get("stalled"):
            why.append("SETTLEMENT STALLED: " + str(out.get("reason") or out.get("error") or "no calendar"))
        if diag.get("first_uncovered_year"):
            why.append(f"cohorts needing {diag['first_uncovered_year']} sessions wait for a VERIFIED {diag['first_uncovered_year']} "
                       "NSE holiday calendar")
        if diag.get("pending_tail") and not diag.get("awaiting_repair"):
            why.append(f"{diag['pending_tail']} trailing session(s) not confirmed in this store yet (vendor final not merged "
                       "or a vendor outage); settlement waits")
        if diag.get("awaiting_repair"):
            why.append(f"{len(diag['awaiting_repair'])} recent session(s) await price finalisation")
        if diag.get("unconfirmed_interior"):
            why.append(f"{len(diag['unconfirmed_interior'])} older session(s) never confirmed: windows through them teach nothing")
        rec = {"checked_utc": datetime.now(timezone.utc).isoformat(), "settled": out.get("settled"),
               "pending": out.get("pending"), "calendar": dict(diag), "why_pending": why}
        atomic_write_text(Path(base) / "settlement_status.json", json.dumps(rec, indent=1, default=str))
    except Exception:
        pass


def settlement_status(base=None) -> dict:
    p = Path(base or Service().base) / "settlement_status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def on_close() -> dict:
    try:
        store = _store()
        cal, unconfirmed, diag = settlement_calendar(store)
        if not cal:
            out = {"settled": 0, "reason": diag.get("reason") or "NO_VERIFIED_CONFIRMED_SESSIONS"}
            _record_settlement_status(Service().base, out, {**diag, "stalled": True})      # review N-M2: never silent
            return {**out, "calendar": diag}
        svc = Service()
        out = svc.settle(history=lambda s: _withhold(store.get_ohlcv(s, tradable_only=False), unconfirmed), calendar=cal)
        _record_settlement_status(svc.base, out, diag)
        return {**out, "calendar": diag}
    except Exception as exc:
        out = {"settled": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}
        try:
            _record_settlement_status(Service().base, out, {"stalled": True})
        except Exception:
            pass
        return out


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
