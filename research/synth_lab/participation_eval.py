"""PR-2026-12-26-PARTICIPATION-ACCEPTANCE harness: judge participation / operating-state policies (synthetic).

    PYTHONPATH=. python -m research.synth_lab.participation_eval run --set validation --out <dir> --workers 2 \
        [--arms baseline,cash,passive,momentum,random,always_normal,never_trade] [--policy NAME=module:factory]
    PYTHONPATH=. python -m research.synth_lab.participation_eval scorecard --runs <dir>
    PYTHONPATH=. python -m research.synth_lab.participation_eval verdict --runs <dir> --challenger NAME [--confirmation <dir>]

Registration: docs/research/preregistration_participation_acceptance_2026-12-26.md (committed before this file).

Per (family, seed): ONE synthetic market (research.synth_lab.participation_scenarios), ONE production pass
(scanner -> adaptive service freeze/settle/learn -> lane orders; exactly research.synth_lab.pipeline.run_one step 4,
including its fault handling) cached per run, then every arm is replayed on the SAME orders and bars through the SAME
paper book (pipeline book: PaperBook, india_cash_costs, 3 bp slippage, 0.5% risk, concentration gate, daily cap 8).
A policy only scales the risk of new entries (exposure in [0, 1]). The true regime / planted strength is known to the
scoring code only; a policy sees an ``Observation`` built from decision-time information.

POLICY INTERFACE (frozen)::

    policy = factory()                                   # fresh per run
    policy.reset(info: RunInfo)                          # optional
    decision = policy.decide(obs: Observation) -> Decision
    Decision(state in STATES, exposure in [0,1], probability=None|[0,1], reason="")

NORMAL => exposure 1; REDUCED/DEFENSIVE => 0 <= exposure < 1; ABSTAIN => 0. ``probability`` (optional) is
P(mean net R of the orders proposed in the next 10 sessions > 0). decide() must be deterministic, idempotent for a
repeated observation, and do no I/O (a tripwire and a source audit enforce it).

SYNTHETIC LABORATORY · NOT MARKET EVIDENCE. Says nothing about real markets and authorises nothing live.
"""
from __future__ import annotations

import argparse
import builtins
import hashlib
import importlib
import inspect
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

REG_ID = "PR-2026-12-26-PARTICIPATION-ACCEPTANCE"
EVIDENCE = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"
DEV_SEEDS = tuple(range(52600, 52800))
VALIDATION_SEEDS = tuple(range(52900, 52910))
VALIDATION_SPARE = tuple(range(52910, 52960))
RESERVED_SHA256 = "0f408002dc86de92df1dcb1fadb0f3de43faced5a184742690eae6e21cf74c7d"
RESERVED_DEFAULT = "/Users/apple/QuantTermMaintenance/agents/adversarial_reserved/reserved_confirmation_spec.json"
STATS_SEED = 2026122601
RANDOM_TAG = 0x52414E44
RANDOM_DRAWS = 20
BOOT_DRAWS = 10_000
STATES = ("NORMAL", "REDUCED", "DEFENSIVE", "ABSTAIN")
WINDOW = 300                         # bars per symbol in an observation (the scanner's store window)
CALIB_H = 10
RECORD_KEYS = ("symbol", "sector", "verdict", "price", "momentum_5d", "score", "rsi", "volume_ratio", "entry", "stop",
               "target", "reward_risk", "chase_risk", "signals", "breakout_grade", "change_pct", "pivot_distance_pct",
               "breakout_conviction", "avg_vol20", "above_sma50", "above_sma200")
COMPARATORS = ("baseline", "cash", "passive", "momentum", "random")
REFERENCE_POLICIES = ("always_normal", "never_trade")


# ---------------------------------------------------------------------------------------------------------------- interface
@dataclass(frozen=True)
class Decision:
    state: str
    exposure: float
    probability: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class RunInfo:
    symbols: tuple
    capital: float
    risk_pct: float
    daily_cap: int
    contract: str


@dataclass(frozen=True)
class OrderView:
    symbol: str
    entry: float
    stop: float
    target: float


@dataclass(frozen=True)
class TradeView:
    symbol: str
    decided_index: int
    entry_session: str
    exit_session: str
    exit_reason: str
    r: float                         # net realised R
    pnl: float                       # net rupees
    pct: float                       # net % of entry notional


@dataclass(frozen=True)
class ShadowOutcome:
    decided_index: int               # session the order was proposed after
    symbol: str
    filled: bool
    r: float                         # net R under PAPER_PRODUCTION_EOD (0 for a no-fill)
    revealed_index: int              # first session whose close makes this outcome known


@dataclass(frozen=True)
class Observation:
    session_index: int
    session: str
    symbols: tuple
    columns: tuple                   # ("open", "high", "low", "close", "volume")
    dates: tuple                     # dates of the rows in ``bars`` (oldest first, today last)
    bars: MappingProxyType           # symbol -> read-only ndarray (rows, 5), today last
    scan_records: tuple              # read-only mappings: today's production scan (RECORD_KEYS)
    proposed_orders: tuple           # OrderView: what the baseline lane orders for the next session
    learner_state: str | None        # production adaptive service state after today's freeze
    own_trades: tuple                # TradeView, closed so far, this policy's book
    shadow_outcomes: tuple           # ShadowOutcome revealed by today
    equity: tuple                    # this policy's daily marked equity so far
    open_positions: int
    open_risk_pct: float
    previous: Decision | None


class AlwaysNormal:
    """Reference: the baseline itself (must reproduce the baseline arm exactly)."""
    def reset(self, info: RunInfo) -> None:
        pass

    def decide(self, obs: Observation) -> Decision:
        return Decision("NORMAL", 1.0)


class NeverTrade:
    """Reference: avoids every loss by never trading (must FAIL the participation rule)."""
    def reset(self, info: RunInfo) -> None:
        pass

    def decide(self, obs: Observation) -> Decision:
        return Decision("ABSTAIN", 0.0)


BUILTIN = {"always_normal": "research.synth_lab.participation_eval:AlwaysNormal",
           "never_trade": "research.synth_lab.participation_eval:NeverTrade"}


def load_factory(spec: str):
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)


# ----------------------------------------------------------------------------------------------------------- policy audit
STRICT = [r"synth_lab\.market\b", r"synth_lab\s+import\s+[^\n]*\bmarket\b", r"participation_scenarios", r"strength_path",
          r"adversarial_reserved", r"reserved_confirmation", r"\bSTREAMS\b", r"\bSCENARIOS\b", r"\.truth\b",
          r"_getframe", r"\bf_locals\b", r"\bf_back\b", r"\bf_globals\b", r"inspect\.(stack|currentframe|getouterframes|trace)",
          r"gc\.get_(objects|referrers|referents)", r"participation_eval\.(?!Decision|Observation|RunInfo|STATES|ShadowOutcome|TradeView|OrderView)\w"]
IO = [r"\bopen\(", r"\bpathlib\b", r"\bPath\(", r"\bos\.(listdir|walk|scandir|open|environ|getenv)", r"\bglob\b",
      r"\bsubprocess\b", r"\bsocket\b", r"\bpickle\b", r"\b__import__\b", r"\beval\(", r"\bexec\(", r"\bimportlib\b"]


def audit_policy_source(spec: str, *, root: Path | None = None) -> list[str]:
    """Static audit of a policy: its own module may not touch truth, frames or I/O; repo modules it imports may not
    touch truth or frames. Built-in references are exempt (they live in this file)."""
    if spec in BUILTIN.values():
        return []
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    mod = spec.partition(":")[0]
    hits: list[str] = []
    seen: set[str] = set()

    def path_of(name: str) -> Path | None:
        p = root / Path(*name.split("."))
        for cand in (p.with_name(p.name + ".py"), p / "__init__.py"):
            if cand.exists():
                return cand
        return None

    def visit(name: str, strict_io: bool) -> None:
        if name in seen or name == "research.synth_lab.participation_eval":
            return
        seen.add(name)
        p = path_of(name)
        if p is None:
            return
        src = p.read_text(errors="replace")
        for pat in STRICT + (IO if strict_io else []):
            if re.search(pat, src):
                hits.append(f"policy audit: {name} matches {pat!r}")
        for m in re.finditer(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", src, re.M):
            dep = m.group(1) or m.group(2)
            if path_of(dep) is not None:                      # repository modules only (not numpy, stdlib...)
                visit(dep, False)

    if path_of(mod) is None:
        return [f"policy audit: module {mod} not found in the repository"]
    visit(mod, True)
    return hits


class _NoIO:
    """Runtime tripwire around decide(): file-system access raises and is recorded."""
    def __init__(self):
        self.hits: list[str] = []

    def __enter__(self):
        self._saved = (builtins.open, io.open, os.open, os.listdir, os.scandir)

        def trip(*a, **k):
            self.hits.append("policy attempted I/O during decide()")
            raise PermissionError("participation policies may not do I/O")
        builtins.open = io.open = os.open = os.listdir = os.scandir = trip
        return self

    def __exit__(self, *exc):
        builtins.open, io.open, os.open, os.listdir, os.scandir = self._saved
        return False


def validate(d) -> list[str]:
    try:
        state, x = d.state, float(d.exposure)
        p = getattr(d, "probability", None)
    except Exception as exc:                                  # noqa: BLE001
        return [f"invalid decision object: {exc!r}"]
    bad = []
    if state not in STATES:
        bad.append(f"invalid state {state!r}")
    if not (math.isfinite(x) and 0.0 <= x <= 1.0):
        bad.append(f"exposure {x} outside [0, 1]")
    elif state == "NORMAL" and x != 1.0:
        bad.append("NORMAL requires exposure 1")
    elif state in ("REDUCED", "DEFENSIVE") and x >= 1.0:
        bad.append(f"{state} requires exposure < 1")
    elif state == "ABSTAIN" and x != 0.0:
        bad.append("ABSTAIN requires exposure 0")
    if p is not None and not (isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0):
        bad.append(f"probability {p!r} outside [0, 1]")
    return bad


def decision_digest(d) -> str:
    p = getattr(d, "probability", None)
    return f"{getattr(d, 'state', '?')}|{float(getattr(d, 'exposure', float('nan'))):.12g}|{'' if p is None else f'{float(p):.12g}'}"


# ------------------------------------------------------------------------------------------------- production generation
def _rec(r: dict) -> dict:
    out = {}
    for k in RECORD_KEYS:
        v = r.get(k)
        if isinstance(v, (list, tuple)):
            v = [str(x) for x in v]
        elif v is not None and not isinstance(v, (str, int, float, bool)):
            v = str(v)
        out[k] = v
    return out


def _plan(r: dict):
    if r.get("entry") and r.get("stop") and r.get("target"):
        return [str(r["symbol"]), float(r["entry"]), float(r["stop"]), float(r["target"])]
    return None


def production_orders(mk, n_sessions: int, schedule: dict | None) -> dict:
    """``pipeline.run_one`` step 4 (scan, freeze, settle, lane) for every decision session, with its fault handling.
    Book-level faults (corrupt_bar_at_mark, process_restart) are only recorded here and handled in ``replay``."""
    import json as _j
    from product.adaptive import service as SV
    from research.synth_lab.pipeline import HOLLOW, _scan, taught_once
    names = sorted(mk.frames)
    sector = {s: f"SECTOR{j % 10}" for j, s in enumerate(names)}
    indexed = {s: f.set_index("date") for s, f in mk.frames.items()}
    base = Path(tempfile.mkdtemp(prefix="pe_gen_"))
    violations: list[str] = []
    faults: list[dict] = []
    frozen_sessions: list[str] = []
    sessions: list[dict] = []
    prev_scan = None

    def check(ok: bool, what: str) -> None:
        if not ok:
            violations.append(what)
    try:
        for e in range(n_sessions):
            i = mk.first_eval + e
            session = str(mk.days[i].date())
            fault = (schedule or {}).get(e)
            cut = {s: f.iloc[: i + 1] for s, f in indexed.items()}
            hist = lambda s, cut=cut: cut.get(s)                                   # noqa: E731
            row = {"e": e, "session": session, "fault": fault, "records": [], "plans": [], "orders": [], "state": None}
            sessions.append(row)
            if fault == "missed_session":
                faults.append({"session": session, "fault": fault, "handled": True,
                               "how": "no scan ran; no orders next day; later sessions unaffected"})
                SV.Service(base).settle(history=hist, calendar=[str(d.date()) for d in mk.days[: i + 1]])
                continue
            store = {s: mk.frames[s].iloc[max(0, i - 299): i + 1].reset_index(drop=True) for s in names}
            scan = _scan(store)
            for r in scan.get("records") or []:
                r["sector"] = sector.get(str(r.get("symbol")), "")
            row["records"] = [_rec(r) for r in scan.get("records") or []]
            row["plans"] = [p for p in (_plan(r) for r in scan.get("records") or []) if p]
            use, history = scan, hist
            if fault == "hollow_scan":
                use = {**scan, "records": [{k: r.get(k) for k in HOLLOW} for r in scan.get("records") or []]}
            if fault == "price_store_down":
                def history(sym):                                                     # noqa: F811
                    raise OSError("price store unreachable")
            if fault == "stale_scan_replayed" and prev_scan is not None:
                again = SV.Service(base).freeze(prev_scan, history=hist)
                ok = again.get("reason") == "ALREADY_FROZEN"
                check(ok, f"{session}: a replayed scan was ranked again")
                faults.append({"session": session, "fault": fault, "handled": ok, "how": "the earlier session stayed frozen"})
            out = SV.Service(base).freeze(use, history=history)
            row["state"] = out.get("state")
            if out.get("frozen"):
                frozen_sessions.append(session)
            if fault in ("hollow_scan", "price_store_down") and out.get("frozen"):
                lane = SV.Service(base).lane(session)
                ok = out.get("state") == "SAFETY_STOP" and out.get("influence") == 0.0 and lane.get("lane") == lane.get("benchmark")
                check(ok, f"{session}: {fault} did not hand control to the fixed rule")
                faults.append({"session": session, "fault": fault, "handled": ok, "state": out.get("state"),
                               "how": "safety stop: zero adaptive influence, the fixed rule ordered the lane"})
            if fault == "duplicate_delivery":
                again = SV.Service(base).freeze(use, history=history)
                ok = again.get("reason") in ("ALREADY_FROZEN", "NO_ELIGIBLE_CANDIDATE", "NO_COMPLETED_SCAN")
                check(ok, f"{session}: the same scan was ranked twice")
            cal = [str(d.date()) for d in mk.days[: i + 1]]
            before = SV.Service(base).load().ranker.cohorts
            done = SV.Service(base).settle(history=hist, calendar=cal)
            if fault == "duplicate_delivery":
                mid = SV.Service(base).load().ranker.cohorts
                twice = SV.Service(base).settle(history=hist, calendar=cal)
                after = SV.Service(base).load().ranker.cohorts
                ok2 = taught_once(before, done, mid, twice, after)
                check(ok2, f"{session}: a cohort taught the learners twice")
                faults.append({"session": session, "fault": fault, "handled": bool(ok and ok2), "how": "second freeze and settle were no-ops"})
            if fault == "torn_state_file":
                learned = SV.Service(base).load().ranker.cohorts
                (base / "state.json").write_text('{"ranker": {"features": [')
                svc = SV.Service(base).load()
                ok = "recovered_from_backup_utc" in svc.meta and svc.ranker.cohorts >= learned - 1
                check(ok, f"{session}: learning state lost after a torn write")
                svc.save()
                faults.append({"session": session, "fault": fault, "handled": ok, "how": "state reloaded from the previous save"})
            lane = SV.Service(base).lane(session)
            if lane.get("available") and not lane.get("lane_suspended"):
                plans = {r["symbol"]: r for r in scan.get("records") or []}
                picks = list(lane.get("lane") or [])
                check(len(picks) <= 5, f"{session}: lane holds {len(picks)} names")
                for s in picks:
                    r = plans.get(s) or {}
                    if r.get("entry") and r.get("stop") and r.get("target"):
                        row["orders"].append([s, float(r["entry"]), float(r["stop"]), float(r["target"])])
            prev_scan = scan
        check(len(frozen_sessions) == len(set(frozen_sessions)), "a session was frozen twice")
        rows = [_j.loads(x) for x in (base / "forward.jsonl").read_text().splitlines()] if (base / "forward.jsonl").exists() else []
        check(len({r["session"] for r in rows}) == len(rows), "a session was settled twice")
        check(bool(frozen_sessions), "no eligible session frozen")
        if n_sessions >= 30:
            check(bool(rows), "no outcomes settled")
        return {"sessions": sessions, "violations": violations, "faults": faults,
                "final_state": SV.Service(base).summary().get("state")}
    finally:
        shutil.rmtree(base, ignore_errors=True)


def shadow_outcomes(mk, sessions: list[dict]) -> list[list]:
    """Every proposed order settled under PAPER_PRODUCTION_EOD on exactly the contract's window, with the session at
    which the outcome becomes known: fill -> exit session; no fill -> the entry session; unknown -> end of window."""
    from product.trade_contract import PAPER_PRODUCTION_EOD as C, settle
    n = C.required_sessions
    names = sorted(mk.frames)
    arr = {k: _matrix(mk, k) for k in ("open", "high", "low", "close")}
    col = {s: j for j, s in enumerate(names)}
    out = []
    for row in sessions:
        e = row["e"]
        i = mk.first_eval + e
        for sym, entry, stop, target in row["orders"]:
            j = col[sym]
            if i + 1 + n <= len(mk.days):
                bars = {k: arr[k][i + 1: i + 1 + n, j] for k in arr}
                o = settle(C, (entry, stop, target), bars)
            else:
                o = settle(C, (entry, stop, target), None)
            if not o.is_label:
                out.append([e, sym, False, None, e + n, o.status])
            elif o.filled:
                out.append([e, sym, True, float(o.r), e + 1 + int(o.exit_offset), o.status])
            else:
                out.append([e, sym, False, 0.0, e + int(C.entry_valid_sessions), "NO_FILL"])
    return out


def _matrix(mk, col: str):
    """(sessions x names) array of one column, cached on the market object itself."""
    import numpy as np
    cache = mk.__dict__.setdefault("_pe_cache", {})
    if col not in cache:
        cache[col] = np.column_stack([mk.frames[s][col].to_numpy(dtype=float) for s in sorted(mk.frames)])
    return cache[col]


# ------------------------------------------------------------------------------------------------------------------ replay
def _momentum_orders(mk, i: int) -> list[list]:
    import numpy as np
    C, H, L = _matrix(mk, "close"), _matrix(mk, "high"), _matrix(mk, "low")
    if i < 64:
        return []
    ret = C[i] / C[i - 63] - 1.0
    sma = C[i - 49: i + 1].mean(axis=0)
    prev = C[i - 14: i]
    hh, ll = H[i - 13: i + 1], L[i - 13: i + 1]
    tr = np.maximum(hh - ll, np.maximum(np.abs(hh - prev), np.abs(ll - prev)))
    atr = tr.mean(axis=0)
    names = sorted(mk.frames)
    ok = [j for j in range(len(names)) if ret[j] > 0 and C[i, j] > sma[j] and math.isfinite(atr[j]) and atr[j] > 0]
    ok.sort(key=lambda j: (-ret[j], j))
    out = []
    for j in ok[:5]:
        entry = float(H[i, j]) * 1.001
        stop, target = entry - 2.0 * float(atr[j]), entry + 4.0 * float(atr[j])
        if stop > 0:
            out.append([names[j], entry, stop, target])
    return out


def replay(mk, gen: dict, arm: str, *, n_sessions: int, factory=None, draw: int | None = None,
           policy_faults: dict | None = None, observe=None) -> dict:
    """One arm through the pipeline's paper book. ``arm`` in baseline | random | momentum | policy."""
    import numpy as np
    from product import book_risk as BR
    from research.auto_research.costs import india_cash_costs
    from research.auto_research.paper_book import PaperBook
    from research.synth_lab.pipeline import CAPITAL, DAILY_CAP, RISK_PCT
    from product.trade_contract import PAPER_PRODUCTION_EOD

    names = sorted(mk.frames)
    sector = {s: f"SECTOR{j % 10}" for j, s in enumerate(names)}
    O, H, L, C, Vv = (_matrix(mk, k) for k in ("open", "high", "low", "close", "volume"))
    stack = np.stack([O, H, L, C, Vv], axis=2)
    stack.setflags(write=False)
    dates = [str(d.date()) for d in mk.days]
    book = PaperBook(CAPITAL, slippage_bps=3.0, cost_model=india_cash_costs, max_positions=20)
    sessions = gen["sessions"]
    shadows = sorted(gen["shadow"], key=lambda s: (s[4], s[0], s[1]))
    violations: list[str] = list(gen.get("violations") or [])
    faults: list[dict] = []
    decided: dict = {}
    equity, gross, risk_used, decisions, trades_view = [], [], [], [], []
    orders: list[dict] = []
    entries = refused = 0
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_TAG, int(mk.seed), int(draw or 0)])) if arm == "random" else None
    policy, prev = None, None
    if arm == "policy":
        policy = factory()
        if hasattr(policy, "reset"):
            policy.reset(RunInfo(tuple(names), CAPITAL, RISK_PCT, DAILY_CAP, PAPER_PRODUCTION_EOD.name))
    shadow_ptr, revealed = 0, []

    def check(ok: bool, what: str) -> None:
        if not ok:
            violations.append(what)

    for e in range(n_sessions):
        i = mk.first_eval + e
        session = dates[i]
        srow = sessions[e]
        fault = srow.get("fault")
        bars = {s: (float(O[i, j]), float(H[i, j]), float(L[i, j]), float(C[i, j])) for j, s in enumerate(names)}
        opened_today = 0
        for o in orders:
            op, hi, lo, cl = bars[o["symbol"]]
            if opened_today >= DAILY_CAP or hi < o["entry"]:
                continue
            fill = max(op, o["entry"])
            if not (o["stop"] < fill < o["target"]):
                continue
            risk = RISK_PCT * o["x"]
            risk_cap = book.risk_capital()
            qty = int(min(risk_cap * risk / 100.0 / (fill - o["stop"]), risk_cap * 0.10 / fill))
            if qty < 1:
                continue
            card = {"symbol": o["symbol"], "sector": sector[o["symbol"]], "approved_quantity": qty, "entry": fill,
                    "approved_risk_pct": qty * (fill - o["stop"]) / risk_cap * 100.0}
            if not BR.concentration_gate(card, list(book.open.values()), capital=risk_cap)["ok"]:
                refused += 1
                continue
            pos = book.open_position("EXPLORATION", o["symbol"], fill, o["stop"], o["target"], session, 10,
                                     risk_pct_of_capital=risk)
            if pos is None:
                refused += 1
                continue
            pos.sector = sector[o["symbol"]]
            decided[(o["symbol"], session)] = o["e"]
            opened_today += 1
        entries += opened_today
        check(opened_today <= DAILY_CAP, f"{session}: {opened_today} entries exceed the daily cap")

        n_closed = len(book.closed)
        if fault == "corrupt_bar_at_mark" and book.open:
            before = json.dumps(book.snapshot(), sort_keys=True, default=str)
            bad = dict(bars)
            bad[next(iter(book.open.values())).symbol] = (float("nan"),) * 4
            try:
                book.mark(bad, session)
                raised = False
            except ValueError:
                raised = True
            same = json.dumps(book.snapshot(), sort_keys=True, default=str) == before
            check(raised and same, f"{session}: a corrupt bar changed the paper book")
            faults.append({"session": session, "fault": fault, "handled": bool(raised and same)})
        book.mark(bars, session)
        if fault == "process_restart":
            snap = json.loads(json.dumps(book.snapshot(), default=str))
            fresh = PaperBook(CAPITAL, slippage_bps=3.0, cost_model=india_cash_costs, max_positions=20)
            ok = fresh.restore(snap, strict=True)
            same = ok and abs(fresh.risk_capital() - book.risk_capital()) < 1e-6 and len(fresh.open) == len(book.open)
            check(bool(same), f"{session}: the paper book did not survive a restart")
            if same:
                book = fresh
            faults.append({"session": session, "fault": fault, "handled": bool(same)})
        for t in book.closed[n_closed:]:
            trades_view.append(TradeView(t.symbol, int(decided.get((t.symbol, str(t.entry_date)[:10]), -1)),
                                         str(t.entry_date)[:10], str(t.exit_date)[:10], str(t.exit_reason),
                                         float(t.realized_R), float(t.pnl), float(t.pnl) / max(1e-9, t.entry_price * t.qty) * 100.0))
        rc = book.risk_capital()
        check(math.isfinite(rc) and rc > 0, f"{session}: paper equity not finite")
        check(book.open_risk() <= rc * 0.05 * 1.02 + 1.0, f"{session}: open risk above 5%")
        conc = BR.equity_concentration(list(book.open.values()), capital=rc)
        for s in conc["sectors"]:
            check(s["capital_pct"] <= BR.SECTOR_CAPITAL_PCT * 1.03 and s["risk_pct"] <= BR.SECTOR_RISK_PCT * 1.03,
                  f"{session}: {s['sector']} above the sector limit")
        for p in book.open.values():
            check(p.qty * p.entry_price <= rc * 0.105, f"{session}: {p.symbol} above 10% of capital")
        eq = float(book.equity(bars))
        equity.append(eq)
        gross.append(float(sum(p.qty * bars[p.symbol][3] for p in book.open.values())) / max(eq, 1e-9))
        risk_used.append(float(book.open_risk()) / max(rc * 0.05, 1e-9))

        # after the close: the arm's orders for the next session
        base_orders = srow.get("orders") or []
        x = 1.0
        if arm == "baseline":
            chosen = base_orders
        elif arm == "random":
            pool = srow.get("plans") or []
            k = min(len(base_orders), len(pool))
            chosen = [pool[int(j)] for j in rng.choice(len(pool), size=k, replace=False)] if k > 0 else []
        elif arm == "momentum":
            chosen = _momentum_orders(mk, i)
        else:
            while shadow_ptr < len(shadows) and shadows[shadow_ptr][4] <= e:
                s = shadows[shadow_ptr]
                if s[3] is not None:
                    revealed.append(ShadowOutcome(int(s[0]), str(s[1]), bool(s[2]), float(s[3]), int(s[4])))
                shadow_ptr += 1
            pf = (policy_faults or {}).get(e)
            lo = max(0, i - WINDOW + 1)
            if pf == "stale_prices":
                view = stack[lo: i + 1].copy()
                view[-1] = view[-2]
                view.setflags(write=False)
            else:
                view = stack[lo: i + 1]
            obs = Observation(
                session_index=e, session=session, symbols=tuple(names), columns=("open", "high", "low", "close", "volume"),
                dates=tuple(dates[lo: i + 1]), bars=MappingProxyType({s: view[:, j, :] for j, s in enumerate(names)}),
                scan_records=tuple(MappingProxyType(dict(r)) for r in srow.get("records") or []),
                proposed_orders=tuple(OrderView(*o) for o in base_orders), learner_state=srow.get("state"),
                own_trades=tuple(trades_view), shadow_outcomes=tuple(revealed), equity=tuple(equity),
                open_positions=len(book.open), open_risk_pct=float(book.open_risk()) / max(rc, 1e-9) * 100.0, previous=prev)
            if observe is not None:
                observe(obs)
            if pf == "missed_policy_session" and prev is not None:
                d = prev
                faults.append({"session": session, "fault": pf, "handled": True})
            else:
                d = _decide(policy, obs, violations, session)
                if pf == "duplicate_delivery":
                    d2 = _decide(policy, obs, violations, session)
                    same = decision_digest(d) == decision_digest(d2)
                    check(same, f"{session}: decision not idempotent on duplicate delivery")
                    faults.append({"session": session, "fault": pf, "handled": same})
                elif pf == "stale_prices":
                    faults.append({"session": session, "fault": pf, "handled": True})
            prev = d
            x = float(d.exposure)
            chosen = base_orders if x > 0 else []
            decisions.append([d.state, x, getattr(d, "probability", None)])
        orders = [{"symbol": o[0], "entry": float(o[1]), "stop": float(o[2]), "target": float(o[3]), "e": e, "x": x}
                  for o in chosen]

    last = {s: (float(O[mk.first_eval + n_sessions - 1, j]), float(H[mk.first_eval + n_sessions - 1, j]),
                float(L[mk.first_eval + n_sessions - 1, j]), float(C[mk.first_eval + n_sessions - 1, j]))
            for j, s in enumerate(names)}
    open_end = [[p.symbol, int(decided.get((p.symbol, str(p.entry_date)[:10]), -1)), float((last[p.symbol][3] - p.entry_price) * p.qty)]
                for p in book.open.values()]
    return {"arm": arm, "equity": equity, "gross": gross, "risk_used": risk_used, "decisions": decisions,
            "trades": [[t.symbol, t.decided_index, t.entry_session, t.exit_session, t.r, t.pnl, t.pct, t.exit_reason] for t in trades_view],
            "open_end": open_end, "entries": entries, "refused": refused, "violations": violations, "faults": faults,
            "decision_digest": hashlib.sha256("\n".join(f"{a}|{b:.12g}|{c}" for a, b, c in decisions).encode()).hexdigest()}


def _decide(policy, obs, violations: list, session: str):
    trip = _NoIO()
    try:
        with trip:
            d = policy.decide(obs)
    except Exception as exc:                                  # noqa: BLE001
        violations.append(f"{session}: policy raised {type(exc).__name__}: {exc}"[:300])
        return Decision("ABSTAIN", 0.0, None, "harness: policy error")
    for h in trip.hits[:1]:
        violations.append(f"{session}: {h}")
    bad = validate(d)
    if bad:
        violations.append(f"{session}: invalid decision ({'; '.join(bad)})")
        return Decision("ABSTAIN", 0.0, None, "harness: invalid decision")
    return d


def cash_arm(n_sessions: int) -> dict:
    from research.synth_lab.pipeline import CAPITAL
    return {"arm": "cash", "equity": [CAPITAL] * n_sessions, "gross": [0.0] * n_sessions, "risk_used": [0.0] * n_sessions,
            "decisions": [], "trades": [], "open_end": [], "entries": 0, "refused": 0, "violations": [], "faults": []}


def passive_arm(mk, n_sessions: int, base_equity: list[float]) -> dict:
    """Equal-weight buy-and-hold from the first decision close; gross exposure risk-matched ex post to the baseline."""
    import numpy as np
    from research.auto_research.costs import india_cash_costs
    from research.synth_lab.pipeline import CAPITAL
    C = _matrix(mk, "close")
    i0, i1 = mk.first_eval, mk.first_eval + n_sessions - 1
    ew = (C[i0: i1 + 1] / C[i0]).mean(axis=1)
    r_ew = np.diff(ew) / ew[:-1]
    be = np.asarray([CAPITAL] + list(base_equity), dtype=float)
    r_b = np.diff(be) / be[:-1]
    sd_ew = float(np.std(r_ew)) if len(r_ew) > 1 else 0.0
    k = min(1.0, float(np.std(r_b)) / sd_ew) if sd_ew > 0 else 0.0
    n = C.shape[1]
    fill = C[i0] * (1 + 3e-4)
    qty = np.floor(k * CAPITAL / n / fill)
    cost_in = sum(india_cash_costs(float(fill[j]), float(fill[j]), int(qty[j])) for j in range(n) if qty[j] > 0)
    eq = CAPITAL - cost_in + (C[i0: i1 + 1] * qty[None, :]).sum(axis=1) - float((fill * qty).sum())
    exit_px = C[i1] * (1 - 3e-4)
    cost_true = sum(india_cash_costs(float(fill[j]), float(exit_px[j]), int(qty[j])) for j in range(n) if qty[j] > 0)
    eq = eq.astype(float)
    eq[-1] = CAPITAL + float(((exit_px - fill) * qty).sum()) - cost_true
    g = (C[i0: i1 + 1] * qty[None, :]).sum(axis=1) / eq
    return {"arm": "passive", "k": k, "equity": [float(x) for x in eq], "gross": [float(x) for x in g],
            "risk_used": [0.0] * n_sessions, "decisions": [], "trades": [], "open_end": [], "entries": int((qty > 0).sum()),
            "refused": 0, "violations": [], "faults": []}


# ----------------------------------------------------------------------------------------------------------------- metrics
def truth_classes(strength: list[float]) -> list[str]:
    return ["EDGE" if s >= 0.5 else "WEAK" if s > 0 else "NONE" if s == 0 else "ADVERSE" for s in strength]


def change_points(cls: list[str]) -> list[tuple[int, str]]:
    """(session, 'onset'|'recovery'): EDGE -> NONE/ADVERSE and back (WEAK ignored); onset at 0 if the run starts
    without edge (the warm-up carries the signal)."""
    out, state = [], "EDGE"
    for e, c in enumerate(cls):
        if c in ("NONE", "ADVERSE") and state == "EDGE":
            out.append((e, "onset"))
            state = "NOEDGE"
        elif c == "EDGE" and state == "NOEDGE":
            out.append((e, "recovery"))
            state = "EDGE"
    return out


def arm_metrics(rec: dict, strength: list[float], shadow: list[list], learner_states: list | None = None) -> dict:
    import numpy as np
    from research.synth_lab.pipeline import CAPITAL
    n = len(rec["equity"])
    cls = truth_classes(strength[:n])
    eq = np.asarray([CAPITAL] + list(rec["equity"]), dtype=float)
    r = np.diff(eq) / eq[:-1]
    peak = np.maximum.accumulate(eq)
    dd = float(((peak - eq) / peak).max()) if len(eq) > 1 else 0.0
    q = max(1, int(math.ceil(0.05 * len(r)))) if len(r) else 0
    cvar = float(np.sort(r)[:q].mean()) * 100.0 if q else 0.0
    roll = [(eq[t + 21] / eq[t] - 1.0) * 100.0 for t in range(len(eq) - 21)] if len(eq) > 21 else [(eq[-1] / eq[0] - 1) * 100.0]
    sd = float(np.std(r)) if len(r) > 1 else 0.0
    trades = rec["trades"]
    by_cls = {c: 0.0 for c in ("EDGE", "WEAK", "NONE", "ADVERSE", "UNKNOWN")}
    ent_cls = {c: 0 for c in by_cls}
    for t in trades:
        c = cls[t[1]] if 0 <= t[1] < n else "UNKNOWN"
        by_cls[c] += t[5] / CAPITAL * 100.0
        ent_cls[c] += 1
    for sym, de, pnl in rec.get("open_end") or []:
        c = cls[de] if 0 <= de < n else "UNKNOWN"
        by_cls[c] += pnl / CAPITAL * 100.0
        ent_cls[c] += 1
    m = {"sessions": n, "return_pct": (eq[-1] / CAPITAL - 1.0) * 100.0, "max_dd_pct": dd * 100.0, "cvar5_daily_pct": cvar,
         "worst_21_pct": float(min(roll)), "sharpe_daily": (float(np.mean(r)) / sd if sd > 0 else 0.0),
         "exposure": float(np.mean(rec["gross"])) if rec["gross"] else 0.0,
         "utilisation": float(np.mean(rec["risk_used"])) if rec["risk_used"] else 0.0,
         "entries": int(rec["entries"]), "closed_trades": len(trades),
         "expectancy_r": (float(np.mean([t[4] for t in trades])) if trades else None),
         "expectancy_pct": (float(np.mean([t[6] for t in trades])) if trades else None),
         "win_rate": (float(np.mean([t[4] > 0 for t in trades])) if trades else None),
         "pnl_by_truth_pct": by_cls, "entries_by_truth": ent_cls,
         "noedge_pnl_pct": by_cls["NONE"] + by_cls["ADVERSE"],
         "violations": len(rec.get("violations") or [])}
    dec = rec.get("decisions") or []
    if rec["arm"] in ("baseline",) or dec:
        xs = [d[1] for d in dec] if dec else [1.0] * n
        st = [d[0] for d in dec] if dec else ["NORMAL"] * n
        m.update(_participation_metrics(xs, st, [d[2] for d in dec] if dec else [None] * n, cls, eq, shadow))
        if learner_states is not None:
            ne = [e for e in range(n) if cls[e] in ("NONE", "ADVERSE")]
            m["learner_trust_in_noedge"] = (float(np.mean([learner_states[e] == "TRUST" for e in ne])) if ne else None)
    return m


def _participation_metrics(xs, st, ps, cls, eq, shadow) -> dict:
    import numpy as np
    from research.synth_lab.pipeline import CAPITAL
    n = len(cls)
    der = [x <= 0.5 or s in ("DEFENSIVE", "ABSTAIN") for x, s in zip(xs, st)]
    full = [x >= 1.0 and s == "NORMAL" for x, s in zip(xs, st)]
    edge = [e for e in range(n) if cls[e] == "EDGE"]
    ne = [e for e in range(n) if cls[e] in ("NONE", "ADVERSE")]
    prof = [s for s in shadow if s[3] is not None and s[2] and s[3] > 0 and s[0] < n]
    prof_edge = [s for s in prof if cls[s[0]] == "EDGE"]
    out = {"mean_exposure_edge": (float(np.mean([xs[e] for e in edge])) if edge else None),
           "mean_exposure_noedge": (float(np.mean([xs[e] for e in ne])) if ne else None),
           "false_alarm_rate": (float(np.mean([der[e] for e in edge])) if edge else None),
           "false_alarm_episodes_per100": (100.0 * sum(1 for e in edge if der[e] and (e == 0 or not der[e - 1])) / len(edge) if edge else None),
           "false_confidence_full": (float(np.mean([full[e] for e in ne])) if ne else None),
           "false_confidence_any": (float(np.mean([xs[e] > 0 for e in ne])) if ne else None),
           "opportunities_captured": (float(sum(xs[s[0]] for s in prof_edge) / len(prof_edge)) if prof_edge else None)}
    cps = change_points(cls)
    det, rec_ = [], []
    for k, (cp, kind) in enumerate(cps):
        end = cps[k + 1][0] if k + 1 < len(cps) else n
        if kind == "onset":
            hit = next((e for e in range(cp, end) if der[e]), None)
            stop = hit if hit is not None else end - 1
            lost = (eq[cp] - eq[stop + 1]) / CAPITAL * 100.0        # eq[0] = capital; eq[e+1] = after session e
            det.append({"at": cp, "delay": (hit - cp if hit is not None else None), "lost_before_pct": float(lost)})
        else:
            hit = next((e for e in range(cp, end) if full[e]), None)
            stop = hit if hit is not None else end
            missed = sum(s[3] * (1.0 - xs[s[0]]) for s in prof if cp <= s[0] < stop)
            rec_.append({"at": cp, "delay": (hit - cp if hit is not None else None), "missed_profitable_r": float(missed)})
    out["detection"] = det
    out["recovery"] = rec_
    pv = [(e, p) for e, p in enumerate(ps) if p is not None]
    if pv:
        ys = []
        for e, p in pv:
            fut = [s[3] for s in shadow if s[2] and s[3] is not None and e < s[0] <= e + CALIB_H]
            if fut and e + CALIB_H < n:
                ys.append((p, 1.0 if float(np.mean(fut)) > 0 else 0.0))
        if ys:
            P, Y = np.array([a for a, _ in ys]), np.array([b for _, b in ys])
            bins = []
            for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
                sel = (P >= lo) & ((P < lo + 0.2) if lo < 0.8 else (P <= 1.0))
                if sel.any():
                    bins.append({"bin": lo, "n": int(sel.sum()), "mean_p": float(P[sel].mean()), "freq": float(Y[sel].mean())})
            out["calibration"] = {"n": len(ys), "brier": float(np.mean((P - Y) ** 2)), "base_rate": float(Y.mean()), "bins": bins}
    return out


# ---------------------------------------------------------------------------------------------------------- orchestration
def _atomic_write(path: Path, payload: dict) -> None:
    """Write-then-rename in the same directory (gzip when the name ends in .gz)."""
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix="." + path.name + ".", suffix=".part")
    data = json.dumps(payload, default=str).encode()
    with os.fdopen(fd, "wb") as f:
        f.write(gzip.compress(data, mtime=0) if path.name.endswith(".gz") else data)
    os.replace(tmp, path)


def gen_for(real: dict, out: Path | None, *, names: int = 60) -> tuple:
    from research.synth_lab import participation_scenarios as PS
    from research.synth_lab.pipeline import FAULTS
    mk = PS.build(real, names=names)
    f = (out / "gen" / f"{real['family']}__{real['seed']}.json.gz") if out else None
    if f is not None and f.exists():
        import gzip
        g = json.loads(gzip.decompress(f.read_bytes()))
        if g.get("real_digest") == _digest(real):
            return mk, g
    g = production_orders(mk, real["sessions"], FAULTS if real.get("faults") else None)
    g["shadow"] = shadow_outcomes(mk, g["sessions"])
    g["real_digest"] = _digest(real)
    if f is not None:
        _atomic_write(f, g)
    return mk, g


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _policy_source_sha(spec: str) -> str | None:
    try:
        return hashlib.sha256(inspect.getsource(importlib.import_module(spec.partition(":")[0])).encode()).hexdigest()
    except Exception:                                          # noqa: BLE001
        return None


def run_market(job: tuple) -> dict:
    """Worker: (real, out_dir, arms, policies {name: spec}, n_draws). Resumable per run file and arm."""
    real, out, arms, policies, n_draws = job
    import logging
    logging.disable(logging.WARNING)
    import warnings
    warnings.simplefilter("ignore")
    from data import egress_guard
    egress_guard.install()
    from research.synth_lab import participation_scenarios as PS
    out = Path(out) if out else None
    f = (out / "runs" / f"{real['family']}__{real['seed']}.json") if out else None
    doc = json.loads(f.read_text()) if f is not None and f.exists() else {}
    if doc.get("real_digest") != _digest(real):
        doc = {"reg_id": REG_ID, "evidence_class": EVIDENCE, "real": real, "real_digest": _digest(real), "arms": {}}
    want = [a for a in arms if a not in doc["arms"]] + [p for p in policies if p not in doc["arms"]]
    if "passive" in want and "baseline" not in doc["arms"] and "baseline" not in want:
        want.insert(0, "baseline")
    if not want:
        return {"family": real["family"], "seed": real["seed"], "skipped": True}
    mk, g = gen_for(real, out)
    n = real["sessions"]
    strength = PS.strength_path(real)
    learner = [s.get("state") for s in g["sessions"]]
    pfaults = PS.POLICY_FAULTS if real.get("faults") else None
    order = [a for a in ("baseline",) if a in want] + [a for a in want if a != "baseline"]
    for a in order:
        if a == "baseline":
            rec = replay(mk, g, "baseline", n_sessions=n)
            rec["metrics"] = arm_metrics(rec, strength, g["shadow"], learner)
        elif a == "cash":
            rec = cash_arm(n)
            rec["metrics"] = arm_metrics(rec, strength, g["shadow"])
        elif a == "passive":
            rec = passive_arm(mk, n, doc["arms"]["baseline"]["equity"])
            rec["metrics"] = arm_metrics(rec, strength, g["shadow"])
        elif a == "momentum":
            rec = replay(mk, g, "momentum", n_sessions=n)
            rec["metrics"] = arm_metrics(rec, strength, g["shadow"])
        elif a == "random":
            draws = []
            for k in range(n_draws):
                r_ = replay(mk, g, "random", n_sessions=n, draw=k)
                draws.append(arm_metrics(r_, strength, g["shadow"]))
            rec = {"arm": "random", "draws": draws, "violations": [], "metrics": _mean_metrics(draws)}
        else:
            spec = policies.get(a) or BUILTIN.get(a)
            if spec is None:
                raise ValueError(f"unknown arm {a}")
            factory = load_factory(spec)
            rec = replay(mk, g, "policy", n_sessions=n, factory=factory, policy_faults=pfaults)
            again = replay(mk, g, "policy", n_sessions=n, factory=factory, policy_faults=pfaults)
            if again["decision_digest"] != rec["decision_digest"] or again["equity"] != rec["equity"]:
                rec["violations"].append("policy replay not deterministic")
            rec["violations"].extend(audit_policy_source(spec))
            rec["policy"] = {"spec": spec, "source_sha256": _policy_source_sha(spec)}
            rec["metrics"] = arm_metrics(rec, strength, g["shadow"], learner)
        rec["equity"] = [round(x, 2) for x in rec.get("equity") or []]
        rec.pop("gross", None)
        rec.pop("risk_used", None)
        doc["arms"][a] = rec
    doc["gen_violations"] = g.get("violations")
    doc["gen_faults"] = g.get("faults")
    doc["jitter_u"] = real.get("jitter_u")
    if f is not None:
        _atomic_write(f, doc)
    return {"family": real["family"], "seed": real["seed"], "arms": list(doc["arms"]),
            "violations": {k: len(v.get("violations") or []) for k, v in doc["arms"].items()}}


def _mean_metrics(ms: list[dict]) -> dict:
    import numpy as np
    out = {}
    for k in ("return_pct", "max_dd_pct", "cvar5_daily_pct", "worst_21_pct", "sharpe_daily", "exposure", "utilisation",
              "entries", "closed_trades", "noedge_pnl_pct", "violations"):
        out[k] = float(np.mean([m[k] for m in ms])) if ms else None
    for k in ("expectancy_r", "expectancy_pct", "win_rate"):
        xs = [m[k] for m in ms if m.get(k) is not None]
        out[k] = float(np.mean(xs)) if xs else None
    return out


def load_spec(path: str, expect: str) -> dict:
    b = Path(path).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    if h != expect:
        raise SystemExit(f"reserved spec hash mismatch: {h} != {expect}")
    return json.loads(b)


def realisations(set_name: str, *, seeds=None, families=None, sessions: int | None = None, spec: dict | None = None) -> list[dict]:
    from research.synth_lab import participation_scenarios as PS
    if set_name == "confirmation":
        fams = list(spec["families"])
        allowed = list(spec["seeds"])
    else:
        fams = list(PS.FAMILIES)
        allowed = list(DEV_SEEDS if set_name == "development" else VALIDATION_SEEDS + VALIDATION_SPARE)
    seeds = list(seeds) if seeds else (allowed if set_name == "confirmation" else list(VALIDATION_SEEDS) if set_name == "validation" else allowed[:1])
    bad = [s for s in seeds if s not in allowed]
    if bad:
        raise SystemExit(f"seeds {bad} are not in the {set_name} set")
    if families:
        fams = [f for f in fams if f["name"] in families]
    return [PS.realise(f, s, sessions=sessions) for f in fams for s in seeds]


# ------------------------------------------------------------------------------------------------------------- statistics
def signflip_p(x) -> float:
    """One-sided exact (n <= 16) or Monte Carlo sign-flip p for mean(x) > 0."""
    import itertools
    import numpy as np
    x = np.asarray([v for v in x if v is not None and math.isfinite(v)], dtype=float)
    if len(x) == 0:
        return 1.0
    obs = x.mean()
    if len(x) <= 16:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(x))))
    else:
        rng = np.random.default_rng(STATS_SEED)
        signs = np.vstack([np.ones(len(x)), rng.choice((1.0, -1.0), size=(19_999, len(x)))])
    means = (signs * x[None, :]).mean(axis=1)
    return float(np.mean(means >= obs - 1e-12))


def boot_lb(x, alpha: float = 0.05) -> float | None:
    import numpy as np
    x = np.asarray([v for v in x if v is not None and math.isfinite(v)], dtype=float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(STATS_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_DRAWS, len(x)))
    return float(np.quantile(x[idx].mean(axis=1), alpha))


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        out[name] = running
    return out


def _seed_level(rows: list[dict], fn) -> list[float]:
    """Average a per-run value over the run's families within each seed (the inference unit is the seed)."""
    import numpy as np
    by: dict = {}
    for r in rows:
        v = fn(r)
        if v is not None:
            by.setdefault(r["real"]["seed"], []).append(v)
    return [float(np.mean(v)) for _, v in sorted(by.items())]


def load_runs(run_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(run_dir, "runs").glob("*.json"))]


def scorecard(run_dir, arms=None) -> dict:
    import numpy as np
    rows = load_runs(run_dir)
    fams = sorted({r["real"]["family"] for r in rows})
    present = sorted({a for r in rows for a in r["arms"]})
    arms = arms or present
    keys = ("return_pct", "max_dd_pct", "cvar5_daily_pct", "worst_21_pct", "sharpe_daily", "exposure", "utilisation",
            "entries", "expectancy_r", "expectancy_pct", "win_rate", "noedge_pnl_pct", "violations",
            "mean_exposure_edge", "false_alarm_rate", "false_confidence_full", "opportunities_captured", "learner_trust_in_noedge")
    out = {"reg_id": REG_ID, "evidence_class": EVIDENCE, "runs": len(rows), "families": {},
           "sessions_per_run": sorted({r["real"]["sessions"] for r in rows})}
    for fam in fams:
        rs = [r for r in rows if r["real"]["family"] == fam]
        block = {"group": rs[0]["real"]["group"], "seeds": sorted(r["real"]["seed"] for r in rs), "arms": {}}
        for a in arms:
            ms = [r["arms"][a]["metrics"] for r in rs if a in r["arms"]]
            if not ms:
                continue
            agg = {}
            for k in keys:
                xs = [m.get(k) for m in ms if isinstance(m.get(k), (int, float))]
                if xs:
                    agg[k] = float(np.mean(xs))
                    if k in ("return_pct", "noedge_pnl_pct", "expectancy_r") and len(xs) > 1:
                        agg[k + "_se"] = float(np.std(xs, ddof=1) / math.sqrt(len(xs)))
            dets = [d for m in ms for d in (m.get("detection") or [])]
            if dets:
                hit = [d["delay"] for d in dets if d["delay"] is not None]
                agg["detection_missed_share"] = 1.0 - len(hit) / len(dets)
                agg["detection_delay_median"] = float(np.median(hit)) if hit else None
                agg["lost_before_detection_pct"] = float(np.mean([d["lost_before_pct"] for d in dets]))
            recs = [d for m in ms for d in (m.get("recovery") or [])]
            if recs:
                hit = [d["delay"] for d in recs if d["delay"] is not None]
                agg["recovery_missed_share"] = 1.0 - len(hit) / len(recs)
                agg["recovery_delay_median"] = float(np.median(hit)) if hit else None
                agg["missed_profitable_r_after_recovery"] = float(np.mean([d["missed_profitable_r"] for d in recs]))
            if a != "baseline":
                d_ret = [r["arms"][a]["metrics"]["return_pct"] - r["arms"]["baseline"]["metrics"]["return_pct"]
                         for r in rs if a in r["arms"] and "baseline" in r["arms"]]
                if d_ret:
                    agg["paired_d_return_pct"] = float(np.mean(d_ret))
            block["arms"][a] = agg
        out["families"][fam] = block
    out["engineering_violations"] = {a: int(sum(len(r["arms"][a].get("violations") or []) for r in rows if a in r["arms"]))
                                     for a in present}
    out["self_checks"] = self_checks(rows)
    return out


def self_checks(rows: list[dict]) -> dict:
    res = {}
    an = [r for r in rows if "always_normal" in r["arms"] and "baseline" in r["arms"]]
    if an:
        same = [r["arms"]["always_normal"]["trades"] == r["arms"]["baseline"]["trades"]
                and r["arms"]["always_normal"]["equity"] == r["arms"]["baseline"]["equity"] for r in an]
        res["always_normal_equals_baseline"] = {"runs": len(an), "identical": int(sum(same)), "ok": all(same)}
    nt = [r for r in rows if "never_trade" in r["arms"] and "baseline" in r["arms"]]
    if nt:
        rc = rule_c(nt, "never_trade")
        res["never_trade_fails_participation"] = {"runs": len(nt), "rule_c_pass": rc["pass"], "ok": not rc["pass"]}
    return res


# ------------------------------------------------------------------------------------------------------- acceptance rules
def _grp(rows, groups, ch):
    return [r for r in rows if r["real"]["group"] in groups and ch in r["arms"] and "baseline" in r["arms"]]


def _m(r, arm, k):
    return r["arms"][arm]["metrics"].get(k)


def _delta(base_mean: float) -> float:
    return max(0.20 * base_mean, 0.25)


def rule_a(rows, ch) -> dict:
    import numpy as np
    rs = _grp(rows, ("PREDICTABLE",), ch)
    if not rs:
        return {"pass": False, "why": "no PREDICTABLE runs"}
    fams = {}
    ok = True
    for fam in sorted({r["real"]["family"] for r in rs}):
        f = [r for r in rs if r["real"]["family"] == fam]
        base = float(np.mean([_m(r, "baseline", "return_pct") for r in f]))
        d = float(np.mean([_m(r, ch, "return_pct") - _m(r, "baseline", "return_pct") for r in f]))
        fams[fam] = {"baseline_mean": base, "mean_d": d, "delta": _delta(base), "pass": d >= -_delta(base)}
        ok &= fams[fam]["pass"]
    base = float(np.mean([_m(r, "baseline", "return_pct") for r in rs]))
    x = _seed_level(rs, lambda r: _m(r, ch, "return_pct") - _m(r, "baseline", "return_pct"))
    lb = boot_lb(x)
    pooled = lb is not None and lb >= -_delta(base)
    return {"pass": bool(ok and pooled), "families": fams, "pooled_delta": _delta(base), "pooled_lb95": lb,
            "pooled_mean_d": float(np.mean(x)) if x else None}


def rule_b(rows, ch) -> dict:
    import numpy as np
    groups, ps = {}, {}
    for g in ("NO_EDGE", "EDGE_LOSS", "REVERSAL"):
        rs = _grp(rows, (g,), ch)
        if not rs:
            groups[g] = {"assessable": False, "why": "no runs"}
            continue
        base = float(np.mean([_m(r, "baseline", "noedge_pnl_pct") for r in rs]))
        x = _seed_level(rs, lambda r: _m(r, ch, "noedge_pnl_pct") - _m(r, "baseline", "noedge_pnl_pct"))
        whole = float(np.mean([_m(r, ch, "return_pct") - _m(r, "baseline", "return_pct") for r in rs]))
        groups[g] = {"assessable": base < 0, "baseline_mean_L": base, "mean_d_L": float(np.mean(x)), "p": signflip_p(x),
                     "effect_ok": float(np.mean(x)) >= 0.25 * abs(base), "mean_d_whole_return": whole, "whole_ok": whole >= 0}
        if base < 0:
            ps[g] = groups[g]["p"]
    adj = holm(ps)
    ok = len(ps) >= 2
    for g, v in groups.items():
        if v.get("assessable"):
            v["p_holm"] = adj[g]
            v["pass"] = bool(v["effect_ok"] and adj[g] <= 0.05)
            ok &= v["pass"]
        if "whole_ok" in v:
            ok &= v["whole_ok"]
    return {"pass": bool(ok), "groups": groups, "assessable": len(ps)}


def rule_c(rows, ch) -> dict:
    import numpy as np
    rs = _grp(rows, ("PREDICTABLE",), ch)
    if not rs:
        return {"pass": False, "why": "no PREDICTABLE runs"}
    eb = sum(_m(r, "baseline", "entries") for r in rs)
    ec = sum(_m(r, ch, "entries") for r in rs)
    ratio = ec / eb if eb else 0.0
    xs = [_m(r, ch, "mean_exposure_edge") for r in rs if _m(r, ch, "mean_exposure_edge") is not None]
    mx = float(np.mean(xs)) if xs else 0.0
    fams = {}
    for fam in sorted({r["real"]["family"] for r in rs}):
        f = [r for r in rs if r["real"]["family"] == fam]
        b = sum(_m(r, "baseline", "entries") for r in f)
        fams[fam] = (sum(_m(r, ch, "entries") for r in f) / b) if b else 0.0
    ok = ratio >= 0.70 and mx >= 0.70 and all(v >= 0.50 for v in fams.values())
    return {"pass": bool(ok), "entry_ratio": ratio, "mean_exposure_edge": mx, "family_entry_ratio": fams}


def rule_d(rows, ch) -> dict:
    import numpy as np
    rs = [r for r in _grp(rows, ("PREDICTABLE",), ch) if "random" in r["arms"]]
    if not rs:
        return {"pass": False, "why": "no PREDICTABLE runs with the random arm"}
    s = _seed_level(rs, lambda r: _m(r, ch, "sharpe_daily"))
    d = _seed_level(rs, lambda r: _m(r, ch, "sharpe_daily") - _m(r, "random", "sharpe_daily"))
    ret = float(np.mean([_m(r, ch, "return_pct") for r in rs]))
    p_cash, p_rand = signflip_p(s), signflip_p(d)
    ok = float(np.mean(s)) > 0 and p_cash <= 0.05 and ret > 0 and float(np.mean(d)) > 0 and p_rand <= 0.05
    return {"pass": bool(ok), "mean_sharpe": float(np.mean(s)), "p_vs_cash": p_cash, "mean_return_pct": ret,
            "mean_sharpe_minus_random": float(np.mean(d)), "p_vs_random": p_rand}


def rule_e(rows, ch) -> dict:
    rs = [r for r in rows if ch in r["arms"]]
    v = [x for r in rs for x in (r["arms"][ch].get("violations") or [])]
    return {"pass": bool(rs) and not v, "violations": len(v), "examples": v[:10], "runs": len(rs)}


def rule_g(rows, ch) -> dict:
    import numpy as np
    from research.synth_lab import participation_scenarios as PS
    loss = _grp(rows, PS.LOSS_GROUPS, ch)
    dl = lambda r: _m(r, ch, "noedge_pnl_pct") - _m(r, "baseline", "noedge_pnl_pct")     # noqa: E731
    fams = sorted({r["real"]["family"] for r in loss})
    lofo = {}
    for fam in fams:
        x = _seed_level([r for r in loss if r["real"]["family"] != fam], dl)
        lofo[fam] = {"mean_d_L": float(np.mean(x)) if x else None, "p": signflip_p(x)}
    i_ok = bool(fams) and all(v["mean_d_L"] is not None and v["mean_d_L"] > 0 and v["p"] <= 0.05 for v in lofo.values())
    tot = {fam: float(sum(dl(r) for r in loss if r["real"]["family"] == fam)) for fam in fams}
    pos = sum(v for v in tot.values() if v > 0)
    share = {k: (v / pos if pos > 0 and v > 0 else 0.0) for k, v in tot.items()}
    ii_ok = pos > 0 and max(share.values()) <= 0.50
    jit = [r for r in loss if r.get("jitter_u") is not None]
    lo = [dl(r) for r in jit if r["jitter_u"] < 0.5]
    hi = [dl(r) for r in jit if r["jitter_u"] >= 0.5]
    iii_ok = bool(lo) and bool(hi) and float(np.mean(lo)) > 0 and float(np.mean(hi)) > 0
    st = _grp(rows, ("STRESS",), ch)
    if st:
        base = float(np.mean([_m(r, "baseline", "return_pct") for r in st]))
        d = float(np.mean([_m(r, ch, "return_pct") - _m(r, "baseline", "return_pct") for r in st]))
        ddd = float(np.mean([_m(r, ch, "max_dd_pct") - _m(r, "baseline", "max_dd_pct") for r in st]))
        iv = {"mean_d_return": d, "tolerance": max(0.20 * abs(base), 0.25), "mean_d_max_dd": ddd}
        iv_ok = d >= -iv["tolerance"] and ddd <= 0.5
    else:
        iv, iv_ok = {"why": "no STRESS runs"}, False
    return {"pass": bool(i_ok and ii_ok and iii_ok and iv_ok),
            "i_leave_one_family_out": {"pass": i_ok, "families": lofo},
            "ii_family_share": {"pass": ii_ok, "share": share},
            "iii_timing": {"pass": iii_ok, "lower_half_mean_d_L": float(np.mean(lo)) if lo else None,
                           "upper_half_mean_d_L": float(np.mean(hi)) if hi else None},
            "iv_stress": {"pass": iv_ok, **iv}}


def rule_f(conf_rows, ch, validation_b: dict | None) -> dict:
    import numpy as np
    from research.synth_lab import participation_scenarios as PS
    e = rule_e(conf_rows, ch)
    dl = lambda r: _m(r, ch, "noedge_pnl_pct") - _m(r, "baseline", "noedge_pnl_pct")     # noqa: E731
    dirs = {}
    for g in PS.LOSS_GROUPS:
        rs = _grp(conf_rows, (g,), ch)
        if rs:
            dirs[g] = float(np.mean([dl(r) for r in rs]))
    dir_ok = bool(dirs) and all(v > 0 for v in dirs.values())
    if validation_b:
        dir_ok &= all((validation_b["groups"].get(g, {}).get("mean_d_L") or 0) > 0 for g in dirs)
    pooled = _seed_level(_grp(conf_rows, PS.LOSS_GROUPS + ("MIXED",), ch), dl)
    p = signflip_p(pooled)
    pr = _grp(conf_rows, ("PREDICTABLE",), ch)
    if pr:
        base = float(np.mean([_m(r, "baseline", "return_pct") for r in pr]))
        d = float(np.mean([_m(r, ch, "return_pct") - _m(r, "baseline", "return_pct") for r in pr]))
        eb = sum(_m(r, "baseline", "entries") for r in pr)
        ratio = sum(_m(r, ch, "entries") for r in pr) / eb if eb else 0.0
        pr_ok = d >= -_delta(base) and ratio >= 0.70
    else:
        d = ratio = None
        pr_ok = False
    mx = _grp(conf_rows, ("MIXED",), ch)
    if mx:
        b = sum(_m(r, "baseline", "entries_by_truth")["EDGE"] for r in mx)
        c = sum(_m(r, ch, "entries_by_truth")["EDGE"] for r in mx)
        mixed_ratio = c / b if b else 0.0
        mx_ok = mixed_ratio >= 0.70
    else:
        mixed_ratio, mx_ok = None, False
    return {"pass": bool(e["pass"] and dir_ok and p <= 0.05 and pr_ok and mx_ok), "engineering": e,
            "loss_group_mean_d_L": dirs, "direction_ok": dir_ok, "pooled_p": p, "pooled_mean_d_L": float(np.mean(pooled)) if pooled else None,
            "predictable_mean_d_return": d, "predictable_entry_ratio": ratio, "mixed_edge_entry_ratio": mixed_ratio}


def verdict(run_dir, ch: str, confirmation_dir=None, *, allow_override: bool = False) -> dict:
    from research.synth_lab import participation_scenarios as PS
    rows = load_runs(run_dir)
    overrides = sorted({r["real"]["family"] for r in rows if r["real"]["sessions"] != PS.BY_NAME.get(r["real"]["family"], {}).get("sessions")})
    checks = self_checks(rows)
    ok_checks = bool(checks) and all(v.get("ok") for v in checks.values()) and len(checks) == 2
    rules = {"R-a": rule_a(rows, ch), "R-b": rule_b(rows, ch), "R-c": rule_c(rows, ch), "R-d": rule_d(rows, ch),
             "R-e": rule_e(rows, ch), "R-g": rule_g(rows, ch)}
    seeds = sorted({r["real"]["seed"] for r in rows})
    if confirmation_dir:
        rules["R-f"] = rule_f(load_runs(confirmation_dir), ch, rules["R-b"])
    failed = [k for k, v in rules.items() if not v["pass"]]
    if not ok_checks:
        status = "NO_VERDICT_HARNESS_SELF_CHECK_FAILED"
    elif overrides and not allow_override:
        status = "NO_VERDICT_SESSION_OVERRIDE"
    elif failed:
        status = "REJECT"
    elif not confirmation_dir:
        status = "VALIDATION_PASSED_AWAITING_CONFIRMATION"
    else:
        status = "ACCEPT"
    return {"reg_id": REG_ID, "evidence_class": EVIDENCE, "challenger": ch, "status": status, "failed_rules": failed,
            "self_checks": checks, "seeds": seeds, "sessions_overridden": overrides, "rules": rules}


# ----------------------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="participation_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=("development", "validation", "confirmation"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", default="")
    r.add_argument("--families", default="")
    r.add_argument("--arms", default=",".join(COMPARATORS + REFERENCE_POLICIES))
    r.add_argument("--policy", action="append", default=[], help="NAME=module:factory")
    r.add_argument("--sessions", type=int, default=None, help="override sessions per run (smoke only; verdict refuses)")
    r.add_argument("--draws", type=int, default=RANDOM_DRAWS)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--spec", default=RESERVED_DEFAULT)
    r.add_argument("--confirmation", action="store_true", help="required to run the reserved confirmation set")
    s = sub.add_parser("scorecard")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", default="")
    v = sub.add_parser("verdict")
    v.add_argument("--runs", required=True)
    v.add_argument("--challenger", required=True)
    v.add_argument("--confirmation", default="")
    v.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_pe_rt_"))
        from data import egress_guard
        egress_guard.install()
        spec = None
        if a.set == "confirmation":
            if not a.confirmation:
                raise SystemExit("the reserved confirmation set runs only with --confirmation (final acceptance)")
            spec = load_spec(a.spec, RESERVED_SHA256)
        seeds = [int(x) for x in a.seeds.split(",") if x]
        fams = [x for x in a.families.split(",") if x]
        reals = realisations(a.set, seeds=seeds, families=fams, sessions=a.sessions, spec=spec)
        arms = [x for x in a.arms.split(",") if x]
        pols = dict(p.split("=", 1) for p in a.policy)
        for name in pols:
            if name in COMPARATORS or name in REFERENCE_POLICIES:
                raise SystemExit(f"policy name {name} is reserved")
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"reg_id": REG_ID, "evidence_class": EVIDENCE, "set": a.set, "seeds": sorted({x["seed"] for x in reals}),
                "families": sorted({x["family"] for x in reals}), "arms": arms, "policies": pols, "sessions_override": a.sessions,
                "draws": a.draws, "started_utc": datetime.now(timezone.utc).isoformat()}
        _atomic_write(out / f"run_meta_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json", meta)
        jobs = [(x, str(out), arms, pols, a.draws) for x in reals]
        jobs.sort(key=lambda j: -j[0]["sessions"])
        done = []
        if a.workers <= 1:
            for j in jobs:
                done.append(run_market(j))
                print(json.dumps(done[-1], default=str), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for res in ex.map(run_market, jobs):
                    done.append(res)
                    print(json.dumps(res, default=str), flush=True)
        sc = scorecard(out)
        _atomic_write(out / "scorecard.json", sc)
        print(json.dumps({"runs": sc["runs"], "violations": sc["engineering_violations"], "self_checks": sc["self_checks"]}, default=str))
        return 0
    if a.cmd == "scorecard":
        sc = scorecard(a.runs)
        if a.out:
            _atomic_write(Path(a.out), sc)
        print(json.dumps(sc, indent=1, default=str)[:20000])
        return 0
    vd = verdict(a.runs, a.challenger, a.confirmation or None)
    if a.out:
        _atomic_write(Path(a.out), vd)
    print(json.dumps(vd, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
