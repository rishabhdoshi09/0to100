"""Canonical Forward Evidence Ledger.

One append-only store for every real-market (or test) candidate the paper
path already decided. Historical decision fields are never overwritten by
later prices. Outcomes live in settlement fields only.

Provenance is mandatory so test fixtures cannot pollute promotion stats.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from core.runtime_paths import logs_dir

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = logs_dir() / "product" / "forward_evidence.jsonl"
SCHEMA_VERSION = 1  # previous: none. Additive research ledger.

REAL_FORWARD_MARKET = "REAL_FORWARD_MARKET"
TEST_FIXTURE = "TEST_FIXTURE"
BACKTEST = "BACKTEST"
WALK_FORWARD = "WALK_FORWARD"
COUNTERFACTUAL = "COUNTERFACTUAL"

PROVENANCES = {
    REAL_FORWARD_MARKET,
    TEST_FIXTURE,
    BACKTEST,
    WALK_FORWARD,
    COUNTERFACTUAL,
}


#: Provenances that describe SIMULATED decisions. They may sit in the ledger
#: for display, but never settle into forward learning (GPT cross-review A-6).
SIMULATED_PROVENANCES = frozenset({BACKTEST, WALK_FORWARD})


def is_forward_evidence(row: Mapping[str, Any]) -> bool:
    """False for a row frozen as a backtest / walk-forward simulation."""
    return str((row or {}).get("provenance") or "") not in SIMULATED_PROVENANCES


def ledger_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    override = os.environ.get("QT_FORWARD_LEDGER")
    if override:
        return Path(override)
    return DEFAULT_PATH


def current_provenance(explicit: str | None = None) -> str:
    if explicit and str(explicit) in PROVENANCES:
        return str(explicit)
    override = os.environ.get("QT_EVIDENCE_PROVENANCE")
    if override and override in PROVENANCES:
        return override
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return TEST_FIXTURE
    return REAL_FORWARD_MARKET


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(path, "".join(json.dumps(dict(r), default=str) + "\n" for r in rows))


def load_ledger(path: str | Path | None = None) -> list[dict[str, Any]]:
    return _read_jsonl(ledger_path(path))


# --------------------------------------------------------------------------------------------- incremental writes --
# 22 Dec 2026: a paper cycle of 90 rejections used to cost 270 full reads and 90 full atomic rewrites of the ~20 MB
# ledger (three load_ledger calls and one rewrite per row in freeze_cycle). Freezes are append-only, so new rows are now
# appended in one durable write per batch, deduplicated against an in-process decision_id -> byte-offset index that is
# rebuilt only when another process changed the file. Settlement still rewrites (it updates rows), once per batch.
# Every append and rewrite holds one cross-process writer lock: before, a freeze that landed while a settler was
# rewriting the file was silently dropped by the rewrite.
_INDEX: dict[str, tuple[tuple[int, int, int] | None, dict[str, int]]] = {}
_INDEX_LOCK = threading.RLock()


@contextmanager
def _writer_lock(target: Path):
    import fcntl
    target.parent.mkdir(parents=True, exist_ok=True)
    with _INDEX_LOCK, open(target.with_name(target.name + ".write.lock"), "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _identity(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _offsets(target: Path) -> dict[str, int]:
    """decision_id -> byte offset of its first committed row (one sequential read, only when the file changed)."""
    ident = _identity(target)
    hit = _INDEX.get(str(target))
    if hit is not None and hit[0] == ident:
        return hit[1]
    index: dict[str, int] = {}
    if ident is not None:
        with open(target, "rb") as fh:
            pos = 0
            for raw in fh:
                line = raw.strip()
                if line:
                    try:
                        payload = json.loads(line)
                    except Exception:
                        payload = None
                    if isinstance(payload, dict):
                        index.setdefault(str(payload.get("decision_id")), pos)
                pos += len(raw)
    _INDEX[str(target)] = (ident, index)
    return index


def _row_at(target: Path, offset: int) -> dict[str, Any] | None:
    with open(target, "rb") as fh:
        fh.seek(offset)
        try:
            payload = json.loads(fh.readline())
        except Exception:
            return None
    return payload if isinstance(payload, dict) else None


def _append_rows(target: Path, rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Append the rows whose decision_id is new, in one durable write. Returns (written, existing rows for duplicates)."""
    from core.atomic_io import durable_sync, quarantine_torn_jsonl_tail
    with _writer_lock(target):
        if target.exists():
            quarantine_torn_jsonl_tail(target)                  # never glue a new row onto a power-cut fragment
        index = _offsets(target)
        fresh, dupes, seen = [], [], set()
        for row in rows:
            did = str(row.get("decision_id"))
            if did in index:
                prev = _row_at(target, index[did])
                dupes.append(prev if prev is not None else dict(row))
            elif did in seen:
                dupes.append(dict(row))
            else:
                seen.add(did)
                fresh.append(dict(row))
        if not fresh:
            return [], dupes
        size = target.stat().st_size if target.exists() else 0
        lines = [(json.dumps(r, default=str) + "\n").encode("utf-8") for r in fresh]
        fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            data = b"".join(lines)
            view, done = memoryview(data), 0
            while done < len(data):
                done += os.write(fd, view[done:])
            durable_sync(fd)
        finally:
            os.close(fd)
        pos = size
        for r, line in zip(fresh, lines):
            index.setdefault(str(r.get("decision_id")), pos)
            pos += len(line)
        _INDEX[str(target)] = (_identity(target), index)
        return fresh, dupes


def real_forward_only(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Promotion statistics must use this filter."""
    return [dict(r) for r in rows if str(r.get("provenance") or "") == REAL_FORWARD_MARKET]


def decision_unit(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """(decision session, symbol, group, reason_code): one independent decision.

    Every paper cycle re-freezes the names it rejects, so a decision repeats
    once per cycle (owner's Mac 2026-11-11: 36 cycles, 3,744 rows, 175 symbols).
    """
    day = str(row.get("market_timestamp") or (row.get("pit_proof") or {}).get("as_of") or "")[:10]
    return (
        day,
        str(row.get("symbol") or "").upper(),
        str(row.get("group") or ""),
        str(row.get("reason_code") or ""),
    )


def independent_decisions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per decision unit; a settled copy is preferred over an unsettled one.

    Statistics must count decisions, not cycle copies. The ledger itself keeps
    every cycle's row as the audit trail.
    """
    kept: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        unit = decision_unit(row)
        current = kept.get(unit)
        if current is None or (current.get("later_outcome") is None and row.get("later_outcome") is not None):
            kept[unit] = row
    return list(kept.values())


def decision_id(
    *,
    as_of: str,
    symbol: str,
    group: str,
    reason_code: str,
    cycle_id: str,
) -> str:
    return "|".join([
        str(as_of or "")[:10],
        str(symbol or "").upper(),
        str(group or ""),
        str(reason_code or ""),
        str(cycle_id or ""),
    ])


PREDICTION_SCHEMA = "forward-prediction/2"


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _prob(x: Any) -> float | None:
    """A probability only if it is a finite real in [0, 1]; bools, percentages (70) and out-of-range values are rejected
    (25 Dec 2026: an independent simulation showed -0.5, 1.1, 70 and True recorded as calibrated probabilities)."""
    if isinstance(x, bool):
        return None
    v = _num(x)
    return v if v is not None and 0.0 <= v <= 1.0 else None


def prediction_snapshot(row: Mapping[str, Any], *, now: str | None = None) -> dict[str, Any]:
    """The probabilities the desk SHOWED at decision time, recorded beside the frozen decision (18 Dec 2026).

    Three quantities, never mixed:
    - ``card``: the recommendation card's pooled Beta-Binomial estimate (product.win_probability; descriptive,
      sources with different exit rules);
    - ``thesis``: ``trade_quality.win_probability`` (product.trading_thesis.decision_quality) - the number Home
      renders as "Profit probability";
    - ``calibrated_model``: the thesis probability ONLY when its source is ACTIVE_FORWARD_PROVEN_MODEL.
    A quantity is available only when its probability VALUE is a finite number; labels or metadata never make it
    available. Never an input to the decision and never part of its identity; ``sha256`` makes a later change
    detectable. Settlement never touches this field."""
    import hashlib
    import json as _json
    card = row.get("card") if isinstance(row.get("card"), Mapping) else {}
    src = {**card, **{k: v for k, v in row.items() if k != "card"}}
    wp = src.get("win_probability")
    wp = wp if isinstance(wp, Mapping) else ({"p_win": wp} if _num(wp) is not None else {})
    card_p = _prob(wp.get("p_win"))
    tq = src.get("trade_quality") if isinstance(src.get("trade_quality"), Mapping) else (
        src.get("quality") if isinstance(src.get("quality"), Mapping) else {})
    th_p = _prob(tq.get("win_probability"))
    th_src = str(tq.get("win_probability_source") or "INSUFFICIENT_EVIDENCE")
    try:
        from product.win_probability import HISTORICAL_WEIGHT, LIVE_HALF_LIFE_DAYS, LIVE_WEIGHT, PRIOR_ALPHA, PRIOR_BETA
        card_model = (f"product.win_probability beta({PRIOR_ALPHA:g},{PRIOR_BETA:g}) hist_w={HISTORICAL_WEIGHT:g} "
                      f"live_w={LIVE_WEIGHT:g} half_life={LIVE_HALF_LIFE_DAYS:g}d")
    except Exception:
        card_model = "product.win_probability"
    snap = {
        "schema": PREDICTION_SCHEMA,
        "recorded_at": now or _now(),
        "outcome_definition": "P(trade R > 0) under the evidence source's own exit rule",
        "card": {"available": card_p is not None, "p": card_p,
                 "low_80": _prob(wp.get("low_80")), "high_80": _prob(wp.get("high_80")),
                 "effective_n": _num(wp.get("effective_n")), "label": wp.get("label"),
                 "sources": [{"source": x.get("source"), "n": _num(x.get("n"))} for x in (wp.get("sources") or [])
                             if isinstance(x, Mapping)],
                 "model_version": card_model,
                 "horizon": "pooled: each source's own exit rule (descriptive, not a calibrated forecast)"},
        "thesis": {"available": th_p is not None, "p": th_p, "source": th_src,
                   "lower_95": _prob(tq.get("win_probability_lower_95")),
                   "shrunk_expectancy_R": _num(tq.get("shrunk_expectancy_R")), "lower_95_R": _num(tq.get("lower_95_R")),
                   "effective_n": _num(tq.get("effective_n")),
                   "model_version": f"product.trading_thesis:{tq.get('thesis_hash') or src.get('thesis_hash') or 'unknown'}",
                   "horizon": tq.get("horizon") or src.get("holding_limit_sessions") or "UNSPECIFIED"},
        "calibrated_model": {"available": th_p is not None and th_src == "ACTIVE_FORWARD_PROVEN_MODEL",
                             "p": th_p if th_src == "ACTIVE_FORWARD_PROVEN_MODEL" else None},
        "evidence_edge": {"edge_r": _num(src.get("edge_r")), "edge_lower_r": _num(src.get("edge_lower_r")),
                          "edge_source": src.get("edge_source")},
    }
    leads = src.get("leads") if isinstance(src.get("leads"), Mapping) else None
    snap["leads"] = ({k: leads.get(k) for k in ("session", "eligible", "registration", "max5_of_21", "overnight_mean_21",
                                                "reversal_5", "composite_pct", "quintile", "universe_n")}
                     if leads else {"available": False})
    rejected = {k: repr(v)[:20] for k, v in (("card", wp.get("p_win")), ("thesis", tq.get("win_probability")))
                if v is not None and _prob(v) is None}
    # Interval ordering (simulation package rec. 3): bounds that do not bracket the point estimate are not attached.
    c = snap["card"]
    if (c["low_80"] is not None or c["high_80"] is not None) and not (
            c["low_80"] is not None and c["high_80"] is not None and c["low_80"] <= c["high_80"]
            and (c["p"] is None or c["low_80"] <= c["p"] <= c["high_80"])):
        rejected["card_interval"] = f"{c['low_80']!r}..{c['high_80']!r} p={c['p']!r}"[:40]
        c["low_80"] = c["high_80"] = None
    t = snap["thesis"]
    if t["lower_95"] is not None and t["p"] is not None and t["lower_95"] > t["p"]:
        rejected["thesis_interval"] = f"lower_95={t['lower_95']!r} > p={t['p']!r}"[:40]
        t["lower_95"] = None
    if rejected:
        snap["rejected_invalid_probability"] = rejected          # never silently dropped, never recorded as a probability
    snap["available"] = bool(snap["card"]["available"] or snap["thesis"]["available"])
    snap["sha256"] = hashlib.sha256(_json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()
    return snap


def freeze_observation(
    row: Mapping[str, Any],
    *,
    cycle_id: str,
    as_of: str,
    rules_hash: str = "",
    group: str = "",
    entered: bool = False,
    surfaced: bool = True,
    provenance: str | None = None,
    path: str | Path | None = None,
    _defer: list | None = None,
) -> dict[str, Any] | None:
    """Freeze a PIT decision. Existing decision_id is left untouched (one durable append; no ledger rewrite)."""
    symbol = str(row.get("symbol") or "").strip().upper()
    if not symbol:
        return None
    try:
        from product.decision_taxonomy import is_non_judgment
        if is_non_judgment(row.get("decision") or row.get("selection_result"), row.get("reason_code")):
            return None
    except Exception:
        if str(row.get("decision") or "").upper() == "NO_JUDGMENT":
            return None
    reason = str(row.get("reason_code") or row.get("decision") or "")
    did = str(row.get("decision_id") or "") or decision_id(
        as_of=as_of, symbol=symbol, group=group, reason_code=reason, cycle_id=cycle_id,
    )
    target = ledger_path(path)
    index = _offsets(target) if target.exists() else {}
    if did in index:                                       # fast path: already frozen (re-checked under the lock below)
        prev = _row_at(target, index[did])
        if prev is not None and str(prev.get("decision_id")) == did:
            return dict(prev)
    portfolio = row.get("portfolio_authority") if isinstance(row.get("portfolio_authority"), Mapping) else {}
    policy = str(row.get("policy_effect") or (row.get("policy") or {}).get("final_effect") or "NEUTRAL")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "decision_id": did,
        "cycle_id": str(cycle_id or ""),
        "provenance": current_provenance(provenance),
        "symbol": symbol,
        "decision_timestamp": _now(),
        "market_timestamp": str(as_of or "")[:32],
        "rules_hash": str(rules_hash or row.get("rules_hash") or ""),
        "freeze_id": str(row.get("freeze_id") or ""),
        "decision_fingerprint": str(row.get("evidence_fingerprint") or row.get("decision_fingerprint") or ""),
        "thesis_hash": str(row.get("thesis_hash") or ""),
        "calibration_snapshot_id": str(row.get("calibration_snapshot_id") or ""),
        "data_snapshot_id": str(row.get("data_snapshot_id") or row.get("source_snapshot_id") or ""),
        "policy_version": str(row.get("policy_version") or ""),
        "recommendation_tier": str(row.get("tier") or row.get("reco_tier") or ""),
        "selection_result": str(row.get("decision") or group or ""),
        "policy_result": policy,
        "portfolio_result": str((portfolio or {}).get("decision") or row.get("portfolio_result") or ""),
        "entry_state": str(row.get("entry_state") or ""),
        "dd_status": str(row.get("dd_status") or row.get("dd_verdict") or ""),
        "setup": str(row.get("setup_label") or row.get("setup") or row.get("primary_thesis") or ""),
        "sector": str(row.get("sector") or ""),
        "regime": str(row.get("regime") or ""),
        "entry": row.get("entry") or row.get("entry_fill"),
        "stop": row.get("stop"),
        "target": row.get("target"),
        "surfaced": bool(surfaced),
        "entered": bool(entered),
        "paper_decision_id": str(row.get("paper_decision_id") or ""),
        # The feature observation this decision froze, if any: never the row id
        # (QT-06). Empty on legacy rows, which are never guessed into a link.
        "feature_decision_id": str(row.get("feature_decision_id") or ""),
        "why": row.get("why") or row.get("detail") or "",
        "reason_code": reason,
        "group": str(group or row.get("group") or ""),
        "later_outcome": None,
        "gross_R": None,
        "execution_adjusted_R": None,
        "execution_coverage": None,
        "execution_charges": None,
        "spread_status": None,
        "slippage_status": None,
        "liquidity_assumptions": None,
        "counterfactual_classification": None,
        "prediction": dict(row["prediction"]) if isinstance(row.get("prediction"), Mapping) else prediction_snapshot(row),
        "pit_proof": {
            "as_of": str(as_of or "")[:10],
            "rules_hash": str(rules_hash or row.get("rules_hash") or ""),
            "scan_scanned_at": str(row.get("scan_scanned_at") or ""),
            "freeze_id": str(row.get("freeze_id") or ""),
            "decision_fingerprint": str(row.get("evidence_fingerprint") or row.get("decision_fingerprint") or ""),
            "decision_frozen": True,
            "future_data_used_for_decision": False,
        },
        "not_pnl": not entered,
    }
    if _defer is not None:
        _defer.append(payload)
        return payload
    written, dupes = _append_rows(target, [payload])
    return dict(written[0]) if written else dict(dupes[0])


def _apply_settlement(
    row: Mapping[str, Any],
    *,
    settled_at: str,
    classification: str | None = None,
    forward_return_pct: float | None = None,
    gross_R: float | None = None,
    execution_adjusted_R: float | None = None,
    execution_coverage: float | None = None,
    execution_charges: float | None = None,
    spread_status: str | None = None,
    slippage_status: str | None = None,
    liquidity_assumptions: str | None = None,
    outcome_provenance: str | None = None,
    eval_spec: str | None = None,
    counterfactual_R: float | None = None,
    closed_trade_key: str | None = None,
) -> dict[str, Any]:
    updated = dict(row)
    if updated.get("later_outcome") is None:
        updated["later_outcome"] = {
            "forward_return_pct": forward_return_pct,
            "settled_at": settled_at,
            "provenance": current_provenance(outcome_provenance),
            "not_pnl": not bool(updated.get("entered")),
            # The rulebook the outcome was measured under; absent on legacy
            # 5-session close-to-close rows, which never enter learning scores.
            "eval_spec": eval_spec,
            "counterfactual_R": counterfactual_R,
        }
        if closed_trade_key:
            # Which paper close settled this row: a close is attached once.
            updated["later_outcome"]["closed_trade_key"] = str(closed_trade_key)
        if classification and updated.get("counterfactual_classification") is None:
            updated["counterfactual_classification"] = classification
        if gross_R is not None and updated.get("gross_R") is None:
            updated["gross_R"] = gross_R
        if execution_adjusted_R is not None and updated.get("execution_adjusted_R") is None:
            updated["execution_adjusted_R"] = execution_adjusted_R
        if execution_coverage is not None and updated.get("execution_coverage") is None:
            updated["execution_coverage"] = execution_coverage
        if execution_charges is not None and updated.get("execution_charges") is None:
            updated["execution_charges"] = execution_charges
        if spread_status and updated.get("spread_status") is None:
            updated["spread_status"] = spread_status
        if slippage_status and updated.get("slippage_status") is None:
            updated["slippage_status"] = slippage_status
        if liquidity_assumptions and updated.get("liquidity_assumptions") is None:
            updated["liquidity_assumptions"] = liquidity_assumptions
    return updated


def attach_settlements(
    settlements: Sequence[Mapping[str, Any]],
    *,
    path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Batch ``attach_settlement``: one read and one atomic rewrite.

    Each item is ``{"decision_id": ..., **attach_settlement keyword fields}``.
    The ledger is rewritten whole, so settling rows one call at a time costs
    O(rows) per row. Owner's Mac 2026-11-18: after a 3-day outage the backlog
    was ~4,000 rows against an 11 MB ledger on the USB HDD, and the outcome
    job ran ~1 row/s for over an hour. If an id repeats, the first item wins,
    matching sequential calls (a settled row is never re-settled). Returns
    ``{decision_id: updated row}`` for every id present in the ledger.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for item in settlements:
        fields = dict(item)
        key = str(fields.pop("decision_id", None))
        by_id.setdefault(key, fields)
    if not by_id:
        return {}
    target = ledger_path(path)
    settled_at = _now()
    found: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    with _writer_lock(target):                             # no freeze can append between this read and the rewrite
        for row in load_ledger(target):
            key = str(row.get("decision_id"))
            fields = by_id.get(key)
            if fields is None:
                out.append(row)
                continue
            updated = _apply_settlement(row, settled_at=settled_at, **fields)
            found[key] = updated
            out.append(updated)
        if found:
            _write_jsonl(target, out)
            _INDEX.pop(str(target), None)                  # offsets moved
    return found


def attach_settlement(
    decision_id_value: str,
    *,
    classification: str | None = None,
    forward_return_pct: float | None = None,
    gross_R: float | None = None,
    execution_adjusted_R: float | None = None,
    execution_coverage: float | None = None,
    execution_charges: float | None = None,
    spread_status: str | None = None,
    slippage_status: str | None = None,
    liquidity_assumptions: str | None = None,
    outcome_provenance: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Write later outcome only. Never mutates PIT decision fields.

    Settling many rows? Use ``attach_settlements`` (one rewrite, not one per row).
    """
    found = attach_settlements(
        [{
            "decision_id": decision_id_value,
            "classification": classification,
            "forward_return_pct": forward_return_pct,
            "gross_R": gross_R,
            "execution_adjusted_R": execution_adjusted_R,
            "execution_coverage": execution_coverage,
            "execution_charges": execution_charges,
            "spread_status": spread_status,
            "slippage_status": slippage_status,
            "liquidity_assumptions": liquidity_assumptions,
            "outcome_provenance": outcome_provenance,
        }],
        path=path,
    )
    return found.get(str(decision_id_value))


def freeze_cycle(cycle: Mapping[str, Any], *, path: str | Path | None = None) -> dict[str, Any]:
    """Freeze every row of one paper cycle: one index read and one durable append for the whole cycle."""
    cycle = dict(cycle or {})
    as_of = str(cycle.get("as_of") or "")[:10]
    rules_hash = str(cycle.get("rules_hash") or "")
    cycle_id = str(cycle.get("cycle_id") or f"{as_of}:{rules_hash}:{cycle.get('recorded_at') or _now()}")
    batch: list[dict[str, Any]] = []
    total = 0
    for group, entered, surfaced in (
        ("taken", True, True),
        ("rejections", False, True),
        ("waits", False, True),
        ("not_surfaced", False, False),
    ):
        for row in list(cycle.get(group) or []):
            if not isinstance(row, Mapping):
                continue
            total += 1
            freeze_observation(
                row,
                cycle_id=cycle_id,
                as_of=as_of,
                rules_hash=rules_hash,
                group=group.upper() if group != "rejections" else "REJECTED",
                entered=entered,
                surfaced=surfaced,
                path=path,
                _defer=batch,
            )
    written, _dupes = _append_rows(ledger_path(path), batch) if batch else ([], [])
    return {"cycle_id": cycle_id, "written": len(written), "skipped_duplicates": total - len(written)}
