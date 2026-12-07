"""H-TOM-01 forward shadow: a prospective, append-only ledger of turn-of-month windows on the Nifty 50.

Each window is registered BEFORE its entry close (prediction, rule, cost, risk lane) and settled only from
permitted Upstox official closes after its exit close. Idempotent by window id, so restarts and repeated
runs never double-count. Evidence class: SHADOW_FORWARD (never mixed with historical or paper P&L).
"""
from __future__ import annotations

import json
import os
import fcntl
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from core.runtime_paths import logs_path

KEY = "NSE_INDEX|Nifty 50"
COST = 0.0010
LEDGER = "research/h_tom_01_shadow.jsonl"
HYPOTHESIS = {
    "id": "H-TOM-01", "lane": "EXPLORATION (forward validation of a historical PASS)",
    "prediction": "Nifty 50 return over the window exceeds cash by more than the 0.10% round-trip cost",
    "expected_net_per_window": 0.0034, "historical_holdout_p": 0.054,
    "rule": "long at the close of the 2nd-to-last session of month m, exit at the close of the 3rd session of m+1",
    "risk": "notional only (no account capital); a future paper allocation needs owner approval",
}


def _ledger_path() -> Path:
    return logs_path(LEDGER)


def window_for(month_start: date, holidays: set) -> dict:
    """Entry/exit sessions of the window that straddles the start of ``month_start``'s month."""
    from research.intelligence.data import nse_calendar as CAL

    first = month_start.replace(day=1)
    last_m = CAL.previous_session(first, holidays)              # last session of the previous month
    entry = CAL.previous_session(last_m, holidays)              # second-to-last session
    s1 = first if CAL.is_session(first, holidays) else CAL.next_session(first, holidays)
    s3 = CAL.next_session(CAL.next_session(s1, holidays), holidays)
    return {"window_id": f"TOM-{first:%Y-%m}", "entry_date": entry.isoformat(), "exit_date": s3.isoformat()}


def _read() -> list[dict]:
    p = _ledger_path()
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(row: dict) -> None:
    p = _ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run(today: date, *, holidays: set | None = None,
        closes: Callable[[str, str], dict[str, float]] | None = None) -> dict:
    """Register the next window if its entry is still ahead; settle every window whose exit has closed."""
    from research.intelligence.data import nse_calendar as CAL

    holidays = CAL.load_holidays() if holidays is None else holidays
    lock_path = _ledger_path().with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:              # one writer across workers/processes
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _run_locked(today, holidays, closes)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _run_locked(today: date, holidays: set, closes) -> dict:
    rows = _read()
    registered = {r["window_id"] for r in rows if r["kind"] == "REGISTERED"}
    settled = {r["window_id"] for r in rows if r["kind"] == "SETTLED"}
    nxt = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
    out = {"registered": [], "settled": [], "pending": []}
    for month in (today.replace(day=1), nxt):
        w = window_for(month, holidays)
        if w["window_id"] not in registered and today < date.fromisoformat(w["entry_date"]):
            _append({"kind": "REGISTERED", **w, **HYPOTHESIS, "registered_utc": datetime.now(timezone.utc).isoformat()})
            registered.add(w["window_id"])
            out["registered"].append(w["window_id"])
    rows = _read()
    for r in [x for x in rows if x["kind"] == "REGISTERED" and x["window_id"] not in settled]:
        if today <= date.fromisoformat(r["exit_date"]):
            out["pending"].append(r["window_id"])
            continue
        px = (closes or _upstox_closes)(r["entry_date"], r["exit_date"])
        a, b = px.get(r["entry_date"]), px.get(r["exit_date"])
        if not a or not b:
            out["pending"].append(r["window_id"] + ":DATA_UNAVAILABLE")
            continue
        gross = b / a - 1
        _append({"kind": "SETTLED", "window_id": r["window_id"], "entry_close": a, "exit_close": b,
                 "gross": gross, "net": gross - COST, "prediction_correct": gross - COST > 0,
                 "settled_utc": datetime.now(timezone.utc).isoformat(), "source": "upstox_api"})
        out["settled"].append(r["window_id"])
    return out


def _upstox_closes(start: str, end: str) -> dict[str, float]:
    from data.upstox_client import UpstoxClient, candles_to_rows

    resp = UpstoxClient().historical_candles(KEY, "days", 1, end, start)
    rows, _issues = candles_to_rows((resp.data or {}).get("candles") or [])
    return {r["date"]: r["close"] for r in rows}


def summary() -> dict:
    rows = _read()
    settled = [r for r in rows if r["kind"] == "SETTLED"]
    nets = [r["net"] for r in settled]
    return {"hypothesis": HYPOTHESIS, "evidence_class": "SHADOW_FORWARD",
            "registered": [r for r in rows if r["kind"] == "REGISTERED"], "settled": settled,
            "n_settled": len(nets), "mean_net": (sum(nets) / len(nets)) if nets else None,
            "hit_rate": (sum(n > 0 for n in nets) / len(nets)) if nets else None,
            "claim": "none until at least 24 settled windows" if len(nets) < 24 else "see pre-registered forward rule"}


if __name__ == "__main__":
    from data import egress_guard

    egress_guard.install()
    print(json.dumps(run(date.today()), indent=1))
