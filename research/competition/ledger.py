"""Teacher-student competition ledger (25 Dec 2026): frozen, prospective, identical contracts.

Each round fixes an information cutoff (a completed session), an entry session and ONE contract shared by every
competitor (next-open entry, exit at the close of the h-th session, equal weight, round-trip cost, same risk limits).
A competitor's selection is frozen with a sha256 and a UTC freeze time; it is PROSPECTIVE only if frozen before the
entry session opens (09:15 IST) — anything later is labelled RETROSPECTIVE and never counted as prospective evidence.
Records are append-only (index.jsonl); a frozen selection is never edited. Settlement (after the window) reads bars only.

Competitors include an external analyst (Claude, development-time only — QuantTerm's runtime never calls an LLM),
QuantTerm's native desk ordering, simple quantitative benchmarks, random selection, the equal-weight universe and cash.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

IST = timezone(timedelta(hours=5, minutes=30))
OPEN = time(9, 15)
DEFAULT_CONTRACT = {"version": "competition-contract/1", "entry": "next session open", "exit": "close of session h",
                    "horizon_sessions": 10, "weighting": "equal", "round_trip_cost": 0.00456,
                    "max_names": 5, "risk": "paper only; 1%/trade, 10%/name, 5% open risk (desk limits)"}


def _root(root: Path | None) -> Path:
    return Path(root) if root else Path("/Users/apple/QuantTermMaintenance/competition")


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def freeze(round_id: str, competitor: str, *, cutoff_session: str, entry_session: str, picks: Sequence[Mapping],
           contract: Mapping | None = None, root: Path | None = None, now: datetime | None = None,
           notes: str = "") -> dict:
    """Freeze one competitor's selection for a round. Refuses a second selection for the same (round, competitor)."""
    from core.atomic_io import atomic_write_text
    contract = dict(contract or DEFAULT_CONTRACT)
    if len(picks) > int(contract.get("max_names", 5)):
        raise ValueError("more picks than the contract allows")
    syms = [str(p["symbol"]).upper() for p in picks]
    if len(set(syms)) != len(syms):
        raise ValueError("duplicate symbols")
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    entry_open = datetime.combine(datetime.fromisoformat(entry_session).date(), OPEN, tzinfo=IST)
    if cutoff_session >= entry_session:
        raise ValueError("cutoff must precede the entry session")
    d = _root(root) / round_id
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{competitor}.json"
    if path.exists():
        raise ValueError(f"{competitor} already frozen for {round_id}: frozen selections are never edited")
    body = {"round_id": round_id, "competitor": competitor, "cutoff_session": cutoff_session,
            "entry_session": entry_session, "contract": contract, "picks": [dict(p) for p in picks], "notes": notes,
            "frozen_at_utc": now.isoformat(timespec="seconds"),
            "evidence_class": "PROSPECTIVE" if now < entry_open.astimezone(timezone.utc) else "RETROSPECTIVE"}
    body["sha256"] = hashlib.sha256(_canon({k: v for k, v in body.items() if k != "sha256"}).encode()).hexdigest()
    atomic_write_text(path, json.dumps(body, indent=1, sort_keys=True))
    with (_root(root) / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(_canon({"round_id": round_id, "competitor": competitor, "sha256": body["sha256"],
                         "frozen_at_utc": body["frozen_at_utc"], "evidence_class": body["evidence_class"]}) + "\n")
    return body


def verify(round_id: str, competitor: str, root: Path | None = None) -> bool:
    body = json.loads((_root(root) / round_id / f"{competitor}.json").read_text(encoding="utf-8"))
    sha = body.pop("sha256")
    return hashlib.sha256(_canon(body).encode()).hexdigest() == sha


def random_picks(universe: Sequence[str], k: int, seed: str) -> list[dict]:
    rng = random.Random(hashlib.sha256(seed.encode()).hexdigest())
    return [{"symbol": s, "rationale": "seeded random draw"} for s in rng.sample(sorted(universe), k)]


def settle(round_id: str, bars: Callable[[str], Any], sessions: Sequence[str], root: Path | None = None) -> dict:
    """Net return per competitor under the round's contract. ``bars(symbol)`` -> DataFrame indexed by ISO date with
    open/close; ``sessions`` = the verified exchange sessions from the entry session on. Missing bars are reported,
    never filled."""
    d = _root(root) / round_id
    out = {}
    for p in sorted(d.glob("*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        c = body["contract"]
        h = int(c["horizon_sessions"])
        win = list(sessions)[:h]
        if len(win) < h:
            out[body["competitor"]] = {"status": "PENDING", "sessions_available": len(win)}
            continue
        if not body["picks"]:                       # cash: a real allocation with a known outcome
            out[body["competitor"]] = {"status": "SETTLED", "window": [win[0], win[-1]], "net_return": 0.0, "names": 0,
                                       "missing": [], "evidence_class": body["evidence_class"],
                                       "sha_ok": verify(round_id, body["competitor"], root)}
            continue
        rets, missing = [], []
        for pk in body["picks"]:
            f = bars(pk["symbol"])
            try:
                o = float(f.loc[win[0], "open"])
                cl = float(f.loc[win[-1], "close"])
                rets.append(cl / o - 1 - float(c["round_trip_cost"]))
            except Exception:
                missing.append(pk["symbol"])
        out[body["competitor"]] = {"status": "SETTLED" if not missing else "INCOMPLETE", "window": [win[0], win[-1]],
                                   "net_return": sum(rets) / len(rets) if rets else None, "names": len(rets),
                                   "missing": missing, "evidence_class": body["evidence_class"],
                                   "sha_ok": verify(round_id, body["competitor"], root)}
    return out
