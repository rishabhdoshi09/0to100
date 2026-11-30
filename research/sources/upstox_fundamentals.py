"""As-observed snapshots of Upstox fundamentals, with revisions tracked and nothing overwritten.

**What Upstox serves** (measured 30 Nov 2026, 13-request pilot):
- statements, share-holdings and ratios carry **period labels only** ("Mar 2026"),
  never a publication date;
- each response holds the latest 4 periods;
- each response is 0.45–0.9 KB compressed.

**How the series is made point-in-time:** QuantTerm records WHEN it observed
each value. The first observation of a period is an upper bound on when that
period became public through Upstox. The true disclosure time is earlier and
unknown, so these values are never used as historical point-in-time evidence;
only prospectively, as observed.

**Each observation records:**
- the raw response, content-addressed;
- an index line with ``observed_at``;
- the digest of the data;
- the periods present;
- the change against the previous observation of the same series:
  - FIRST: no earlier observation;
  - SAME: nothing changed;
  - NEW_PERIOD: a period appeared;
  - RESTATED: a value of an already-observed period changed;
  - NEW_PERIOD_AND_RESTATED: both;
  - CHANGED: for undated content such as ratios.

Nothing is ever rewritten.

**Bounds:**
- a per-run budget (at most 300);
- a per-IST-day cap (at most 400 observations);
- a cadence per series (weekly for quarterly statements and share-holdings,
  monthly for the rest).

It is not scheduled. Activating it is a separate, budgeted step (plan:
``docs/research/upstox_financial_intelligence_plan_2026-11-30.md``).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from core.atomic_io import atomic_write_bytes

IST = timezone(timedelta(hours=5, minutes=30))
# (kind, params, cadence days), in priority order.
VARIANTS = (
    ("income-statement", {"time_period": "quarterly", "fs": "true"}, 7),
    ("share-holdings", {}, 7),
    ("income-statement", {"time_period": "yearly", "fs": "true"}, 30),
    ("balance-sheet", {"fs": "true"}, 30),
    ("cash-flow", {"fs": "true"}, 30),
    ("key-ratios", {}, 30),
)
MAX_PER_RUN = 300
MAX_PER_DAY = 400


def series_id(isin: str, kind: str, params: dict) -> str:
    return f"{isin}/{kind}/" + ",".join(f"{k}={v}" for k, v in sorted(params.items()))


def period_values(data: Any) -> dict[str, dict[str, Any]]:
    """{period: {line: value}} from any statement or share-holding shape; {} when there are no periods."""
    out: dict[str, dict[str, Any]] = {}

    def take(line: str, hist):
        for h in hist or []:
            if isinstance(h, dict) and h.get("period"):
                out.setdefault(h["period"], {})[line] = h.get("value")

    if isinstance(data, dict):
        for key in ("income_statement", "cash_flow"):
            for item in data.get(key) or []:
                if isinstance(item, dict):
                    take(item.get("category") or "?", item.get("history"))
        for h in data.get("history") or []:                          # balance sheet summary
            if isinstance(h, dict) and h.get("period"):
                out.setdefault(h["period"], {}).update({k: v for k, v in h.items() if k != "period"})
        for item in data.get("full_statement") or []:
            if isinstance(item, dict):
                take("fs:" + str(item.get("particular") or item.get("category") or "?"), item.get("history"))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "history" in item:
                take(item.get("category") or "?", item.get("history"))
    return out


def classify(previous: dict | None, current: dict) -> tuple[str, list[str]]:
    """Change class and the restated periods, comparing per-period values (never the raw bytes)."""
    if previous is None:
        return "FIRST", []
    if "__whole__" in current or "__whole__" in previous:          # undated content (ratios): whole-content compare
        return ("SAME" if previous.get("__whole__") == current.get("__whole__") else "CHANGED"), []
    new = sorted(set(current) - set(previous))
    restated = sorted(p for p in set(current) & set(previous) if current[p] != previous[p])
    if new and restated:
        return "NEW_PERIOD_AND_RESTATED", restated
    if new:
        return "NEW_PERIOD", []
    if restated:
        return "RESTATED", restated
    return "SAME", []


def observed_time(fallback: datetime, provenance: dict | None) -> datetime:
    """When a response was actually in hand: its validated completion time, never earlier than ``fallback``."""
    try:
        done = datetime.fromisoformat((provenance or {})["completed_at"])
        if done.tzinfo is not None:
            return max(fallback, done)
    except (KeyError, TypeError, ValueError):
        pass
    return fallback


class SnapshotStore:
    def __init__(self, root: str | Path):
        from research.sources.upstox_history import inside_checkout
        root = Path(root).expanduser().resolve()          # the path checked is the path written (F07)
        if inside_checkout(root):
            raise ValueError("raw provider payloads never go inside a Git checkout (the repository is public)")
        self.root = root
        self.index = self.root / "observations.jsonl"

    def observations(self) -> list[dict]:
        if not self.index.exists():
            return []
        return [json.loads(x) for x in self.index.read_text().splitlines() if x.strip()]

    def last(self) -> dict[str, dict]:
        out = {}
        for rec in self.observations():
            out[rec["series"]] = rec
        return out

    def values(self, rec: dict) -> dict:
        payload = json.loads(gzip.decompress((self.root / "raw" / f"{rec['raw_sha256']}.json.gz").read_bytes()))
        pv = period_values(payload["data"])
        return pv if pv else {"__whole__": hashlib.sha256(json.dumps(payload["data"], sort_keys=True).encode())
                                                        .hexdigest()}

    def put(self, series: str, isin: str, kind: str, params: dict, data: Any, provenance: dict,
            observed_at: datetime) -> dict:
        body = json.dumps({"provenance": provenance, "data": data}, sort_keys=True).encode()
        raw_sha = hashlib.sha256(body).hexdigest()
        path = self.root / "raw" / f"{raw_sha}.json.gz"
        if not path.exists():
            atomic_write_bytes(path, gzip.compress(body, mtime=0))
        prev = self.last().get(series)
        pv = period_values(data)
        cur = pv if pv else {"__whole__": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()}
        change, restated = classify(self.values(prev) if prev else None, cur)
        rec = {"series": series, "isin": isin, "kind": kind, "params": params, "observed_at": observed_at.isoformat(),
               "raw_sha256": raw_sha, "data_sha256": hashlib.sha256(json.dumps(data, sort_keys=True).encode())
               .hexdigest(), "periods": sorted(p for p in cur if p != "__whole__"), "change": change,
               "restated_periods": restated, "pit": "AS_OBSERVED (publication time unknown; first observation is "
                                                   "an upper bound)"}
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.index, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def due(store: SnapshotStore, isins: Sequence[str], now: datetime) -> list[tuple[str, str, dict]]:
    """(isin, kind, params) pairs whose cadence has elapsed, in variant priority then staleness order."""
    last = store.last()
    out = []
    for rank, (kind, params, days) in enumerate(VARIANTS):
        for isin in isins:
            rec = last.get(series_id(isin, kind, params))
            seen = datetime.fromisoformat(rec["observed_at"]) if rec else None
            if seen is None or now - seen >= timedelta(days=days):
                out.append((rank, seen.isoformat() if seen else "", isin, kind, params))
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(i, k, p) for _, _, i, k, p in out]


def run(store_root: str | Path, client, isins: Sequence[str], *, budget: int = 100,
        now: datetime | None = None) -> dict:
    """One bounded pass: at most ``budget`` (and never more than the run and day caps) requests."""
    from data import upstox_client as U
    store = SnapshotStore(store_root)
    now = now or datetime.now(IST)
    today = now.astimezone(IST).date().isoformat()
    spent_today = sum(1 for r in store.observations()
                      if datetime.fromisoformat(r["observed_at"]).astimezone(IST).date().isoformat() == today)
    allowed = max(0, min(budget, MAX_PER_RUN, MAX_PER_DAY - spent_today))
    rep = {"allowed": allowed, "requested": 0, "changes": {}, "errors": {}}
    for isin, kind, params in due(store, isins, now)[:allowed]:
        rep["requested"] += 1
        try:
            r = client.fundamentals(isin, kind, **params)
        except U.UpstoxRefused:
            break
        except U.UpstoxError as exc:
            rep["errors"][exc.code] = rep["errors"].get(exc.code, 0) + 1
            if exc.code == "RATE_LIMITED":
                break
            continue
        rec = store.put(series_id(isin, kind, params), isin, kind, params, r.data, r.provenance,
                        observed_time(now, r.provenance))                       # F03: completion, not tick start
        rep["changes"][rec["change"]] = rep["changes"].get(rec["change"], 0) + 1
    return rep
