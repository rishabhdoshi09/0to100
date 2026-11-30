"""Resumable, bounded Upstox history acquisition and its validation against held exchange files.

Built on ``data.upstox_client`` (read-only, Analytics Token, paced). This module adds:

* **planning**: per-request date windows within Upstox's limits (daily: 1 decade
  per request; minutes 1-15: 1 month; longer minutes and hours: 1 quarter);
* **a content-addressed, append-only store**: one raw gzip per response, named
  by its SHA-256, plus ``manifest.jsonl`` with provenance and integrity issues.
  A run resumes from the manifest and never re-fetches a completed window;
* **bounds**: a pilot (<= PILOT_MAX_REQUESTS) may run anywhere. Anything larger
  is refused unless the caller passes ``allow_bulk=True`` AND the store root is
  on the mounted Expansion volume: a real mount point, on its own device, with
  the destination on that device. A directory that merely has the expected
  path while the disk is away does not qualify, and nothing is created before
  the check (review QT-12);
* **status**: ``EMPTY`` only for an explicit, well-formed empty candle array. A
  response without a candle array, or with candles that cannot be parsed, is a
  retryable ``ERROR`` with its raw body and provenance kept (QT-03);
* **assembly**: windows are merged, and overlapping dates must agree exactly on
  every retained field, open interest included (a conflict is reported, never
  resolved silently; QT-09);
* **validation**: Upstox daily closes are compared with the held NSE bhavcopy
  (same symbol and date), with the share of matching closes, the ratio pattern
  that reveals corporate-action adjustment, and sessions missing on either side.

Nothing here makes a predictive look or uses outcomes.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

from core.atomic_io import atomic_write_bytes, atomic_write_text
from data import upstox_client as U

PILOT_MAX_REQUESTS = 400
BULK_ROOT_PREFIX = "/Volumes/Expansion/"


@dataclass(frozen=True)
class Chunk:
    instrument_key: str
    unit: str
    interval: int
    from_date: str
    to_date: str

    @property
    def chunk_id(self) -> str:
        return f"{self.instrument_key}/{self.unit}/{self.interval}/{self.from_date}/{self.to_date}"


def _window_days(unit: str, interval: int) -> int:
    if unit in ("days",):
        return 3650                                   # "1 decade" per request
    if unit == "minutes" and interval <= 15:
        return 28                                     # "1 month"; stay inside it
    if unit in ("minutes", "hours"):
        return 88                                     # "1 quarter"
    return 365 * 30                                   # weeks/months: no limit


def plan_chunks(instrument_key: str, unit: str, interval: int, start: date, end: date) -> list[Chunk]:
    span = timedelta(days=_window_days(unit, interval))
    out, lo = [], start
    while lo <= end:
        hi = min(end, lo + span - timedelta(days=1))
        out.append(Chunk(instrument_key, unit, int(interval), lo.isoformat(), hi.isoformat()))
        lo = hi + timedelta(days=1)
    return out


def on_archive_volume(root: str | os.PathLike) -> bool:
    """True only if ``root`` resolves onto the MOUNTED archive volume (not a same-named plain directory)."""
    mount = Path(BULK_ROOT_PREFIX.rstrip("/"))
    try:
        if not os.path.ismount(mount):
            return False
        resolved = Path(root).resolve()
        resolved.relative_to(mount.resolve())
        probe = resolved
        while not probe.exists():
            probe = probe.parent
        dev = os.stat(mount).st_dev
        return os.stat(probe).st_dev == dev and dev != os.stat("/").st_dev
    except (OSError, ValueError):
        return False


class Store:
    """Append-only, content-addressed store of raw Upstox responses. Nothing is created until a write."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.manifest = self.root / "manifest.jsonl"

    def _ensure(self) -> None:
        (self.root / "raw").mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict]:
        if not self.manifest.exists():
            return []
        return [json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()]

    def completed(self) -> set[str]:
        return {r["chunk_id"] for r in self.records() if r.get("status") in ("OK", "EMPTY")}

    def put_raw(self, payload: dict) -> str:
        self._ensure()
        body = json.dumps(payload, sort_keys=True, default=str).encode()
        sha = hashlib.sha256(body).hexdigest()
        path = self.root / "raw" / f"{sha}.json.gz"
        if not path.exists():
            atomic_write_bytes(path, gzip.compress(body))
        return sha

    def get_raw(self, sha: str) -> dict:
        return json.loads(gzip.decompress((self.root / "raw" / f"{sha}.json.gz").read_bytes()))

    def append(self, record: dict) -> None:
        self._ensure()
        with self.manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def acquire(client: U.UpstoxClient, store: Store, chunks: Sequence[Chunk], *, max_requests: int = PILOT_MAX_REQUESTS,
            allow_bulk: bool = False) -> dict:
    todo = [c for c in chunks if c.chunk_id not in store.completed()]
    if len(todo) > PILOT_MAX_REQUESTS or max_requests > PILOT_MAX_REQUESTS:
        if not (allow_bulk and on_archive_volume(store.root)):
            raise U.UpstoxRefused(f"{len(todo)} requests exceeds the pilot bound {PILOT_MAX_REQUESTS}: bulk acquisition "
                                  f"needs allow_bulk and a store on the mounted volume {BULK_ROOT_PREFIX}")
    report = {"planned": len(chunks), "already_done": len(chunks) - len(todo), "requested": 0, "ok": 0, "empty": 0,
              "errors": {}, "stopped": ""}
    for c in todo:
        if report["requested"] >= max_requests:
            report["stopped"] = "MAX_REQUESTS"
            break
        report["requested"] += 1
        rec = {"chunk_id": c.chunk_id, "instrument_key": c.instrument_key, "unit": c.unit, "interval": c.interval,
               "from_date": c.from_date, "to_date": c.to_date, "recorded_at": datetime.now(timezone.utc).isoformat()}
        try:
            resp = client.historical_candles(c.instrument_key, c.unit, c.interval, c.to_date, c.from_date)
        except U.UpstoxRefused as exc:
            report["stopped"] = f"REFUSED: {exc}"
            break
        except U.UpstoxError as exc:
            rec.update(status="ERROR", code=exc.code, http_status=exc.status, provenance=exc.provenance)
            store.append(rec)
            report["errors"][exc.code] = report["errors"].get(exc.code, 0) + 1
            if exc.code == "RATE_LIMITED":
                report["stopped"] = "RATE_LIMITED"
                break
            continue
        sha = store.put_raw({"provenance": resp.provenance, "data": resp.data})
        candles = resp.data.get("candles") if isinstance(resp.data, dict) else None
        if not isinstance(candles, list):
            # No candle array is not evidence of an empty window: retryable (QT-03).
            rec.update(status="ERROR", code="MALFORMED_RESPONSE", raw_sha256=sha, provenance=resp.provenance)
            store.append(rec)
            report["errors"]["MALFORMED_RESPONSE"] = report["errors"].get("MALFORMED_RESPONSE", 0) + 1
            continue
        rows, issues = U.candles_to_rows(candles)
        unusable = [i for i in issues if i.startswith(("short candle", "unparseable candle"))]
        if unusable:
            rec.update(status="ERROR", code="MALFORMED_CANDLES", n=len(rows), issues=issues, raw_sha256=sha,
                       provenance=resp.provenance)
            store.append(rec)
            report["errors"]["MALFORMED_CANDLES"] = report["errors"].get("MALFORMED_CANDLES", 0) + 1
            continue
        status = "OK" if rows else "EMPTY"          # EMPTY: an explicit, well-formed empty array only
        rec.update(status=status, n=len(rows), first=rows[0]["date"] if rows else None,
                   last=rows[-1]["date"] if rows else None, issues=issues, raw_sha256=sha, provenance=resp.provenance)
        store.append(rec)
        report["ok" if rows else "empty"] += 1
    return report


def assemble(store: Store, instrument_key: str, unit: str = "days", interval: int = 1) -> tuple[list[dict], list[str]]:
    """Merge completed windows for one series; overlapping timestamps must agree exactly."""
    by_ts: dict[str, dict] = {}
    conflicts: list[str] = []
    for r in store.records():
        if (r.get("instrument_key"), r.get("unit"), r.get("interval"), r.get("status")) != (instrument_key, unit, interval, "OK"):
            continue
        rows, _ = U.candles_to_rows((store.get_raw(r["raw_sha256"])["data"] or {}).get("candles") or [])
        for row in rows:
            held = by_ts.get(row["timestamp"])
            if held is None:
                by_ts[row["timestamp"]] = row
            elif any(held[k] != row[k] for k in ("open", "high", "low", "close", "volume", "oi")):
                conflicts.append(f"{row['timestamp']}: windows disagree")
    return [by_ts[k] for k in sorted(by_ts)], conflicts


class BhavConflict(ValueError):
    """Two held files give different values for the same symbol and content date."""


def _bhav_closes(bhav_dir: str | os.PathLike, symbol: str, series: str = "EQ") -> dict[str, tuple[float, float]]:
    """{date: (close, prev_close)} for one symbol from held sec_bhavdata_full files (content-dated).

    Files are keyed by the date INSIDE them. Two files that disagree for the same
    symbol and date raise ``BhavConflict`` instead of the last file silently
    winning (QT-09); identical duplicates are fine."""
    out: dict[str, tuple[float, float]] = {}
    origin: dict[str, str] = {}
    for f in sorted(Path(bhav_dir).glob("*.csv")):
        found = None
        try:
            with f.open(newline="", encoding="utf-8", errors="ignore") as fh:
                rd = csv.DictReader(fh)
                rd.fieldnames = [h.strip() for h in (rd.fieldnames or [])]
                for row in rd:
                    if row.get("SYMBOL", "").strip() == symbol and row.get("SERIES", "").strip() == series:
                        d = datetime.strptime(row["DATE1"].strip(), "%d-%b-%Y").date().isoformat()
                        found = (d, (float(row["CLOSE_PRICE"]), float(row["PREV_CLOSE"])))
                        break
        except (OSError, ValueError, KeyError):
            continue
        if found is None:
            continue
        d, value = found
        if d in out and out[d] != value:
            raise BhavConflict(f"{symbol} {d}: {origin[d]} gives {out[d]}, {f.name} gives {value}")
        out.setdefault(d, value)
        origin.setdefault(d, f.name)
    return out


def _paise(x: float) -> int:
    return int(round(x * 100))


def validate_against_bhav(rows: Sequence[dict], bhav: dict[str, tuple[float, float]], *, tick: float = 0.05) -> dict:
    """Compare Upstox daily closes with exchange closes on common dates (no repair, no adjustment)."""
    up = {r["date"]: r["close"] for r in rows}
    common = sorted(set(up) & set(bhav))
    # ONE predicate, in integer paise, decides both the match share and the mismatch set (QT-09).
    tol = _paise(tick)
    mismatched = [d for d in common if abs(_paise(up[d]) - _paise(bhav[d][0])) > tol]
    bad = set(mismatched)
    match = [d for d in common if d not in bad]
    ratios = sorted({round(bhav[d][0] / up[d], 4) for d in mismatched if up[d] > 0})
    lo, hi = (min(bhav), max(bhav)) if bhav else (None, None)
    return {"common_dates": len(common), "close_match_share": round(len(match) / len(common), 4) if common else None,
            "mismatch_ratios": ratios[:12], "adjusted_suspected": bool(ratios),
            "missing_in_upstox": len([d for d in bhav if d not in up and lo <= d <= hi]),
            "missing_in_bhav": len([d for d in up if lo and lo <= d <= hi and d not in bhav]),
            "upstox_first": min(up) if up else None, "upstox_last": max(up) if up else None}


PILOT_INSTRUMENTS = (
    # (label, instrument_key, bhav symbol or None) - representative strata, fixed before any data is seen.
    # "Delisted" = the ISIN is absent from the active NSE_EQ master; Upstox's suspended-instrument file also
    # lists suspended SERIES of live companies (Reliance, TCS appear there), so it is not a delisting list.
    ("index Nifty 50", "NSE_INDEX|Nifty 50", None),
    ("index Nifty 500", "NSE_INDEX|Nifty 500", None),
    ("index India VIX", "NSE_INDEX|India VIX", None),
    ("large Reliance", "NSE_EQ|INE002A01018", "RELIANCE"),
    ("large TCS", "NSE_EQ|INE467B01029", "TCS"),
    ("large HDFC Bank", "NSE_EQ|INE040A01034", "HDFCBANK"),
    ("large Infosys", "NSE_EQ|INE009A01021", "INFY"),
    ("renamed Tata Consumer (TATAGLOBAL 2020)", "NSE_EQ|INE192A01025", "TATACONSUM"),
    ("delisted Mindtree (merged 2022)", "NSE_EQ|INE018I01017", "MINDTREE"),
    ("delisted IDFC Ltd (merged 2024)", "NSE_EQ|INE043D01016", "IDFC"),
    ("delisted Tata Motors DVR (2024)", "NSE_EQ|IN9155A01020", "TATAMTRDVR"),
)


def pilot_chunks(start: date = date(2000, 1, 1), end: date | None = None) -> list[Chunk]:
    end = end or date.today()
    out: list[Chunk] = []
    for _, key, _ in PILOT_INSTRUMENTS:
        out += plan_chunks(key, "days", 1, start, end)
    return out


def main(argv: Iterable[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Bounded Upstox validation pilot (read-only; Analytics Token)")
    ap.add_argument("--root", required=True, help="store directory (small; pilot only)")
    ap.add_argument("--bhav", default=None,
                    help="directory of held sec_bhavdata_full CSVs (default: the runtime logs/bhav)")
    ap.add_argument("--max-requests", type=int, default=60)
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.bhav is None:
        from core.runtime_paths import logs_path
        try:
            args.bhav = str(logs_path("bhav"))
        except RuntimeError as exc:
            print(json.dumps({"error": "RUNTIME_ROOT_UNAVAILABLE", "detail": str(exc), "hint": "pass --bhav"}))
            return 2
    # The pilot exists to compare with the held exchange files: no requests are
    # spent if there is nothing to compare against.
    if not any(Path(args.bhav).glob("*.csv")):
        print(json.dumps({"error": "NO_HELD_BHAVCOPY", "bhav": args.bhav, "hint": "pass --bhav <dir of held CSVs>"}))
        return 2
    client = U.UpstoxClient()
    health = client.health()
    print(json.dumps({"health": health}))
    if not health.get("ok"):
        return 2
    store = Store(args.root)
    rep = acquire(client, store, pilot_chunks(), max_requests=args.max_requests)
    out = {"acquire": rep, "series": {}}
    for label, key, sym in PILOT_INSTRUMENTS:
        rows, conflicts = assemble(store, key)
        entry = {"key": key, "rows": len(rows), "first": rows[0]["date"] if rows else None,
                 "last": rows[-1]["date"] if rows else None, "conflicts": conflicts[:5]}
        if sym and rows:
            try:
                entry["vs_held_bhavcopy"] = validate_against_bhav(rows, _bhav_closes(args.bhav, sym))
            except BhavConflict as exc:
                entry["vs_held_bhavcopy"] = {"error": f"BHAV_CONFLICT: {exc}"}
        out["series"][label] = entry
    atomic_write_text(Path(args.root) / "pilot_report.json", json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
