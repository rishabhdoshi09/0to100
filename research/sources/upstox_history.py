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


def declared_bulk_root(root: str | os.PathLike) -> bool:
    """A non-Mac host may declare one bulk store root (``QT_UPSTOX_BULK_ROOT``); never inside the checkout."""
    declared = (os.environ.get("QT_UPSTOX_BULK_ROOT") or "").strip()
    if not declared:
        return False
    try:
        same = Path(root).resolve() == Path(declared).resolve()
    except OSError:
        return False
    return same and not inside_checkout(root)


# Upstox's documented answer for a key it does not recognise (historical-candle page: "The instrument key you
# provided doesn't match any of the recognized keys in the system"). Definitive, so never silently re-requested.
NOT_SERVED_CODES = frozenset({"UDAPI100011"})


IST = timezone(timedelta(hours=5, minutes=30))


def provisional(record: dict) -> bool:
    """A window fetched on or before its own end date (IST) may still gain that day's bar: not final.

    Measured 30 Nov 2026: at 20:37 IST the day's daily candle was not yet served."""
    to, at = record.get("to_date"), record.get("recorded_at")
    if not to or not at:
        return False
    try:
        fetched = datetime.fromisoformat(at).astimezone(IST).date()
    except ValueError:
        return True
    return fetched <= date.fromisoformat(to)


REFERENCE_KEY = "NSE_INDEX|Nifty 50"


def inside_checkout(path: str | os.PathLike) -> bool:
    """True when ``path`` resolves inside a Git checkout or worktree: raw provider payloads never go there,
    where one ``git add -A`` would stage them (review UPX-09; the repository is public)."""
    probe = Path(path).expanduser().resolve()
    for parent in (probe, *probe.parents):
        if (parent / ".git").exists():
            return True
    return False


def _fetched_ist(record: dict) -> date | None:
    try:
        return datetime.fromisoformat(record["recorded_at"]).astimezone(IST).date()
    except (KeyError, TypeError, ValueError):
        return None


def _reference_settled(r: dict) -> bool:
    """A reference window is final once it holds its end date, or was fetched two days after it."""
    if provisional(r):
        return False
    fetched = _fetched_ist(r)
    return r.get("last") == r.get("to_date") or bool(fetched and fetched >= date.fromisoformat(r["to_date"])
                                                     + timedelta(days=2))


def _stable(fetches: list[dict]) -> bool:
    """Two post-end fetches on different IST days with the same coverage: the gap is real, not a lag."""
    seen: dict[tuple, set] = {}
    for r in fetches:
        seen.setdefault((r.get("n"), r.get("first"), r.get("last")), set()).add(_fetched_ist(r))
    return any(len(days) >= 2 for days in seen.values())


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

    def completed(self, *, retry_not_served: bool = False) -> set[str]:
        """Windows that need no further request.

        A candle window is complete only when its coverage is established
        (review UPX-06), not merely because the calendar date changed. It must
        have been fetched after its end date, AND:
        - its last bar reaches the last session of a settled reference-index
          window covering it; OR
        - two fetches on different days after the end date returned the same
          coverage (a suspension, not a publication lag); OR
        - with no covering reference, it was fetched at least two days after
          its end date.
        """
        records = self.records()
        refs = self._reference_windows(records)
        post: dict[str, list[dict]] = {}
        for r in records:
            if r.get("status") in ("OK", "EMPTY") and r.get("to_date") and not provisional(r):
                post.setdefault(r["chunk_id"], []).append(r)
        out = set()
        for r in records:
            status = r.get("status")
            # A recorded unrecognised-key answer is terminal whether it was written as NOT_SERVED or, before
            # that status existed, as ERROR with the documented code.
            not_served = status == "NOT_SERVED" or (status == "ERROR" and r.get("code") in NOT_SERVED_CODES)
            if not_served and not retry_not_served:
                out.add(r["chunk_id"])
            elif status in ("OK", "EMPTY"):
                if not r.get("to_date"):
                    out.add(r["chunk_id"])                       # auxiliary records (corporate actions, quotes)
                elif self._window_complete(r, refs, post.get(r["chunk_id"], [])):
                    out.add(r["chunk_id"])
        return out

    def _reference_windows(self, records: list[dict]) -> list[tuple[str, str, list[str]]]:
        """(from, to, session dates) of each reference-index window whose own coverage is settled."""
        out = []
        for r in records:
            if (r.get("instrument_key") != REFERENCE_KEY or r.get("status") != "OK" or not r.get("to_date")
                    or not _reference_settled(r)):
                continue
            rows, _ = U.candles_to_rows((self.get_raw(r["raw_sha256"])["data"] or {}).get("candles") or [])
            out.append((r.get("from_date") or "", r["to_date"], sorted(x["date"] for x in rows)))
        return out

    @staticmethod
    def _window_complete(r: dict, refs: list[tuple[str, str, list[str]]], post_fetches: list[dict]) -> bool:
        if provisional(r):
            return False
        if r.get("instrument_key") == REFERENCE_KEY:
            return _reference_settled(r)
        frm, to = r.get("from_date") or "", r["to_date"]
        for rf, rt, dates in refs:
            if rf <= frm and rt >= to:                          # a settled reference covers this window
                inside = [d for d in dates if frm <= d <= to]
                if not inside:
                    return True                                  # no session in the window: nothing missing
                return (r.get("last") or "") >= inside[-1] or _stable(post_fetches)
        fetched = _fetched_ist(r)
        return bool(fetched and fetched >= date.fromisoformat(to) + timedelta(days=2)) or _stable(post_fetches)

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
            allow_bulk: bool = False, retry_not_served: bool = False, refetch: bool = False) -> dict:
    """``refetch`` re-requests completed windows too (restatement checks); never more than ``max_requests``."""
    done = set() if refetch else store.completed(retry_not_served=retry_not_served)
    todo = [c for c in chunks if c.chunk_id not in done]
    if len(todo) > PILOT_MAX_REQUESTS or max_requests > PILOT_MAX_REQUESTS:
        if not (allow_bulk and (on_archive_volume(store.root) or declared_bulk_root(store.root))):
            raise U.UpstoxRefused(f"{len(todo)} requests exceeds the pilot bound {PILOT_MAX_REQUESTS}: bulk acquisition "
                                  f"needs allow_bulk and a store on the mounted volume {BULK_ROOT_PREFIX}")
    report = {"planned": len(chunks), "already_done": len(chunks) - len(todo), "requested": 0, "ok": 0, "empty": 0,
              "not_served": 0, "errors": {}, "stopped": ""}
    # The bound is on wire attempts, retries included, when the client counts them (review UPX-07).
    capped = hasattr(client, "wire_sent")
    saved_cap = getattr(client, "wire_cap", None)
    if capped:
        client.wire_cap = client.wire_sent + max_requests
    try:
        _acquire_loop(client, store, todo, max_requests, report)
    finally:
        if capped:
            client.wire_cap = saved_cap
    return report


def _acquire_loop(client, store: Store, todo: list[Chunk], max_requests: int, report: dict) -> None:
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
            if exc.code in NOT_SERVED_CODES:
                rec.update(status="NOT_SERVED", code=exc.code, http_status=exc.status, provenance=exc.provenance)
                store.append(rec)
                report["not_served"] += 1
                continue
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


SESSION_UNITS = ("days", "weeks", "months")


def assemble(store: Store, instrument_key: str, unit: str = "days", interval: int = 1) -> tuple[list[dict], list[str]]:
    """Merge completed windows for one series; overlapping bars must agree exactly.

    Daily, weekly and monthly bars are keyed by their session DATE: Upstox stamps
    some daily candles with a time of day (``T09:15``) and others at midnight
    (measured 30 Nov 2026), so a timestamp key would count one session twice
    when windows overlap. Intraday bars stay keyed by the full timestamp."""
    field = "date" if unit in SESSION_UNITS else "timestamp"
    by_key: dict[str, dict] = {}
    conflicts: list[str] = []
    for r in store.records():
        if (r.get("instrument_key"), r.get("unit"), r.get("interval"), r.get("status")) != (instrument_key, unit, interval, "OK"):
            continue
        rows, _ = U.candles_to_rows((store.get_raw(r["raw_sha256"])["data"] or {}).get("candles") or [])
        for row in rows:
            held = by_key.get(row[field])
            if held is None:
                by_key[row[field]] = row
            elif any(held[k] != row[k] for k in ("open", "high", "low", "close", "volume", "oi")):
                # Two bars for one session with different values, across windows or inside one response
                # (measured 30 Nov: India VIX 2015, Tata Consumer 2015-12-31). Neither is chosen as true:
                # the kept bar is marked so that every consumer can exclude the session.
                held["conflict"] = True
                conflicts.append(f"{row[field]}: two bars disagree ({r['chunk_id']})")
    return [by_key[k] for k in sorted(by_key)], conflicts


def restatement(store: Store, instrument_key: str, unit: str = "days", interval: int = 1) -> dict:
    """Compare repeated fetches of the same window: did Upstox change bars it had already served?

    For each window fetched more than once, the latest fetch is compared with the
    first, session by session, on every retained field."""
    field = "date" if unit in SESSION_UNITS else "timestamp"
    fetches: dict[str, list[dict]] = {}
    for r in store.records():
        if (r.get("instrument_key"), r.get("unit"), r.get("interval"), r.get("status")) == (instrument_key, unit, interval, "OK"):
            fetches.setdefault(r["chunk_id"], []).append(r)
    compared = changed = added = removed = 0
    sample: list[dict] = []
    refetched = 0
    for cid, recs in fetches.items():
        if len(recs) < 2:
            continue
        refetched += 1
        def bars(rec):
            rows, _ = U.candles_to_rows((store.get_raw(rec["raw_sha256"])["data"] or {}).get("candles") or [])
            return {row[field]: row for row in rows}
        first, last = bars(recs[0]), bars(recs[-1])
        added += len(set(last) - set(first))
        removed += len(set(first) - set(last))
        for k in sorted(set(first) & set(last)):
            compared += 1
            a, b = first[k], last[k]
            diff = {f: (a[f], b[f]) for f in ("open", "high", "low", "close", "volume", "oi") if a[f] != b[f]}
            if diff:
                changed += 1
                if len(sample) < 12:
                    ratio = round(b["close"] / a["close"], 6) if a["close"] else None
                    sample.append({"date": k, "close_ratio_new_over_old": ratio, "fields": sorted(diff)})
    return {"windows_refetched": refetched, "sessions_compared": compared, "sessions_changed": changed,
            "sessions_added": added, "sessions_removed": removed, "changed_sample": sample}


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


def pilot_end(store: Store) -> date:
    """The pilot's fixed end: the last window already planned in the store, else today.

    Pinning it makes a later run resume the same 33 windows instead of planning
    a new final window each day and re-fetching it."""
    keys = {key for _, key, _ in PILOT_INSTRUMENTS}
    ends = [r["to_date"] for r in store.records()
            if r.get("instrument_key") in keys and r.get("unit") == "days" and r.get("from_date") == "2019-12-27"]
    return date.fromisoformat(max(ends)) if ends else date.today()


RECENT_PROBE_DAYS = 7


def recent_probe_chunks(end: date, keys: Sequence[str]) -> list[Chunk]:
    """One short daily window per key ending at ``end``: is the latest session served yet, and are the
    sessions already held re-served with identical values (restatement check)? One request per key."""
    return [Chunk(k, "days", 1, (end - timedelta(days=RECENT_PROBE_DAYS - 1)).isoformat(), end.isoformat())
            for k in keys]


# Auxiliary, Upstox-only evidence for the capability profile (each bounded and counted).
CA_MAX_REQUESTS = 10           # one corporate-action list per pilot equity ISIN (8 today)
QUOTE_MAX_KEYS = 500


def pilot_equity_isins() -> list[str]:
    return [key.split("|", 1)[1] for _, key, _ in PILOT_INSTRUMENTS if key.startswith("NSE_EQ|")]


def _record_aux(store: Store, chunk_id: str, kind: str, resp: U.Response | None, *, extra: dict,
                error: U.UpstoxError | None = None, expect=list) -> str:
    rec = {"chunk_id": chunk_id, "kind": kind, "recorded_at": datetime.now(timezone.utc).isoformat(), **extra}
    if error is not None:
        rec.update(status="ERROR", code=error.code, http_status=error.status, provenance=error.provenance)
    else:
        sha = store.put_raw({"provenance": resp.provenance, "data": resp.data})
        if not isinstance(resp.data, expect):
            rec.update(status="ERROR", code="MALFORMED_RESPONSE", raw_sha256=sha, provenance=resp.provenance)
        else:
            rec.update(status="OK" if resp.data else "EMPTY", n=len(resp.data), raw_sha256=sha,
                       provenance=resp.provenance)
    store.append(rec)
    return rec["status"]


def fetch_corporate_actions(client: U.UpstoxClient, store: Store, isins: Sequence[str], *,
                            max_requests: int = CA_MAX_REQUESTS) -> dict:
    """Upstox's own dated corporate-action list per ISIN (resumable; never more than ``max_requests``)."""
    if max_requests > CA_MAX_REQUESTS:
        raise U.UpstoxRefused(f"corporate-action requests are bounded at {CA_MAX_REQUESTS}")
    done = store.completed()
    rep = {"requested": 0, "ok": 0, "empty": 0, "errors": {}, "stopped": ""}
    for isin in isins:
        cid = f"fundamentals/{isin}/corporate-actions"
        if cid in done:
            continue
        if rep["requested"] >= max_requests:
            rep["stopped"] = "MAX_REQUESTS"
            break
        rep["requested"] += 1
        try:
            resp = client.fundamentals(isin, "corporate-actions")
        except U.UpstoxRefused as exc:
            rep["stopped"] = f"REFUSED: {exc}"
            break
        except U.UpstoxError as exc:
            _record_aux(store, cid, "corporate_actions", None, extra={"isin": isin}, error=exc)
            rep["errors"][exc.code] = rep["errors"].get(exc.code, 0) + 1
            if exc.code == "RATE_LIMITED":
                rep["stopped"] = "RATE_LIMITED"
                break
            continue
        status = _record_aux(store, cid, "corporate_actions", resp, extra={"isin": isin})
        if status == "ERROR":
            rep["errors"]["MALFORMED_RESPONSE"] = rep["errors"].get("MALFORMED_RESPONSE", 0) + 1
        else:
            rep[status.lower()] += 1
    return rep


def fetch_quote_check(client: U.UpstoxClient, store: Store, keys: Sequence[str], *, now: datetime | None = None) -> dict:
    """One market-quote OHLC (1d) request for the pilot keys, at most once per IST calendar day."""
    keys = list(keys)
    if not 1 <= len(keys) <= QUOTE_MAX_KEYS:
        raise U.UpstoxRefused(f"between 1 and {QUOTE_MAX_KEYS} keys")
    ist = (now or datetime.now(timezone.utc)).astimezone(timezone(timedelta(hours=5, minutes=30)))
    cid = f"market-quote/ohlc/1d/{ist.date()}"
    if any(r.get("chunk_id") == cid for r in store.records()):      # one ATTEMPT per IST day (UPX-07)
        return {"requested": 0, "already_done": True}
    try:
        resp = client.quotes(keys, kind="ohlc", interval="1d")
    except U.UpstoxError as exc:
        _record_aux(store, cid, "quote_ohlc", None, extra={"keys": keys, "ist_fetch": ist.isoformat()}, error=exc)
        return {"requested": 1, "error": exc.code}
    status = _record_aux(store, cid, "quote_ohlc", resp, extra={"keys": keys, "ist_fetch": ist.isoformat()},
                         expect=dict)
    return {"requested": 1, "status": status}


def aux_payloads(store: Store, kind: str) -> list[tuple[dict, object]]:
    """(manifest record, data) for every successful auxiliary response of ``kind``, oldest first."""
    out = []
    for r in store.records():
        if r.get("kind") == kind and r.get("status") in ("OK", "EMPTY"):
            out.append((r, store.get_raw(r["raw_sha256"])["data"]))
    return out


def main(argv: Iterable[str] | None = None) -> int:
    """The pilot, in two separately reported parts.

    * **Upstox-only capability validation** (default): coverage, gaps against
      Upstox's own index calendar, delisted-key availability, split/bonus
      behaviour at Upstox's own dated corporate actions, index coverage and
      cross-endpoint agreement. No held exchange file is opened.
    * **Cross-source validation** (``--cross-source``): closes compared with the
      held NSE bhavcopy. Continued use of those copies is owner decision D2, so
      this part runs only with ``--d2-confirmed`` (passed once the owner has
      confirmed D2), and it stops before any request otherwise.
    """
    import argparse
    from research.sources import upstox_capability as CAP
    ap = argparse.ArgumentParser(description="Bounded Upstox validation pilot (read-only; Analytics Token)")
    ap.add_argument("--root", required=True, help="store directory (small; pilot only)")
    ap.add_argument("--max-requests", type=int, default=60, help="historical-candle requests in this run")
    ap.add_argument("--corporate-actions", action="store_true",
                    help=f"also fetch Upstox's corporate actions for the pilot equities (<= {CA_MAX_REQUESTS} requests)")
    ap.add_argument("--quote-check", action="store_true",
                    help="also fetch one market-quote OHLC (1d) for the pilot keys (1 request)")
    ap.add_argument("--offline", action="store_true", help="no requests: re-analyse what the store holds")
    ap.add_argument("--recent-probe", default=None, metavar="YYYY-MM-DD",
                    help=f"also re-fetch a {RECENT_PROBE_DAYS}-day window ending on this date for each key served "
                         "so far (one request per key; restatement and latest-session availability)")
    ap.add_argument("--probe-keys", type=int, default=len(PILOT_INSTRUMENTS),
                    help="probe only the first N served keys (the reference index first)")
    ap.add_argument("--cross-source", action="store_true",
                    help="also compare with held NSE bhavcopy (owner decision D2 must be confirmed)")
    ap.add_argument("--d2-confirmed", action="store_true",
                    help="the owner has confirmed continued private use of the held NSE copies (D2)")
    ap.add_argument("--bhav", default=None,
                    help="cross-source only: directory of held sec_bhavdata_full CSVs (default: the runtime logs/bhav)")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cross_source:
        if not args.d2_confirmed:
            print(json.dumps({"error": "D2_UNRESOLVED", "detail": "cross-source validation reads the held NSE "
                              "copies; run it only after the owner confirms D2 (--d2-confirmed)"}))
            return 2
        if args.bhav is None:
            from core.runtime_paths import logs_path
            try:
                args.bhav = str(logs_path("bhav"))
            except RuntimeError as exc:
                print(json.dumps({"error": "RUNTIME_ROOT_UNAVAILABLE", "detail": str(exc), "hint": "pass --bhav"}))
                return 2
        # Nothing to compare against: no requests are spent.
        if not any(Path(args.bhav).glob("*.csv")):
            print(json.dumps({"error": "NO_HELD_BHAVCOPY", "bhav": args.bhav, "hint": "pass --bhav <dir of held CSVs>"}))
            return 2
    args.root = str(Path(args.root).expanduser().resolve())     # the path checked is the path written (F07)
    if inside_checkout(args.root):
        print(json.dumps({"error": "ROOT_INSIDE_CHECKOUT", "root": args.root,
                          "hint": "raw provider payloads never go inside a Git checkout (the repository is public)"}))
        return 2
    store = Store(args.root)
    requests = {"health": 0, "historical_candles": 0, "corporate_actions": 0, "market_quote": 0}
    out: dict = {"mode": "offline" if args.offline else "online", "requests": requests}
    if not args.offline:
        client = U.UpstoxClient()
        health = client.health()
        requests["health"] = 1
        out["health"] = health
        print(json.dumps({"health": health}))
        if not health.get("ok"):
            return 2
        out["acquire"] = acquire(client, store, pilot_chunks(end=pilot_end(store)), max_requests=args.max_requests)
        requests["historical_candles"] = out["acquire"]["requested"]
        left = max(0, args.max_requests - out["acquire"]["requested"])     # one candle budget for both (UPX-07)
        if args.recent_probe and left:
            served = [key for _, key, _ in PILOT_INSTRUMENTS if assemble(store, key)[0]][:max(0, args.probe_keys)]
            probe = recent_probe_chunks(date.fromisoformat(args.recent_probe), served)
            out["recent_probe"] = acquire(client, store, probe, max_requests=min(left, len(probe)))
            out["recent_probe"]["keys"] = served
            requests["historical_candles"] += out["recent_probe"]["requested"]
        if args.corporate_actions:
            out["corporate_actions_fetch"] = fetch_corporate_actions(client, store, pilot_equity_isins())
            requests["corporate_actions"] = out["corporate_actions_fetch"]["requested"]
        if args.quote_check:
            out["quote_fetch"] = fetch_quote_check(client, store, [k for _, k, _ in PILOT_INSTRUMENTS])
            requests["market_quote"] = out["quote_fetch"]["requested"]
    series = {}
    for label, key, _ in PILOT_INSTRUMENTS:
        rows, conflicts = assemble(store, key)
        series[label] = {"key": key, "rows": rows, "conflicts": conflicts}
    ca_lists = {r["isin"]: data for r, data in aux_payloads(store, "corporate_actions")}
    quotes = aux_payloads(store, "quote_ohlc")
    out["upstox_only"] = CAP.profile(series, ca_lists, quotes, store_records=store.records())
    out["upstox_only"]["restatement"] = {label: restatement(store, key) for label, key, _ in PILOT_INSTRUMENTS
                                         if series[label]["rows"]}
    out["upstox_only"]["provisional_windows"] = sorted({r["chunk_id"] for r in store.records()
                                                        if r.get("status") in ("OK", "EMPTY") and provisional(r)}
                                                       - store.completed())
    if args.cross_source:
        cross = {}
        for label, key, sym in PILOT_INSTRUMENTS:
            rows = series[label]["rows"]
            if not (sym and rows):
                continue
            try:
                cross[label] = validate_against_bhav(rows, _bhav_closes(args.bhav, sym))
            except BhavConflict as exc:
                cross[label] = {"error": f"BHAV_CONFLICT: {exc}"}
        out["cross_source"] = {"status": "RUN_UNDER_D2", "bhav": args.bhav, "series": cross}
    else:
        out["cross_source"] = {"status": "NOT_RUN_D2_UNRESOLVED",
                               "why": "continued use of the held NSE copies is owner decision D2"}
    atomic_write_text(Path(args.root) / "pilot_report.json", json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "upstox_only"}, indent=1, default=str))
    print(json.dumps({"upstox_only_summary": out["upstox_only"].get("summary")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
