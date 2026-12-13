"""Live end-of-day prospective evidence collector for NSE cash equities.

Research-only.  No broker session, no order surface, no production store.

Every evening after NSE publishes, one tick:

1. fetches the official archives for each due date (``sec_bhavdata_full`` for
   OHLC/delivery, the UDiFF CM bhavcopy for ISIN identity, the corporate-action
   table and the quarterly-results dissemination log) and proves the date is a
   session by its CONTENT date and NSE's own PREV_CLOSE chain;
2. freezes, before the next open, the complete ordinary-equity denominator with
   eligibility reasons and pre-registered point-in-time features, hash-chained
   to the previous freeze and stamped with the local clock cross-checked
   against NSE's server ``Date`` header;
3. matures every frozen session at the 1/5/10/20/60-session horizons once the
   whole window is adjacency-verified, with total returns, unfilled entries and
   unresolved paths kept in the denominator.

A freeze that cannot be committed before its deadline becomes an immutable
MISSED record.  Nothing is reconstructed after the fact.  Every receipt is
written once; a repeat must be byte-identical or the tick stops with an
integrity error.

Storage: ``root`` must be durable native storage.  ``/tmp`` is refused in live
mode because macOS ``periodic daily`` deletes files idle for three days there;
``/Volumes`` is refused because the transactional root must not live on the
exFAT USB disk.
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data import egress_guard as _egress_guard  # noqa: E402,F401  importing data installs the source-registry guard
from core.atomic_io import atomic_write_text
from research.panel import fullpanel as fp

IST = timezone(timedelta(hours=5, minutes=30))
SCHEMA = "prospective-eod/1"
HORIZONS = (1, 5, 10, 20, 60)
PUBLISH_AFTER = time(18, 30)          # official full bhavcopy is normally out by ~18:00-19:00 IST
FREEZE_DEADLINE = time(9, 0)          # next calendar session, before its open
FREEZE_MARGIN = timedelta(minutes=10)  # commit must land this long before the deadline
MAX_CLOCK_SKEW_S = 120
MIN_ELIGIBLE_TURNOVER_LACS = 1000.0   # Rs 10 crore median trailing daily turnover
MIN_HISTORY = 60
HISTORY_SESSIONS = 260
BASKET_MIN_COVERAGE = 0.98
DEFAULT_COST_BPS = 32                 # round trip, delivery
MAX_FETCHES_PER_TICK = 40
SEC_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
CM_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
CA_URL = "https://www.nseindia.com/api/corporates-corporateActions"
FR_URL = "https://www.nseindia.com/api/corporates-financial-results"
# SEBI Integrated Filing (results from the Mar-2025 quarter onward); paginated.
IF_URL = "https://www.nseindia.com/api/integrated-filing-results"
IF_TYPE = "Integrated Filing- Financials"
IF_PAGE_SIZE = 100
IF_MAX_PAGES = 80
IF_WINDOW_DAYS = 7          # covers weekends + holiday runs, so a deferred or failed day is re-covered
# corporates-pit returned no rows after 2 May 2026; Regulation 7 disclosures continue in
# corporates-pit-gg (listing) + one XBRL file per filing on the official archive host.
PIT_URL = "https://www.nseindia.com/api/corporates-pit-gg"
PIT_XML_PREFIX = "https://nsearchives.nseindia.in/corporate/xbrl/"
PIT_MAX_XML_PER_RUN = 400
PIT_WINDOW_DAYS = 7         # SEBI-PIT disclosures disseminated in [d-7, d]; overlapping windows re-cover gaps
_ARCHIVE_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Referer": "https://www.nseindia.com/",
}


class CollectorIntegrityError(RuntimeError):
    """A receipt would change, a chain is broken, or the root is unsafe."""


# ------------------------------------------------------------------ helpers --
def _enc(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _clean(x):
    """JSON-safe floats: NaN/inf -> None, numpy scalars -> python, rounded."""
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 8)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_once(path: Path, payload: bytes) -> bool:
    """Immutable write: create durably, or verify byte-identical. True if newly written."""
    path.parent.mkdir(parents=True, exist_ok=True)     # also migrates roots created before raw/if existed
    if path.exists():
        if path.read_bytes() != payload:
            raise CollectorIntegrityError(f"Immutable receipt would change: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as fh:
        fh.write(payload)
        fh.flush()
        try:
            fcntl.fcntl(fh.fileno(), fcntl.F_FULLFSYNC)
        except (AttributeError, OSError):
            os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return True


def check_root(root: Path, *, ephemeral_test: bool) -> Path:
    root = Path(root).expanduser().resolve()
    tmp = Path("/private/tmp").resolve()
    if not ephemeral_test:
        purged = [tmp, Path("/tmp").resolve(), Path("/private/var/folders"), Path("/var/folders").resolve()]
        if any(root.is_relative_to(x) for x in purged):
            raise CollectorIntegrityError("Live root under a temporary directory is deleted by macOS periodic cleanup")
        from core.live_volume import on_live_volume
        if on_live_volume(root):   # canonical guard: firmlink, case and identity spellings
            raise CollectorIntegrityError("Live transactional root must be internal native storage")
    root.mkdir(parents=True, exist_ok=True)
    st = os.statvfs(root)
    if st.f_flag & os.ST_RDONLY:
        raise CollectorIntegrityError("Root is read-only")
    return root


def free_bytes(root: Path) -> int:
    st = os.statvfs(root)
    return st.f_bavail * st.f_frsize


@contextmanager
def tick_lock(root: Path):
    fh = open(root / "tick.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise CollectorIntegrityError("Another tick holds the lock")
    try:
        yield
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def code_identity() -> str:
    here = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "research/prospective",
                                "research/panel"], capture_output=True, text=True, timeout=5).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ fetching --
@dataclass
class Fetched:
    url: str
    status: int | None
    body: bytes
    last_modified: str | None
    server_date: str | None
    fetched_at: str
    error: str | None = None


class HttpSource:
    """Read-only GETs to the fixed official NSE hosts. No credentials."""

    def __init__(self, pace_s: float = 1.0):
        import requests
        self._r = requests
        self._api = None
        self._pace = pace_s
        self._last = 0.0

    def _wait(self):
        import time as _t
        gap = self._pace - (_t.monotonic() - self._last)
        if gap > 0:
            _t.sleep(gap)
        self._last = _t.monotonic()

    @staticmethod
    def _permission_refusal(url: str) -> Fetched | None:
        """A source whose automated-access permission is not established is never contacted.

        The refusal is recorded as ``SOURCE_PERMISSION_<status>:<source>``, a
        precise blocked-source condition rather than a network error
        (data/source_permissions.py; NSE's Terms of Use prohibit automated
        collection, so NSE web hosts are UNRESOLVED unless the owner sets
        QT_SOURCE_ALLOW=nse_web in the service definition).
        """
        from data import source_permissions as SP
        ok, sid, status, _ = SP.decision(url)
        if ok:
            return None
        return Fetched(url, None, b"", None, None, datetime.now(timezone.utc).isoformat(),
                       f"SOURCE_PERMISSION_{status}:{sid}")

    def archive(self, url: str) -> Fetched:
        refused = self._permission_refusal(url)
        if refused is not None:
            return refused
        self._wait()
        try:
            resp = self._r.get(url, headers=_ARCHIVE_HEADERS, timeout=25, allow_redirects=False)
            body = resp.content
        except Exception as exc:
            return Fetched(url, None, b"", None, None, datetime.now(timezone.utc).isoformat(), type(exc).__name__)
        done = datetime.now(timezone.utc).isoformat()          # completion time, not request start
        return Fetched(url, resp.status_code, body, resp.headers.get("Last-Modified"),
                       resp.headers.get("Date"), done)

    def api(self, url: str, params: dict) -> Fetched:
        refused = self._permission_refusal(url)
        if refused is not None:
            return refused
        from data.corporate_actions import _nse_session
        if self._api is None:
            self._api = _nse_session()
        self._wait()
        try:
            resp = self._api.get(url, params=params, timeout=30)
            if resp.status_code in (401, 403):
                self._api = _nse_session()
                resp = self._api.get(url, params=params, timeout=30)
        except Exception as exc:
            return Fetched(url, None, b"", None, None, datetime.now(timezone.utc).isoformat(), type(exc).__name__)
        now = datetime.now(timezone.utc).isoformat()
        return Fetched(url + "?" + "&".join(f"{k}={v}" for k, v in params.items()), resp.status_code,
                       resp.content, resp.headers.get("Last-Modified"), resp.headers.get("Date"), now)


def clock_skew_s(fetched: Fetched) -> float | None:
    if not fetched.server_date:
        return None
    try:
        server = parsedate_to_datetime(fetched.server_date)
        local = datetime.fromisoformat(fetched.fetched_at)
    except (TypeError, ValueError):
        return None
    return (local - server).total_seconds()


# ---------------------------------------------------------------- the store --
class Store:
    """One tick's view of the root. Caches are valid for a single tick only."""

    def __init__(self, root: Path):
        self.root = root
        self.config = json.loads((root / "CONFIG.json").read_bytes())
        self._actions = None
        self._sessions = None
        self.cv = calendar_view()

    def invalidate(self):
        self._sessions = None
        self._actions = None

    def actions(self) -> dict:
        if self._actions is None:
            acts = fp.parse_corporate_actions(self.ca_rows())
            ident = self.identity()
            self._actions = fp.resolve_action_symbols(acts, ident) if len(ident) else acts
        return self._actions

    # -- append-only commit-order hash chain over FREEZE and MISSED records --
    def chain(self) -> list[dict]:
        f = self.p("chain.jsonl")
        if not f.exists():
            return []
        out = []
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    raise CollectorIntegrityError("torn chain tail; recover_chain repairs it") from None
        return out

    def repair_chain_framing(self) -> None:
        """A crash can leave the last entry unterminated or half-written.

        A complete final object only lacks its newline: terminate it.  A partial
        final object is not evidence (its record file is): rewrite the index
        atomically without it, log the repair, and let orphan recovery re-append.
        """
        f = self.p("chain.jsonl")
        if not f.exists():
            return
        raw = f.read_bytes()
        if not raw or raw.endswith(b"\n"):
            return
        head, _, tail = raw.rpartition(b"\n")
        try:
            json.loads(tail)
            fixed = raw + b"\n"
            action = "TERMINATED_COMPLETE_TAIL"
        except json.JSONDecodeError:
            fixed = head + b"\n" if head else b""
            action = "DROPPED_PARTIAL_TAIL"
        atomic_write_text(f, fixed.decode(), durable=True)
        with open(self.p("log", "chain_repairs.jsonl"), "a") as fh:
            fh.write(json.dumps({"at": datetime.now(IST).isoformat(), "action": action,
                                 "tail_sha256": _sha(tail)}) + "\n")

    def chain_tail(self) -> str | None:
        entries = self.chain()
        return entries[-1]["sha256"] if entries else None

    def chain_append(self, kind: str, session: str, payload: bytes) -> None:
        entry = {"seq": len(self.chain()), "kind": kind, "session": session, "sha256": _sha(payload)}
        with open(self.p("chain.jsonl"), "a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def recover_chain(self) -> None:
        """Append records written before a crash prevented their chain entry."""
        self.repair_chain_framing()
        known = {(e["kind"], e["session"]) for e in self.chain()}
        orphans = []
        for kind, sub in (("FREEZE", "freezes"), ("MISSED", "missed")):
            for f in self.p(sub).glob("*.json"):
                if (kind, f.name[:10]) not in known:
                    orphans.append((kind, f))
        if len(orphans) > 1:
            raise CollectorIntegrityError(f"{len(orphans)} unchained records; manual review required")
        for kind, f in orphans:
            payload = f.read_bytes()
            if json.loads(payload).get("prev_sha256") != self.chain_tail():
                raise CollectorIntegrityError(f"Unchained {f.name} does not extend the chain tail")
            self.chain_append(kind, f.name[:10], payload)

    def p(self, *parts) -> Path:
        return self.root.joinpath(*parts)

    def source_receipt(self, d: date) -> dict | None:
        f = self.p("receipts", "source", f"{d}.json")
        return json.loads(f.read_bytes()) if f.exists() else None

    def sessions(self) -> list[date]:
        if self._sessions is None:
            out = []
            for f in sorted(self.p("receipts", "source").glob("*.json")):
                r = json.loads(f.read_bytes())
                if r["status"] == "SESSION":
                    out.append(date.fromisoformat(r["date"]))
            self._sessions = out
        return list(self._sessions)

    def history_sessions(self) -> list[date]:
        return sorted(date.fromisoformat(f.name[:10]) for f in self.p("raw", "sec").glob("*.csv.gz"))

    def sec_frame(self, d: date) -> pd.DataFrame:
        raw = gzip.decompress(self.p("raw", "sec", f"{d}.csv.gz").read_bytes())
        return fp.read_archive(io.BytesIO(raw))

    def sec_bytes(self, d: date) -> bytes:
        return gzip.decompress(self.p("raw", "sec", f"{d}.csv.gz").read_bytes())

    def store_sec(self, d: date, raw: bytes) -> str:
        digest = _sha(raw)
        path = self.p("raw", "sec", f"{d}.csv.gz")
        if path.exists():
            if _sha(gzip.decompress(path.read_bytes())) != digest:
                raise CollectorIntegrityError(f"Archive for {d} would change")
        else:
            write_once(path, gzip.compress(raw, mtime=0))
        return digest

    def ca_rows(self) -> list[dict]:
        rows = []
        for f in sorted(self.p("raw", "ca").glob("*.json.gz")):
            payload = json.loads(gzip.decompress(f.read_bytes()))
            if isinstance(payload, list):
                rows += payload
        return rows

    def identity(self, only: date | None = None) -> pd.DataFrame:
        if only is not None:
            f = self.p("raw", "cm", f"{only}.zip")
            files = [f] if f.exists() else []
        else:
            files = sorted(self.p("raw", "cm").glob("*.zip"))
        return fp.read_identity(files) if files else pd.DataFrame(columns=["as_of", "symbol", "isin"])


# --------------------------------------------------------------------- init --
def init(root, *, start: date, history_dir: str | None, ephemeral_test=False, source=None,
         cost_bps=DEFAULT_COST_BPS, now: datetime | None = None) -> dict:
    """Freeze the protocol and seed trailing history (labelled backfill, never prospective)."""
    root = check_root(Path(root), ephemeral_test=ephemeral_test)
    now = now or datetime.now(IST)
    if now >= freeze_deadline(start):
        raise CollectorIntegrityError("Start session's freeze deadline has passed; it can never be prospective")
    if (root / "CONFIG.json").exists():
        raise CollectorIntegrityError("Already initialised; protocol is frozen")
    config = {"schema": SCHEMA, "start": str(start), "horizons": list(HORIZONS), "cost_bps_round_trip": cost_bps,
              "eligibility": {"isin_prefix": "INE", "series": "EQ", "min_history_sessions": MIN_HISTORY,
                              "median_turnover_20_lacs_min": MIN_ELIGIBLE_TURNOVER_LACS},
              "entry": "next verified session open (bar-simulated; displayed depth is not a fill)",
              "basket_min_coverage": BASKET_MIN_COVERAGE, "max_clock_skew_s": MAX_CLOCK_SKEW_S,
              "features": FEATURE_SPEC, "code": code_identity(), "created_at": now.isoformat(),
              "ephemeral_test": bool(ephemeral_test),
              "evaluation_rule": ("A hypothesis registered at time T may be evaluated only on freezes whose "
                                  "session is strictly after T; outcomes never feed back into the freeze.")}
    config_bytes = json.dumps(config, indent=1, sort_keys=True).encode()
    for sub in ("raw/sec", "raw/cm", "raw/ca", "raw/fr", "raw/if", "receipts/source", "receipts/backfill", "freezes",
                "missed", "outcomes", "log"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    write_once(root / "CONFIG.json", config_bytes)
    store = Store(root)
    seeded = 0
    if history_dir:
        sessions = fp.index_archives(history_dir, start=start - timedelta(days=420),
                                     end=min(start - timedelta(days=1), date(9999, 1, 1)), reserve_guard=False)
        for item in sessions[-HISTORY_SESSIONS:]:
            store.store_sec(item.session, item.path.read_bytes())
            seeded += 1
    write_once(root / "log" / "init.json", _enc({"seeded_history_sessions": seeded, "history_dir": history_dir,
                                                 "label": "BACKFILL_NOT_PROSPECTIVE"}))
    fetched = backfill(store, source or HttpSource(), until=start - timedelta(days=1), now=now)
    return {"root": str(root), "seeded_from_disk": seeded, "backfilled_from_nse": fetched,
            "config_sha256": _sha(config_bytes)}


def backfill(store: Store, source, *, until: date, now: datetime, max_requests: int = 120) -> dict:
    """Fill trailing history from the official archive up to ``until`` (never prospective).

    Also seeds the corporate-action table over the history window so trailing
    features are split/dividend adjusted.  Every archive is content-date checked.
    """
    have = set(store.history_sessions())
    first = (max(have) + timedelta(days=1)) if have else until - timedelta(days=400)
    got, skipped, requests = 0, 0, 0
    d = first
    while d <= until and requests < max_requests:
        if d.weekday() < 5 and d not in have:
            item = source.archive(SEC_URL.format(d=d))
            requests += 1
            cd = _content_date(item.body) if item.status == 200 else None
            if cd == d:
                store.store_sec(d, item.body)
                got += 1
            else:
                skipped += 1
            write_once(store.p("receipts", "backfill", f"{d}.json"),
                       _enc({"date": str(d), "http": item.status, "content_date": str(cd) if cd else None,
                             "sha256": _sha(item.body), "fetched_at": item.fetched_at,
                             "label": "BACKFILL_NOT_PROSPECTIVE"}))
        d += timedelta(days=1)
    hist = store.history_sessions()
    ca_fetched = 0
    if hist:
        lo = hist[0]
        end = until + timedelta(days=10)
        while end >= lo:
            beg = max(lo, end - timedelta(days=180))
            ca = source.api(CA_URL, {"index": "equities", "from_date": beg.strftime("%d-%m-%Y"),
                                     "to_date": end.strftime("%d-%m-%Y")})
            if ca.status == 200 and ca.body[:1] in (b"[", b"{"):
                write_once(store.p("raw", "ca", f"init-{beg}-{end}.json.gz"), gzip.compress(ca.body, mtime=0))
                ca_fetched += 1
            end = beg - timedelta(days=1)
    store.invalidate()
    return {"archives": got, "not_sessions_or_unavailable": skipped, "requests": requests,
            "ca_windows": ca_fetched, "history_sessions": len(store.history_sessions())}


# --------------------------------------------------------------- source step --
def _content_date(raw: bytes) -> date | None:
    try:
        return fp._content_date(raw)
    except Exception:
        return None


def due_dates(store: Store, now: datetime) -> list[date]:
    """Weekdays and documented special sessions from start up to the latest published close."""
    from research.intelligence.data import nse_calendar as cal
    local = now.astimezone(IST)
    last = local.date() if local.time() >= PUBLISH_AFTER else local.date() - timedelta(days=1)
    specials = {date.fromisoformat(s) for s in cal.documented_special_sessions(cal.load_manifest())}
    d, out = date.fromisoformat(store.config["start"]), []
    while d <= last:
        if (d.weekday() < 5 or d in specials) and store.source_receipt(d) is None:
            out.append(d)
        d += timedelta(days=1)
    return out


def calendar_view() -> dict:
    """The canonical verified NSE calendar (holidays, covered years, special sessions)."""
    from research.intelligence.data import nse_calendar as cal
    holidays = cal.load_holidays()
    manifest = cal.load_manifest()
    return {"holidays": holidays, "covered": cal.covered_years(holidays, manifest),
            "specials": {date.fromisoformat(x) for x in cal.documented_special_sessions(manifest)}}


def calendar_says(d: date, cv: dict) -> str:
    """SESSION / HOLIDAY from a verified year, else UNCOVERED."""
    from research.intelligence.data import nse_calendar as cal
    if d.year not in cv["covered"]:
        return "UNCOVERED"
    if d in cv["specials"]:
        return "SESSION"
    return "SESSION" if cal.is_session(d, cv["holidays"]) else "HOLIDAY"


def next_calendar_session(d: date, cv: dict | None = None) -> date | None:
    """First verified session after ``d`` (specials, incl. weekend ones, count). None if unverified."""
    cv = cv or calendar_view()
    nxt = d + timedelta(days=1)
    for _ in range(15):
        verdict = calendar_says(nxt, cv)
        if verdict == "UNCOVERED":
            return None
        if verdict == "SESSION":
            return nxt
        nxt += timedelta(days=1)
    return None


def freeze_deadline(d: date, cv: dict | None = None) -> datetime:
    """09:00 IST on the next verified session (a Sunday Muhurat counts).

    If the next session cannot be established from a verified calendar year the
    deadline is the start of the next day, which makes any later freeze fail
    closed (CALENDAR_UNVERIFIED) rather than risk postdating an outcome session.
    """
    nxt = next_calendar_session(d, cv)
    if nxt is None:
        return datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=IST)
    return datetime.combine(nxt, FREEZE_DEADLINE, tzinfo=IST)


def acquire(store: Store, d: date, source, now: datetime, cv: dict | None = None) -> dict:
    """Fetch and judge one date. Returns the (possibly final) source receipt."""
    sec = source.archive(SEC_URL.format(d=d))
    receipt = {"date": str(d), "sec": {"url": sec.url, "http": sec.status, "bytes": len(sec.body),
                                        "sha256": _sha(sec.body), "last_modified": sec.last_modified,
                                        "server_date": sec.server_date, "fetched_at": sec.fetched_at,
                                        "error": sec.error, "clock_skew_s": clock_skew_s(sec)}}
    if sec.status == 200:
        cd = _content_date(sec.body)
        receipt["sec"]["content_date"] = str(cd) if cd else None
        if cd == d:
            history = [s for s in store.history_sessions() if s < d]
            prior = history[-1] if history else None
            adjacency = None
            if prior is not None:
                both = pd.concat([store.sec_frame(prior).assign(date=pd.Timestamp(prior)),
                                  fp.read_archive(io.BytesIO(sec.body)).assign(date=pd.Timestamp(d))])
                row = fp.verify_adjacency(both).iloc[0]
                adjacency = {"prior": str(prior), "share": round(float(row.share), 6),
                             "continuing": int(row.continuing), "adjacent": bool(row.adjacent)}
            store.store_sec(d, sec.body)
            cm = source.archive(CM_URL.format(d=d))
            cm_ok = cm.status == 200 and cm.body[:2] == b"PK"
            if cm_ok:
                write_once(store.p("raw", "cm", f"{d}.zip"), cm.body)
            receipt.update(status="SESSION", adjacency=adjacency,
                           calendar=calendar_says(d, cv or calendar_view()),
                           cm={"url": cm.url, "http": cm.status, "sha256": _sha(cm.body) if cm_ok else None,
                               "fetched_at": cm.fetched_at, "last_modified": cm.last_modified})
            _acquire_events(store, d, source, receipt, now)
            return receipt
        if cd is not None and cd < d:
            verdict = calendar_says(d, cv or calendar_view())
            if verdict == "HOLIDAY":
                receipt.update(status="NOT_A_SESSION", reason=f"CALENDAR_HOLIDAY_REPLAY_OF_{cd}")
                return receipt
            if verdict == "UNCOVERED":
                receipt.update(status="NOT_A_SESSION", reason=f"INFERRED_REPLAY_OF_{cd}")
                return receipt
            receipt.update(status="PENDING", reason=f"REPLAY_ON_CALENDAR_SESSION_{cd}")   # not yet published
            return receipt
    # 404 / transport failure: provisional until the next session proves adjacency.
    receipt.update(status="PENDING")
    return receipt


def _acquire_events(store: Store, d: date, source, receipt: dict, now: datetime) -> None:
    """Required event evidence bound into the session receipt (two quick requests)."""
    ca = source.api(CA_URL, {"index": "equities", "from_date": (d - timedelta(days=10)).strftime("%d-%m-%Y"),
                             "to_date": (d + timedelta(days=10)).strftime("%d-%m-%Y")})
    fr = source.api(FR_URL, {"index": "equities", "period": "Quarterly",
                             "from_date": (d - timedelta(days=3)).strftime("%d-%m-%Y"),
                             "to_date": d.strftime("%d-%m-%Y")})
    for key, item, sub in (("ca", ca, "ca"), ("fr", fr, "fr")):
        ok = item.status == 200 and item.body[:1] in (b"[", b"{")
        if ok:
            write_once(store.p("raw", sub, f"{d}.json.gz"), gzip.compress(item.body, mtime=0))
        receipt[key] = {"url": item.url, "http": item.status, "sha256": _sha(item.body) if ok else None,
                        "fetched_at": item.fetched_at}


# --------------------------------------------- optional exchange logs (after freezes) ---
# Integrated Filing results and SEBI-PIT insider disclosures are exchange records
# of WHEN information became public.  They are optional: they run only after every
# due freeze has been committed, in their own write-once receipts
# (receipts/if, receipts/pit), under a wall-clock budget that ends well before any
# still-open freeze deadline (QT-01).  Nothing here can delay or cost a freeze.
OPTIONAL_BUDGET_S = 600
OPTIONAL_LOOKBACK_DAYS = 7          # older dates are re-covered by the overlapping windows
OPTIONAL_DEADLINE_MARGIN = timedelta(minutes=30)


class BudgetExhausted(Exception):
    pass


def _strict_json(raw: bytes):
    """JSON that refuses duplicate object keys: a repeated "data" member silently drops rows (QT-02)."""
    def pairs(items):
        keys = [k for k, _ in items]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate JSON key")
        return dict(items)
    return json.loads(raw, object_pairs_hook=pairs)


def _record_raw(store: Store, sub: str, name_prefix: str, item, rec: dict, records: list,
                suffix: str = ".json.gz") -> None:
    """Account for an attempt BEFORE persisting it (QT-03).

    Every HTTP 200 body is kept, valid or not, under its full SHA-256; the
    record (file + digest) enters the receipt's list first, so a failed write
    still leaves the bytes' expected identity on record."""
    records.append(rec)
    if item.status == 200:
        digest = _sha(item.body)
        rec.update(file=f"{name_prefix}{digest}{suffix}", sha256=digest)
        write_once(store.p("raw", sub, rec["file"]), gzip.compress(item.body, mtime=0))


def _filing_key(row: dict) -> str | None:
    """One identity per filing document: exchange sequence id, else the XBRL document link."""
    for k in ("seq_Id", "xbrl"):
        v = row.get(k)
        if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
            return f"{k}:{str(v).strip()}"
    return None


def _acquire_integrated(store: Store, d: date, source, state: dict | None = None, *,
                        stop_at: datetime | None = None, clock=None) -> dict:
    """Every page of SEBI Integrated Filing results broadcast in [d-7, d], raw and write-once.

    ``complete`` is claimed only when: every page parsed (duplicate JSON keys
    refused); ``totalCount`` is a real integer and identical on every page;
    unique filing keys reach it; the page cap was not hit; the wall-clock budget
    held; and a re-read of page 1 at the end matches the first read.  Page files
    are content-addressed by their full digest.
    """
    state = state if state is not None else {}
    pages, keys, totals, problems = [], set(), [], []
    state.update(pages=pages, problems=problems)        # partial evidence survives an exception
    window = {"from_date": (d - timedelta(days=IF_WINDOW_DAYS)).strftime("%d-%m-%Y"), "to_date": d.strftime("%d-%m-%Y")}
    state["window"] = window

    def fetch(page, recheck=False):
        if clock is not None and stop_at is not None and clock() >= stop_at:
            raise BudgetExhausted()
        item = source.api(IF_URL, {"index": "equities", "period_ended": "all", "type": IF_TYPE,
                                   **window, "page": page, "size": IF_PAGE_SIZE})
        rec = {"page": page, "http": item.status, "fetched_at": item.fetched_at, **({"recheck": True} if recheck else {})}
        _record_raw(store, "if", f"{d}-p{page:03d}-", item, rec, pages)
        try:
            body = _strict_json(item.body) if item.status == 200 else None
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            rec["error"] = "UNREADABLE_PAGE"
            return None, None
        rows = [r for r in body["data"] if isinstance(r, dict)]
        if len(rows) != len(body["data"]):
            problems.append(f"NON_OBJECT_ROWS_PAGE_{page}")
        total = body.get("totalCount")
        total = total if type(total) is int and total >= 0 else None
        page_keys = [_filing_key(r) for r in rows]
        if any(k is None for k in page_keys):
            problems.append(f"FILING_WITHOUT_ID_PAGE_{page}")
        rec.update(rows=len(rows), total=total)
        return rows, page_keys

    first_digest, finished, stable, budget_hit = None, False, None, False
    try:
        for page in range(1, IF_MAX_PAGES + 1):
            rows, page_keys = fetch(page)
            if rows is None:
                break
            if page == 1:
                first_digest = pages[-1]["sha256"]
            totals.append(pages[-1]["total"])
            keys.update(k for k in page_keys if k)
            if len(rows) < IF_PAGE_SIZE:            # a short or empty page ends the listing
                finished = True
                break
        if pages and pages[0].get("error") is None and len([p for p in pages if not p.get("recheck")]) > 1:
            rows, _ = fetch(1, recheck=True)        # did the listing shift while we paged?
            stable = rows is not None and pages[-1].get("sha256") == first_digest
            if not stable:
                problems.append("LISTING_CHANGED_DURING_PAGING")
    except BudgetExhausted:
        budget_hit = True
        problems.append("BUDGET_EXHAUSTED")
    first_pass = [p for p in pages if not p.get("recheck")]
    truncated = not finished and not budget_hit and len(first_pass) == IF_MAX_PAGES and first_pass[-1].get("error") is None
    ok_pages = all(pg.get("error") is None for pg in pages)
    expected = totals[0] if totals and all(t == totals[0] for t in totals) else None
    if totals and expected is None:
        problems.append("TOTALCOUNT_CHANGED_OR_MISSING")
    if expected is not None and len(keys) > expected:
        problems.append("MORE_FILINGS_THAN_TOTALCOUNT")
    blocking = ("FILING_WITHOUT_ID", "NON_OBJECT_ROWS", "MORE_FILINGS_THAN_TOTALCOUNT", "BUDGET_EXHAUSTED")
    complete = bool(ok_pages and finished and expected is not None and len(keys) >= expected and not truncated
                    and stable is not False and not any(p.startswith(blocking) for p in problems))
    return {"url": IF_URL, "window": window, "pages": pages, "unique_filings": len(keys), "expected": expected,
            "complete": complete, "truncated_at_max_pages": truncated, "problems": problems}


def _pit_key(row: dict) -> str | None:
    """One identity per filing: the successor feed's appId (legacy feed: disclosure id)."""
    for field, tag in (("appId", "app"), ("did", "did")):
        v = row.get(field)
        if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
            return f"{tag}:{str(v).strip()}"
    return None


def _valid_pit_xml(body: bytes) -> bool:
    """A Regulation 7 XBRL filing, structurally (QT-01): parses, is an xbrl document, carries a filing-level
    MainI context and at least one DisclosureN context.  An HTML error page never passes."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return False
    if not (isinstance(root.tag, str) and root.tag.rsplit("}", 1)[-1].split(":")[-1].lower() == "xbrl"):
        return False
    refs = {el.attrib.get("contextRef") for el in root.iter() if "contextRef" in el.attrib}
    return "MainI" in refs and any(str(r).startswith("Disclosure") for r in refs)


def _held_pit_xml(store: Store, app: str, url: str) -> dict | None:
    """A previously VERIFIED copy of this filing at this URL, re-hashed and re-validated now; else None."""
    for rf in sorted(store.p("receipts", "pit").glob("*.json")):
        try:
            rec = json.loads(rf.read_bytes())
        except ValueError:
            continue
        for x in rec.get("xmls") or []:
            if (x.get("appId") == app and x.get("url") == url and x.get("error") is None and x.get("file")
                    and x.get("sha256") and not x.get("reused")):
                f = store.p("raw", "pit_xml", x["file"])
                try:
                    body = gzip.decompress(f.read_bytes())
                except (OSError, EOFError, gzip.BadGzipFile):
                    continue
                if _sha(body) == x["sha256"] and _valid_pit_xml(body):
                    return {"appId": app, "url": url, "file": x["file"], "sha256": x["sha256"], "reused": True,
                            "from_receipt": rf.name}
    return None


def _safe_app_id(v) -> str | None:
    s = str(v).strip() if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
    return s if s and s.isalnum() and len(s) <= 32 else None


_COUNT_FIELDS = ("totalCount", "total", "count", "totalRecords", "recordsTotal")


def _acquire_pit(store: Store, d: date, source, state: dict | None = None, *,
                 stop_at: datetime | None = None, clock=None) -> dict:
    """SEBI-PIT insider disclosures disseminated in [d-7, d], raw and write-once.

    1. The listing (``corporates-pit-gg``, one response, no paging) is read twice.
       It must parse with no duplicate JSON keys, carry rows (an empty
       market-wide week is an outage, not a quiet week), every row must be an
       object with a filing id, no count field may contradict the rows (QT-02),
       and the two reads must be byte-identical.
    2. Each listed filing's transactions are in one XBRL file.  It is fetched only
       from the official archive prefix (a URL taken from a payload is never
       followed blindly), stored content-addressed by full digest, and reused
       when already held (an id carries at most one stored version per run).
    ``complete`` additionally needs every listed filing's XML held and readable.
    Every HTTP 200 body is kept under its full digest and recorded before it is
    written (QT-03).  A later revision lands in a new file beside earlier bytes.
    """
    state = state if state is not None else {}
    reads, xmls, problems = [], [], []
    state.update(reads=reads, xmls=xmls, problems=problems)  # partial evidence survives an exception
    window = {"from_date": (d - timedelta(days=PIT_WINDOW_DAYS)).strftime("%d-%m-%Y"), "to_date": d.strftime("%d-%m-%Y")}
    state["window"] = window
    listed: list[dict] = []

    def budget():
        if clock is not None and stop_at is not None and clock() >= stop_at:
            raise BudgetExhausted()

    def fetch(n):
        budget()
        item = source.api(PIT_URL, {"index": "equities", **window})
        rec = {"read": n, "http": item.status, "fetched_at": item.fetched_at}
        _record_raw(store, "pit", f"{d}-", item, rec, reads)
        try:
            body = _strict_json(item.body) if item.status == 200 else None
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            rec["error"] = "UNREADABLE_LISTING"
            return rec
        rows = [r for r in body["data"] if isinstance(r, dict)]
        if len(rows) != len(body["data"]):
            problems.append(f"NON_OBJECT_ROWS_READ_{n}")
        if not rows:
            problems.append(f"EMPTY_LISTING_READ_{n}")
        for f in _COUNT_FIELDS:
            v = body.get(f)
            if v is not None and (type(v) is not int or v != len(body["data"])):
                problems.append(f"COUNT_CONTRADICTS_ROWS_READ_{n}")
        keys = [_pit_key(r) for r in rows]
        if any(k is None for k in keys):
            problems.append(f"DISCLOSURE_WITHOUT_ID_READ_{n}")
        ids = [k for k in keys if k]
        rec.update(rows=len(rows), unique_ids=len(set(ids)), duplicate_ids=len(ids) - len(set(ids)))
        if n == 1:
            listed.extend(rows)
        return rec

    stable = None
    try:
        first = fetch(1)
        if first.get("error") is None:
            second = fetch(2)
            stable = second.get("error") is None and second.get("sha256") == first.get("sha256")
            if not stable:
                problems.append("LISTING_CHANGED_BETWEEN_READS")
        if stable:
            fetched = 0
            for row in listed:
                app = _safe_app_id(row.get("appId"))
                url = str(row.get("xmlFileName") or "")
                if app is None:
                    problems.append("FILING_WITHOUT_SAFE_ID")
                    continue
                if not url.startswith(PIT_XML_PREFIX) or ".." in url:
                    problems.append(f"XML_URL_NOT_OFFICIAL_{app}")
                    continue
                held = _held_pit_xml(store, app, url)
                if held:
                    xmls.append(held)
                    continue
                if fetched >= PIT_MAX_XML_PER_RUN:
                    problems.append("XML_RUN_CAP_REACHED")
                    break
                budget()
                item = source.archive(url)
                rec = {"appId": app, "url": url, "http": item.status, "fetched_at": item.fetched_at}
                _record_raw(store, "pit_xml", f"{app}-", item, rec, xmls, suffix=".xml.gz")
                fetched += 1
                if item.status is None and str(item.error or "").startswith("SOURCE_PERMISSION_"):
                    rec["error"] = item.error                 # the precise blocked-source reason (QT-06)
                elif item.status != 200 or not _valid_pit_xml(item.body):
                    rec["error"] = "UNREADABLE_XML"
        if clock is not None and stop_at is not None and clock() > stop_at:
            problems.append("BUDGET_EXHAUSTED")          # QT-11: the last request finished after the deadline
    except BudgetExhausted:
        problems.append("BUDGET_EXHAUSTED")
    first = reads[0] if reads else {}
    ok_xml = {x["appId"] for x in xmls if x.get("error") is None and x.get("file")}
    missing = [a for a in (_safe_app_id(r.get("appId")) for r in listed) if a and a not in ok_xml]
    if stable and missing:
        problems.append(f"XML_MISSING_{len(missing)}")
    blocking = ("NON_OBJECT_ROWS", "DISCLOSURE_WITHOUT_ID", "EMPTY_LISTING", "COUNT_CONTRADICTS_ROWS",
                "BUDGET_EXHAUSTED", "FILING_WITHOUT_SAFE_ID", "XML_URL_NOT_OFFICIAL", "XML_RUN_CAP", "XML_MISSING")
    complete = bool(reads and first.get("error") is None and stable
                    and not any(p.startswith(blocking) for p in problems))
    return {"url": PIT_URL, "window": window, "reads": reads, "xmls": xmls,
            "unique_disclosures": first.get("unique_ids"), "complete": complete, "problems": problems}


def _open_deadlines(store: Store, now: datetime) -> list[datetime]:
    """Freeze deadlines of every due session not yet frozen or missed (and of still-pending dates)."""
    out = []
    start = date.fromisoformat(store.config["start"])
    for d in store.sessions():
        if d >= start and not (store.p("freezes", f"{d}.json").exists() or store.p("missed", f"{d}.json").exists()):
            out.append(freeze_deadline(d, store.cv))
    for d in due_dates(store, now):
        out.append(freeze_deadline(d, store.cv))
    return out


def optional_log_keys() -> tuple[str, ...]:
    """Which optional logs run.

    ``if`` (the Integrated Filing listing) is a request the deployed collector
    already makes. ``pit`` (the successor insider listing plus every filing's
    XML) is a NEW automated source. NSE's Terms of Use prohibit systematic
    automated collection (docs/research/source_permissions_2026-11-30.md), so it
    runs only when the deployment sets ``QT_COLLECTOR_PIT_LOG=1``, after the
    owner's decision F1.
    """
    return ("if", "pit") if os.environ.get("QT_COLLECTOR_PIT_LOG") == "1" else ("if",)


def optional_logs(store: Store, source, now: datetime, report: dict, *, clock=None,
                  budget_s: int | None = None) -> None:
    """Run the optional exchange logs for recent sessions lacking them, AFTER the freezes.

    One write-once receipt per (log, session).  The phase stops at the earlier of
    the wall-clock budget and 30 minutes before any open freeze deadline; a log
    cut short is recorded as incomplete (BUDGET_EXHAUSTED) and the next date's
    overlapping window re-covers it.
    """
    clock = clock or (lambda: datetime.now(IST))
    budget = timedelta(seconds=OPTIONAL_BUDGET_S if budget_s is None else budget_s)
    stop_at = clock() + budget
    for dl in _open_deadlines(store, now):
        if dl > clock():                                  # passed deadlines are already MISSED records
            stop_at = min(stop_at, dl - OPTIONAL_DEADLINE_MARGIN)
    if clock() >= stop_at:
        report.setdefault("optional", []).append({"skipped": "NEAR_AN_OPEN_FREEZE_DEADLINE_OR_NO_BUDGET"})
        return
    keys = optional_log_keys()
    if "pit" not in keys:
        report.setdefault("optional", []).append({"log": "pit", "skipped": "DISABLED_PENDING_OWNER_DECISION_F1"})
    recent = [d for d in store.sessions() if d >= now.date() - timedelta(days=OPTIONAL_LOOKBACK_DAYS)]
    for d in recent:
        rec = store.source_receipt(d)
        if not rec or rec.get("status") != "SESSION":
            continue
        for key, fn in (("if", _acquire_integrated), ("pit", _acquire_pit)):
            if key not in keys:
                continue
            target = store.p("receipts", key, f"{d}.json")
            if target.exists() or (rec.get(key) is not None):       # done, or recorded in an older-format receipt
                continue
            if clock() >= stop_at:
                report.setdefault("optional", []).append({"date": str(d), "log": key, "skipped": "BUDGET"})
                return
            state: dict = {}
            try:
                result = fn(store, d, source, state, stop_at=stop_at, clock=clock)
            except Exception as exc:                                  # an optional log never costs anything
                result = {**state, "error": f"{type(exc).__name__}: {str(exc)[:160]}", "complete": False}
            write_once(target, _enc({"schema": SCHEMA, "kind": f"OPTIONAL_LOG_{key.upper()}", "session": str(d),
                                     "recorded_at": clock().isoformat(), **result}))
            report.setdefault("optional", []).append({"date": str(d), "log": key, "complete": result.get("complete")})


def finalize_pending(store: Store, d: date, now: datetime, cv: dict | None = None) -> dict | None:
    """Final verdict for a date with no usable archive.

    Verified calendar years are authoritative: a calendar holiday is
    NOT_A_SESSION; a calendar session can only become SESSION_MISSING (once a
    later session exists), never a holiday, however similar the prices.  Only
    uncovered years fall back to the PREV_CLOSE chain, labelled as inferred.
    """
    verdict = calendar_says(d, cv or calendar_view())
    if verdict == "HOLIDAY":
        return {"date": str(d), "status": "NOT_A_SESSION", "reason": "CALENDAR_HOLIDAY"}
    later = [s for s in store.sessions() if s > d]
    if verdict == "SESSION":
        return ({"date": str(d), "status": "SESSION_MISSING", "reason": "CALENDAR_SESSION_WITHOUT_ARCHIVE"}
                if later else None)
    if not later:
        return None
    nxt = later[0]
    rec = store.source_receipt(nxt)
    adj = rec.get("adjacency") or {}
    before = [s for s in store.history_sessions() if s < d]
    if adj.get("adjacent") and before and adj.get("prior") == str(before[-1]):
        return {"date": str(d), "status": "NOT_A_SESSION", "reason": f"INFERRED_CHAIN_{before[-1]}_TO_{nxt}"}
    return {"date": str(d), "status": "SESSION_MISSING", "reason": "NO_ARCHIVE_AND_CHAIN_BROKEN"}


# ----------------------------------------------------------------- features --
FEATURE_SPEC = {
    "ret_1": "total return over the last session",
    "ret_5": "compounded total return over the last 5 sessions",
    "ret_20": "compounded total return over the last 20 sessions",
    "ret_60": "compounded total return over the last 60 sessions",
    "mom_12_1": "compounded total return from session t-252 to t-21",
    "dist_52wh": "close / max adjusted close over 252 sessions - 1",
    "vol_20": "std of daily total returns, 20 sessions",
    "vol_60": "std of daily total returns, 60 sessions",
    "max_ret_20": "max daily total return over 20 sessions",
    "turnover_med_20_lacs": "median daily turnover (Rs lakh), 20 sessions",
    "turnover_ratio_5_20": "mean turnover last 5 / mean turnover last 20",
    "deliv_pct_5": "mean delivery %, last 5 sessions",
    "deliv_pct_60": "mean delivery %, last 60 sessions",
    "gap_ret_0": "close(t-1) -> open(t) total return",
    "intraday_0": "open(t) -> close(t)",
    "amihud_20": "mean |ret| / turnover (Rs crore), 20 sessions",
    "beta_60": "OLS beta of daily total return on the equal-weight eligible basket, 60 sessions",
}


def _window_frames(store: Store, sessions: list[date]) -> pd.DataFrame:
    frames = [store.sec_frame(s).assign(date=pd.Timestamp(s)) for s in sessions]
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)


def compute_features(store: Store, d: date) -> tuple[pd.DataFrame, dict]:
    hist = [s for s in store.history_sessions() if s <= d][-(HISTORY_SESSIONS + 1):]
    panel = _window_frames(store, hist)
    adjacency = fp.verify_adjacency(panel)
    rets = fp.daily_returns(panel, store.actions(), adjacency)
    df = panel.merge(rets[["date", "symbol", "ret", "gap_ret", "intraday", "status"]], on=["date", "symbol"])
    wide_r = df.pivot(index="date", columns="symbol", values="ret")
    turn = df.pivot(index="date", columns="symbol", values="turnover_lacs")
    deliv = df.pivot(index="date", columns="symbol", values="deliv_pct")
    close = df.pivot(index="date", columns="symbol", values="close")
    today = df[df["date"] == pd.Timestamp(d)].set_index("symbol")

    def comp(n, lag=0):
        w = wide_r.iloc[len(wide_r) - n - lag: len(wide_r) - lag] if lag else wide_r.iloc[-n:]
        ok = w.notna().sum() >= int(0.9 * n)
        return ((1 + w.fillna(0)).prod() - 1).where(ok)

    # adjusted close index from total returns (for 52-week-high distance)
    idx = (1 + wide_r.fillna(0)).cumprod()
    n_hist = wide_r.notna().sum()
    feats = pd.DataFrame({
        "ret_1": wide_r.iloc[-1], "ret_5": comp(5), "ret_20": comp(20), "ret_60": comp(60),
        "mom_12_1": comp(231, lag=21) if len(wide_r) >= 252 else np.nan,
        "dist_52wh": (idx.iloc[-1] / idx.iloc[-252:].max() - 1).where(n_hist >= 240),
        "vol_20": wide_r.iloc[-20:].std(), "vol_60": wide_r.iloc[-60:].std(),
        "max_ret_20": wide_r.iloc[-20:].max(),
        "turnover_med_20_lacs": turn.iloc[-20:].median(),
        "turnover_ratio_5_20": turn.iloc[-5:].mean() / turn.iloc[-20:].mean(),
        "deliv_pct_5": deliv.iloc[-5:].mean(), "deliv_pct_60": deliv.iloc[-60:].mean(),
        "amihud_20": (wide_r.abs() / (turn / 100.0)).iloc[-20:].mean(),
        "history_sessions": n_hist,
    })
    feats["gap_ret_0"] = today["gap_ret"]
    feats["intraday_0"] = today["intraday"]
    feats["traded_today"] = close.iloc[-1].notna()
    feats["series_today"] = today["series"]
    # beta vs equal-weight basket of today's provisionally liquid names
    liquid = feats.index[(feats["turnover_med_20_lacs"] >= MIN_ELIGIBLE_TURNOVER_LACS)]
    basket = wide_r[liquid].iloc[-60:].mean(axis=1)
    r60 = wide_r.iloc[-60:]
    var = basket.var()
    feats["beta_60"] = (r60.sub(r60.mean()).mul(basket - basket.mean(), axis=0).sum() / (len(basket) - 1) / var
                        if var and np.isfinite(var) else np.nan)
    meta = {"history_first": str(hist[0]), "history_last": str(hist[-1]), "history_sessions": len(hist),
            "non_adjacent_pairs": [str(x.date()) for x in adjacency.loc[~adjacency["adjacent"], "date"]],
            "archive_sha256": {str(s): _sha(store.sec_bytes(s)) for s in hist[-HORIZONS[-1]:]}}
    return feats, meta


def build_freeze(store: Store, d: date, now: datetime, receipt: dict) -> dict:
    feats, meta = compute_features(store, d)
    ident = store.identity(only=d)
    today_id = ident.set_index("symbol")["isin"] if len(ident) else pd.Series(dtype=str)
    cm_path = store.p("raw", "cm", f"{d}.zip")
    identity_sha = _sha(cm_path.read_bytes()) if cm_path.exists() else None
    rows = []
    for sym, f in feats[feats["traded_today"]].sort_index().iterrows():
        isin = today_id.get(sym)
        if isin is None or not str(isin).startswith("INE"):
            continue                      # not an ordinary equity on the dated identity
        reasons = []
        if f["series_today"] != "EQ":
            reasons.append(f"SERIES_{f['series_today']}")
        if not (f["history_sessions"] >= MIN_HISTORY):
            reasons.append("SHORT_HISTORY")
        if not (f["turnover_med_20_lacs"] >= MIN_ELIGIBLE_TURNOVER_LACS):
            reasons.append("ILLIQUID")
        rows.append({"symbol": sym, "isin": str(isin), "eligible": not reasons, "reasons": reasons,
                     "features": {k: _clean(f[k]) for k in FEATURE_SPEC}})
    deadline = freeze_deadline(d, store.cv)
    return {"schema": SCHEMA, "kind": "FREEZE", "session": str(d), "label": "PROSPECTIVE",
            "config_sha256": _sha((store.root / "CONFIG.json").read_bytes()), "code": code_identity(),
            "prev_sha256": store.chain_tail(), "source_receipt_sha256": _sha(_enc(receipt)),
            "identity_available": bool(len(today_id)), "identity_sha256": identity_sha,
            "deadline": deadline.isoformat(),
            "denominator": len(rows), "eligible": sum(r["eligible"] for r in rows),
            "history": meta, "rows": rows}


# ----------------------------------------------------------------- maturing --
def mature(store: Store, d: date, h: int) -> dict | None:
    sessions = store.sessions()
    after = [s for s in sessions if s > d][:h]
    if len(after) < h:
        return None
    chain = [d] + after
    for s in after:
        adj = (store.source_receipt(s) or {}).get("adjacency") or {}
        if not adj.get("adjacent"):
            return {"status": "UNRESOLVED_MISSING_SESSION", "window": [str(x) for x in after], "at": str(s)}
    freeze = json.loads(store.p("freezes", f"{d}.json").read_bytes())
    panel = _window_frames(store, chain)
    rets = fp.daily_returns(panel, store.actions(), fp.verify_adjacency(panel))
    rets = rets.set_index(["symbol", "date"]).sort_index()
    rows = []
    for item in (r for r in freeze["rows"] if r["eligible"]):
        sym = item["symbol"]
        try:
            path = rets.loc[sym]
        except KeyError:
            path = pd.DataFrame()
        first = pd.Timestamp(after[0])
        if first not in path.index or not np.isfinite(path.loc[first, "intraday"]):
            rows.append({"symbol": sym, "status": "NO_ENTRY", "gross": None})
            continue
        gross, status = 1 + path.loc[first, "intraday"], "OK"
        for s in after[1:]:
            ts = pd.Timestamp(s)
            if ts not in path.index:
                continue                       # multi-session span is priced on the next traded day
            r = path.loc[ts]
            if r["status"] != "OK" or not np.isfinite(r["ret"]):
                status = f"UNRESOLVED_{r['status']}"
                break
            gross *= 1 + r["ret"]
        if status == "OK" and pd.Timestamp(after[-1]) not in path.index:
            status = "EXIT_UNAVAILABLE"
        rows.append({"symbol": sym, "status": status, "gross": _clean(gross - 1) if status == "OK" else None})
    ok = [r["gross"] for r in rows if r["status"] == "OK"]
    coverage = len(ok) / len(rows) if rows else 0.0
    basket = float(np.mean(ok)) if ok and coverage >= BASKET_MIN_COVERAGE else None
    cost = store.config["cost_bps_round_trip"] / 1e4
    for r in rows:
        r["net"] = _clean(r["gross"] - cost) if r["gross"] is not None else None
        r["excess"] = _clean(r["gross"] - basket) if (r["gross"] is not None and basket is not None) else None
    return {"schema": SCHEMA, "kind": "OUTCOME", "session": str(d), "horizon": h, "label": "PROSPECTIVE",
            "freeze_sha256": _sha(store.p("freezes", f"{d}.json").read_bytes()),
            "window": [str(x) for x in after], "entry": "open of first window session (bar-simulated)",
            "coverage": round(coverage, 6), "basket_gross": _clean(basket), "status": "MATURED",
            "archive_sha256": {str(s): _sha(store.sec_bytes(s)) for s in chain}, "rows": rows,
            "counts": pd.Series([r["status"] for r in rows]).value_counts().to_dict() if rows else {}}


# --------------------------------------------------------------------- tick --
def tick(root, *, source=None, now: datetime | None = None, ephemeral_test=False,
         min_free_bytes: int = 2 * 1024**3) -> dict:
    root = check_root(Path(root), ephemeral_test=ephemeral_test)
    store = Store(root)
    source = source or HttpSource()
    now = now or datetime.now(IST)
    report = {"tick_at": now.isoformat(), "fetched": [], "frozen": [], "missed": [], "matured": [],
              "pending": [], "errors": []}
    with tick_lock(root):
        store.recover_chain()
        free = free_bytes(root)
        report["free_bytes"] = free
        if free < min_free_bytes:
            report["errors"].append("DISK_FLOOR: intake stopped")
        else:
            for d in due_dates(store, now)[:MAX_FETCHES_PER_TICK]:
                rec = acquire(store, d, source, now, store.cv)
                if rec["status"] == "PENDING":
                    final = finalize_pending(store, d, now, store.cv)
                    if final is None:
                        report["pending"].append(str(d))
                        if now < freeze_deadline(d, store.cv):
                            break          # keep chronology: never acquire past a still-open date
                        continue
                    rec = {**rec, **final}
                write_once(store.p("receipts", "source", f"{d}.json"), _enc(rec))
                store.invalidate()
                report["fetched"].append({"date": str(d), "status": rec["status"]})
        # freezes (or immutable misses) for every session at/after start
        start = date.fromisoformat(store.config["start"])
        for d in (s for s in store.sessions() if s >= start):
            if store.p("freezes", f"{d}.json").exists() or store.p("missed", f"{d}.json").exists():
                continue
            rec = store.source_receipt(d)
            deadline = freeze_deadline(d, store.cv)
            fetched = datetime.fromisoformat(rec["sec"]["fetched_at"])
            skew = rec["sec"].get("clock_skew_s")
            reason = None
            if next_calendar_session(d, store.cv) is None:
                reason = "CALENDAR_UNVERIFIED"
            elif fetched >= deadline - FREEZE_MARGIN:
                reason = "ARCHIVE_FETCHED_AFTER_DEADLINE"
            elif now >= deadline:
                reason = ("IDENTITY_UNAVAILABLE" if not store.p("raw", "cm", f"{d}.zip").exists()
                          else "NOT_FROZEN_BEFORE_DEADLINE")
            elif skew is None or abs(skew) > MAX_CLOCK_SKEW_S:
                reason = "CLOCK_UNTRUSTED"
            if reason is None and not store.p("raw", "cm", f"{d}.zip").exists():
                # Without the dated ISIN file the ordinary-equity denominator is unknown:
                # retry while the deadline is open, never freeze an empty or guessed universe.
                cm = source.archive(CM_URL.format(d=d))
                if cm.status == 200 and cm.body[:2] == b"PK":
                    write_once(store.p("raw", "cm", f"{d}.zip"), cm.body)
                elif now < deadline:
                    report["pending"].append(f"{d}:IDENTITY")
                    continue
                else:
                    reason = "IDENTITY_UNAVAILABLE"
            if reason:
                payload = _enc({"schema": SCHEMA, "kind": "MISSED", "session": str(d), "reason": reason,
                                "deadline": deadline.isoformat(), "detected_at": now.isoformat(),
                                "prev_sha256": store.chain_tail()})
                write_once(store.p("missed", f"{d}.json"), payload)
                store.chain_append("MISSED", str(d), payload)
                report["missed"].append({"date": str(d), "reason": reason})
                continue
            try:
                freeze = build_freeze(store, d, now, rec)
                commit = datetime.now(IST) if not ephemeral_test else now
                if commit >= deadline - FREEZE_MARGIN:
                    raise CollectorIntegrityError("deadline margin passed during computation")
                freeze["committed_at"] = commit.isoformat()
                freeze["clock_skew_s"] = skew
                payload = _enc(freeze)
                write_once(store.p("freezes", f"{d}.json"), payload)
                store.chain_append("FREEZE", str(d), payload)
                report["frozen"].append({"date": str(d), "denominator": freeze["denominator"],
                                         "eligible": freeze["eligible"]})
            except CollectorIntegrityError:
                raise
            except Exception as exc:          # retry next tick while the deadline is open
                report["errors"].append(f"FREEZE {d}: {type(exc).__name__}: {str(exc)[:160]}")
        # maturation
        for f in sorted(store.p("freezes").glob("*.json")):
            d = date.fromisoformat(f.name[:10])
            for h in HORIZONS:
                out = store.p("outcomes", str(d), f"h{h:02d}.json")
                if out.exists():
                    continue
                try:
                    res = mature(store, d, h)
                except Exception as exc:
                    report["errors"].append(f"MATURE {d} h{h}: {type(exc).__name__}: {str(exc)[:160]}")
                    continue
                if res is None:
                    continue
                if res.get("status") == "UNRESOLVED_MISSING_SESSION":
                    res = {"schema": SCHEMA, "kind": "OUTCOME", "session": str(d), "horizon": h, **res}
                write_once(out, _enc(res))
                report["matured"].append({"date": str(d), "h": h, "status": res["status"]})
        if free >= min_free_bytes:
            optional_logs(store, source, now, report, clock=(lambda: now) if ephemeral_test else None)
        status = summarize(store)
        status["last_tick"] = report
        atomic_write_text(root / "status.json", json.dumps(status, indent=1, default=str))
        (root / "log").mkdir(exist_ok=True)       # a root restored from backup has no log/ (backups skip logs)
        with open(root / "log" / f"ticks-{now:%Y-%m}.jsonl", "a") as fh:
            fh.write(json.dumps(report, default=str) + "\n")
    return report


def summarize(store: Store) -> dict:
    sess = store.sessions()
    freezes = sorted(f.name[:10] for f in store.p("freezes").glob("*.json"))
    missed = sorted(f.name[:10] for f in store.p("missed").glob("*.json"))
    outcomes = sorted(str(f.relative_to(store.p("outcomes"))) for f in store.p("outcomes").glob("*/*.json"))
    return {"root": str(store.root), "start": store.config["start"], "sessions_verified": len(sess),
            "last_session": str(sess[-1]) if sess else None, "freezes": len(freezes), "missed": missed,
            "outcomes": len(outcomes), "free_bytes": free_bytes(store.root),
            "bytes_on_disk": sum(p.stat().st_size for p in store.root.rglob("*") if p.is_file())}


def _digest_or_none(path: Path, gz: bool):
    """Digest of the evidence bytes, or None if absent or damaged (never crash verify; QT-RC-08, QT-09)."""
    import zlib
    try:
        raw = path.read_bytes()
        return _sha(gzip.decompress(raw) if gz else raw)
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error):
        return None


def _check_log_records(store: Store, d: str, sub: str, label: str, records, problems: list, referenced: set,
                       *, strict: bool = True):
    """Every read with a body must name its file AND digest, and the file must hash to it.

    ``strict=False`` only for older inline receipts, which did not keep unparsable 200 bodies."""
    for rd in records or []:
        f, digest = rd.get("file"), rd.get("sha256")
        if f:
            referenced.add(f)
        if strict and rd.get("http") == 200 and not (f and digest):
            problems.append(f"{label} record for {d} has no file or digest (unverifiable)")
        elif digest and not f:
            problems.append(f"{label} record for {d} has a digest but no file (unverifiable)")
        elif f and not digest:
            problems.append(f"{label} record for {d} has a file but no digest (unverifiable)")
        elif f and _digest_or_none(store.p("raw", sub, f), True) != digest:
            problems.append(f"raw {label} {f} does not match its receipt")


def verify(root) -> dict:
    """Re-hash every receipt, check freeze chain and outcome->freeze bindings."""
    store = Store(Path(root))
    problems, warnings, referenced = [], [], set()
    chain = store.chain()
    prev = None
    seen = set()
    for i, entry in enumerate(chain):
        sub = "freezes" if entry["kind"] == "FREEZE" else "missed"
        f = store.p(sub, f"{entry['session']}.json")
        if entry["seq"] != i or not f.exists():
            problems.append(f"chain entry {i} missing or out of sequence")
            continue
        payload = f.read_bytes()
        if _sha(payload) != entry["sha256"] or json.loads(payload).get("prev_sha256") != prev:
            problems.append(f"chain break at seq {i} ({entry['session']})")
        prev = entry["sha256"]
        seen.add((entry["kind"], entry["session"]))
    for kind, sub in (("FREEZE", "freezes"), ("MISSED", "missed")):
        for f in store.p(sub).glob("*.json"):
            if (kind, f.name[:10]) not in seen:
                problems.append(f"unchained record {sub}/{f.name}")
    # every freeze binds its source receipt; every receipt binds its raw evidence
    for f in store.p("freezes").glob("*.json"):
        fz = json.loads(f.read_bytes())
        rf = store.p("receipts", "source", f"{fz['session']}.json")
        if not rf.exists() or _sha(rf.read_bytes()) != fz.get("source_receipt_sha256"):
            problems.append(f"freeze {fz['session']} not bound to its source receipt")
        if fz.get("identity_sha256"):
            cm = store.p("raw", "cm", f"{fz['session']}.zip")
            if not cm.exists() or _sha(cm.read_bytes()) != fz["identity_sha256"]:
                problems.append(f"freeze {fz['session']} identity file does not match")
    for rf in store.p("receipts", "source").glob("*.json"):
        rec = json.loads(rf.read_bytes())
        if rec.get("status") != "SESSION":
            continue
        d = rec["date"]
        checks = [("sec", store.p("raw", "sec", f"{d}.csv.gz"), True), ("cm", store.p("raw", "cm", f"{d}.zip"), False),
                  ("ca", store.p("raw", "ca", f"{d}.json.gz"), True), ("fr", store.p("raw", "fr", f"{d}.json.gz"), True)]
        for key, path, gz in checks:
            want = (rec.get(key) or {}).get("sha256")
            if want is None:
                continue
            if _digest_or_none(path, gz) != want:
                problems.append(f"raw {key} for {d} does not match its receipt")
        # older-format receipts carried the optional logs inline
        _check_log_records(store, d, "if", "integrated page", (rec.get("if") or {}).get("pages"), problems, referenced,
                           strict=False)
        _check_log_records(store, d, "pit", "insider listing", (rec.get("pit") or {}).get("reads"), problems, referenced,
                           strict=False)
    for key, sub, label, field, pattern in (("if", "if", "integrated page", "pages", "*.json.gz"),
                                            ("pit", "pit", "insider listing", "reads", "*.json.gz"),
                                            ("pit", "pit_xml", "insider filing", "xmls", "*.xml.gz")):
        for rf in store.p("receipts", key).glob("*.json"):
            try:
                obj = json.loads(rf.read_bytes())
            except ValueError:
                problems.append(f"optional receipt {key}/{rf.name} is unreadable")
                continue
            _check_log_records(store, obj.get("session", rf.name[:10]), sub, label, obj.get(field), problems, referenced)
        for raw in store.p("raw", sub).glob(pattern):
            if raw.name not in referenced:
                warnings.append(f"raw {label} {raw.name} is referenced by no receipt (interrupted attempt?)")
    # QT-01: a receipt marked complete must hold a readable XML for EVERY filing in its own listing
    for rf in store.p("receipts", "pit").glob("*.json"):
        try:
            obj = json.loads(rf.read_bytes())
        except ValueError:
            continue
        if not obj.get("complete"):
            continue
        reads = [r for r in obj.get("reads") or [] if r.get("file")]
        try:
            listing = _strict_json(gzip.decompress(store.p("raw", "pit", reads[0]["file"]).read_bytes()))
            apps = {_safe_app_id(r.get("appId")) for r in listing.get("data") or [] if isinstance(r, dict)}
        except (IndexError, OSError, EOFError, ValueError, gzip.BadGzipFile, AttributeError):
            problems.append(f"complete insider receipt {rf.name} has no readable listing")
            continue
        held = {x.get("appId") for x in obj.get("xmls") or [] if x.get("file") and x.get("sha256")
                and x.get("error") is None}
        if None in apps or not apps <= held:
            problems.append(f"complete insider receipt {rf.name} lacks XML for {len(apps - held)} listed filing(s)")
        for x in obj.get("xmls") or []:
            if x.get("file") and x.get("error") is None:
                try:
                    body = gzip.decompress(store.p("raw", "pit_xml", x["file"]).read_bytes())
                except (OSError, EOFError, gzip.BadGzipFile):
                    continue                              # digest problems are reported above
                if not _valid_pit_xml(body):
                    problems.append(f"insider filing {x['file']} in a complete receipt is not a valid filing")
    for f in store.p("outcomes").glob("*/*.json"):
        obj = json.loads(f.read_bytes())
        fz = store.p("freezes", f"{obj['session']}.json")
        if obj.get("status") == "MATURED" and (not fz.exists() or _sha(fz.read_bytes()) != obj["freeze_sha256"]):
            problems.append(f"outcome {f.relative_to(store.root)} not bound to its freeze")
        for s, digest in (obj.get("archive_sha256") or {}).items():
            if _sha(store.sec_bytes(date.fromisoformat(s))) != digest:
                problems.append(f"archive {s} changed")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "freezes_and_misses": len(chain)}


def backup(root, dest) -> dict:
    """Copy every immutable file not yet present at ``dest``; verify digests. Never deletes."""
    src, dst = Path(root), Path(dest)
    dst.mkdir(parents=True, exist_ok=True)
    copied, verified = 0, 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.name in ("tick.lock", "status.json") or p.suffix == ".partial" or "log" in p.parts:
            continue
        q = dst / p.relative_to(src)
        if p.name == "chain.jsonl":
            new = p.read_bytes()
            if q.exists() and not new.startswith(q.read_bytes()):
                raise CollectorIntegrityError("backup chain is not a prefix of the live chain")
            q.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(q, new.decode())
            verified += 1
            continue
        if not q.exists():
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
            copied += 1
        if _sha(q.read_bytes()) != _sha(p.read_bytes()):
            raise CollectorIntegrityError(f"backup digest mismatch: {q}")
        verified += 1
    return {"copied": copied, "verified": verified, "dest": str(dst)}
