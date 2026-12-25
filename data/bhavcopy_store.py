"""
NSE Bhavcopy Store — official whole-market OHLCV, no Yahoo.

One daily CSV from NSE covers EVERY listed stock. We keep ~500 trading (DEFAULT_DAYS)
days of these on disk (logs/bhav/) and build per-symbol OHLCV frames
in memory. First build downloads history once; after that only the
newest day is fetched.

Source: https://nsearchives.nseindia.com/products/content/
        sec_bhavdata_full_DDMMYYYY.csv          (EQ series filtered)

Data is end-of-day official NSE. Live prices come from Google Finance
(data/google_finance.py) and are overlaid on results separately.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from logger import get_logger
from core.runtime_paths import logs_dir, logs_path
from data.bhavcopy_integrity import parse_archive_date, validate_archive_bytes, validate_archive_path

log = get_logger(__name__)

_BHAV_DIR = logs_path("bhav")
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"

_lock = threading.Lock()
_store: dict[str, pd.DataFrame] = {}     # symbol -> OHLCV df (lowercase cols)
_store_last_day: Optional[date] = None
_store_sessions: int = 0                  # how many sessions the store covers
#: Monotonic revision of the official history held in ``_store``: bumped by
#: every builder (full build, append, pickle load, reset), never by the live
#: intraday overlay. Derived caches key on it (product.pit_features).
_store_revision: int = 0
#: Official history of names below the full build's 30-row floor. They are not
#: served, but they are kept: when a later archive lists one, it joins the
#: store with its COMPLETE history, not only the sessions after the build
#: (store integrity audit 2026-11-22: 50 names had lost up to 27 sessions).
_pending: dict[str, pd.DataFrame] = {}
#: Every save of the pickle, and every repair of it, holds an exclusive OS lock
#: on this file in the store directory. A repair holds it from its checks to its
#: swap, so a save prepared before the repair cannot publish after it, and the
#: OS releases it if the holder dies, so it can never go stale (GPT ST-01,
#: verification QT-05/QT-09).
PUBLISH_LOCK = ".store_publish.lock"
#: A save that found the store under repair is retried on the next refresh.
_SAVE_PENDING = False


def publish_lock_path() -> Path:
    return _BHAV_DIR / PUBLISH_LOCK


def _try_publish_lock(path: Path, wait_s: float = 2.0):
    """An open fd holding the exclusive publish lock, or None if a repair holds it."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(0.05)


def store_revision() -> tuple[int, int]:
    """(revision, identity of the symbol map) of the official history in memory."""
    with _lock:
        return _store_revision, id(_store)
_MIN_DAYS = 60                            # need at least this much history to be usable
_PKL = _BHAV_DIR / "store_cache.pkl"      # consolidated cache — skip re-parsing CSVs
DEFAULT_DAYS = 500                        # ~2 years: doubles backtest evidence


def _day_path(d: date) -> Path:
    return _BHAV_DIR / f"{d.strftime('%d%m%Y')}.csv"


def _holidays() -> set[str]:
    from research.intelligence.data.nse_calendar import load_holidays
    return load_holidays()


def _is_session(d: date, holidays: set[str] | None = None) -> bool:
    hols = _holidays() if holidays is None else holidays
    return d.weekday() < 5 and d.isoformat() not in hols


@lru_cache(maxsize=8192)
def _validated_disk_file(path: str, iso_day: str, size: int, mtime_ns: int) -> bool:
    """Validation is cached by file identity, not just name, for cheap health reads."""
    valid, _reason = validate_archive_path(path, date.fromisoformat(iso_day))
    return valid


# ── Persisted archive verdicts ────────────────────────────────────────────────
# Validating an archive reads it. Every QuantTerm process (API, market_ops,
# autonomy, the host bootstrap child) used to re-read all 1,754 archives on its
# first history check: ~18 s of USB reads per process on the owner's Mac, on
# every restart. Verdicts are now persisted, keyed by each file's identity
# (size, mtime_ns, inode) and by the validator's own source, so a changed file
# or changed validation rules always re-validate. A file modified within the
# last few seconds is never persisted (coarse-timestamp safety).
_VERDICT_LOCK = threading.Lock()
_VERDICTS: Optional[dict] = None          # name -> (size, mtime_ns, ino, valid)
_VERDICTS_SIG: Optional[tuple] = None
_PENDING_VERDICTS: dict = {}
_VERDICT_QUIET_S = 2.0


@lru_cache(maxsize=1)
def _validator_id() -> str:
    import hashlib
    import data.bhavcopy_integrity as integrity

    try:
        return hashlib.sha256(Path(integrity.__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def _verdict_cache_path() -> Path:
    # Beside the archive directory, not inside it: writing it must not change
    # the directory identity that keys the archive listing cache.
    return _BHAV_DIR.with_name(_BHAV_DIR.name + ".validation.json")


def _read_verdict_file(path: Path) -> dict:
    import json

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("schema") != 1 or raw.get("validator") != _validator_id():
        return {}
    out = {}
    for name, row in dict(raw.get("entries") or {}).items():
        if isinstance(row, (list, tuple)) and len(row) == 4:
            out[str(name)] = (int(row[0]), int(row[1]), int(row[2]), bool(row[3]))
    return out


def _persisted_verdicts() -> dict:
    """Caller holds _VERDICT_LOCK. Reload when another process rewrote the file."""
    global _VERDICTS, _VERDICTS_SIG
    path = _verdict_cache_path()
    try:
        st = path.stat()
        sig = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        sig = (str(path), None)
    if _VERDICTS is None or _VERDICTS_SIG != sig:
        _VERDICTS = _read_verdict_file(path) if sig[1] is not None else {}
        _VERDICTS_SIG = sig
    return _VERDICTS


def _flush_verdicts(listed_names: set[str]) -> None:
    """Merge this process's new verdicts into the shared file (last writer wins)."""
    global _VERDICTS, _VERDICTS_SIG
    with _VERDICT_LOCK:
        if not _PENDING_VERDICTS:
            return
        path = _verdict_cache_path()
        merged = _read_verdict_file(path)
        merged.update(_PENDING_VERDICTS)
        merged = {k: v for k, v in merged.items() if k in listed_names}
        try:
            from core.atomic_io import atomic_write_json

            atomic_write_json(
                path,
                {"schema": 1, "validator": _validator_id(),
                 "entries": {k: list(v) for k, v in sorted(merged.items())}},
                indent=None,
            )
        except OSError:
            return
        _PENDING_VERDICTS.clear()
        _VERDICTS = merged
        try:
            st = path.stat()
            _VERDICTS_SIG = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            _VERDICTS_SIG = None


def _is_valid_archive(path: Path, day: date) -> bool:
    try:
        stat = path.stat()
    except OSError:
        return False
    identity = (int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ino))
    name = path.name
    with _VERDICT_LOCK:
        known = _PENDING_VERDICTS.get(name) or _persisted_verdicts().get(name)
    if known is not None and tuple(known[:3]) == identity:
        return bool(known[3])
    quiet = time.time() - stat.st_mtime > _VERDICT_QUIET_S
    try:
        # Racy-clean: a file rewritten within one coarse timestamp tick keeps its
        # (size, mtime) identity, so only a quiet file's verdict may be memoised.
        if quiet:
            valid = _validated_disk_file(str(path), day.isoformat(), stat.st_size, stat.st_mtime_ns)
        else:
            valid = validate_archive_path(str(path), day)[0]
    except OSError:
        return False
    if quiet:
        with _VERDICT_LOCK:
            _PENDING_VERDICTS[name] = (*identity, bool(valid))
    return valid


def _download_day(d: date, retries: int = 2, *, verified_special: bool = False) -> bool:
    """
    Fetch one bhavcopy to disk. 404 = holiday (no retry). Network errors
    retry with backoff so a flaky connection can't punch holes in history.
    """
    if not verified_special and not _is_session(d):
        return False
    path = _day_path(d)
    if path.exists():
        if _is_valid_archive(path, d):
            return True
        log.warning("bhav_existing_archive_invalid", day=str(d), path=str(path))
        return False
    from data import fixture_provenance
    if fixture_provenance.is_fixture_runtime():
        return False          # a fixture runtime never mixes in real archives
    import requests
    url = _URL.format(d=d.strftime("%d%m%Y"))
    from data.source_permissions import SourcePermissionBlocked, require
    try:
        require(url)                  # defence in depth: refuse here even without the egress guard
    except SourcePermissionBlocked as exc:
        log.warning("bhav_download_refused_by_source_permission", day=str(d), source=exc.source_id, status=exc.status)
        return False
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=12)
            if resp.status_code == 404:
                return False          # holiday/weekend — retrying won't help
            if resp.status_code == 200 and len(resp.content) >= 1000:
                valid, reason = validate_archive_bytes(resp.content, d)
                if not valid:
                    log.warning("bhav_download_session_rejected", day=str(d), reason=reason)
                    return False
                _BHAV_DIR.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".download.tmp")
                try:
                    tmp.write_bytes(resp.content)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
                return True
        except Exception as exc:
            if type(exc).__name__ == "EgressPermissionBlocked":
                return False      # automated collection not permitted: never retried, never substituted
            if attempt == retries:
                log.debug("bhav_download_failed", day=str(d), error=str(exc))
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    return False


ORDINARY_SERIES = ("EQ", "BE", "BZ")   # same contract as research.panel.fullpanel
#: symbol -> series of its latest official bar. History keeps BE/BZ sessions for
#: continuity; eligibility for new normal-market entries stays EQ only.
_SERIES_LAST: dict[str, str] = {}
#: {session iso: sha256 of the vendor CSV merged into THIS process's store} (25 Dec 2026, review N-M1). Staleness and
#: settlement confirmation are judged against what this store holds, never against eod_failover's shared applied.json,
#: which another process may have advanced while this store still holds provisional rows. Saved in the pickle.
_VENDOR_MERGED: dict[str, str] = {}


def _latest_series(allday: pd.DataFrame) -> dict[str, str]:
    if "series" not in allday.columns or allday.empty:
        return {}
    last = allday.sort_values("date", kind="mergesort").drop_duplicates("symbol", keep="last")
    return dict(zip(last["symbol"].astype(str), last["series"].astype(str)))


def _vendor_day_path(d: date) -> Optional[Path]:
    """An accepted permitted-source session (data.eod_failover) when no official archive exists.

    Only with the host setting QT_EOD_VENDOR_FAILOVER=1. The file lives in logs/bhav_vendor, never in the official
    directory, and its level (VENDOR_PROVISIONAL / VENDOR_FINAL) is reported by data.eod_failover.session_level."""
    from data import eod_failover as EF
    if not EF.vendor_enabled():
        return None
    return EF.vendor_day_file(_BHAV_DIR.parent, d)


def _vendor_candidates(candidates: list[date]) -> tuple[list[date], list[date]]:
    """(vendor days usable now, vendor days whose content changed since merged) — empty unless enabled."""
    from data import eod_failover as EF
    if not EF.vendor_enabled():
        return [], []
    days = EF.vendor_days(_BHAV_DIR.parent, candidates)
    stale = []
    for d in days:                                   # judged against THIS store's record (review N-M1), not applied.json
        p = EF.vendor_day_file(_BHAV_DIR.parent, d)
        if p is not None and _VENDOR_MERGED.get(d.isoformat()) != EF._csv_sha(p):
            stale.append(d)
    return days, sorted(stale)


def _read_day(d: date, *, ordinary: bool = True) -> Optional[pd.DataFrame]:
    """Parse one day's file → DataFrame[symbol, series, open, high, low, close, volume].

    ``ordinary`` keeps EQ, BE and BZ rows (EQ preferred if a symbol is listed twice) so a
    stock moved to trade-for-trade keeps continuous history; ``ordinary=False`` is EQ only.
    """
    path = _day_path(d)
    source = "official"
    if not path.exists():
        path = _vendor_day_path(d)
        source = "vendor"
        if path is None:
            return None
    try:
        import hashlib
        import io
        raw = path.read_bytes()                 # one read: the parsed bytes are the hashed bytes (review A-m1)
        # Some NSE archives aren't valid UTF-8 (stray high bytes) — a plain read
        # throws and we silently LOSE that trading day. latin-1 decodes every byte,
        # so retry with it before giving up (the columns we need are ASCII).
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str)
        except Exception:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="latin-1")
        df.columns = [c.strip().upper() for c in df.columns]
        if "QT_PROVENANCE" in df.columns:
            # In-band label of acceptance-fixture archives (no official archive has this column):
            # never parsed outside the authorised CI lane, marker file or not.
            from data import fixture_provenance
            if not fixture_provenance.authorized():
                log.warning("bhav_fixture_archive_refused", day=str(d))
                return None
        if "DATE1" not in df.columns:
            log.warning("bhav_source_date_missing", day=str(d))
            return None
        embedded_dates = {
            parse_archive_date(v) for v in df["DATE1"].astype(str).unique()
        }
        if embedded_dates != {d}:
            log.warning(
                "bhav_source_date_mismatch", day=str(d),
                embedded=sorted(str(x) for x in embedded_dates),
            )
            return None
        series = df["SERIES"].astype(str).str.strip().str.upper()
        allowed = ORDINARY_SERIES if ordinary else ("EQ",)
        df = df[series.isin(allowed)].assign(_rank=series.map({k: i for i, k in enumerate(ORDINARY_SERIES)}))
        df = (df.assign(_sym=df["SYMBOL"].str.strip().str.upper())
              .sort_values("_rank", kind="mergesort").drop_duplicates("_sym"))
        out = pd.DataFrame({
            "symbol": df["_sym"],
            "series": df["SERIES"].astype(str).str.strip().str.upper(),
            "open":   pd.to_numeric(df["OPEN_PRICE"], errors="coerce"),
            "high":   pd.to_numeric(df["HIGH_PRICE"], errors="coerce"),
            "low":    pd.to_numeric(df["LOW_PRICE"], errors="coerce"),
            "close":  pd.to_numeric(df["CLOSE_PRICE"], errors="coerce"),
            "volume": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce"),
        })
        # Delivery % — institutional accumulation footprint (buy-and-hold vs intraday)
        if "DELIV_PER" in df.columns:
            out["deliv_per"] = pd.to_numeric(
                df["DELIV_PER"].str.strip().replace("-", None), errors="coerce")
        out["date"] = pd.Timestamp(d)
        res = out.dropna(subset=["close"])
        res.attrs["qt_source"] = source
        res.attrs["qt_sha256"] = hashlib.sha256(raw).hexdigest() if source == "vendor" else None
        return res
    except Exception as exc:
        log.debug("bhav_parse_failed", day=str(d), error=str(exc))
        return None


def _trading_days_back(n_days: int) -> list[date]:
    """Candidate weekdays across a calendar horizon large enough for n_days sessions.

    The 1.55 safety factor is a *calendar-day* allowance for weekends and exchange
    holidays. Counting 1.55x weekdays accidentally requested about 775 downloads
    for a 500-session store, turning a cold bootstrap into a multi-year backfill.
    """
    target = max(1, int(n_days))
    horizon_days = max(target, int(target * 1.55))
    start = date.today()
    floor = start - timedelta(days=horizon_days - 1)
    holidays = _holidays()
    out, d = [], start
    while d >= floor:
        if _is_session(d, holidays):
            out.append(d)
        d -= timedelta(days=1)
    return out


def _save_pkl() -> None:
    """Persist the built store so restarts load in seconds, not minutes."""
    global _SAVE_PENDING
    try:
        import fcntl
        import pickle
        fd = _try_publish_lock(_PKL.parent / PUBLISH_LOCK)
        if fd is None:
            _SAVE_PENDING = True
            log.warning("bhav_pkl_save_deferred", reason="the store pickle is under repair")
            return
        try:
            with _lock:
                # Shallow copies under the lock: a concurrent append cannot add
                # or swap a frame half-way through serialisation.
                data = {"store": dict(_store), "last_day": _store_last_day,
                        "sessions": _store_sessions, "pending": dict(_pending),
                        "series_last": dict(_SERIES_LAST), "vendor_merged": dict(_VENDOR_MERGED)}
            tmp = _PKL.with_suffix(".pkl.tmp")
            with open(tmp, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(_PKL)                 # atomic — no half-written cache
            _SAVE_PENDING = False
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    except Exception as exc:
        log.debug("bhav_pkl_save_failed", error=str(exc))


def _load_pkl(*, remove_invalid: bool = True) -> bool:
    """Load the consolidated cache, optionally preserving an unreadable snapshot."""
    global _store, _store_last_day, _store_sessions, _pending
    try:
        import pickle
        if not _PKL.exists():
            return False
        with open(_PKL, "rb") as f:
            data = pickle.load(f)
        if not data.get("store"):
            return False
        # An old pickle may already contain a holiday bar fabricated from a
        # mismatched filename. Reject it; never declare that cache current.
        last_day = data.get("last_day")
        if not isinstance(last_day, date) or (
                last_day not in _dates_on_disk() and _vendor_day_path(last_day) is None):
            # The cached last session must be backed by an archive on disk: an official one, or (host setting
            # QT_EOD_VENDOR_FAILOVER=1) an accepted permitted-source session. Without the second case every
            # process start rejected the pickle and rebuilt 500 sessions from CSV whenever the latest was vendor.
            log.warning("bhav_cached_session_rejected", last_day=str(last_day))
            return False
        store, pending = data["store"], dict(data.get("pending") or {})
        resorted = _chronological(store) + _chronological(pending)
        with _lock:
            _store = store
            _store_last_day = data["last_day"]
            _store_sessions = int(data.get("sessions") or 0)
            _pending = pending
            _SERIES_LAST.clear()
            _SERIES_LAST.update(dict(data.get("series_last") or {}))   # legacy EQ-only pickle: empty
            _VENDOR_MERGED.clear()
            _VENDOR_MERGED.update(dict(data.get("vendor_merged") or {}))   # legacy pickle: empty -> vendor days re-merge
            _bump_revision_locked()
        if resorted:
            log.warning("bhav_store_resorted_on_load", frames=resorted)
        log.info("bhav_store_loaded_from_cache", symbols=len(_store),
                 sessions=_store_sessions, latest=str(_store_last_day))
        return True
    except Exception as exc:
        log.debug("bhav_pkl_load_failed", error=str(exc))
        if remove_invalid:
            try:
                _PKL.unlink()                 # corrupt cache — remove it
            except OSError:
                pass
        return False


def _chronological(frames: dict) -> int:
    """Re-sort, in place, any frame whose dates are out of order. Returns how many.

    A pickle saved before cycle 5 can hold frames where a late archive was
    appended after a live row (6 in production). Every reader slices bars by
    position, so an out-of-order frame hands a decision its FUTURE bars (GPT
    QT-01, cycle 6). The audit and the gated rebuild still see the pickle as
    saved; only the served copy is put in date order. Attributes (the live
    overlay marker) are kept.
    """
    fixed = 0
    for sym, df in list(frames.items()):
        try:
            if df is None or df.index.is_monotonic_increasing:
                continue
            attrs = dict(getattr(df, "attrs", {}) or {})
            out = df.sort_index(kind="stable")
            out.attrs.update(attrs)
            frames[sym] = out
            fixed += 1
        except Exception:
            continue
    return fixed


def _bump_revision_locked() -> None:
    global _store_revision
    _store_revision += 1


def _full_build(available: list[date]) -> int:
    global _store, _store_last_day, _store_sessions, _pending
    frames = []
    parsed_days = []
    for d in sorted(available):
        f = _read_day(d)
        if f is not None:
            frames.append(f)
            parsed_days.append(d)
    if not frames:
        return 0
    allday = pd.concat(frames, ignore_index=True)
    keep_cols = ["open", "high", "low", "close", "volume"]
    if "deliv_per" in allday.columns:
        keep_cols.append("deliv_per")
    new_series = _latest_series(allday)
    new_store: dict[str, pd.DataFrame] = {}
    new_pending: dict[str, pd.DataFrame] = {}
    for sym, g in allday.groupby("symbol"):
        g = g.sort_values("date").set_index("date")
        frame = g[[c for c in keep_cols if c in g.columns]]
        if len(g) >= 30:
            new_store[sym] = frame
        else:
            new_pending[sym] = frame
    merged = {d.isoformat(): f.attrs.get("qt_sha256") or "" for d, f in zip(parsed_days, frames)
              if f.attrs.get("qt_source") == "vendor"}   # vendor sessions this rebuild read, hashed from the parsed bytes
    with _lock:
        _store = new_store
        _pending = new_pending
        _store_last_day = max(parsed_days)
        _store_sessions = len(frames)
        _SERIES_LAST.clear()
        _SERIES_LAST.update(new_series)
        _VENDOR_MERGED.clear()
        _VENDOR_MERGED.update(merged)
        _bump_revision_locked()
    log.info("bhav_store_built", symbols=len(new_store), sessions=len(frames),
             latest=str(max(parsed_days)))
    _save_pkl()
    return len(new_store)


def _incremental_append(new_days: list[date]) -> None:
    """Append only the fresh sessions onto the loaded store."""
    global _store_last_day, _store_sessions
    parsed = [(d, f) for d in sorted(new_days)
              if (f := _read_day(d)) is not None]
    if not parsed:
        return
    frames = [f for _, f in parsed]
    allday = pd.concat(frames, ignore_index=True)
    appended = {d.isoformat() for d, _ in parsed}
    held_before = _store_dates()
    dropped = 0
    with _lock:
        # An archive is the authority for its own session. A symbol it does
        # not list has no official bar that day, so a row of that date can
        # only be a live intraday overlay: drop it before it is persisted as
        # history (GPT cross-review RS-02, 22 Nov 2026).
        for d, f in parsed:
            listed = set(f["symbol"].astype(str))
            ts = pd.Timestamp(d)
            for sym in list(_store):
                if sym in listed:
                    continue
                frame = _store[sym]
                if ts in frame.index:
                    kept = frame.drop(index=ts)
                    kept.attrs = {k: v for k, v in frame.attrs.items()
                                  if not (k == "quantterm_live_overlay_date" and str(v)[:10] == d.isoformat())}
                    _store[sym] = kept
                    dropped += 1
        for sym, g in allday.groupby("symbol"):
            g = g.sort_values("date").set_index("date")
            cols = [c for c in ("open", "high", "low", "close", "volume",
                                "deliv_per") if c in g.columns]
            old = _store.get(sym)
            if old is None and sym in _pending:
                old = _pending.pop(sym)
            if old is not None:
                merged = pd.concat([old, g[[c for c in cols if c in old.columns
                                            or c in g.columns]]])
                # A late archive (older than rows already held) must not leave
                # the history out of date order: readers take iloc[-1] as the
                # latest bar (store integrity audit 2026-11-22).
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                # concat drops attrs. Today's live row survives a merge of an
                # OLDER archive, and so must its marker, or the next quote and
                # the PIT readers would take it for official (verification QT-06).
                marker = str(getattr(old, "attrs", {}).get("quantterm_live_overlay_date") or "")[:10]
                if marker and marker not in appended:
                    merged.attrs["quantterm_live_overlay_date"] = marker
                _store[sym] = merged
            elif len(g) >= 1:
                _store[sym] = g[cols]
        newest = max(d for d, _ in parsed)
        if _store_last_day is None or newest >= _store_last_day:
            _SERIES_LAST.update(_latest_series(allday))
        _store_last_day = newest if _store_last_day is None else max(_store_last_day, newest)
        # a re-append of a session already held (a vendor day finalized) replaces its rows, never adds a session
        _store_sessions += sum(1 for d, _ in parsed if pd.Timestamp(d).value not in held_before)
        for d, f in parsed:                         # what THIS store now holds for each appended session
            if f.attrs.get("qt_source") == "vendor":
                _VENDOR_MERGED[d.isoformat()] = f.attrs.get("qt_sha256") or ""
            else:
                _VENDOR_MERGED.pop(d.isoformat(), None)   # official rows replaced the vendor rows (review A-M1)
        _bump_revision_locked()
    if dropped:
        log.warning("bhav_store_overlay_rows_dropped", rows=dropped,
                    reason="symbol absent from that session's official archive")
    log.info("bhav_store_appended", days=len(frames), latest=str(_store_last_day))
    _save_pkl()
    try:
        from data import eod_failover as EF
        if EF.vendor_enabled():
            EF.record_applied(_BHAV_DIR.parent, [d for d, _ in parsed])
    except Exception as exc:                       # never fails the append; the next build re-checks
        log.warning("bhav_vendor_applied_record_failed", error=str(exc)[:200])


def vendor_merged_sha(d) -> str | None:
    """sha256 of the vendor CSV this process's store merged for session ``d`` (None if official or not merged)."""
    key = d.isoformat() if hasattr(d, "isoformat") else str(d)[:10]
    with _lock:
        return _VENDOR_MERGED.get(key)


def _store_dates() -> set:
    """Every session date held by any served or pending frame, as Timestamp.value (ns) ints.

    A session held only by names below the build floor (pending) was merged
    too: counting it keeps a refresh from re-reading it and promoting them.
    """
    import numpy as np

    with _lock:
        indexes = [f.index for f in _store.values()] + [f.index for f in _pending.values()]
    if not indexes:
        return set()
    # as_unit("ns"): an index may be stored in us (pandas 3 default for
    # parsed dates); Timestamp.value is always ns.
    stamps = np.concatenate([pd.DatetimeIndex(idx).normalize().as_unit("ns").asi8 for idx in indexes])
    return set(np.unique(stamps).tolist())


class HistoryAcquisitionCancelled(RuntimeError):
    """Raised when a shutdown signal interrupts bhavcopy acquisition."""


def build_store(days: int = DEFAULT_DAYS, progress=None, should_stop=None) -> int:
    """
    Ensure the store covers ~`days` sessions (~2 years by default).
    Fast paths: in-memory → pickle cache → incremental append of new
    days only. Full CSV re-parse happens once, then never again.

    ``should_stop`` is an optional predicate polled between completed
    downloads. Without it this loop is uninterruptible: it submits every
    missing session up front and the executor's context manager then waits for
    all of them, so a Ctrl-C arriving mid-acquisition was deferred until
    hundreds of requests had finished. On cancellation the queued futures are
    dropped and HistoryAcquisitionCancelled is raised; whatever reached disk
    stays there, because a partial history is still a real history.
    """
    if _fixture_blocked():
        return 0
    candidates = _trading_days_back(days)

    # Download whatever is missing on disk, bounded concurrency
    missing = [d for d in candidates if not _is_valid_archive(_day_path(d), d)]
    if missing:
        log.info("bhav_download_start", missing=len(missing))
        done = 0
        cancelled = False
        pool = ThreadPoolExecutor(max_workers=6)
        try:
            futs = {pool.submit(_download_day, d): d for d in missing}
            for fut in as_completed(futs):
                done += 1
                if progress:
                    try:
                        progress(done, len(missing))
                    except Exception:
                        pass
                if should_stop is not None:
                    try:
                        stop_now = bool(should_stop())
                    except Exception:
                        stop_now = False
                    if stop_now:
                        cancelled = True
                        break
        finally:
            # cancel_futures drops everything still queued; at most max_workers
            # requests remain in flight and each carries its own timeout, so
            # shutdown stays bounded.
            pool.shutdown(wait=not cancelled, cancel_futures=True)
        if cancelled:
            log.info("bhav_download_cancelled", completed=done, requested=len(missing))
            raise HistoryAcquisitionCancelled(
                f"History acquisition cancelled after {done}/{len(missing)} sessions"
            )

    available = [d for d in candidates if _is_valid_archive(_day_path(d), d)]
    vendor, refreshed = _vendor_candidates([d for d in candidates if d not in set(available)])
    with _lock:
        held_vendor = set(_VENDOR_MERGED)
    superseded = [d for d in available if d.isoformat() in held_vendor]   # an official archive arrived (review A-M1)
    refreshed = sorted(set(refreshed) | set(superseded))
    available = sorted(set(available) | set(vendor))
    if len(available) < _MIN_DAYS:
        log.warning("bhav_insufficient_history", have=len(available))
        return 0
    newest = max(available)

    with _lock:
        have_store = bool(_store)
        last, sessions = _store_last_day, _store_sessions

    # Cold start → try the pickle cache before parsing 500 CSVs
    if not have_store and _load_pkl():
        with _lock:
            last, sessions = _store_last_day, _store_sessions
        have_store = True

    if have_store:
        deep_enough = sessions >= min(days, len(available)) * 0.9
        # A verified session inside this refresh window that NO served frame
        # holds was never merged: an archive that arrived after a newer one
        # (a missed-EOD catch-up). Merge it. Nothing else behind the
        # high-water date is re-read: a corrected archive, or history outside
        # the window, is adopted only by the gated rebuild
        # (product.bhav_store_rebuild), never silently by a refresh
        # (GPT ST-08; verification QT-01/QT-07).
        late = []
        if deep_enough and last:
            present = _store_dates()
            late = [d for d in available if d <= last and pd.Timestamp(d).value not in present]
        late = sorted(set(late) | set(refreshed))           # finalized vendor days replace provisional rows
        if last == newest and deep_enough and not late:
            if _SAVE_PENDING:
                _save_pkl()                   # a save the repair deferred
            with _lock:
                return len(_store)            # current — nothing to do
        if deep_enough and last and (late or last < newest):
            _incremental_append(sorted(set(late) | {d for d in available if d > last}))
            with _lock:
                return len(_store)
        # store too shallow (e.g. old 260-day cache, now want 500) → rebuild

    return _full_build(available)


@lru_cache(maxsize=16384)
def _archive_day_from_stem(stem: str) -> Optional[date]:
    from datetime import datetime as _dt
    try:
        return _dt.strptime(stem, "%d%m%Y").date()
    except ValueError:
        return None


_SESSION_LISTING_LOCK = threading.Lock()
_SESSION_LISTING: Optional[tuple[tuple, tuple[tuple[Path, date], ...]]] = None


def _session_archives_listed(holidays: set[str]) -> tuple[tuple[Path, date], ...]:
    """(path, session day) for every ``*.csv`` named like a session in the store dir.

    The listing and name parsing are cached by the directory's identity (inode,
    mtime_ns, size) and the holiday set: adding, removing or renaming an archive
    changes the directory mtime and forces a fresh listing. File *contents* are
    not trusted from this cache; ``_dates_on_disk`` still validates each file by
    its own stat identity. On the owner's Mac (1,754 archives on an external
    sparsebundle) the uncached listing cost ~0.3 s and Home called it 5 times.
    """
    global _SESSION_LISTING
    st = os.stat(_BHAV_DIR)
    key = (str(_BHAV_DIR), st.st_ino, st.st_mtime_ns, st.st_size, frozenset(holidays))
    with _SESSION_LISTING_LOCK:
        cached = _SESSION_LISTING
    if cached is not None and cached[0] == key:
        return cached[1]
    rows: list[tuple[Path, date]] = []
    with os.scandir(_BHAV_DIR) as entries:
        for entry in entries:
            name = entry.name
            if not name.endswith(".csv"):
                continue
            day = _archive_day_from_stem(name[: -len(".csv")])
            if day is not None and _is_session(day, holidays):
                rows.append((Path(entry.path), day))
    listing = tuple(rows)
    # Racy-clean guard: on filesystems with coarse timestamps (HFS+, exFAT) an
    # archive added within the same tick would not move the directory mtime.
    # Only trust a listing once its directory has been quiet for a while.
    if time.time() - st.st_mtime > _LISTING_QUIET_S:
        with _SESSION_LISTING_LOCK:
            _SESSION_LISTING = (key, listing)
    return listing


_LISTING_QUIET_S = 2.0


#: _dates_on_disk() stat()s every archive (~1,755) to re-validate it. It sits
#: behind official_history_freshness(), which /api/health, Home, the dashboard
#: and data-readiness call on every poll. On the owner's Mac the archives live
#: in an exFAT sparsebundle on a USB *spinning* disk; concurrent polls each
#: issuing ~1,755 metadata reads starved the API for minutes (2026-11-12,
#: /api/health > 120 s). Cache the validated result per directory identity for
#: a short TTL, single-flight. Downloads write a temp file and rename it, which
#: moves the directory mtime and invalidates the cache immediately.
_DATES_CACHE_TTL_S = 60.0
_DATES_CACHE: tuple | None = None
_DATES_CACHE_LOCK = threading.Lock()
_DATES_COMPUTE_LOCK = threading.Lock()


def _dates_on_disk() -> list[date]:
    """Trading dates for every valid bhavcopy CSV already present in the store dir."""
    global _DATES_CACHE
    try:
        holidays = _holidays()
        st = os.stat(_BHAV_DIR)
    except OSError:
        return []
    try:
        validator = _validator_id()
    except Exception:
        validator = ""
    # An in-place rewrite (no rename) is not visible in the directory identity;
    # it is re-validated once the TTL lapses rather than on every poll.
    key = (str(_BHAV_DIR), st.st_ino, st.st_mtime_ns, st.st_size, frozenset(holidays), validator)

    def _cached() -> list[date] | None:
        with _DATES_CACHE_LOCK:
            hit = _DATES_CACHE
        if hit is not None and hit[0] == key and time.monotonic() - hit[1] < _DATES_CACHE_TTL_S:
            return list(hit[2])
        return None

    got = _cached()
    if got is not None:
        return got
    with _DATES_COMPUTE_LOCK:
        got = _cached()  # another reader may have just computed it
        if got is not None:
            return got
        try:
            listed = _session_archives_listed(holidays)
        except OSError:
            return []
        days = sorted(day for path, day in listed if _is_valid_archive(path, day))
        if _PENDING_VERDICTS:
            _flush_verdicts({path.name for path, _day in listed})
        if time.time() - st.st_mtime > _LISTING_QUIET_S:
            with _DATES_CACHE_LOCK:
                _DATES_CACHE = (key, time.monotonic(), tuple(days))
        return days


def build_from_local() -> int:
    """Build the store from bhavcopy CSVs ALREADY on disk (user-supplied via the
    Historical Data Setup page), with NO network. Reuses the canonical parser/builder
    (`_full_build`) — this is a local-load entry point for the SAME store, not a parallel
    database. Returns the symbol count (0 if no usable files on disk)."""
    if _fixture_blocked():
        return 0
    available = _dates_on_disk()
    if not available:
        return 0
    return _full_build(available)


def _fixture_blocked() -> bool:
    """A runtime holding acceptance-fixture history, outside the authorised CI lane."""
    from data import fixture_provenance
    return fixture_provenance.is_fixture_runtime() and not fixture_provenance.authorized()


# ── Corporate-action adjustment, applied ON READ ─────────────────────────────
# The on-disk store stays RAW; adjustment happens here so there is no double-
# adjustment across rebuilds and an updated CA table needs no re-download. When
# no CA table exists (logs/ca_events.json absent) `_CA_EVENTS` is {} and
# get_ohlcv returns the raw frame — behaviour is byte-for-byte unchanged.
_CA_EVENTS: Optional[dict] = None      # None = not yet loaded; {} = none on file


def _ca_events() -> dict:
    global _CA_EVENTS
    if _CA_EVENTS is None:
        try:
            from data.corporate_actions import load_events
            _CA_EVENTS = load_events()
        except Exception:
            _CA_EVENTS = {}
    return _CA_EVENTS


def reload_corporate_actions() -> int:
    """Re-read the CA table from disk (after it is updated). Returns the number of
    symbols with at least one event. Cheap — adjustment is on read."""
    global _CA_EVENTS
    try:
        from data.corporate_actions import load_events
        _CA_EVENTS = load_events()
    except Exception:
        _CA_EVENTS = {}
    return len(_CA_EVENTS)


def get_ohlcv(symbol: str, *, tradable_only: bool = True) -> Optional[pd.DataFrame]:
    # tradable_only: a symbol whose latest official bar is not EQ (moved to BE/BZ) is not
    # a normal-market candidate; research passes False to read the continuous history.
    # .copy() must happen INSIDE the lock: nse_live.apply_live_to_store()
    # mutates today's row of this same DataFrame in place (df.loc[...] = )
    # under this same lock during market hours. Copying after releasing the
    # lock could race that in-place write mid-copy — a torn read of
    # today's live-overlaid bar (e.g. new close, stale volume).
    sym = symbol.upper()
    if _fixture_blocked():
        return None              # synthetic acceptance history outside its CI lane
    with _lock:
        df = _store.get(sym)
        df = df.copy() if df is not None else None
    if df is None:
        return None
    if tradable_only and _SERIES_LAST.get(sym, "EQ") != "EQ":
        return None
    events = _ca_events().get(sym)
    if events:
        try:
            from data.corporate_actions import adjust_frame
            # get_ohlcv already owns a private copy → adjust in place, no re-copy
            return adjust_frame(df, events, copy=False)
        except Exception:
            return df               # fail-open: raw beats a crash
    return df


def latest_two_eq_sessions():
    """Last two EQ bhavcopy days already on disk (newest, previous).

    Pulse/report movers use this instead of copying every in-memory OHLCV
    frame. Returns (today_df, prev_df, session_date) — any part may be None.
    """
    dates = _dates_on_disk()
    if len(dates) < 2:
        return None, None, None
    newest, prev = dates[-1], dates[-2]
    return _read_day(newest, ordinary=False), _read_day(prev, ordinary=False), newest


def store_symbols() -> list[str]:
    if _fixture_blocked():
        return []
    with _lock:
        return list(_store.keys())


def membership_rows() -> tuple[list[dict], dict]:
    """Official NSE EQ first/last session per symbol from the bhavcopy store.

    ``listed`` is the first session this process has on file, not an IPO date
    from before the archive. A name missing from the latest stored session is
    marked ``delisted`` the calendar day after its last bar. No invented rows.
    """
    if _fixture_blocked():
        return [], {"source": "acceptance_fixture", "blocked": "FIXTURE_OUTSIDE_CI"}
    if not _store:
        _load_pkl()
    with _lock:
        last_day = _store_last_day
        sessions = int(_store_sessions or 0)
        items: list[tuple[str, object, object]] = []
        for sym, df in _store.items():
            if df is None or len(df) == 0:
                continue
            items.append((str(sym).upper(), df.index.min(), df.index.max()))
    meta = {
        "last_day": last_day.isoformat() if hasattr(last_day, "isoformat") else (str(last_day) if last_day else ""),
        "sessions": sessions,
        "n_symbols": len(items),
    }
    if last_day is None or not items:
        return [], meta
    last_ts = pd.Timestamp(last_day).normalize()
    rows: list[dict] = []
    for sym, first, last in items:
        rec = {
            "symbol": sym,
            "listed": pd.Timestamp(first).date().isoformat(),
            "source": "official_nse_bhavcopy",
        }
        last_bar = pd.Timestamp(last).normalize()
        if last_bar < last_ts:
            rec["delisted"] = (last_bar + pd.Timedelta(days=1)).date().isoformat()
        rows.append(rec)
    rows.sort(key=lambda r: r["symbol"])
    meta["n_symbols"] = len(rows)
    return rows, meta


def reset_in_memory_store() -> None:
    """Clear the process-local symbol map (tests and worker isolation)."""
    global _store, _store_last_day, _store_sessions, _pending
    with _lock:
        _store = {}
        _pending = {}
        _store_last_day = None
        _store_sessions = 0
        _bump_revision_locked()


def is_ready() -> bool:
    if _fixture_blocked():
        return False
    with _lock:
        return len(_store) > 0
