"""Cross-process runtime access to the canonical NSE bhavcopy store.

``data.bhavcopy_store`` keeps an in-memory symbol map for speed and persists the
same map to ``logs/bhav/store_cache.pkl``. QuantTerm runs the autonomy supervisor
and FastAPI bridge in separate processes, so every reader must load that persisted
cache before treating the store as unavailable.

This module does not create a second database and never fetches live data. It only
loads the canonical persisted cache, optionally rebuilding it from already-downloaded
CSV files when explicitly requested by a worker.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import threading
from typing import Any


_CACHE_RELOAD_LOCK = threading.Lock()
_LAST_CACHE_RELOAD_ATTEMPT: tuple[Any, ...] | None = None


def _store_module():
    from data import bhavcopy_store as store
    return store


def _cache_signature(path: Path) -> tuple[int, int, int] | None:
    """Cheap identity for the persisted pickle currently visible on disk."""
    try:
        stat = path.stat()
        return (int(stat.st_mtime_ns), int(stat.st_size), int(stat.st_ino))
    except Exception:
        return None


def _sync_persisted_cache(store) -> None:
    """Reload a newer persisted cache at most once per unchanged cache file.

    Raw CSVs can appear before another process has finished rebuilding/writing the
    canonical pickle. Comparing only ``csv_latest > memory_latest`` therefore used
    to reload the same large pickle on every health poll. Remember the exact cache
    file identity attempted for a given memory/disk date pair: a failed-to-advance
    reload is suppressed until the atomic pickle file actually changes.
    """
    global _LAST_CACHE_RELOAD_ATTEMPT

    with _CACHE_RELOAD_LOCK:
        with store._lock:
            empty = not bool(store._store)
            memory_latest = store._store_last_day

        if empty:
            store._load_pkl()
            return

        dates = store._dates_on_disk()
        disk_latest = dates[-1] if dates else None
        if disk_latest is None or (
            isinstance(memory_latest, date) and disk_latest <= memory_latest
        ):
            return

        attempt = (memory_latest, disk_latest, _cache_signature(store._PKL))
        if attempt == _LAST_CACHE_RELOAD_ATTEMPT:
            return

        # Mark before loading. _load_pkl() is fail-safe and may legitimately leave
        # memory on the older completed session; repeated requests must not spin on
        # that same unchanged pickle. An atomic rewrite changes the signature and
        # permits the next coherence reload immediately.
        _LAST_CACHE_RELOAD_ATTEMPT = attempt
        store._load_pkl()


def _snapshot(store) -> dict[str, Any]:
    with store._lock:
        symbols = len(store._store)
        sessions = int(store._store_sessions or 0)
        latest = store._store_last_day
    dates = store._dates_on_disk()
    # Accepted permitted-source sessions (data.eod_failover, host setting QT_EOD_VENDOR_FAILOVER=1) are history
    # too, each with its own level; official archives always win for their own session.
    vendor: dict = {}
    try:
        from data import eod_failover as EF
        if EF.vendor_enabled():
            vendor = EF.accepted_vendor_sessions(store._BHAV_DIR.parent)
    except Exception:
        vendor = {}
    all_dates = sorted(set(dates) | set(vendor))
    # Existing processes may hold a poisoned pickle in memory. Cross-check
    # its advertised last session with *validated* CSV dates, rather than
    # marking stale/holiday data as READY until a restart.
    invalid_session = False
    if isinstance(latest, date):
        from research.intelligence.data.nse_calendar import is_session, load_holidays
        invalid_session = (
            not is_session(latest, load_holidays())
            or not all_dates
            or latest > all_dates[-1]
        )
    from data import fixture_provenance
    prov = fixture_provenance.state()
    integrity = "INVALID" if invalid_session else "OK"
    if prov["blocked"]:
        # Synthetic acceptance history outside its authorised CI lane is never
        # usable: not ready, whatever its size or dates.
        integrity = fixture_provenance.OUTSIDE_CI
    return {
        "ready": symbols > 0 and not invalid_session and not prov["blocked"],
        "session_integrity": integrity,
        "provenance": prov["provenance"],
        "provenance_label": prov.get("label", ""),
        "symbols": symbols,
        "sessions": sessions,
        "latest_date": latest.isoformat() if isinstance(latest, date) else str(latest or ""),
        "csv_files": len(dates),
        "csv_latest_date": dates[-1].isoformat() if dates else "",
        "vendor_latest_date": max(vendor).isoformat() if vendor else "",
        "vendor_sessions": {d.isoformat(): lvl for d, lvl in sorted(vendor.items())},
        "latest_level": (vendor.get(latest, "OFFICIAL") if isinstance(latest, date) else "MISSING"),
        "confirmed": (vendor.get(latest, "OFFICIAL") in ("OFFICIAL", "VENDOR_FINAL")) if isinstance(latest, date) else False,
        "cache_exists": bool(store._PKL.exists()),
        "cache_path": str(store._PKL),
        "bhavcopy_dir": str(store._BHAV_DIR),
        "minimum_sessions": int(store._MIN_DAYS),
        "source": "acceptance_fixture" if prov["fixture"] else "official_nse_bhavcopy",
    }


def status(*, load_cache: bool = False) -> dict[str, Any]:
    """Return canonical history readiness without network access.

    ``load_cache=True`` keeps this process coherent with the persisted canonical
    cache. It loads ``store_cache.pkl`` when memory is empty and reloads when a
    newer raw session exists, but never reloads the same unchanged pickle in a
    tight loop while another process is still publishing that session.
    """
    store = _store_module()
    if load_cache:
        _sync_persisted_cache(store)
    return _snapshot(store)


def ensure_loaded(*, rebuild_from_local: bool = False) -> dict[str, Any]:
    """Load the persisted canonical cache into the current process.

    When ``rebuild_from_local`` is true, a worker may rebuild the same cache from
    CSV files already present under ``logs/bhav``. No network call occurs here.
    """
    store = _store_module()
    current = status(load_cache=True)
    if current["ready"] or not rebuild_from_local:
        return current
    if current["csv_files"] >= int(current["minimum_sessions"]):
        store.build_from_local()
    return status(load_cache=False)


def get_ohlcv(symbol: str):
    """Return canonical OHLCV after lazily loading the persisted cache."""
    ensure_loaded(rebuild_from_local=False)
    return _store_module().get_ohlcv(symbol)


def expected_latest_completed_session(
    *,
    now: datetime | None = None,
    holidays: set | None = None,
) -> date:
    """Most recent completed-and-published NSE session.

    Uses the existing exchange calendar: weekends and holidays walk back, and
    today's file is required only after the official publication cutoff.
    """
    from research.intelligence.data.nse_calendar import latest_required_session, load_holidays, _now_ist

    clock = now or _now_ist()
    hols = holidays if holidays is not None else load_holidays()
    return latest_required_session(clock, hols)


def official_history_freshness(
    history: dict[str, Any] | None = None,
    *,
    now: datetime | None = None,
    holidays: set | None = None,
    load_cache: bool = True,
    require_store: bool = True,
) -> dict[str, Any]:
    """Compare official bhavcopy ``latest_date`` to the expected completed session.

    A large store that ends on an old session is stale. Missing dates stay
    missing — this never invents bars.

    ``require_store=True`` (scan/ops default) fails closed until the in-memory
    pickle is loaded. ``require_store=False`` is the DATA-lane date check: an
    official CSV session on disk can be current even if this process has not
    unpickled ``store_cache.pkl``.
    """
    from research.intelligence.data.nse_calendar import (
        is_session, load_holidays, publication_window, sessions_gap,
    )

    current = dict(history) if history is not None else status(load_cache=load_cache)
    hols = holidays if holidays is not None else load_holidays()
    window = publication_window(now, hols)
    completed = window["completed_session"]
    minimum_required = window["minimum_required_official_session"]
    expected = completed
    latest_raw = str(current.get("latest_date") or current.get("csv_latest_date") or "")[:10]
    if not require_store:
        # The date check reads the validated archives on disk. A process that
        # unpickled the store earlier keeps an older in-memory latest_date
        # until something reloads it; preferring that hid a session another
        # process had already fetched. On the owner's Mac (2026-11-15) the API
        # reported Friday's archive as "publishing" for good, although the
        # missed-EOD catch-up had it on disk at 21:09.
        csv_raw = str(current.get("csv_latest_date") or "")[:10]
        if csv_raw > latest_raw:
            latest_raw = csv_raw
        vendor_raw = str(current.get("vendor_latest_date") or "")[:10]
        if vendor_raw > latest_raw:
            latest_raw = vendor_raw
    try:
        latest = date.fromisoformat(latest_raw) if latest_raw else None
    except ValueError:
        latest = None
    sessions = int(current.get("sessions", 0) or 0)
    ready = bool(current.get("ready"))
    stale_sessions = sessions_gap(latest, completed, hols) if latest is not None else None
    try:
        from research.intelligence.data.nse_calendar import _now_ist
        today = (now or _now_ist()).date()
    except Exception:
        today = completed

    # Four truths, deliberately not collapsed into one boolean:
    #   current           -- we hold the latest CLOSED session. Never true just
    #                        because a clock crossed the publication cutoff.
    #   usable_for_scan   -- we hold everything that is MANDATORY right now.
    #   publication_pending -- the completed session's archive has not landed,
    #                        and is not yet mandatory.
    #   stale             -- something mandatory is missing. Fail closed.
    publication_pending = False
    store_gate = bool(require_store)
    if store_gate and not ready:
        reason_code, current_ok, usable = "HISTORY_NOT_READY", False, False
    elif store_gate and sessions < 60:
        reason_code, current_ok, usable = "HISTORY_TOO_SHALLOW", False, False
    elif not store_gate and latest is None and not ready:
        reason_code, current_ok, usable = "HISTORY_NOT_READY", False, False
    elif not store_gate and ready and sessions < 60:
        reason_code, current_ok, usable = "HISTORY_TOO_SHALLOW", False, False
    elif latest is None:
        reason_code, current_ok, usable = "HISTORY_DATE_MISSING", False, False
    elif latest > today:
        reason_code, current_ok, usable = "HISTORY_FUTURE_DATED", False, False
    elif not is_session(latest, hols):
        reason_code, current_ok, usable = "HISTORY_NON_SESSION_DATE", False, False
    elif latest >= completed:
        reason_code, current_ok, usable = "HISTORY_CURRENT", True, True
    elif latest >= minimum_required:
        reason_code, current_ok, usable = "HISTORY_PUBLICATION_PENDING", False, True
        publication_pending = True
    else:
        reason_code, current_ok, usable = "HISTORY_STALE", False, False
    return {
        **current,
        "current": current_ok,
        "usable_for_scan": usable,
        "publication_pending": publication_pending,
        "expected_latest_completed_session": expected.isoformat(),
        "completed_session": completed.isoformat(),
        "minimum_required_official_session": minimum_required.isoformat(),
        "publication_deadline": window["publication_deadline"].isoformat(),
        "in_publication_grace": bool(window["in_publication_grace"]),
        "available_session": latest.isoformat() if latest is not None else latest_raw,
        "stale_sessions": 0 if current_ok else (stale_sessions if stale_sessions is not None else None),
        "reason_code": reason_code,
        # dual-stage EOD (20 Dec 2026): the available session's level; new paper entries need confirmed=True
        "level": (dict(current.get("vendor_sessions") or {}).get(latest.isoformat(), "OFFICIAL")
                  if latest is not None else "MISSING"),
        "confirmed": (dict(current.get("vendor_sessions") or {}).get(latest.isoformat(), "OFFICIAL")
                      in ("OFFICIAL", "VENDOR_FINAL")) if latest is not None else False,
        "store_loaded": ready,
        "history": current,
    }
