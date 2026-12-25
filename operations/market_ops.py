"""Dedicated market-operations worker for QuantTerm.

User-requested scans and market-data jobs run here, independently of PAPER autonomy.
The worker has isolated lanes so a news refresh or paper cycle cannot delay a market
scan. Every operation writes durable progress to SQLite and visible console output.

At startup the worker also inspects persisted product state and queues only the work
that is missing or stale. This makes the terminal self-preparing without creating a
second data source or hiding provider failures.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import signal
import threading
import time
import traceback
from typing import Any

import sqlite3

from data.bhavcopy_store import HistoryAcquisitionCancelled
from operations.store import BLOCKED, CANCELLED, FAILED, PENDING, SUCCEEDED, OperationStore
from core.runtime_paths import logs_dir, logs_path

MARKET_SCAN = "MARKET_SCAN"
LONG_TERM_SCAN = "LONG_TERM_SCAN"
LONG_TERM_REFRESH = "LONG_TERM_REFRESH"
NEWS_REFRESH = "NEWS_REFRESH"
FNO_REFRESH = "FNO_REFRESH"
DATA_PREPARE = "DATA_PREPARE"
DUE_DILIGENCE_ACQUIRE = "DUE_DILIGENCE_ACQUIRE"
MARKET_REPORT = "MARKET_REPORT"
US_MARKET_SCAN = "US_MARKET_SCAN"
DUE_DILIGENCE_DEADLINE_S = 12 * 60
DUE_DILIGENCE_SYMBOL_S = 90.0
PIPELINE_SNAPSHOT_EVERY_S = 45.0

LANES = {
    MARKET_SCAN: "market_scan",
    LONG_TERM_SCAN: "long_term",
    LONG_TERM_REFRESH: "long_term",
    NEWS_REFRESH: "news",
    MARKET_REPORT: "news",
    FNO_REFRESH: "fno",
    DATA_PREPARE: "data",
    DUE_DILIGENCE_ACQUIRE: "due_diligence",
    US_MARKET_SCAN: "us_market",
}
EXPECTED_LANES = tuple(sorted(set(LANES.values())))

ROOT = Path(__file__).resolve().parents[1]
OPS_ROOT = logs_dir() / "market_ops"
RUNTIME_PATH = OPS_ROOT / "runtime.json"
LOCK_PATH = OPS_ROOT / "worker.lock"
RSS_PATH = OPS_ROOT / "rss.jsonl"
_RSS_SAMPLE_EVERY_S = 30.0
#: Liveness cadence. The heartbeat thread does nothing but publish this, so the
#: age of heartbeat_epoch measures whether the worker process is alive -- never
#: whether SQLite happens to be busy.
HEARTBEAT_EVERY_S = 2.0
#: Store maintenance runs on its own thread at its own pace. It may block for as
#: long as the database makes it block; that is a database fact, not a liveness
#: fact.
MAINTENANCE_EVERY_S = 5.0
#: Maintenance is only called degraded once it has been failing for this long.
#: One busy-timeout does not mean the operation store is unhealthy.
MAINTENANCE_DEGRADED_AFTER_S = 120.0
_RSS_KEEP_LINES = 2000

NEWS_FRESH_S = 20 * 60
FNO_FRESH_S = 24 * 60 * 60
SCAN_FRESH_S = 6 * 60 * 60
LONG_TERM_FRESH_S = 3 * 24 * 60 * 60
DUE_DILIGENCE_FRESH_S = 24 * 60 * 60
HISTORY_DAYS = 500
HISTORY_WAIT_POLL_S = 1.0
HISTORY_WAIT_MAX_S = 30 * 60
_LANE_IDLE_S = {
    "market_scan": 0.05,
    "long_term": 0.25,
    "data": 0.25,
    "news": 0.5,
    "due_diligence": 0.5,
    "us_market": 0.25,
}
_DEFAULT_IDLE_S = 0.5


# Owner directive 25 Dec 2026: new F&O entries stay BLOCKED (forensics: 22 closed trades -Rs 160,695, no direction
# skill, rule set REJECTED). Fail-closed: only QT_FNO_NEW_ENTRIES=1 re-enables them. Open positions are still
# managed and exited every cycle (stops, targets, max-hold, expiry) — only NEW option risk is refused.
def fno_new_entries_enabled() -> bool:
    return str(os.environ.get("QT_FNO_NEW_ENTRIES", "")).strip() == "1"


class OperationBlocked(RuntimeError):
    def __init__(self, message: str, *, code: str = "BLOCKED", result: dict | None = None):
        super().__init__(message)
        self.code = code
        self.result = result or {}


class SingleWorkerLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = None

    def acquire(self) -> bool:
        try:
            import fcntl
            self._handle = self.path.open("w")
            try:
                fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._handle.close()
                self._handle = None
                return False
            self._handle.write(str(os.getpid()))
            self._handle.flush()
            return True
        except Exception:
            return False

    def release(self) -> None:
        try:
            if self._handle is not None:
                import fcntl
                fcntl.flock(self._handle, fcntl.LOCK_UN)
                self._handle.close()
            self.path.unlink(missing_ok=True)
        except Exception:
            pass


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _process_rss_mb(pid: int | None = None) -> float | None:
    """Resident set size in megabytes from /proc. None if unavailable."""
    try:
        status = Path(f"/proc/{int(pid or os.getpid())}/status").read_text(encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            try:
                return round(int(parts[1]) / 1024.0, 1)
            except (IndexError, ValueError):
                return None
    return None


def _append_rss_sample(rss_mb: float | None) -> None:
    if rss_mb is None:
        return
    RSS_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.time(),
        "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": os.getpid(),
        "rss_mb": rss_mb,
    }
    with RSS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    try:
        text = RSS_PATH.read_text(encoding="utf-8")
        lines = text.splitlines()
        if len(lines) > _RSS_KEEP_LINES:
            RSS_PATH.write_text("\n".join(lines[-_RSS_KEEP_LINES:]) + "\n", encoding="utf-8")
    except OSError:
        pass


def _emit(kind: str, message: str) -> None:
    from core.market_clock import console_stamp

    print(f"[{console_stamp()}] MARKET OPS {kind:<9} {message}", flush=True)


def _operation_log_summary(result: dict[str, Any]) -> str:
    """Log bounded completion facts; full scan/evidence remains in operation store."""
    if not isinstance(result, dict):
        return "result=unavailable"
    payload = result.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    parts = []
    for name, value in (
        ("status", result.get("status")),
        ("records", result.get("records")),
        ("scanned", payload.get("scanned")),
        ("qualified", payload.get("qualified_rows")),
        ("as_of_session", result.get("as_of_session")),
        ("source_snapshot_id", result.get("source_snapshot_id")),
    ):
        if isinstance(value, (int, float, bool)) or (isinstance(value, str) and value):
            parts.append(f"{name}={str(value)[:80]}")
    return " ".join(parts) if parts else "result=persisted"


def _operation_result(report: Any) -> dict[str, Any]:
    if hasattr(report, "as_dict"):
        return dict(report.as_dict())
    if isinstance(report, dict):
        return dict(report)
    return {"value": str(report)}


def _stale(path: Path, max_age_s: float, *, now: float | None = None) -> bool:
    if not path.exists():
        return True
    try:
        age = float(now if now is not None else time.time()) - path.stat().st_mtime
        return age < 0 or age > float(max_age_s)
    except Exception:
        return True


def _write_instrument_cache(rows: list[dict[str, Any]]) -> Path:
    path = logs_dir() / "instruments_cache.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({str(key) for row in rows for key in row})
    from core.atomic_io import atomic_write_with

    def _fill(handle) -> None:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

    atomic_write_with(path, _fill, newline="")
    return path


def _persist_fno_report(report) -> Path:
    path = logs_dir() / "product" / "fno_universe.json"
    payload = {
        "generated_at": time.time(),
        "source": report.source,
        "total_instrument_rows": report.total_instrument_rows,
        "total_future_contracts": report.total_future_contracts,
        "index_future_contracts": report.index_future_contracts,
        "unique_stock_underlyings": report.unique_stock_underlyings,
        "mapped_underlyings": report.mapped_underlyings,
        "underlyings": [item.__dict__ for item in report.underlyings],
        "exclusions": [item.__dict__ for item in report.exclusions],
    }
    _atomic_json(path, payload)
    return path


def _persist_fo_directional(payload: dict[str, Any]) -> Path:
    path = logs_dir() / "product" / "fo_directional.json"
    body = dict(payload or {})
    body.setdefault("generated_at", time.time())
    _atomic_json(path, body)
    return path


class MarketOperationsWorker:
    def __init__(self, store: OperationStore | None = None) -> None:
        self.store = store or OperationStore(OPS_ROOT / "jobs.db")
        self.stop_event = threading.Event()
        self.lock = SingleWorkerLock(LOCK_PATH)
        self._active_lock = threading.Lock()
        self._active: dict[str, dict[str, Any]] = {}
        self._threads: list[threading.Thread] = []
        self._lane_threads: dict[str, threading.Thread] = {}
        self._lane_threads_started = False
        self._history_lock = threading.Lock()
        self._last_rss_sample = 0.0
        self._last_pipeline_snapshot = 0.0
        # Operational (database) health, published alongside liveness but never
        # gating it. Start optimistic: a worker that has not yet run a pass has
        # not yet failed one.
        self._maint_lock = threading.Lock()
        self._maint_last_ok = time.time()
        self._maint_last_error = ""
        self._maint_in_flight = False
        self._maint_started_at = 0.0

    def _set_active(self, lane: str, operation: dict[str, Any] | None) -> None:
        with self._active_lock:
            if operation:
                self._active[lane] = {
                    "operation_id": operation.get("operation_id"),
                    "kind": operation.get("kind"),
                    "started_at": operation.get("started_at") or time.time(),
                    "attempt": operation.get("attempt"),
                }
            else:
                self._active.pop(lane, None)

    def _runtime_payload(self, *, running: bool) -> dict[str, Any]:
        with self._active_lock:
            active = {lane: dict(value) for lane, value in self._active.items()}
        rss_mb = _process_rss_mb()
        fd_count = None
        try:
            from product.process_resources import count_open_fds

            fd_count = count_open_fds(os.getpid())
        except Exception:
            fd_count = None
        lane_thread_map = getattr(self, "_lane_threads", {})
        lane_threads = {
            lane: bool(thread and thread.is_alive())
            for lane in EXPECTED_LANES
            for thread in [lane_thread_map.get(lane)]
        }
        return {
            "process_running": bool(running),
            "worker_pid": os.getpid(),
            "heartbeat_epoch": time.time(),
            "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "lanes": list(EXPECTED_LANES),
            "lane_threads_started": bool(getattr(self, "_lane_threads_started", False)),
            "lane_threads": lane_threads,
            "active": active,
            "rss_mb": rss_mb,
            "fd_count": fd_count,
            **self._maintenance_snapshot(),
        }

    def _maintenance_snapshot(self) -> dict[str, Any]:
        """Operational health, reported separately from liveness.

        A pass still running is slow, not broken, so it is never reported as a
        failure. Only sustained failure -- nothing succeeding for
        MAINTENANCE_DEGRADED_AFTER_S -- marks the store degraded.
        """
        with self._maint_lock:
            last_ok = self._maint_last_ok
            error = self._maint_last_error
            in_flight = self._maint_in_flight
            started = self._maint_started_at
        now = time.time()
        degraded = bool(error) and (now - last_ok) > MAINTENANCE_DEGRADED_AFTER_S
        return {
            "maintenance_ok": not degraded,
            "maintenance_last_ok_epoch": last_ok,
            "maintenance_last_error": error,
            "maintenance_in_flight": bool(in_flight),
            "maintenance_in_flight_for_s": round(now - started, 3) if in_flight else 0.0,
        }

    def _heartbeat_loop(self) -> None:
        """Publish liveness, and nothing else.

        This loop must never touch the operation store, the filesystem beyond
        one atomic write, or anything else that can block on a busy database.
        It used to run recover_dead_running/recover_stale_running first, so a
        legitimately contended SQLite file aged the heartbeat past the
        supervisor's threshold and a live worker -- same pid, same start count,
        still scanning -- was reported unhealthy.
        """
        while not self.stop_event.wait(HEARTBEAT_EVERY_S):
            try:
                _atomic_json(RUNTIME_PATH, self._runtime_payload(running=True))
            except Exception:
                # A transient write failure must not kill the liveness thread;
                # the next beat is two seconds away.
                pass

    def _maintenance_loop(self) -> None:
        """Store upkeep, on its own thread and its own clock."""
        while not self.stop_event.wait(MAINTENANCE_EVERY_S):
            self._run_maintenance_pass()

    def _run_maintenance_pass(self) -> None:
        with self._maint_lock:
            self._maint_in_flight = True
            self._maint_started_at = time.time()
        errors: list[str] = []

        def _attempt(label: str, fn) -> None:
            try:
                fn()
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}")

        try:
            _attempt("recover_dead_running",
                     lambda: self.store.recover_dead_running(keep_pid=os.getpid()))
            _attempt("recover_stale_running", self.store.recover_stale_running)
            now = time.time()
            if now - self._last_pipeline_snapshot >= PIPELINE_SNAPSHOT_EVERY_S:
                self._last_pipeline_snapshot = now

                def _snapshot() -> None:
                    from product.desk_pipeline import refresh_desk_pipeline_snapshot

                    refresh_desk_pipeline_snapshot(self.store)

                _attempt("desk_pipeline_snapshot", _snapshot)
            if now - self._last_rss_sample >= _RSS_SAMPLE_EVERY_S:
                self._last_rss_sample = now
                try:
                    _append_rss_sample(_process_rss_mb())
                except Exception:
                    pass          # sampling is telemetry, not store health
        finally:
            with self._maint_lock:
                self._maint_in_flight = False
                self._maint_last_error = "; ".join(errors)[:300]
                if not errors:
                    self._maint_last_ok = time.time()

    def _progress(self, operation_id: str, stage: str, message: str,
                  current: int | None = None, total: int | None = None) -> None:
        self.store.progress(
            operation_id,
            stage=stage,
            message=message,
            current=current,
            total=total,
        )
        if total and current is not None:
            pct = (current / total) * 100 if total else 0
            _emit("PROGRESS", f"{operation_id[:8]} · {stage} · {current}/{total} ({pct:.0f}%) · {message}")
        else:
            _emit("PROGRESS", f"{operation_id[:8]} · {stage} · {message}")

    def _history_ready(self, snapshot: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        """Can we scan? That is usable_for_scan, NOT exact currency.

        Between a session's close and the next session's pre-open deadline the
        completed session's bhavcopy may not exist yet. Holding the previous
        official session is enough to scan during that window; demanding exact
        currency paralysed the desk every evening at 18:00 IST.
        """
        from data.bhavcopy_runtime import official_history_freshness

        freshness = official_history_freshness(snapshot, load_cache=True)
        return bool(freshness.get("usable_for_scan")), freshness

    def _ensure_history(self, operation_id: str, *, days: int = HISTORY_DAYS,
                        blocking: bool = True) -> dict[str, Any]:
        from data.bhavcopy_runtime import status as history_status
        try:
            current = history_status(load_cache=True)
            ready, freshness = self._history_ready(current)
            if ready:
                self._progress(
                    operation_id,
                    "HISTORY_READY",
                    f"Official history ready · {current.get('sessions', 0)} sessions · "
                    f"{freshness.get('available_session') or current.get('latest_date') or 'unknown'} session",
                    current=0,
                    total=0,
                )
                return {**current, **{k: freshness[k] for k in (
                    "current", "expected_latest_completed_session", "available_session",
                    "stale_sessions", "reason_code",
                ) if k in freshness}}
            if not blocking:
                self._progress(
                    operation_id,
                    "HISTORY_STALE",
                    "Official history is not current — scan must wait for DATA_PREPARE",
                    current=0,
                    total=0,
                )
                raise OperationBlocked(
                    "Official NSE history is not current enough to scan",
                    code=str(freshness.get("reason_code") or "HISTORY_STALE"),
                    result=freshness,
                )
        except OperationBlocked:
            raise
        except Exception:
            current = {}
            if not blocking:
                raise OperationBlocked(
                    "Official NSE history could not be read",
                    code="HISTORY_NOT_READY",
                    result=current,
                )
        acquired = self._history_lock.acquire(timeout=0)
        if not acquired:
            self._progress(
                operation_id,
                "WAITING_FOR_HISTORY",
                "Waiting for the official price download already in progress",
            )
            self._history_lock.acquire()
        try:
            current = history_status(load_cache=True)
            ready, freshness = self._history_ready(current)
            if ready:
                self._progress(
                    operation_id,
                    "HISTORY_READY",
                    f"Official history ready · {current.get('sessions', 0)} sessions · "
                    f"{freshness.get('available_session') or current.get('latest_date') or 'unknown'} session",
                    current=0,
                    total=0,
                )
                return {**current, **{k: freshness[k] for k in (
                    "current", "expected_latest_completed_session", "available_session",
                    "stale_sessions", "reason_code",
                ) if k in freshness}}
            stale_note = ""
            if freshness.get("reason_code") == "HISTORY_STALE":
                stale_note = (
                    f" — latest {freshness.get('available_session') or 'unknown'} "
                    f"behind expected {freshness.get('expected_latest_completed_session')}"
                )
            self._progress(
                operation_id,
                "PREPARING_HISTORY",
                f"Preparing {days}-session official NSE history — not scanning stocks yet{stale_note}",
                current=0,
                total=0,
            )
            from data.bhavcopy_store import build_store

            def progress(current_count: int, total: int) -> None:
                # Days on disk, never stock counts. The desk ETA only uses SCANNING.
                self._progress(
                    operation_id,
                    "PREPARING_HISTORY",
                    f"Downloading official NSE bhavcopy · {int(current_count)}/{int(total)} sessions",
                    current=0,
                    total=0,
                )

            # Shutdown must not wait out a full history acquisition.
            build_store(days=days, progress=progress, should_stop=self.stop_event.is_set)
            current = history_status(load_cache=True)
            ready, freshness = self._history_ready(current)
            if not current.get("ready"):
                raise OperationBlocked(
                    "Official NSE bhavcopy history could not be prepared",
                    code="BHAVCOPY_NOT_READY",
                    result=freshness or current,
                )
            if not ready:
                raise OperationBlocked(
                    "Official NSE history is still behind the latest completed session",
                    code=str(freshness.get("reason_code") or "HISTORY_STALE"),
                    result=freshness,
                )
            return {**current, **{k: freshness[k] for k in (
                "current", "expected_latest_completed_session", "available_session",
                "stale_sessions", "reason_code",
            ) if k in freshness}}
        finally:
            self._history_lock.release()

    def _require_current_history(self, operation: dict[str, Any]) -> dict[str, Any]:
        """Execution-boundary freshness guard for MARKET_SCAN.

        A persisted or priority-jumped scan still cannot evaluate a stale store
        as today's market. One scan waits for the existing DATA_PREPARE lane.
        """
        operation_id = str(operation["operation_id"])
        ready, freshness = self._history_ready()
        if ready:
            self._queue_finalization_if_due(freshness)
            pending = bool(freshness.get("publication_pending"))
            self._progress(
                operation_id,
                "HISTORY_PUBLICATION_PENDING" if pending else "HISTORY_READY",
                (f"Official history usable · {freshness.get('sessions', 0)} sessions · "
                 f"{freshness.get('available_session') or 'unknown'} session · "
                 f"{freshness.get('completed_session') or 'unknown'} archive still publishing"
                 if pending else
                 f"Official history current · {freshness.get('sessions', 0)} sessions · "
                 f"{freshness.get('available_session') or 'unknown'} session"),
                current=0,
                total=0,
            )
            return freshness
        data_op, created = self.store.enqueue(
            DATA_PREPARE,
            lane=LANES[DATA_PREPARE],
            requested_by=str(operation.get("requested_by") or "market_scan"),
            payload={
                "reason": "HISTORY_STALE",
                "expected_latest_completed_session": freshness.get("expected_latest_completed_session"),
                "available_session": freshness.get("available_session"),
            },
            deduplicate=True,
        )
        self._progress(
            operation_id,
            "HISTORY_STALE",
            "Today's latest market data is still being prepared. "
            f"Expected {freshness.get('expected_latest_completed_session') or 'unknown'} · "
            f"available {freshness.get('available_session') or 'unknown'}",
            current=0,
            total=0,
        )
        data_id = str(data_op.get("operation_id") or "")
        deadline = time.monotonic() + float(HISTORY_WAIT_MAX_S)
        while time.monotonic() < deadline:
            ready, freshness = self._history_ready()
            if ready:
                self._progress(
                    operation_id,
                    "HISTORY_READY",
                    f"Official history current · {freshness.get('available_session') or 'unknown'} session",
                    current=0,
                    total=0,
                )
                return freshness
            rec = self.store.get(data_id) if data_id else self.store.latest(DATA_PREPARE)
            status = str((rec or {}).get("status") or "")
            if status in {FAILED, BLOCKED}:
                raise OperationBlocked(
                    "Official NSE history is stale and the data refresh did not become current",
                    code=str(freshness.get("reason_code") or "HISTORY_STALE"),
                    result={**freshness, "data_prepare_status": status, "non_actionable": True},
                )
            if status == SUCCEEDED:
                ready, freshness = self._history_ready()
                if ready:
                    self._progress(
                        operation_id,
                        "HISTORY_READY",
                        f"Official history current · {freshness.get('available_session') or 'unknown'} session",
                        current=0,
                        total=0,
                    )
                    return freshness
                raise OperationBlocked(
                    "Official NSE history is still behind the latest completed session",
                    code=str(freshness.get("reason_code") or "HISTORY_STALE"),
                    result={**freshness, "data_prepare_status": status, "non_actionable": True},
                )
            stage = "WAITING_FOR_HISTORY" if status in {PENDING, "RUNNING"} or created else "HISTORY_STALE"
            self._progress(
                operation_id,
                stage,
                "Getting the latest market data before scanning. "
                f"Expected {freshness.get('expected_latest_completed_session') or 'unknown'} · "
                f"available {freshness.get('available_session') or 'unknown'}",
                current=0,
                total=0,
            )
            if self.stop_event.wait(float(HISTORY_WAIT_POLL_S)):
                raise OperationBlocked(
                    "Scan stopped while waiting for official history",
                    code="HISTORY_STALE",
                    result={**freshness, "non_actionable": True},
                )
        raise OperationBlocked(
            "Timed out waiting for official NSE history to become current",
            code="HISTORY_STALE",
            result={**freshness, "non_actionable": True},
        )

    def _notify_scan_telegram(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            from research.autonomy import default_root
            from research.autonomy.telegram_notifications import TelegramNotifier
            notifier = TelegramNotifier(default_root())
            sent = notifier.notify_scan(payload, phase="intraday") or {}
            if str(sent.get("reason") or "") == "send_failed":
                time.sleep(1.0)
                sent = notifier.drain_last_scan(payload, min_interval_s=0.0) or sent
            try:
                sent = dict(sent or {})
                sent["desk"] = notifier.drain_desk_alerts()
            except Exception:
                pass
            print(
                f"[TELEGRAM] scan alerts · setups={int(sent.get('setup') or 0)} · "
                f"near-breakout={int(sent.get('prebreakout') or 0)}"
                + (f" · {sent.get('reason')}" if sent.get("reason") else ""),
                flush=True,
            )
            return sent
        except Exception as exc:
            print(f"[TELEGRAM] scan alert send failed: {type(exc).__name__}: {exc}", flush=True)
            return {"error": str(exc), "reason": "send_failed"}

    def _run_market_scan(self, operation: dict[str, Any]) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        history = self._require_current_history(operation)
        try:
            from scan.bulk_fetcher import adopt_ready_store
            adopt_ready_store(overlay_live=True)
        except Exception:
            pass
        universe_n = 0
        try:
            from data.nse_universe import get_nse_universe
            universe_n = len(get_nse_universe() or [])
        except Exception:
            universe_n = 0
        self._progress(
            operation_id,
            "LOADING_UNIVERSE",
            f"Loading approved NSE cash universe · {universe_n:,} names" if universe_n else "Loading approved NSE cash universe",
            current=0,
            total=universe_n or None,
        )
        from product.scan_progress import eta_label, finish_progress, write_progress
        from scan.market_scan_service import run_whole_market_scan

        def prepared_prefetch(symbols, *, progress=None):
            from scan.bulk_fetcher import adopt_ready_store, prefetch as warm_ohlcv
            ready = adopt_ready_store(overlay_live=True)
            if ready >= 200:
                return ready
            self._progress(
                operation_id,
                "WARMING_HISTORY",
                f"Warming official OHLCV for {len(list(symbols or []))} names — not scanning yet",
                current=0,
                total=0,
            )
            # Do not pass scan_progress here: build_store reports missing
            # bhav days (e.g. 11), which was shown as "Scanning 11 stocks".
            return warm_ohlcv(symbols)

        started = time.monotonic()
        last_store = 0.0

        def scan_progress(current, total=0, **_kw):
            nonlocal last_store
            now = time.monotonic()
            payload = write_progress(
                current=int(current or 0),
                total=int(total or 0),
                stage="SCANNING",
                source="market_ops",
            )
            remain = payload.get("eta_label") or ""
            message = (
                f"Scanning {int(current or 0)}/{int(total or 0)} stocks"
                + (f" · ETA {remain}" if remain else "")
            )
            if int(current or 0) <= 1 or int(current or 0) == int(total or 0) or now - last_store >= 0.8:
                self._progress(
                    operation_id,
                    "SCANNING",
                    message,
                    current=int(current or 0),
                    total=int(total or 0) or None,
                )
                last_store = now

        self._progress(
            operation_id,
            "SCANNING",
            f"Evaluating whole NSE universe with {history.get('sessions', 0)} official sessions",
            current=0,
            total=0,
        )
        write_progress(current=0, total=0, stage="STARTING", source="market_ops")
        requested_snapshot = str(
            (operation.get("payload") or {}).get("snapshot_id") or ""
        )
        try:
            report = run_whole_market_scan(
                prefetch_fn=prepared_prefetch,
                progress_callback=scan_progress,
                save=True,
                snapshot_id=requested_snapshot or None,
            )
        except Exception:
            finish_progress(error="scan_failed")
            raise
        result = _operation_result(report)
        if not getattr(report, "ok", False):
            finish_progress(error=str(getattr(report, "error_code", "") or "scan_failed"))
            code = str(getattr(report, "error_code", "SCAN_FAILED") or "SCAN_FAILED")
            message = str(getattr(report, "error_message", "Whole-market scan failed") or "Whole-market scan failed")
            if str(getattr(report, "status", "")) == "DATA_UNAVAILABLE":
                raise OperationBlocked(message, code=code, result=result)
            raise RuntimeError(f"{code}: {message}")
        payload = dict(getattr(report, "payload", {}) or {})
        summary = dict(payload.get("summary", {}) or {})
        if "qualified" not in summary:
            summary["qualified"] = int(summary.get("with_any_setup") or 0)
        result["summary"] = summary
        result["records"] = len(payload.get("records", []) or [])
        result["history"] = history
        result["source_snapshot_id"] = str(payload.get("source_snapshot_id") or "")
        result["requested_snapshot_id"] = requested_snapshot
        as_of_session = str(
            history.get("available_session") or history.get("latest_date") or ""
        )[:10]
        if as_of_session:
            result["as_of_session"] = as_of_session
            result["history_latest_date"] = as_of_session
            try:
                from product.scan_store import default_scan_path, load_scan, save_scan

                saved = load_scan(default_scan_path())
                if saved:
                    saved["as_of_session"] = as_of_session
                    saved["history_latest_date"] = as_of_session
                    save_scan(saved)
            except Exception:
                pass
        finish_progress(records=result["records"], setups=int(summary.get("with_any_setup") or 0))
        result["telegram"] = self._notify_scan_telegram(payload)
        result["long_term_overlay"] = dict(payload.get("long_term_overlay") or {})
        elapsed = time.monotonic() - started
        _emit("DONE", f"MARKET_SCAN ranked · {result['records']} rows · {elapsed:.1f}s")
        return result

    def _run_long_term(self, operation: dict[str, Any], *, refresh: bool) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        history = self._ensure_history(operation_id)
        self._progress(
            operation_id,
            "TECHNICAL_SCREEN",
            f"Running long-term screen across {history.get('symbols', 0):,} history symbols",
        )
        from scan.long_term_service import run_long_term_scan
        report = run_long_term_scan(refresh_fundamentals=refresh, save=True)
        result = _operation_result(report)
        status = str(getattr(report, "status", ""))
        if hasattr(report, "ok") and not report.ok and status != "NO_CANDIDATES":
            code = str(getattr(report, "error_code", "LONG_TERM_FAILED") or "LONG_TERM_FAILED")
            message = str(getattr(report, "error_message", "Long-term scan failed") or "Long-term scan failed")
            if status == "DATA_UNAVAILABLE":
                raise OperationBlocked(message, code=code, result=result)
            raise RuntimeError(f"{code}: {message}")
        payload = dict(getattr(report, "payload", {}) or {})
        result["summary"] = dict(payload.get("summary", {}) or {})
        result["records"] = len(payload.get("records", []) or [])
        result["history"] = history
        return result

    def _run_news(self, operation: dict[str, Any]) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        self._progress(operation_id, "FETCHING_SOURCES", "Fetching official and editorial market-news sources")
        from news.curator import NewsCurator
        with NewsCurator() as curator:
            report = curator.refresh()
        result = report.as_dict()
        self._progress(
            operation_id,
            "CURATED",
            f"Curated {result.get('curated_articles', 0)} articles from {result.get('sources_ok', 0)} healthy sources",
        )
        if int(result.get("sources_ok", 0) or 0) <= 0:
            raise OperationBlocked(
                "No configured news source returned usable data",
                code="NEWS_SOURCES_UNAVAILABLE",
                result=result,
            )
        return result

    def _run_due_diligence_acquire(self, operation: dict[str, Any]) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        payload = dict(operation.get("payload") or {})
        symbol = str(payload.get("symbol") or "").strip().upper()
        force = bool(payload.get("force"))
        deadline = time.monotonic() + float(DUE_DILIGENCE_DEADLINE_S)
        from product.due_diligence.acquire import AcquireTimeout, acquire_shortlist, acquire_symbol

        def _tick(name: str) -> None:
            self._progress(operation_id, "ACQUIRING", f"Downloading filings and fundamentals for {name}")

        if symbol:
            self._progress(operation_id, "ACQUIRING", f"Downloading filings and fundamentals for {symbol}")
            try:
                result = acquire_symbol(symbol, force=force, deadline_monotonic=deadline)
            except AcquireTimeout as exc:
                raise TimeoutError(str(exc)) from exc
            n_ok = 1 if result.get("ok") or result.get("n_ok") or result else 0
            self._progress(operation_id, "ACQUIRED", f"Investigate acquire finished for {symbol}")
            out = dict(result) if isinstance(result, dict) else {"value": str(result)}
            out["symbol"] = symbol
            out["n_ok"] = int(out.get("n_ok") or n_ok)
            return out
        self._progress(operation_id, "ACQUIRING", "Downloading filings and fundamentals for shortlisted names")
        result = acquire_shortlist(
            force=force,
            deadline_monotonic=deadline,
            per_symbol_s=DUE_DILIGENCE_SYMBOL_S,
            progress_cb=_tick,
        )
        if result.get("timed_out"):
            exc = TimeoutError(
                f"Due-diligence exceeded {int(DUE_DILIGENCE_DEADLINE_S)}s; "
                f"{result.get('n_ok', 0)} name(s) acquired"
            )
            exc.result = result  # type: ignore[attr-defined]
            raise exc
        self._progress(
            operation_id,
            "ACQUIRED",
            f"Investigate acquire finished for {result.get('n_ok', 0)} name(s)",
        )
        return result

    def _run_market_report(self, operation: dict[str, Any]) -> dict[str, Any]:
        """Assemble today's report from official files. Never invent headlines or prints."""
        operation_id = str(operation["operation_id"])
        news_result: dict[str, Any] = {}
        self._progress(operation_id, "ASSEMBLING", "Assembling today's market report from official files")
        try:
            from product.desk_pipeline import news_is_fresh
            stale_news = not news_is_fresh()
        except Exception:
            stale_news = True
        if stale_news:
            self._progress(operation_id, "FETCHING_SOURCES", "Refreshing sourced news for the report")
            try:
                news_result = self._run_news(operation)
            except OperationBlocked as exc:
                news_result = {"blocked": True, "code": exc.code, "error": str(exc), **dict(exc.result or {})}
            except Exception as exc:
                news_result = {"error": str(exc)[:200]}
        self._progress(operation_id, "WRITING", "Writing today's pulse, wrap and missing-lane status")
        scan: dict[str, Any] = {}
        try:
            from product.scan_store import load_scan
            scan = load_scan() or {}
        except Exception:
            scan = {}
        news: dict[str, Any] = {}
        try:
            from news.curator_store import NewsCuratorStore
            store = NewsCuratorStore(logs_dir() / "news_curator.sqlite3")
            try:
                articles = [item.as_dict() for item in store.recent(hours=168, limit=120)]
            finally:
                store.close()
            news = {"available": bool(articles), "articles": articles}
        except Exception:
            news = {"available": False, "articles": []}
        from product.recommendations_workspace import build_market_reports_workspace
        workspace = build_market_reports_workspace(
            persist_today=True,
            rebuild=True,
            news_payload=news,
            scan_payload=scan,
        )
        pulse = dict(workspace.get("today_pulse") or {})
        wrap_n = len(list((workspace.get("desk_note") or {}).get("daily_wrap") or []))
        sourced = int((workspace.get("desk_note") or {}).get("wrap_sourced") or 0)
        missing_lanes = list(workspace.get("missing_lanes") or [])
        market_ctx = dict(workspace.get("market") or {})
        regime_reason = str(market_ctx.get("unavailable_reason") or "")
        # This is a *blocked* external feed, not a successful regime estimate.
        # Only a measured absence of the canonical NIFTY index series can
        # qualify. Internal exceptions and generic missing regime remain FAIL.
        nifty_unavailable = (
            missing_lanes == ["regime"]
            and market_ctx.get("available") is False
            and market_ctx.get("data_source") == "unavailable"
            and "lacked a usable Nifty series" in regime_reason
        )
        return {
            "as_of_ist": workspace.get("as_of_ist") or "",
            "takeaways": len(list(pulse.get("takeaways") or [])),
            "reports": len(list(workspace.get("reports") or [])),
            "wrap_lines": wrap_n,
            "wrap_sourced": sourced,
            "scan_rows": int((workspace.get("scan_highlights") or {}).get("row_count") or 0),
            "needs_refresh": bool(workspace.get("needs_refresh")),
            "missing_lanes": missing_lanes,
            "regime_dependency": {
                "blocked": True,
                "code": "NIFTY_INDEX_DATA_UNAVAILABLE",
                "error": regime_reason,
            } if nifty_unavailable else {},
            "news": news_result,
        }

    def _run_fno(self, operation: dict[str, Any]) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        self._progress(operation_id, "LOADING_INSTRUMENTS", "Refreshing NSE/NFO instrument master")
        from data.fno_universe import build_fno_universe, current_fno_universe
        from research.intelligence.data import nse_calendar as CAL

        now_ist = CAL._now_ist()
        as_of = now_ist.date()
        report = None
        live_error = ""
        rows: list[dict[str, Any]] = []
        market_client = None
        try:
            from data.nfo_market import NfoMarketDataClient

            market_client = NfoMarketDataClient.from_config()
            rows = [
                dict(row)
                for row in (
                    list(market_client.instruments("NSE"))
                    + list(market_client.instruments("NFO"))
                )
            ]
            if rows:
                _write_instrument_cache(rows)
                report = build_fno_universe(rows, as_of=as_of, source="zerodha_kite")
        except Exception as exc:
            live_error = str(exc)

        if report is None:
            report = current_fno_universe(as_of=as_of)

        operation_payload = dict(operation.get("payload") or {})
        operation_slot = str(operation_payload.get("slot") or "")

        result = {
            "source": report.source,
            "live_refresh_error": live_error,
            "total_instrument_rows": report.total_instrument_rows,
            "total_future_contracts": report.total_future_contracts,
            "index_future_contracts": report.index_future_contracts,
            "unique_stock_underlyings": report.unique_stock_underlyings,
            "mapped_underlyings": report.mapped_underlyings,
            "exclusions": len(report.exclusions),
        }
        _persist_fno_report(report)

        if report.mapped_underlyings <= 0:
            _persist_fo_directional({
                "available": False,
                "status": "BLOCKED",
                "code": "FNO_UNIVERSE_UNAVAILABLE",
                "candidates": [],
                "paper_only": True,
                "live_execution_allowed": False,
            })
            raise OperationBlocked(
                "No current stock F&O underlyings could be mapped; Zerodha login or instrument cache is required",
                code="FNO_UNIVERSE_UNAVAILABLE",
                result=result,
            )

        directional: dict[str, Any]
        if not CAL.is_session(as_of, CAL.load_holidays()):
            directional = {
                "available": True, "status": "READY", "as_of": as_of.isoformat(),
                "decision": "NO_ELIGIBLE_TRADE", "reason": "NSE_SESSION_CLOSED",
                "universe_size": report.mapped_underlyings, "candidate_count": 0,
                "candidates": [], "paper_only": True, "live_execution_allowed": False,
            }
        elif market_client is None or not rows:
            directional = {
                "available": False,
                "status": "BLOCKED",
                "code": "NFO_LIVE_MARKET_DATA_UNAVAILABLE",
                "reason": live_error or "Connected read-only Zerodha derivatives data is unavailable",
                "universe_size": report.mapped_underlyings,
                "candidates": [],
                "paper_only": True,
                "live_execution_allowed": False,
            }
        else:
            self._progress(
                operation_id,
                "SCANNING_DIRECTIONAL_OPTIONS",
                "Evaluating F&O breakouts, futures OI and bounded option chains",
            )
            try:
                from product.fo_runtime import run_fo_directional_scan

                directional = run_fo_directional_scan(
                    report=report,
                    instrument_rows=rows,
                    client=market_client,
                    as_of=as_of,
                    progress_callback=lambda stage, message, current, total: self._progress(
                        operation_id, stage, message, current, total,
                    ),
                )
            except Exception as exc:
                directional = {
                    "available": False,
                    "status": "BLOCKED",
                    "code": "FNO_DIRECTIONAL_SCAN_ERROR",
                    "reason": f"{type(exc).__name__}: {exc}"[:240],
                    "universe_size": report.mapped_underlyings,
                    "candidates": [],
                    "paper_only": True,
                    "live_execution_allowed": False,
                }

        directional["generated_at"] = time.time()
        _persist_fo_directional(directional)

        # Forward F&O paper evidence is advanced only on a real NSE session.
        # DATA_PREPARE can call _run_fno off-hours/weekends, so never let that
        # maintenance path consume a fake holding session. New option risk is
        # even stricter: only the canonical 09:30-15:15 entry window may open it.
        paper: dict[str, Any]
        if market_client is None:
            paper = {
                "available": False,
                "status": "BLOCKED",
                "code": "NFO_PAPER_QUOTES_UNAVAILABLE",
                "paper_only": True,
                "live_execution_allowed": False,
            }
        else:
            try:
                from product.fo_costs import zerodha_nse_option_cost_model_from_env
                from product.fo_paper_runtime import run_fo_paper_cycle
                from product.fo_paper_store import FoPaperStore
                from research.autonomy import schedules as SCH

                holidays = CAL.load_holidays()
                minute = now_ist.hour * 60 + now_ist.minute
                session_day = CAL.is_session(now_ist.date(), holidays)
                manage_window = session_day and (9 * 60 + 15) <= minute <= (15 * 60 + 40)
                allow_new_entries = bool(
                    manage_window and SCH.entries_allowed_by_clock(now_ist, holidays)
                    and fno_new_entries_enabled()
                )
                if manage_window:
                    cost_model, cost_model_name = zerodha_nse_option_cost_model_from_env()
                    from product.fo_paper_runtime import account_paper_capital
                    paper = run_fo_paper_cycle(
                        directional,
                        client=market_client,
                        now_ist=now_ist,
                        allow_new_entries=allow_new_entries,
                        capital=account_paper_capital(),
                        cost_model=cost_model,
                        cost_model_name=cost_model_name,
                    )
                    paper["cycle_ran"] = True
                    try:
                        from product.fo_futures_paper import run_cycle as run_futures_cycle
                        paper["futures"] = run_futures_cycle(
                            directional, client=market_client, now=now_ist,
                            allow_new_entries=allow_new_entries, capital=account_paper_capital())
                    except Exception as exc:
                        paper["futures"] = {"status": "BLOCKED", "code": "FUTURES_PAPER_CYCLE_ERROR",
                                            "reason": f"{type(exc).__name__}: {exc}"[:200]}
                else:
                    with FoPaperStore() as paper_store:
                        store_status = paper_store.status()
                        open_positions = paper_store.load_positions()
                    paper = {
                        "available": True,
                        "status": "IDLE",
                        "reason": "NSE_PAPER_MANAGEMENT_WINDOW_CLOSED",
                        "session": now_ist.date().isoformat(),
                        "new_entries_allowed": False,
                        "cycle_ran": False,
                        "open_count": int(store_status.get("open_positions") or 0),
                        "open_positions": open_positions,
                        "store": store_status,
                        "paper_only": True,
                        "live_execution_allowed": False,
                    }
            except Exception as exc:
                paper = {
                    "available": False,
                    "status": "BLOCKED",
                    "code": "FNO_PAPER_CYCLE_ERROR",
                    "reason": f"{type(exc).__name__}: {exc}"[:240],
                    "paper_only": True,
                    "live_execution_allowed": False,
                }

        result["directional"] = {
            "available": bool(directional.get("available")),
            "status": directional.get("status"),
            "code": directional.get("code"),
            "decision": directional.get("decision"),
            "prefilter_passed": int(directional.get("prefilter_passed") or 0),
            "deep_evaluated": int(directional.get("deep_evaluated") or 0),
            "candidate_count": int(directional.get("candidate_count") or 0),
            "paper_only": True,
            "live_execution_allowed": False,
        }
        result["paper"] = paper
        try:
            from research.autonomy import default_root
            from research.autonomy.telegram_notifications import TelegramNotifier
            result["telegram"] = TelegramNotifier(default_root()).notify_fno(directional, paper)
        except Exception as exc:
            result["telegram"] = {"reason": "send_failed", "error": str(exc)[:200]}

        # Build IV percentile history from one consistent near-close snapshot
        # across the whole mapped F&O universe. Intraday scans only read prior
        # completed-session history; they never write candidate-conditioned IV.
        if operation_slot == "closing-1530" and market_client is not None and rows:
            try:
                from product.fo_iv_history import collect_close_iv_snapshot

                result["iv_history"] = collect_close_iv_snapshot(
                    symbols=[
                        str(getattr(item, "symbol", "") or "")
                        for item in list(getattr(report, "underlyings", ()) or ())
                    ],
                    instrument_rows=rows,
                    client=market_client,
                    as_of=as_of,
                )
            except Exception as exc:
                result["iv_history"] = {
                    "available": False,
                    "status": "DEGRADED",
                    "reason": f"{type(exc).__name__}: {exc}"[:240],
                    "session": as_of.isoformat(),
                    "historical_backfill": False,
                }
        else:
            result["iv_history"] = {
                "available": False,
                "status": "NOT_DUE",
                "reason": "CLOSING_1530_SNAPSHOT_ONLY",
                "session": as_of.isoformat(),
                "historical_backfill": False,
            }
        return result

    def _run_vendor_eod(self, operation_id: str) -> dict[str, Any]:
        """Permitted-source EOD (data.eod_failover, host setting QT_EOD_VENDOR_FAILOVER=1): acquire, finalize
        and repair recent sessions before the history build. Never fails DATA_PREPARE; states are reported."""
        try:
            from core.runtime_paths import logs_dir
            from data import eod_failover as EF
            if not EF.vendor_enabled():
                return {"enabled": False}
            self._progress(operation_id, "VENDOR_EOD", "Permitted-source EOD: acquire / finalize / repair")
            return EF.run_scheduled(logs_dir())
        except Exception as exc:
            return {"enabled": True, "error": f"{type(exc).__name__}: {exc}"[:300]}

    def _queue_finalization_if_due(self, freshness: dict[str, Any]) -> bool:
        """A provisional latest session whose official close is due (09:20 IST next session) gets a DATA_PREPARE.

        History is "current" while provisional, so nothing else would finalize it; the scan still runs (a
        PRELIMINARY ranking) and the finalization's confirmed-price rescan is what allows entries."""
        if str(freshness.get("level") or "") != "VENDOR_PROVISIONAL":
            return False
        try:
            from datetime import date as _date
            from data import eod_failover as EF
            if not EF.finalization_due(_date.fromisoformat(str(freshness.get("available_session"))[:10])):
                return False
            self.store.enqueue(DATA_PREPARE, lane=LANES[DATA_PREPARE], requested_by="vendor_finalization",
                               payload={"reason": "VENDOR_FINALIZATION_DUE",
                                        "session": freshness.get("available_session")},
                               deduplicate=True)
            return True
        except Exception:
            return False

    def _rescan_on_confirmed(self, vendor_eod: dict[str, Any]) -> bool:
        """Confirmed closes (a session became VENDOR_FINAL) re-rank the market before any entry: queue a scan.

        The paper gate refuses recommendations ranked on provisional closes (PRELIMINARY_RANKING), so the fresh
        scan is what allows entries. Deduplicated; never fails DATA_PREPARE."""
        finalized = [a for a in vendor_eod.get("actions") or []
                     if str(a.get("outcome") or "").startswith("accepted VENDOR_FINAL")]
        if not finalized:
            return False
        try:
            self.store.enqueue(
                MARKET_SCAN,
                lane=LANES[MARKET_SCAN],
                requested_by="confirmed_prices",
                payload={"reason": "CONFIRMED_PRICES_RESCAN",
                         "sessions": sorted({str(a.get("session")) for a in finalized})},
                deduplicate=True,
            )
            return True
        except Exception:
            return False

    def _run_data_prepare(self, operation: dict[str, Any]) -> dict[str, Any]:
        operation_id = str(operation["operation_id"])
        vendor_eod = self._run_vendor_eod(operation_id)
        history = self._ensure_history(operation_id)
        if vendor_eod.get("enabled"):
            history = {**dict(history or {}), "vendor_eod": vendor_eod}
            self._rescan_on_confirmed(vendor_eod)
        try:
            fno = self._run_fno(operation)
            return {"history": history, "fno": fno}
        except OperationBlocked as exc:
            # Official history can be current while F&O still needs a broker login.
            # Do not pretend the whole data refresh failed.
            return {
                "history": history,
                "fno": {"blocked": True, "code": exc.code, "error": str(exc), **dict(exc.result or {})},
                "degraded": True,
                "missing_lanes": ["fno"],
            }

    def _supervise_us_paper(self, operation_id: str, market_scope: dict[str, Any]) -> dict[str, Any]:
        """India-only mode: manage existing US paper positions, open nothing.

        No US universe scan runs. ``review_cycle`` applies stops, targets,
        trailing and time-stops, settles realized P&L exactly once and runs the
        daily-loss breaker, so existing positions and records stay true.
        """
        self._progress(operation_id, "SUPERVISING_US", "India-only: supervising existing US paper positions")
        from execution.us_autopilot import get_status, review_cycle

        try:
            review_cycle()
            paper = dict(get_status() or {})
        except Exception as exc:
            raise OperationBlocked(
                "US paper supervision failed; no US entries are possible in India-only mode",
                code="US_PAPER_SUPERVISION_FAILED",
                result={
                    "market": "US", "mode": "SUPERVISE_ONLY",
                    "market_scope": market_scope["market_scope"],
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "paper_only": True, "live_locked": True,
                },
            )
        return {
            "market": "US",
            "mode": "SUPERVISE_ONLY",
            "market_scope": market_scope["market_scope"],
            "scan": "SKIPPED_INDIA_ONLY",
            "new_entries_allowed": False,
            "paper": {
                "armed": bool(paper.get("armed")),
                "open_trades": len(list(paper.get("open_trades") or [])),
                "realized_pnl": paper.get("realized_pnl"),
                "state_recovery_required": bool(paper.get("state_recovery_required")),
            },
            "paper_only": True,
            "live_locked": True,
        }

    def _run_us_market_scan(self, operation: dict[str, Any]) -> dict[str, Any]:
        """Run the supervised US paper-market scan on the dedicated US lane.

        The US lane is paper-only. It persists its scan artifact and feeds the
        US virtual-paper autopilot; no broker submission path exists here.
        """
        operation_id = str(operation["operation_id"])
        payload = dict(operation.get("payload") or {})
        from core.market_scope import scope_status
        market_scope = scope_status()
        # Decided at execution time as well: the scope may change between
        # enqueue and lease, and only the current scope may open US risk.
        if str(payload.get("mode") or "") == "SUPERVISE_ONLY" or not market_scope["us_new_entries_allowed"]:
            return self._supervise_us_paper(operation_id, market_scope)
        scope = str(payload.get("scope") or os.environ.get("QT_US_SCAN_SCOPE") or "S&P 500").strip()
        index = None if scope.lower() in {"", "all"} else scope
        self._progress(operation_id, "SCANNING_US", f"Scanning {scope} with the canonical US setup engine")
        from scan.us_scanner import last_paper_feed_error, persisted_us_scan, scan_us

        previous = persisted_us_scan().get("scanned_at")
        rows = list(scan_us(index=index) or [])
        persisted = dict(persisted_us_scan() or {})
        if persisted.get("scanned_at") == previous or persisted.get("status") not in {"ready", "partial"}:
            raise OperationBlocked("US scan did not produce a usable new data evaluation",
                                   code="US_SCAN_DATA_UNAVAILABLE", result={"scan": persisted})
        try:
            from execution.us_autopilot import get_status, report_card
            paper = dict(get_status() or {})
            report = dict(report_card() or {})
        except Exception as exc:
            paper = {"error": str(exc)[:200]}
            report = {}
        result = {
            "market": "US",
            "scope": str(persisted.get("scope") or scope),
            "scanned_at": str(persisted.get("scanned_at") or ""),
            "setups": len(rows),
            "scan_status": persisted.get("status"),
            "coverage": persisted.get("coverage") or {},
            "reason": persisted.get("reason") or "",
            "paper": {
                "armed": bool(paper.get("armed")),
                "allocation": paper.get("allocation"),
                "open_trades": len(list(paper.get("open_trades") or [])),
                "trades_today": int(paper.get("trades_today_count") or 0),
            },
            "learning_report": report,
            "paper_only": True,
            "live_locked": True,
        }
        feed_error = last_paper_feed_error()
        if feed_error:
            result["paper_feed_error"] = feed_error
            raise OperationBlocked(
                "US scan persisted, but the US paper review/entry step failed",
                code="US_PAPER_FEED_FAILED",
                result=result,
            )
        return result

    def _execute(self, operation: dict[str, Any]) -> dict[str, Any]:
        kind = str(operation.get("kind", ""))
        if kind == MARKET_SCAN:
            return self._run_market_scan(operation)
        if kind == LONG_TERM_SCAN:
            return self._run_long_term(operation, refresh=False)
        if kind == LONG_TERM_REFRESH:
            return self._run_long_term(operation, refresh=True)
        if kind == NEWS_REFRESH:
            return self._run_news(operation)
        if kind == MARKET_REPORT:
            return self._run_market_report(operation)
        if kind == DUE_DILIGENCE_ACQUIRE:
            return self._run_due_diligence_acquire(operation)
        if kind == FNO_REFRESH:
            return self._run_fno(operation)
        if kind == DATA_PREPARE:
            return self._run_data_prepare(operation)
        if kind == US_MARKET_SCAN:
            return self._run_us_market_scan(operation)
        raise RuntimeError(f"No market-operations handler for {kind}")

    def _lane_loop(self, lane: str) -> None:
        while not self.stop_event.is_set():
            try:
                self.store.recover_dead_running(keep_pid=os.getpid())
            except Exception:
                pass
            try:
                self.store.recover_stale_running()
            except Exception:
                pass
            try:
                operation = self.store.lease_next(lane, worker_pid=os.getpid())
            except sqlite3.OperationalError as exc:
                _emit("INFO", f"lane {lane} waiting for operations db · {exc}")
                self.stop_event.wait(1.0)
                continue
            if operation is None:
                self.stop_event.wait(float(_LANE_IDLE_S.get(lane, _DEFAULT_IDLE_S)))
                continue
            self._set_active(lane, operation)
            operation_id = str(operation["operation_id"])
            kind = str(operation["kind"])
            completed_kind = kind
            started = time.monotonic()
            _emit("START", f"{kind} · id={operation_id} · lane={lane} · attempt={operation.get('attempt')}")
            try:
                result = self._execute(operation)
                elapsed = time.monotonic() - started
                message = f"{kind} completed in {elapsed:.1f}s"
                self.store.finish(operation_id, status=SUCCEEDED, message=message, result=result)
                _emit("DONE", f"{kind} · id={operation_id} · {elapsed:.1f}s · {_operation_log_summary(result)}")
            except OperationBlocked as exc:
                elapsed = time.monotonic() - started
                self.store.finish(
                    operation_id,
                    status=BLOCKED,
                    message=str(exc),
                    result=exc.result,
                    error_code=exc.code,
                    error_message=str(exc),
                )
                _emit("BLOCKED", f"{kind} · id={operation_id} · {elapsed:.1f}s · {exc.code}: {exc}")
            except HistoryAcquisitionCancelled as exc:
                # Shutdown interrupted the lane. This is not a failure of the
                # operation and must not read as one: record CANCELLED so the
                # next boot requeues it truthfully.
                elapsed = time.monotonic() - started
                self.store.finish(
                    operation_id,
                    status=CANCELLED,
                    message=f"{kind} cancelled by shutdown after {elapsed:.1f}s",
                    error_code="SHUTDOWN_CANCELLED",
                    error_message=str(exc),
                )
                _emit("CANCELLED", f"{kind} · id={operation_id} · {elapsed:.1f}s · shutdown")
            except Exception as exc:
                elapsed = time.monotonic() - started
                partial = getattr(exc, "result", None)
                error_code = (
                    "DEADLINE_EXCEEDED"
                    if isinstance(exc, TimeoutError) or "deadline" in str(exc).lower()
                    else type(exc).__name__
                )
                self.store.finish(
                    operation_id,
                    status=FAILED,
                    message=f"{kind} failed after {elapsed:.1f}s",
                    result=partial if isinstance(partial, dict) else None,
                    error_code=error_code,
                    error_message=str(exc),
                )
                _emit("FAILED", f"{kind} · id={operation_id} · {elapsed:.1f}s · {type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                self._set_active(lane, None)
                try:
                    _atomic_json(RUNTIME_PATH, self._runtime_payload(running=True))
                except OSError as exc:
                    # A transient filesystem/descriptor-pressure failure must
                    # not silently kill an entire operation lane after the job
                    # itself has already completed. The dedicated heartbeat
                    # thread will continue publishing liveness and the next loop
                    # iteration can recover.
                    _emit(
                        "WARN",
                        f"lane {lane} runtime snapshot deferred · {type(exc).__name__}: {exc}",
                    )
                # Execution worker only: finishing any operation must never invent
                # the next one. Supervisor/manual controls are the sole scheduling
                # authorities. This is especially important after PAPER_CYCLE has
                # terminally completed its data identity.
                _emit(
                    "IDLE",
                    f"{completed_kind} complete · no automatic continuation",
                )

    def _bootstrap(self) -> list[str]:
        """Passive worker bootstrap with legacy-queue retirement.

        The autonomy supervisor is the single scheduling authority. Old pipeline
        rows created by the retired cascading scheduler must not execute after an
        upgrade/restart. A new snapshot-bound MARKET_SCAN is preserved, as are
        manual/operator requests.
        """
        stale: list[str] = []
        try:
            for operation in self.store.active():
                if str(operation.get("status") or "") != PENDING:
                    continue
                requested_by = str(operation.get("requested_by") or "").lower()
                if requested_by not in {"pipeline", "bootstrap", "autonomy"}:
                    continue
                kind = str(operation.get("kind") or "")
                snapshot_id = str((operation.get("payload") or {}).get("snapshot_id") or "")
                if kind == MARKET_SCAN and snapshot_id:
                    continue
                stale.append(str(operation.get("operation_id") or ""))
            cancelled = self.store.cancel_pending_ids(
                stale,
                message="Retired legacy automatic continuation after one-shot scheduler upgrade",
            )
            if cancelled:
                _emit("CLEANUP", f"retired {cancelled} legacy automatic operation(s)")
        except Exception as exc:
            _emit("INFO", f"legacy operation cleanup skipped · {type(exc).__name__}: {exc}")

        try:
            from product.desk_pipeline import refresh_desk_pipeline_snapshot
            refresh_desk_pipeline_snapshot(self.store)
        except Exception:
            pass
        return []

    def run(self) -> int:
        if not self.lock.acquire():
            _emit("INFO", "another market-operations worker already owns the lock")
            return 1
        # Claim runtime before bootstrap. Loading official history can stall the
        # GIL long enough for the launcher to treat a missing heartbeat as death.
        _atomic_json(RUNTIME_PATH, self._runtime_payload(running=True))
        heartbeat = threading.Thread(target=self._heartbeat_loop, name="market-ops-heartbeat", daemon=True)
        heartbeat.start()
        maintenance = threading.Thread(
            target=self._maintenance_loop, name="market-ops-maintenance", daemon=True)
        maintenance.start()
        self._threads = [heartbeat, maintenance]
        recovered = self.store.recover_orphans()
        bootstrap = self._bootstrap()
        _emit(
            "ONLINE",
            f"pid={os.getpid()} · lanes={','.join(sorted(set(LANES.values())))} · "
            f"recovered={recovered} · bootstrap={','.join(bootstrap) or 'nothing_due'}",
        )
        for lane in EXPECTED_LANES:
            thread = threading.Thread(
                target=self._lane_loop,
                args=(lane,),
                name=f"market-ops-{lane}",
                daemon=True,
            )
            thread.start()
            self._lane_threads[lane] = thread
            self._threads.append(thread)
        self._lane_threads_started = True
        try:
            while not self.stop_event.wait(1.0):
                pass
        finally:
            self.stop_event.set()
            for thread in self._threads:
                thread.join(timeout=3.0)
            _atomic_json(RUNTIME_PATH, self._runtime_payload(running=False))
            self.lock.release()
            _emit("OFFLINE", "market-operations worker stopped")
        return 0

    def stop(self, *_args) -> None:
        self.stop_event.set()


def run_worker() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except Exception:
        pass
    worker = MarketOperationsWorker()
    signal.signal(signal.SIGINT, worker.stop)
    signal.signal(signal.SIGTERM, worker.stop)
    return worker.run()


if __name__ == "__main__":
    from data import egress_guard

    egress_guard.install()
    raise SystemExit(run_worker())
