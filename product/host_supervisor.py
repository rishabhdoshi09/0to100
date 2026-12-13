"""Always-on host supervisor for the QuantTerm paper/shadow desk.

The OS service manager owns exactly this process; this process owns the desk
children. Mutable state stays under QT_RUNTIME_ROOT, live execution is verified
locked before any child starts, and failure/recovery truth is persisted.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Callable

from core.runtime_paths import REPO_ROOT, ensure_logs_path, logs_path, runtime_path, runtime_root

STATUS_PATH = Path("state") / "host_supervisor.json"
START_HISTORY_PATH = Path("state") / "host_start_history.json"
FAILURE_ALERT_PATH = Path("state") / "host_failure_alert.json"
LOCK_NAME = "quantterm.supervisor.lock"
OWNER_NAME = "quantterm.supervisor.owner.json"
HEARTBEAT_SECONDS = 2.0
MARKET_REPROBE_SECONDS = 1800.0
HEALTH_HTTP_TIMEOUT_S = 5.0
STARTUP_HEALTH_GRACE_S = 45.0
HEALTH_FAILURE_WINDOW_S = 60.0
CRASH_LOOP_WINDOW_S = 300.0
CRASH_LOOP_LIMIT = 5
SERVICE_START_WINDOW_S = 300.0
SERVICE_START_LIMIT = 5
FAILURE_ALERT_DEDUPE_S = 6 * 60 * 60
STOP_GRACE_S = 12.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _actual_git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=8, check=True,
        ).stdout.strip()
    except Exception:
        return ""


def _git_sha() -> str:
    return os.environ.get("QT_BUILD_SHA", "").strip() or _actual_git_sha()


def machine_lock_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or os.environ.get("TMPDIR") or "/tmp"
    return Path(runtime) / LOCK_NAME


def machine_owner_path() -> Path:
    return machine_lock_path().with_name(OWNER_NAME)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _port_url_ok(url: str, timeout: float = HEALTH_HTTP_TIMEOUT_S) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return int(response.status) == 200
    except Exception:
        return False


def _tcp_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


#: Unchanged. The heartbeat is published by a thread that does nothing else, so
#: this age measures the worker process, not database contention. Raising it
#: would only hide a real stall.
MARKET_OPS_HEARTBEAT_MAX_AGE_S = 15.0


def _market_ops_runtime() -> dict[str, Any]:
    return json.loads(logs_path("market_ops", "runtime.json").read_text(encoding="utf-8"))


def _market_ops_alive(payload: dict[str, Any]) -> bool:
    """Process liveness: is the worker there and still beating?"""
    pid = int(payload.get("worker_pid") or 0)
    heartbeat = float(payload.get("heartbeat_epoch") or 0)
    if not payload.get("process_running") or pid <= 1:
        return False
    if time.time() - heartbeat > MARKET_OPS_HEARTBEAT_MAX_AGE_S:
        return False
    if payload.get("lane_threads_started") is True:
        required_lanes = [str(x) for x in (payload.get("lanes") or []) if str(x)]
        lane_threads = payload.get("lane_threads") or {}
        if required_lanes and not all(lane_threads.get(lane) is True for lane in required_lanes):
            return False
    os.kill(pid, 0)
    return True


def _market_ops_liveness() -> bool:
    """What the RESTART decision is allowed to use.

    A worker whose operation store is struggling is degraded, not dead. Killing
    it would abandon in-flight scan work and change nothing about the database,
    so liveness deliberately excludes operational health.
    """
    try:
        return _market_ops_alive(_market_ops_runtime())
    except Exception:
        return False


def _market_ops_health() -> bool:
    """What gets REPORTED: liveness plus operational health.

    The worker marks maintenance degraded only after sustained failure, so a
    slow or busy pass reads as healthy here while a genuinely broken store does
    not. Either way this answer is reported; only _market_ops_liveness restarts.
    """
    try:
        payload = _market_ops_runtime()
        if not _market_ops_alive(payload):
            return False
        return payload.get("maintenance_ok", True) is not False
    except Exception:
        return False


def _autonomy_health() -> bool:
    """Cheap process-liveness probe for the autonomy child.

    Host supervision must never call the full UI projection here: that path
    inspects the autonomy job ledger and incident history and can block behind a
    busy SQLite writer. A blocked child-health probe also blocks this host
    supervisor's own heartbeat, making a healthy generation look dead during
    installation. The console runtime heartbeat is intentionally tiny and is
    the canonical process-liveness surface.
    """
    try:
        from research.autonomy import default_root
        from research.autonomy.health import _fresh

        payload = json.loads((Path(default_root()) / "runtime.json").read_text(encoding="utf-8"))
        if not bool(payload.get("process_running")) or not _fresh(payload):
            return False
        pid = int(payload.get("scheduler_owner_pid") or 0)
        if pid <= 1:
            return False
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _rotate_service_log(path: Path, *, max_bytes: int = 20 * 1024 * 1024, backups: int = 5) -> None:
    try:
        if not path.exists() or path.stat().st_size < max_bytes:
            return
        for index in range(backups, 0, -1):
            src = path.with_name(path.name + f".{index}")
            if index == backups:
                src.unlink(missing_ok=True)
            else:
                dst = path.with_name(path.name + f".{index + 1}")
                if src.exists():
                    os.replace(src, dst)
        os.replace(path, path.with_name(path.name + ".1"))
    except OSError:
        pass


@dataclass(frozen=True)
class ChildSpec:
    name: str
    argv: tuple[str, ...]
    health: Callable[[], bool]
    start_after: tuple[str, ...] = ()
    liveness: Callable[[], bool] | None = None


def child_specs() -> tuple[ChildSpec, ...]:
    python = sys.executable
    npm = shutil.which("npm") or "npm"
    return (
        ChildSpec("autonomy", (python, "-u", "main.py", "autonomy"), _autonomy_health),
        ChildSpec("market_ops", (python, "-u", "-m", "operations.market_ops"), _market_ops_health,
                  liveness=_market_ops_liveness),
        ChildSpec(
            "market_api",
            (python, "-u", "-m", "uvicorn", "terminal_product_api_parallel:app",
             "--host", "127.0.0.1", "--port", "8765"),
            lambda: _port_url_ok("http://127.0.0.1:8765/api/health"),
            liveness=lambda: _tcp_port_open("127.0.0.1", 8765),
        ),
        ChildSpec(
            "report_api",
            (python, "-u", "-m", "uvicorn", "report_api:app",
             "--host", "127.0.0.1", "--port", "8766"),
            lambda: _port_url_ok("http://127.0.0.1:8766/health"),
            liveness=lambda: _tcp_port_open("127.0.0.1", 8766),
        ),
        ChildSpec(
            "frontend",
            (npm, "--prefix", str(REPO_ROOT / "frontend"), "run", "dev", "--",
             "--host", "127.0.0.1", "--port", "5173"),
            lambda: _port_url_ok("http://127.0.0.1:5173/"),
            start_after=("market_api",),
            liveness=lambda: _tcp_port_open("127.0.0.1", 5173),
        ),
    )


class Child:
    def __init__(self, spec: ChildSpec):
        self.spec = spec
        self.proc: subprocess.Popen | None = None
        self.log: IO[bytes] | None = None
        self.restarts = 0
        self.health_failures = 0
        self.last_start = 0.0
        self.last_health_ok: bool | None = None
        self.health_bad_since: float | None = None

    @property
    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)

    def start(self) -> None:
        if self.alive:
            return
        log_path = ensure_logs_path("service", f"{self.spec.name}.log")
        _rotate_service_log(log_path)
        self.log = open(log_path, "ab", buffering=0)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["QT_NONINTERACTIVE"] = "1"
        env["QT_NO_BROWSER"] = "1"
        self.proc = subprocess.Popen(
            list(self.spec.argv), cwd=REPO_ROOT, env=env,
            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        self.last_start = time.time()
        self.health_failures = 0
        self.last_health_ok = None
        self.health_bad_since = None

    def signal_stop(self) -> None:
        """Ask the child's whole process group to stop (SIGTERM); do not wait."""
        proc = self.proc
        if not proc or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass

    def terminate(self, grace_s: float = STOP_GRACE_S) -> None:
        self.signal_stop()
        self.finish_stop(time.monotonic() + grace_s)

    def finish_stop(self, deadline: float) -> None:
        """Wait until ``deadline`` for an already-signalled child, then SIGKILL it."""
        proc = self.proc
        if not proc or proc.poll() is not None:
            self.close_log()
            return
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        self.close_log()

    def close_log(self) -> None:
        if self.log:
            try:
                self.log.close()
            except Exception:
                pass
            self.log = None


class HostSupervisor:
    def __init__(self):
        self.children = {spec.name: Child(spec) for spec in child_specs()}
        self.stop_requested = False
        self.started_at = _now()
        self.restart_times: dict[str, deque[float]] = defaultdict(deque)
        self.scan_kicked = False
        self.lock_fh: IO[str] | None = None
        self.bootstrap: dict[str, Any] = {}
        self.market_access: dict[str, Any] = {}
        self._last_market_probe = 0.0
        self._market_probe_thread: threading.Thread | None = None
        self._scan_kick_thread: threading.Thread | None = None

    def verify_safety(self) -> None:
        if not os.environ.get("QT_RUNTIME_ROOT", "").strip():
            raise RuntimeError("QT_RUNTIME_ROOT is required for installed host operation")
        if runtime_root().resolve() == REPO_ROOT.resolve():
            raise RuntimeError("installed host runtime root must be outside the source checkout")
        expected_sha = os.environ.get("QT_BUILD_SHA", "").strip()
        actual_sha = _actual_git_sha()
        if expected_sha and actual_sha and expected_sha != actual_sha:
            raise RuntimeError(
                f"installed service is pinned to {expected_sha} but checkout is {actual_sha}; "
                "reinstall/validate the exact SHA before starting"
            )
        from product.live_execution_interlock import get_live_execution_state
        state = get_live_execution_state()
        if not (state.locked and state.verified) or state.authorized:
            raise RuntimeError(f"live execution is not verified-locked: {state.status}")

    def _register_service_start(self) -> bool:
        """Persist a host-level restart window so launchd cannot loop forever."""
        path = runtime_path(START_HISTORY_PATH)
        now = time.time()
        payload = _read_json(path)
        starts = []
        for value in payload.get("starts") or []:
            try:
                epoch = float(value)
            except Exception:
                continue
            if now - epoch <= SERVICE_START_WINDOW_S:
                starts.append(epoch)
        starts.append(now)
        _atomic_json(path, {
            "schema_version": 1,
            "window_s": SERVICE_START_WINDOW_S,
            "limit": SERVICE_START_LIMIT,
            "starts": starts,
            "updated_at": _now(),
        })
        return len(starts) <= SERVICE_START_LIMIT

    def _alert_failure_once(self, reason: str) -> None:
        """Send one bounded outage alert per SHA/reason inside a long dedupe window."""
        try:
            path = runtime_path(FAILURE_ALERT_PATH)
            text = str(reason or "host supervisor failed")[:300]
            fingerprint = hashlib.sha256(f"{_git_sha()}|{text}".encode("utf-8")).hexdigest()
            previous = _read_json(path)
            previous_epoch = float(previous.get("alerted_epoch") or 0)
            if previous.get("fingerprint") == fingerprint and time.time() - previous_epoch < FAILURE_ALERT_DEDUPE_S:
                return
            from product.host_alerts import send_operational_alert
            result = send_operational_alert(f"QuantTerm host supervisor FAILED: {text}")
            _atomic_json(path, {
                "schema_version": 1,
                "fingerprint": fingerprint,
                "sha": _git_sha(),
                "reason": text,
                "alerted_at": _now(),
                "alerted_epoch": time.time(),
                "alert": result.to_dict(),
            })
        except Exception:
            # Alerting must never mutate trading state or mask the original failure.
            pass

    def bootstrap_host(self) -> None:
        # Child interpreter: verifying history unpickles the whole official
        # store, which must not stay resident in this long-lived supervisor.
        from product.host_bootstrap import bootstrap_host_state_isolated
        self.bootstrap = bootstrap_host_state_isolated(should_stop=lambda: self.stop_requested)
        state = str(self.bootstrap.get("state") or "FAILED")
        if state in {"FAILED", "CANCELLED"}:
            raise RuntimeError(
                f"host bootstrap {state.lower()}: {self.bootstrap.get('error') or 'no detail'}"
            )

    def _bootstrap_with_heartbeat(self) -> None:
        """Run the potentially long first-history build while publishing liveness."""
        errors: list[BaseException] = []
        done = threading.Event()

        def worker() -> None:
            try:
                self.bootstrap_host()
            except BaseException as exc:  # propagate to the supervisor thread
                errors.append(exc)
            finally:
                done.set()

        self.write_status(state="BOOTSTRAPPING")
        thread = threading.Thread(target=worker, name="quantterm-host-bootstrap", daemon=True)
        thread.start()
        while not done.wait(HEARTBEAT_SECONDS):
            self.write_status(state="BOOTSTRAPPING")
        thread.join(timeout=1)
        self.write_status(state="STARTING")
        if errors:
            raise errors[0]

    def _probe_market_access_worker(self) -> None:
        try:
            from product.host_preflight import FAIL, UNKNOWN, probe_market_access
            checks, environment = probe_market_access()
            self.market_access = {
                "checked_at": _now(),
                "environment": environment,
                "checks": [c.to_dict() for c in checks],
            }
            required_blocked = any(c.required and c.status in {FAIL, UNKNOWN} for c in checks)
            if str(self.bootstrap.get("state") or "") == "DEGRADED" and not required_blocked:
                from product.host_bootstrap import bootstrap_host_state_isolated
                self.bootstrap = bootstrap_host_state_isolated(should_stop=lambda: self.stop_requested)
        except Exception as exc:
            self.market_access = {
                "checked_at": _now(), "environment": {}, "checks": [],
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }

    def maybe_reprobe_market_access(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_market_probe < MARKET_REPROBE_SECONDS:
            return
        if self._market_probe_thread is not None and self._market_probe_thread.is_alive():
            return
        self._last_market_probe = now
        self._market_probe_thread = threading.Thread(
            target=self._probe_market_access_worker,
            name="quantterm-market-egress-probe", daemon=True,
        )
        self._market_probe_thread.start()

    def acquire_machine_lock(self) -> None:
        path = machine_lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_fh = open(path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self.lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.lock_fh.close()
            self.lock_fh = None
            raise RuntimeError("another QuantTerm supervisor owns the machine lock") from exc
        _atomic_json(machine_owner_path(), {
            "pid": os.getpid(), "root": str(REPO_ROOT.resolve()),
            "runtime_root": str(runtime_root().resolve()), "sha": _git_sha(),
            "started_at": self.started_at,
        })

    def _record_restart(self, name: str) -> None:
        now = time.monotonic()
        q = self.restart_times[name]
        q.append(now)
        while q and now - q[0] > CRASH_LOOP_WINDOW_S:
            q.popleft()
        if len(q) > CRASH_LOOP_LIMIT:
            raise RuntimeError(f"{name} entered a crash loop ({len(q)} starts in {CRASH_LOOP_WINDOW_S:.0f}s)")

    def start_child(self, name: str) -> None:
        child = self.children[name]
        for dependency in child.spec.start_after:
            dep = self.children[dependency]
            if not dep.alive or not dep.spec.health():
                return
        self._record_restart(name)
        child.start()
        child.restarts += 1

    def start_all(self) -> None:
        for name in ("autonomy", "market_ops", "market_api", "report_api"):
            self.start_child(name)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and not self.children["market_api"].spec.health():
            if not self.children["market_api"].alive:
                break
            self.write_status(state="STARTING")
            time.sleep(0.5)
        self.start_child("frontend")

    def _kick_scan_worker(self) -> None:
        try:
            proc = subprocess.run(
                [sys.executable, "scripts/local_stack.py", "scan"], cwd=REPO_ROOT,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0:
                self.scan_kicked = True
        except Exception:
            pass

    def _kick_scan_once(self) -> None:
        """Schedule the first scan without ever blocking supervisor heartbeats.

        The scan command is allowed a 20s subprocess budget. Running it inline
        made the supervisor status heartbeat appear stale to the exact-SHA
        installer on slower Intel Macs even though every child process was
        alive. Keep the bounded scan, but execute it off the supervision loop.
        """
        if self.scan_kicked:
            return
        if self._scan_kick_thread is not None and self._scan_kick_thread.is_alive():
            return
        if not self.children["market_api"].spec.health() or not _market_ops_health():
            return
        self._scan_kick_thread = threading.Thread(
            target=self._kick_scan_worker,
            name="quantterm-startup-scan",
            daemon=True,
        )
        self._scan_kick_thread.start()

    def _supervise_child(self, child: Child) -> None:
        if not child.alive:
            child.last_health_ok = False
            child.close_log()
            self.start_child(child.spec.name)
            return
        try:
            healthy = bool(child.spec.health())
        except Exception:
            healthy = False
        child.last_health_ok = healthy
        if healthy:
            child.health_failures = 0
            child.health_bad_since = None
            return
        if time.time() - child.last_start < STARTUP_HEALTH_GRACE_S:
            return

        child.health_failures += 1
        if child.health_bad_since is None:
            child.health_bad_since = time.time()

        # An HTTP endpoint can be slow under swap while its process and socket are
        # still alive. Do not convert pressure into a restart storm.
        if child.spec.liveness is not None:
            try:
                if child.spec.liveness():
                    return
            except Exception:
                pass

        if time.time() - child.health_bad_since < HEALTH_FAILURE_WINDOW_S:
            return
        child.terminate()
        self.start_child(child.spec.name)

    def status_payload(self, *, state: str = "RUNNING", error: str = "") -> dict[str, Any]:
        now = time.time()
        return {
            "schema_version": 1,
            "state": state,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "heartbeat_at": _now(),
            "production_sha": _git_sha(),
            "runtime_root": str(runtime_root()),
            "live_locked_required": True,
            "error": error,
            "bootstrap": self.bootstrap,
            "market_access": self.market_access,
            "children": {
                name: {
                    "pid": child.proc.pid if child.proc else None,
                    "alive": child.alive,
                    "exit_code": (
                        child.proc.poll()
                        if child.proc is not None and child.proc.poll() is not None
                        else None
                    ),
                    "healthy": child.last_health_ok,
                    "health_failures": child.health_failures,
                    "health_bad_for_s": None if child.health_bad_since is None else max(0.0, now - child.health_bad_since),
                    "starts": child.restarts,
                }
                for name, child in self.children.items()
            },
        }

    def write_status(self, **kwargs: Any) -> None:
        try:
            _atomic_json(runtime_path(STATUS_PATH), self.status_payload(**kwargs))
        except Exception:
            pass

    def stop_all(self, *, terminal_state: str = "STOPPED", error: str = "") -> None:
        # Signal every child first, then wait once against a shared deadline.
        # Stopping them one by one (12 s grace each) could take over a minute,
        # while launchd SIGKILLs the supervisor a few seconds after bootout:
        # on the owner's Mac (2026-11-10) that left the autonomy writer running
        # as an orphan of PID 1 still holding the scheduler lock. Children run
        # in their own sessions, so launchd never reaps them for us.
        order = ("frontend", "market_api", "report_api", "market_ops", "autonomy")
        for name in order:
            self.children[name].signal_stop()
        deadline = time.monotonic() + STOP_GRACE_S
        for name in order:
            self.children[name].finish_stop(deadline)
        self.write_status(state=terminal_state, error=error)

    def run(self) -> int:
        terminal_state = "STOPPED"
        terminal_error = ""
        try:
            if not self._register_service_start():
                terminal_state = "FAILED"
                terminal_error = (
                    f"host service restart limit exceeded: more than {SERVICE_START_LIMIT} starts "
                    f"inside {SERVICE_START_WINDOW_S:.0f}s"
                )
                self.write_status(state=terminal_state, error=terminal_error)
                self._alert_failure_once(terminal_error)
                # Successful exit intentionally defeats launchd SuccessfulExit=false
                # and systemd Restart=on-failure, stopping an unbounded loop.
                return 0
            self.verify_safety()
            self.acquire_machine_lock()
            self._bootstrap_with_heartbeat()
            self.maybe_reprobe_market_access(force=True)
            self.start_all()
            # Populate child health before ever publishing RUNNING. The old
            # sequence wrote RUNNING with healthy=None for every child, which
            # made the installer treat a valid fresh generation as unproven and
            # eventually roll it back.
            for child in self.children.values():
                self._supervise_child(child)
            ready = all(
                child.alive and child.last_health_ok is True
                for child in self.children.values()
            )
            self.write_status(state="RUNNING" if ready else "STARTING")
            while not self.stop_requested:
                for child in self.children.values():
                    self._supervise_child(child)
                self._kick_scan_once()
                self.maybe_reprobe_market_access()
                ready = all(
                    child.alive and child.last_health_ok is True
                    for child in self.children.values()
                )
                self.write_status(state="RUNNING" if ready else "STARTING")
                time.sleep(HEARTBEAT_SECONDS)
            return 0
        except Exception as exc:
            terminal_state = "FAILED"
            terminal_error = f"{type(exc).__name__}: {exc}"[:300]
            self.write_status(state=terminal_state, error=terminal_error)
            self._alert_failure_once(terminal_error)
            print(f"HOST SUPERVISOR FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.stop_all(terminal_state=terminal_state, error=terminal_error)


def main() -> int:
    from data import egress_guard

    egress_guard.install()   # this process probes market routes itself; children install their own (13 Dec)
    supervisor = HostSupervisor()

    def _stop(_signum, _frame):
        supervisor.stop_requested = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
