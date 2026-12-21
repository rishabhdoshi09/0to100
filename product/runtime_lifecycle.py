"""Desk lifecycle from real process and job state.

Cheap: file reads, PID checks, port probes. No network scrapes, no scans.
"""
from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from core.runtime_paths import logs_dir

ROOT = Path(__file__).resolve().parents[1]
STARTING = "STARTING"
READY = "READY"
DEGRADED = "DEGRADED"
FAILED = "FAILED"
RECOVERING = "RECOVERING"
LIFECYCLES = (STARTING, READY, DEGRADED, FAILED, RECOVERING)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _pid_alive(pid: Any) -> bool:
    try:
        value = int(pid or 0)
    except (TypeError, ValueError):
        return False
    if value <= 1:
        return False
    try:
        os.kill(value, 0)
        return True
    except OSError:
        return False


def _port_open(port: int) -> bool:
    sock = socket.socket()
    sock.settimeout(0.25)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False
    finally:
        sock.close()


def _live_safety() -> dict[str, Any]:
    """Return canonical execution-boundary truth; unknown never becomes locked."""
    try:
        from product.live_execution_interlock import get_live_execution_state

        state = get_live_execution_state()
        verified = bool(state.verified)
        locked = bool(state.locked and not state.authorized) if verified else None
        return {
            "live_locked": locked,
            "live_lock_verified": verified,
            "live_execution_authorized": bool(state.authorized) if verified else None,
            "live_lock_status": str(state.status or ("LOCKED" if locked else "UNLOCKED")),
            "live_lock_reason": str(state.reason or ""),
            "live_lock_source": str(state.source or "product.live_execution_interlock"),
        }
    except Exception as exc:
        return {
            "live_locked": None,
            "live_lock_verified": False,
            "live_execution_authorized": None,
            "live_lock_status": "UNVERIFIED",
            "live_lock_reason": f"Canonical live-execution interlock could not be verified: {exc}",
            "live_lock_source": "product.live_execution_interlock",
        }


# The autonomy supervisor's own states, mapped once. Liveness is not
# capability: a supervisor can be running perfectly while unable to do
# anything, and the component must report the second, not the first.
_AUTONOMY_STATE_TO_COMPONENT = {
    "OBSERVING": READY,
    "PAPER_ACTIVE": READY,
    "RESEARCHING": READY,
    "DATA_READY": READY,
    "DATA_REFRESHING": READY,
    "STARTING": STARTING,
    "AUTH_REQUIRED": DEGRADED,
    "DATA_BLOCKED": DEGRADED,
    "DEGRADED": DEGRADED,
    "HALTED": DEGRADED,
    "UNKNOWN": STARTING,
}


def _component(name: str, status: str, *, detail: str = "", pid: Any = None) -> dict[str, Any]:
    """One runtime component, with status and detail forced to agree.

    The same defect the system-health lanes had lives here on a different
    surface: status measured whether a process was alive while detail
    described what it could actually do, so the desk reported

        autonomy | READY | DATA_BLOCKED

    An operator reads the status word. A component whose own detail describes
    a blocked or degraded condition is not READY, whatever its PID says.
    """
    state = str(status or STARTING)
    text = detail or ""
    contradiction = ""
    if state == READY:
        try:
            from product.system_health_contract import detail_contradicts_healthy

            contradiction = detail_contradicts_healthy(text)
        except Exception:
            contradiction = ""
        if contradiction:
            state = DEGRADED
    row = {
        "name": name,
        "status": state,
        "detail": text,
        "pid": int(pid) if _pid_alive(pid) else None,
    }
    if contradiction:
        row["status_demoted_from"] = READY
        row["status_demoted_because"] = f"the component's own detail reports {contradiction!r}"
    return row


def _autonomy_component_status(autonomy: Mapping[str, Any], *, alive: bool) -> str:
    """Status from the supervisor's own state, the same place the detail comes from."""
    if not alive:
        return STARTING
    state = str(autonomy.get("state") or "").strip().upper()
    return _AUTONOMY_STATE_TO_COMPONENT.get(state, DEGRADED if state else STARTING)


def inspect_runtime(*, api_serving: bool = True) -> dict[str, Any]:
    """Return STARTING / READY / DEGRADED / FAILED / RECOVERING from live checks."""
    ops_path = Path(os.environ.get("QT_MARKET_OPS_RUNTIME") or (logs_dir() / "market_ops" / "runtime.json"))
    auto_status = Path(os.environ.get("QT_AUTONOMY_STATUS") or (logs_dir() / "autonomy" / "status.json"))
    auto_runtime = Path(os.environ.get("QT_AUTONOMY_RUNTIME") or (logs_dir() / "autonomy" / "runtime.json"))
    ops = _read_json(ops_path)
    autonomy = _read_json(auto_status)
    if not autonomy:
        autonomy = _read_json(auto_runtime)

    ops_pid = ops.get("worker_pid") or ops.get("pid")
    ops_hb = float(ops.get("heartbeat_epoch") or 0)
    ops_fresh = bool(ops_hb and (time.time() - ops_hb) <= 12)
    ops_alive = bool(ops.get("process_running") or ops.get("running")) and _pid_alive(ops_pid) and ops_fresh
    ops_known_dead = bool(ops) and (
        (ops.get("process_running") is False and not _pid_alive(ops_pid))
        or (bool(ops_pid) and not _pid_alive(ops_pid) and bool(ops_hb))
    )

    auto_pid = autonomy.get("scheduler_owner_pid") or autonomy.get("worker_pid")
    auto_alive = bool(autonomy.get("running") or autonomy.get("process_running")) and _pid_alive(auto_pid)

    api_listen = _port_open(8765)
    ui_listen = _port_open(5173)
    report_listen = _port_open(8766)

    history = {}
    try:
        from data.bhavcopy_runtime import official_history_freshness, status as history_status

        history = dict(official_history_freshness(history_status(load_cache=False), require_store=False))
    except Exception as exc:
        history = {"current": False, "ready": False, "reason_code": "HISTORY_PROBE_FAILED", "error": str(exc)[:200]}

    scan = _read_json(logs_dir() / "product" / "latest_momentum_scan.json")
    scan_status = "MISSING"
    scan_detail = "no saved whole-market scan"
    try:
        from product.startup_check import _scan_evidence_status

        expected_scan_session = str(
            history.get("available_session")
            if history.get("usable_for_scan")
            else history.get("expected_latest_completed_session")
            or history.get("available_session")
            or ""
        )[:10]
        scan_status, scan_detail = _scan_evidence_status(
            scan,
            expected_session=expected_scan_session,
        )
        scan_ok = scan_status in {"READY", "HEALTHY", "CURRENT"}
        scan_stale = scan_status == "STALE"
    except Exception:
        scan_ok = bool(scan.get("records") or scan.get("scanned_at"))
        scan_stale = False
        scan_detail = str(scan.get("scanned_at") or "no saved whole-market scan")

    history_current = bool(history.get("current"))
    history_usable = bool(history.get("usable_for_scan"))
    history_pending = bool(history.get("publication_pending"))
    history_present = bool(history.get("ready") or history.get("sessions") or history.get("available_session"))

    components = [
        _component(
            "api",
            READY if (api_serving or api_listen) else FAILED,
            detail="Terminal API is serving" if api_serving or api_listen else "Port 8765 is not listening",
        ),
        _component(
            "desk_ui",
            READY if ui_listen else STARTING,
            detail="Vite desk is listening" if ui_listen else "Desk UI is not on :5173 yet",
        ),
        _component(
            "market_ops",
            READY if ops_alive else (
                RECOVERING if _pid_alive(ops_pid) and not ops_fresh
                else (FAILED if ops_known_dead else STARTING)
            ),
            detail=(
                f"heartbeat {int(time.time() - ops_hb)}s ago" if ops_hb else "no heartbeat file"
            ),
            pid=ops_pid,
        ),
        _component(
            "autonomy",
            _autonomy_component_status(autonomy, alive=auto_alive),
            detail=str(autonomy.get("plain_state") or autonomy.get("state") or "not running"),
            pid=auto_pid,
        ),
        _component(
            "reports",
            READY if report_listen else STARTING,
            detail="Research-report API on :8766" if report_listen else "Report API not listening",
        ),
        _component(
            "official_history",
            READY if history_usable else (DEGRADED if history_present else FAILED),
            detail=(
                f"as of {history.get('available_session') or history.get('latest_date') or 'unknown'}"
                + (f" · {history.get('level')} (Upstox; "
                   + ("confirmed" if history.get("confirmed") else "provisional: rankings preliminary, new entries wait")
                   + ")" if str(history.get("level") or "OFFICIAL") != "OFFICIAL" else "")
                if history_current
                else (
                    f"usable through {history.get('available_session') or 'unknown'} · "
                    f"{history.get('expected_latest_completed_session') or 'next'} archive publishing"
                    if history_pending and history_usable
                    else str(history.get("reason_code") or history.get("error") or "official history not usable")
                )
            ),
        ),
        _component(
            "scan_artifact",
            READY if scan_ok else (DEGRADED if scan_stale or scan.get("records") or scan.get("scanned_at") else STARTING),
            detail=scan_detail,
        ),
    ]

    by_name = {row["name"]: row["status"] for row in components}
    reasons: list[str] = []
    if by_name["api"] == FAILED:
        reasons.append("Terminal API is not listening on :8765")
    if by_name["market_ops"] == FAILED:
        reasons.append("Market-operations worker is not alive")
    elif by_name["market_ops"] == RECOVERING:
        reasons.append("Market-operations heartbeat is stale; supervisor should restart it")
    if not history_usable:
        reasons.append(str(history.get("reason_code") or "Official NSE history is not usable"))
    if scan_stale:
        reasons.append("Saved whole-market scan is stale")
    elif not scan_ok and history_usable:
        reasons.append("Official history is usable but no matching scan artifact exists yet")

    operational_blockers: list[str] = []
    if by_name["api"] == FAILED:
        operational_blockers.append("api")
    if by_name["market_ops"] in {FAILED, RECOVERING, STARTING}:
        operational_blockers.append("market_ops")
    operational_ready = by_name["api"] == READY and by_name["market_ops"] == READY
    if by_name["api"] == FAILED or by_name["market_ops"] == FAILED:
        operational_status = FAILED
    elif by_name["market_ops"] == RECOVERING:
        operational_status = RECOVERING
    elif operational_ready:
        operational_status = READY
    else:
        operational_status = STARTING

    evidence_blockers: list[str] = []
    if not history_usable:
        evidence_blockers.append("official_history")
    if not scan_ok:
        evidence_blockers.append("scan_artifact")
    evidence_ready = history_usable and scan_ok
    if evidence_ready:
        evidence_status = READY
    elif scan_stale or (history_present and not history_usable):
        evidence_status = DEGRADED if (history_present or scan_stale or scan.get("records")) else FAILED
        if history_present and not history_usable:
            evidence_status = DEGRADED
        if scan_stale:
            evidence_status = DEGRADED
    elif history_present or scan.get("records") or scan.get("scanned_at"):
        evidence_status = STARTING
    else:
        evidence_status = FAILED

    if by_name["api"] == FAILED:
        lifecycle = FAILED
    elif by_name["market_ops"] == RECOVERING:
        lifecycle = RECOVERING
    elif by_name["market_ops"] == FAILED:
        lifecycle = FAILED
    elif operational_ready and evidence_ready:
        lifecycle = READY
    elif operational_ready and not evidence_ready:
        # Runtime is up; evidence is stale/missing. Do not call this STARTING.
        lifecycle = DEGRADED
    elif by_name["api"] == READY and by_name["market_ops"] in {STARTING, READY}:
        lifecycle = STARTING
    else:
        lifecycle = STARTING

    if lifecycle == READY and (not auto_alive or not report_listen):
        lifecycle = DEGRADED
        if not auto_alive:
            reasons.append("Autonomy supervisor is not running")
            operational_blockers.append("autonomy")
        if not report_listen:
            reasons.append("Research-report API is not listening")
            operational_blockers.append("reports")
        operational_ready = False
        operational_status = DEGRADED

    oldest_running = None
    active_age = None
    for lane, row in (ops.get("active") or {}).items():
        if not isinstance(row, dict):
            continue
        try:
            started = float(row.get("started_at") or 0)
        except (TypeError, ValueError):
            started = 0.0
        if started <= 0:
            continue
        age = time.time() - started
        if active_age is None or age > active_age:
            active_age = age
            oldest_running = {
                "lane": lane,
                "kind": row.get("kind"),
                "operation_id": row.get("operation_id"),
                "age_s": round(age, 1),
            }

    resources = {}
    try:
        from product.process_resources import RESOURCE_EXHAUSTED, RESOURCE_PRESSURE, resource_diagnostics

        resources = resource_diagnostics(
            api_pid=os.getpid() if api_serving else None,
            market_ops_pid=int(ops_pid) if ops_pid else None,
            oldest_running=oldest_running,
            active_operation_age_s=None if active_age is None else round(active_age, 1),
        )
        state = str(resources.get("state") or "")
        if state == RESOURCE_EXHAUSTED:
            lifecycle = FAILED
            operational_ready = False
            operational_status = FAILED
            if "resources" not in operational_blockers:
                operational_blockers.append("resources")
            reasons.insert(0, str(resources.get("reason") or "Resource exhausted"))
        elif state == RESOURCE_PRESSURE and lifecycle == READY:
            lifecycle = DEGRADED
            operational_status = DEGRADED
            reasons.append(str(resources.get("reason") or "Resource pressure"))
    except Exception as exc:
        resources = {"state": "UNKNOWN", "reason": f"resource probe failed: {exc}"[:200]}

    live_safety = _live_safety()
    live_lock_verified = live_safety.get("live_lock_verified") is True
    live_locked = live_safety.get("live_locked") if live_lock_verified else None
    if not live_lock_verified:
        lifecycle = FAILED
        operational_ready = False
        operational_status = FAILED
        if "live_execution_interlock" not in operational_blockers:
            operational_blockers.append("live_execution_interlock")
        reasons.insert(0, str(live_safety.get("live_lock_reason") or "Live execution interlock is unverified"))
    elif live_locked is not True:
        lifecycle = FAILED
        operational_ready = False
        operational_status = FAILED
        if "live_execution_interlock" not in operational_blockers:
            operational_blockers.append("live_execution_interlock")
        reasons.insert(0, str(live_safety.get("live_lock_reason") or "Live money is not locked"))

    if operational_ready and evidence_ready:
        reason = "Required services are alive and official history is current"
    elif operational_ready and not evidence_ready:
        reason = reasons[0] if reasons else "Runtime is operating; evidence is not fully ready"
    elif lifecycle == FAILED:
        reason = reasons[0] if reasons else "Operational runtime failed"
    else:
        reason = reasons[0] if reasons else "Desk is still coming up"

    return {
        "schema_version": 3,
        "lifecycle": lifecycle,
        "checked_at": _now(),
        "reason": reason,
        "reasons": reasons,
        "operational_ready": bool(operational_ready),
        "evidence_ready": bool(evidence_ready),
        "operational": {
            "ready": bool(operational_ready),
            "status": operational_status,
            "blockers": operational_blockers,
        },
        "evidence": {
            "ready": bool(evidence_ready),
            "status": evidence_status,
            "blockers": evidence_blockers,
        },
        "components": components,
        "history": {
            "current": bool(history.get("current")),
            "available_session": history.get("available_session") or history.get("latest_date") or "",
            "expected_session": history.get("expected_latest_completed_session") or "",
            "reason_code": history.get("reason_code") or "",
            # OFFICIAL, or FIXTURE in the CI acceptance lane (data/fixture_provenance.py)
            "provenance": history.get("provenance") or "UNKNOWN",
            "provenance_label": history.get("provenance_label") or "",
        },
        "resources": resources,
        "operating_state": operating_state(_operating_facts(components=components, history=history, scan_stale=scan_stale)),
        **live_safety,
    }


# ------------------------------------------------------------------------------------------- operating state --
#: Explicit operating states (owner directive 22 Dec 2026), most severe first. The desk is READY only when none
#: applies: a critical dependency that is unavailable is never reported as ready.
OPERATING_STATES = ("STORAGE_UNAVAILABLE", "BROKER_LOGIN_REQUIRED", "STALE_DATA", "DEGRADED", "NO_ELIGIBLE_TRADE",
                    "RESEARCH_DEFERRED", "READY")
_STATE_TEXT = {
    "STORAGE_UNAVAILABLE": "The runtime storage is not available: QuantTerm is paused and writes nothing.",
    "BROKER_LOGIN_REQUIRED": "Zerodha session is not valid: run the daily login (python main.py login) before the session.",
    "STALE_DATA": "Market data is stale: history or the saved scan is behind the expected session.",
    "DEGRADED": "A required component is degraded.",
    "NO_ELIGIBLE_TRADE": "Everything is working; no candidate cleared the gates this cycle.",
    "RESEARCH_DEFERRED": "Background research is deferred by the resource governor.",
    "READY": "Required services are alive, data is current and the broker session is valid.",
}


def operating_state(facts: Mapping[str, Any]) -> dict[str, Any]:
    """Pure: every applicable state from the facts, and the most severe one as ``state``."""
    flags = []
    if facts.get("storage_ok") is False:
        flags.append("STORAGE_UNAVAILABLE")
    if facts.get("broker_ready") is False:
        flags.append("BROKER_LOGIN_REQUIRED")
    if facts.get("history_current") is False or facts.get("scan_stale") is True:
        flags.append("STALE_DATA")
    if facts.get("degraded_components"):
        flags.append("DEGRADED")
    if str(facts.get("paper_eligibility") or "") == "NO_ELIGIBLE_TRADE":
        flags.append("NO_ELIGIBLE_TRADE")
    if facts.get("research_deferred") is True:
        flags.append("RESEARCH_DEFERRED")
    state = min(flags, key=OPERATING_STATES.index) if flags else "READY"
    return {"state": state, "flags": flags or ["READY"], "text": _STATE_TEXT[state],
            "details": {k: facts.get(k) for k in ("broker_state", "degraded_components", "paper_eligibility_as_of",
                                                   "research_reasons") if facts.get(k)}}


def _operating_facts(*, components: list[dict[str, Any]], history: Mapping[str, Any], scan_stale: bool) -> dict[str, Any]:
    """Facts for operating_state from what this process already holds or persisted state (no network)."""
    facts: dict[str, Any] = {"history_current": bool(history.get("current")), "scan_stale": bool(scan_stale)}
    try:
        from core.runtime_paths import runtime_root
        facts["storage_ok"] = runtime_root().exists()
    except Exception:
        facts["storage_ok"] = False
    facts["degraded_components"] = [c["name"] for c in components
                                    if c.get("status") in (DEGRADED, FAILED, RECOVERING) and c["name"] != "scan_artifact"]
    try:
        from product.operator_health import _broker_lane
        lane = _broker_lane()
        facts["broker_state"] = lane.get("state") or lane.get("auth_status")
        facts["broker_ready"] = (False if lane.get("login_required") else True if lane.get("auth_ready")
                                 else None)                    # CHECKING / provider trouble: unknown, never READY
    except Exception:
        facts["broker_ready"] = None                                   # unknown is not READY, but not a login demand
    try:
        reports = logs_dir() / "autonomy" / "paper_cycle_reports"
        latest = max(reports.glob("*.jsonl"), default=None)
        if latest is not None:
            last = [line for line in latest.read_text(encoding="utf-8").splitlines() if line.strip()][-1]
            row = json.loads(last)
            facts["paper_eligibility"] = row.get("eligibility")
            facts["paper_eligibility_as_of"] = row.get("as_of")
    except Exception:
        pass
    try:
        import os
        root = os.environ.get("QT_RESEARCH_SUPERVISOR_ROOT", "").strip()
        if root:
            ticks = Path(root) / "ticks.jsonl"
            with ticks.open("rb") as fh:
                fh.seek(max(0, ticks.stat().st_size - 16384))
                tail = [line for line in fh.read().decode("utf-8", "ignore").splitlines() if line.strip()]
            gov = ((json.loads(tail[-1]).get("research") or {}).get("governor") or {}) if tail else {}
            if gov:
                facts["research_deferred"] = not gov.get("allowed")
                facts["research_reasons"] = gov.get("reasons")
    except Exception:
        pass
    return facts
