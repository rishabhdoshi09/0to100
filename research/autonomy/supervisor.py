"""The single durable scheduler and mutation owner for QuantTerm PAPER_AUTO."""
from __future__ import annotations

import json
import os
import time
from datetime import date as _date, timedelta
from pathlib import Path

from research.autonomy import job_store as JS
from research.autonomy import schedules as SCH
from research.autonomy import supervisor_state as ST
from research.autonomy import health as H
from research.autonomy import jobs as JOBS
from research.autonomy import controls as CTRL
from research.autonomy.dialogue import DialogueLog, Record, OPERATIONAL_INCIDENT
from core.runtime_paths import logs_path

_MAX_ATTEMPTS = 5
_BASE_BACKOFF_S = 2.0
_MAX_BACKOFF_S = 300.0


class SingleInstanceLock:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def acquire(self) -> bool:
        try:
            import fcntl
            self._fh = open(self.path, "w")
            try:
                fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._fh.close(); self._fh = None
                return False
            self._fh.write(str(os.getpid())); self._fh.flush()
            return True
        except Exception:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode()); os.close(fd)
                return True
            except FileExistsError:
                return False

    def release(self) -> None:
        try:
            if self._fh is not None:
                import fcntl
                fcntl.flock(self._fh, fcntl.LOCK_UN)
                self._fh.close()
            if self.path.exists():
                self.path.unlink()
        except Exception:
            pass


class Supervisor:
    def __init__(self, root, *, deps=None, clock=None, owner="supervisor"):
        import time
        self.clock = clock or time.time
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner = owner
        self.deps = deps or JOBS.Deps(self.root)
        from research.autonomy.live_feed import LiveFeedController
        self.live_feed = LiveFeedController(self.root / "live_feed.json")
        if isinstance(self.deps, JOBS.Deps):
            self.deps.live_feed = self.live_feed
        self.jobs = JS.JobStore(self.root / "jobs.db", clock=self.clock)
        self.controls = CTRL.ControlStore(self.root / "controls.db")
        self._state_persist = ST.StatePersistence(self.root / "state.json")
        self.state = self._state_persist.load()
        self.dialogue = DialogueLog(self.root / "dialogue.jsonl")
        from research.autonomy.incident_store import IncidentStore
        self.incidents = IncidentStore(self.root / "incidents.json")
        self.lock = SingleInstanceLock(self.root / "supervisor.lock")
        self._status_path = self.root / "status.json"
        self._failures_path = self.root / "failures.json"
        self._owner_path = self.root / "owner_state.json"
        self.failures = self._load_failures()
        self.owner_state = self._load_owner_state()
        if self.owner_state.get("new_entries_paused"):
            self.failures.add(H.OWNER_PAUSED)
        else:
            self.failures.discard(H.OWNER_PAUSED)
        self._save_failures()
        self._stop = False
        self._running = False
        self._started_at = None
        self._boot_retained_state = False

    def _load_failures(self) -> set:
        try:
            raw = set(json.loads(self._failures_path.read_text(encoding="utf-8")))
        except Exception:
            raw = set()
        return H.canonicalize_failures(raw)

    def _save_failures(self) -> None:
        from core.atomic_io import atomic_write_text
        atomic_write_text(self._failures_path, json.dumps(sorted(self.failures)))

    def _load_owner_state(self) -> dict:
        try:
            data = json.loads(self._owner_path.read_text(encoding="utf-8"))
            return {
                "paper_auto_enabled": bool(data.get("paper_auto_enabled", True)),
                "new_entries_paused": bool(data.get("new_entries_paused", False)),
                "halted": bool(data.get("halted", False)),
                "observe_only_date": str(data.get("observe_only_date") or "")[:10],
                "completed_snapshot_id": str(data.get("completed_snapshot_id") or ""),
                "completed_snapshot_at": str(data.get("completed_snapshot_at") or ""),
                "completed_session_date": str(data.get("completed_session_date") or "")[:10],
            }
        except Exception:
            enabled = True
            try:
                cfg = json.loads(logs_path("intelligence", "paper_config.json").read_text())
                enabled = bool(cfg.get("enabled", True))
            except Exception:
                pass
            return {
                "paper_auto_enabled": enabled,
                "new_entries_paused": not enabled,
                "halted": False,
                "observe_only_date": "",
                "completed_snapshot_id": "",
                "completed_snapshot_at": "",
                "completed_session_date": "",
            }

    def _save_owner_state(self) -> None:
        from core.atomic_io import atomic_write_text
        # The owner's pause/halt must survive a disk disconnect: full flush.
        atomic_write_text(self._owner_path, json.dumps(self.owner_state, indent=2), durable=True)

    def start(self) -> bool:
        if not self.lock.acquire():
            return False
        os.environ["QT_AUTONOMY_OWNER"] = "1"
        self._running = True
        self._started_at = self.clock()
        try:
            from product.decision_simulation_gate import begin_startup
            begin_startup()
        except Exception:
            pass
        persisted = str(self.state.state or ST.STARTING)
        # Restart must not wipe a durable operational state back to STARTING.
        # AUTH_HEALTH is a broker probe; it is not a reason to forget DATA_READY.
        if persisted in ST.STATES and persisted != ST.STARTING:
            self._boot_retained_state = True
            self._transition(
                persisted,
                "owner_resume",
                "Supervisor re-acquired the lock and retained the last persisted operational state.",
                "start",
            )
        else:
            self._boot_retained_state = False
            self._transition(ST.STARTING, "boot", "Supervisor acquired the single mutation-owner lock.", "start")
        # Leftover BLOCKED CA/universe rows from when the ledger files were
        # missing must retry now that the jobs actually fetch official NSE data.
        try:
            self.jobs.unblock_dependency(JOBS.DEP_CA_SOURCE)
            self.jobs.unblock_dependency(JOBS.DEP_UNIVERSE_SOURCE)
        except Exception:
            pass
        # A previous process may have died while an exactly-once automatic
        # PAPER_CYCLE was RUNNING. Replaying that unknown partial mutation after
        # restart is unsafe; retire it fail-closed and wait for a new data identity.
        self._retire_orphaned_paper_mutations()

        # Legacy recurring rows from the old time-bucket scheduler must not fire
        # after an upgrade. Manual controls use "manual:" keys and are preserved.
        self._retire_legacy_recurring_work()
        self._retire_obsolete_data_refresh_work()
        if hasattr(self.deps, "notify_online"):
            try:
                self.deps.notify_online()
            except Exception:
                pass
        if hasattr(self.deps, "replay_scan_alerts"):
            try:
                self.deps.replay_scan_alerts()
            except Exception:
                pass
        return True

    def _transition(self, to_state, reason, explanation, trigger, snapshot_id=None):
        self.state.transition(to_state, reason_code=reason, explanation=explanation, trigger=trigger,
                              snapshot_id=snapshot_id)
        self._state_persist.save(self.state)
        self._write_status()

    def heartbeat(self):
        self._write_status()

    def _retire_orphaned_paper_mutations(self) -> None:
        """Fail closed on an automatic paper mutation left RUNNING across restart.

        Once this process owns the single-instance lock, any persisted RUNNING
        snapshot_paper row belongs to a dead predecessor. Its mutation boundary is
        unknown, so retrying it could duplicate a paper entry. Preserve the row as
        terminal failure and require a new snapshot identity (or explicit manual
        operator action) for any later paper attempt.
        """
        for job in self.jobs.list(limit=2000):
            key = str(job.idempotency_key or "")
            if (
                job.job_type == SCH.PAPER_CYCLE
                and job.status == JS.RUNNING
                and key.startswith((
                    "snapshot_paper:",
                    "snapshot_slot_paper:",
                    "snapshot_manage:",
                ))
            ):
                self.jobs.complete(
                    job.job_id,
                    JS.PERMANENT_FAILED,
                    result_summary=(
                        "orphaned automatic paper cycle retired after restart; "
                        "unknown partial mutation will not be replayed"
                    ),
                    error_code="ORPHANED_PAPER_CYCLE_RESTART",
                    error_message=(
                        "previous supervisor exited while snapshot paper mutation was RUNNING"
                    ),
                )

    _SLOT_PREFIXES = ("snapshot_slot_scan:", "snapshot_slot_paper:", "snapshot_manage:")

    @classmethod
    def _slot_session_date(cls, idempotency_key: str) -> str:
        """The session of an intraday slot key (``<prefix><snap>:<YYYY-MM-DD>:<slot>``), else ""."""
        key = str(idempotency_key or "")
        if not key.startswith(cls._SLOT_PREFIXES):
            return ""
        parts = key.rsplit(":", 2)
        if len(parts) != 3:
            return ""
        try:
            return _date.fromisoformat(parts[1]).isoformat()
        except ValueError:
            return ""

    @staticmethod
    def _past_session_slot(session_date: str, now_ist) -> bool:
        """True only for a parseable slot session strictly before today's IST date."""
        if not session_date or now_ist is None:
            return False
        try:
            return _date.fromisoformat(str(session_date)[:10]) < now_ist.date()
        except (TypeError, ValueError, AttributeError):
            return False

    def _retire_legacy_recurring_work(self) -> None:
        """Retire only rows owned by the superseded recurring scheduler.

        New durable identities survive restart:
          snapshot_*         -> one real forward scan/paper transaction
          forward_*          -> once/session forward settlement/learning/research
          hist_*             -> closed-market historical paper/learning/research
          *:eod              -> once/session official-data recovery
          bhavcopy_update:<day>:catchup:<hour>
                             -> missed-EOD archive recovery after host downtime
          eod:scan:<active>  -> the EOD rescan of the current snapshot
          index_warmup:<day> -> tonight's/last session's reference upkeep

        Manual controls always survive.

        This runs on EVERY tick, so anything the current scheduler enqueues
        must be recognised here. It used to cancel the EOD rescan
        (``eod:scan:<snap>``) and the nightly ``index_warmup:<day>`` within
        ~15 s of enqueueing them (owner's Mac, 2026-11-09 and 2026-11-11): the
        desk then had no verified scan from the close until the next morning's
        first intraday slot, and the Kite index store froze on 2026-10-01.
        """
        active_snapshot = ""
        upkeep_days: set[str] = set()
        now_ist = None
        try:
            active_snapshot = str(self.deps.active_snapshot_id() or "")
        except Exception:
            active_snapshot = ""
        try:
            now_ist = self.deps.now_ist()
            upkeep_days.add(now_ist.date().isoformat())
            last = SCH.last_completed_session_date(now_ist, self.deps.holidays())
            if last:
                upkeep_days.add(str(last)[:10])
        except Exception:
            pass
        try:
            for job in self.jobs.list(limit=2000):
                if job.status not in {JS.PENDING, JS.BLOCKED}:
                    continue
                key = str(job.idempotency_key or "")
                if key.startswith("manual:"):
                    continue

                retire = False
                slot_session = Supervisor._slot_session_date(key)
                if slot_session and Supervisor._past_session_slot(slot_session, now_ist):
                    # An intraday slot belongs to its own session. After a host
                    # outage its scan snapshot cannot certify entries, and the
                    # current session's slots manage the open book.
                    self.jobs.complete(
                        job.job_id,
                        JS.CANCELLED,
                        result_summary=f"retired intraday slot of past session {slot_session}",
                    )
                    continue
                if job.job_type == SCH.NEWS_REFRESH:
                    retire = True
                elif job.job_type == SCH.MARKET_SCAN:
                    try:
                        from product.decision_simulation_gate import current_startup_id
                        current_startup = current_startup_id()
                    except Exception:
                        current_startup = ""
                    retire = not (
                        key.startswith("snapshot_scan:")
                        or key.startswith("snapshot_slot_scan:")
                        or (
                            current_startup
                            and key.startswith(f"startup_discovery_scan:{current_startup}:")
                        )
                        # The EOD rescan is only worth running for the snapshot
                        # that is still active; an older one is superseded.
                        or (
                            bool(active_snapshot)
                            and key == f"eod:scan:{active_snapshot}"
                        )
                    )
                elif job.job_type == SCH.PAPER_CYCLE:
                    retire = not (
                        key.startswith("snapshot_paper:")
                        or key.startswith("snapshot_slot_paper:")
                        or key.startswith("snapshot_manage:")
                    )
                elif job.job_type == SCH.OUTCOME_RESOLUTION:
                    retire = not key.startswith("forward_outcome:")
                elif job.job_type == SCH.LEARNING_CYCLE:
                    retire = not (
                        key.startswith("forward_learning:")
                        or key.startswith("hist_learning:")
                    )
                elif job.job_type == SCH.RESEARCH_CYCLE:
                    retire = not (
                        key.startswith("forward_research:")
                        or key.startswith("hist_research:")
                        or key.startswith("research_replan:")
                        or key == SCH.OUTCOME_DISCOVERY_KEY
                        or key.startswith((SCH.OUTCOME_PROGRAMME_PREFIX, SCH.OUTCOME_FRONTIER_PREFIX,
                                              SCH.ECONOMIC_READINESS_PREFIX))
                    )
                elif job.job_type == SCH.HISTORICAL_PAPER_CYCLE:
                    retire = not key.startswith("hist_paper:")
                elif job.job_type == SCH.DATA_REFRESH:
                    retire = False  # current session + eod refresh are both valid
                elif job.job_type == SCH.BHAVCOPY_UPDATE:
                    retire = not (key.endswith(":eod") or ":catchup:" in key or ":special:" in key)
                elif job.job_type in {
                    SCH.CORPORATE_ACTIONS,
                    SCH.UNIVERSE_HISTORY,
                }:
                    # start() deliberately unblocks these durable official-data
                    # recovery jobs. Cancelling them here would undo recovery in
                    # the same startup transaction.
                    retire = False
                elif job.job_type == SCH.INDEX_WARMUP:
                    # _enqueue_reference_upkeep owns index_warmup:<session>.
                    # Keep the current one; rows from older days are legacy.
                    day = key[len("index_warmup:"):] if key.startswith("index_warmup:") else ""
                    retire = day not in upkeep_days
                elif job.job_type in {
                    SCH.LONG_TERM_SCAN,
                    SCH.LONG_TERM_REFRESH,
                    SCH.INSTRUMENT_REFRESH,
                }:
                    retire = True

                if retire:
                    self.jobs.complete(
                        job.job_id,
                        JS.CANCELLED,
                        result_summary="retired legacy recurring scheduler row",
                    )
        except Exception:
            pass


    def _retire_obsolete_data_refresh_work(self) -> None:
        """Keep at most one relevant automatic DATA_REFRESH intent.

        DATA_REFRESH is a canonical snapshot refresh, not an append-only queue.
        Old session rows may survive an unclean shutdown. When official history
        is already usable under the canonical freshness policy, those historical
        intents are obsolete and must not keep the desk in DATA_REFRESHING.

        If data is genuinely stale, preserve one newest recovery intent so the
        safety gate remains fail-closed and the system can recover autonomously.
        Manual refresh controls are never touched.
        """
        try:
            now_ist = self.deps.now_ist()
            today = now_ist.date().isoformat()
            rows = [
                job for job in self.jobs.list(limit=2000)
                if job.job_type == SCH.DATA_REFRESH
                and job.status in {JS.PENDING, JS.BLOCKED}
                and not str(job.idempotency_key or "").startswith("manual:")
            ]
            if not rows:
                return

            def session_key(job):
                key = str(job.idempotency_key or "")
                parts = key.split(":")
                return parts[1] if len(parts) >= 2 and parts[0] == "data_refresh" else ""

            today_rows = [job for job in rows if session_key(job) == today]
            keep_ids = set()

            if today_rows:
                # During the cash session the normal current-session refresh is
                # authoritative. In the EOD publication window prefer the stricter
                # :eod intent. Outside both, keep only the newest current-day row.
                holidays = self.deps.holidays() if hasattr(self.deps, "holidays") else None
                if SCH.in_eod_window(now_ist, holidays):
                    preferred = [j for j in today_rows if str(j.idempotency_key or "").endswith(":eod")]
                elif SCH.market_is_open(now_ist, holidays):
                    preferred = [j for j in today_rows if not str(j.idempotency_key or "").endswith(":eod")]
                else:
                    preferred = []
                candidates = preferred or today_rows
                candidates = sorted(
                    candidates,
                    key=lambda j: (float(j.scheduled_for or 0.0), str(j.job_id)),
                    reverse=True,
                )
                keep_ids.add(candidates[0].job_id)
            else:
                try:
                    from product.readiness import official_history
                    usable = bool((official_history() or {}).get("usable_for_scan"))
                except Exception:
                    usable = False
                if not usable:
                    # Genuine stale/missing data: preserve one newest recovery
                    # intent. We do not cancel the only path that can clear the
                    # freshness blocker.
                    newest = max(
                        rows,
                        key=lambda j: (float(j.scheduled_for or 0.0), str(j.job_id)),
                    )
                    keep_ids.add(newest.job_id)

            for job in rows:
                if job.job_id in keep_ids:
                    continue
                self.jobs.complete(
                    job.job_id,
                    JS.CANCELLED,
                    result_summary="obsolete data-refresh intent retired by canonical freshness truth",
                )
        except Exception:
            # Scheduler cleanup must never weaken the underlying data gate.
            return


    def _activity_truth(self) -> dict:
        try:
            from research.autonomy.runtime_truth import derive_activity
            return derive_activity(
                self.jobs.list(limit=2000),
                now_epoch=float(self.clock()),
            )
        except Exception as exc:
            return {
                "activity": "UNKNOWN",
                "busy": False,
                "current_jobs": [],
                "current_count": 0,
                "primary_job": {},
                "source": "runtime_truth_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _resource_budget(self) -> dict:
        try:
            from research.autonomy.resource_governor import assess
            return assess(self.jobs.list(limit=2000), now_epoch=float(self.clock()))
        except Exception as exc:
            return {
                "historical_replay_allowed": False,
                "decision": "DEFER_HISTORICAL_REPLAY",
                "reason": f"resource governor unavailable: {type(exc).__name__}",
                "learning_allowed": True,
                "research_allowed": True,
                "live_money_unchanged": True,
            }

    def _write_status(self):
        caps = H.capabilities(self.failures)
        d = self.state.as_dict()
        activity_truth = self._activity_truth()
        last_cycle = {}
        if isinstance(self.deps, JOBS.Deps):
            try:
                from research.auto_research.scheduler import get_brain
                last_cycle = dict(get_brain().state.last_intel_cycle or {})
            except Exception:
                last_cycle = {}
        d.update({
            "heartbeat_ist": ST._now_ist_iso(), "active_failures": sorted(self.failures),
            "capabilities": caps, "overdue_critical": [j.job_type for j in self.jobs.overdue_critical()],
            "jobs": self._job_counts(), "owner_state": dict(self.owner_state),
            "scheduler_owner_pid": os.getpid(), "scheduler_of_record": "quantterm-autonomy",
            "process_running": bool(self._running), "last_cycle": last_cycle,
            "live_feed": self.live_feed.health(),
            "resource_governor": self._resource_budget(),
            "activity_truth": activity_truth,
            "current_activity": activity_truth.get("activity", "UNKNOWN"),
        })
        from core.atomic_io import atomic_write_text
        atomic_write_text(self._status_path, json.dumps(d, indent=2, default=str))

    def _job_counts(self) -> dict:
        counts = {}
        for job in self.jobs.list(limit=1000):
            counts[job.status] = counts.get(job.status, 0) + 1
        return counts

    def _enqueue_daily_foundation(self, now_ist, session_date):
        """Automatic intraday trigger: DATA_REFRESH only.

        Price preparation/scan/paper form one snapshot transaction. Secondary
        foundation/news/research work must not interleave with or repeat it.
        """
        return self.jobs.enqueue(
            SCH.DATA_REFRESH,
            idempotency_key=SCH.data_refresh_key(session_date),
            critical=True,
        )

    def _ensure_decision_simulation_authority(self) -> bool:
        """Authorize simulation only for the current scan/thesis discovery identity.

        Startup approval remains durable, but it is not permission to use a stale
        decision projection after learning changes effective selection behavior or
        a newer scan replaces the approved scan. The current discovery projection
        must exist first. Live-money authority is independent and remains locked.
        """
        try:
            from product.decision_simulation_gate import (
                ensure_autonomous_approval,
                status,
            )

            gate = dict(status() or {})
            if not gate.get("discovery_ready"):
                return False
            if gate.get("approved"):
                return True
            approval = ensure_autonomous_approval()
            return bool(approval.get("accepted") and approval.get("approved"))
        except Exception as exc:
            self._incident(
                "DECISION_SIMULATION_AUTHORITY_ERROR",
                f"Decision Simulation authority check failed: {type(exc).__name__}: {exc}",
            )
            return False

    def _market_scan_in_flight(self) -> bool:
        """Do not spend minutes projecting discovery from a scan being replaced."""
        try:
            from core.runtime_paths import logs_dir
            runtime = json.loads(
                (logs_dir() / "market_ops" / "runtime.json").read_text(encoding="utf-8")
            )
            return any(
                str(row.get("kind") or "") == "MARKET_SCAN"
                for row in dict(runtime.get("active") or {}).values()
                if isinstance(row, dict)
            )
        except Exception:
            return False

    def _ensure_startup_trade_discovery(self) -> None:
        """Queue one current official-session scan before autonomous simulation.

        This is discovery only. Its idempotency key is not a snapshot_scan key,
        so scan completion cannot auto-enter PAPER_CYCLE until discovery is
        truthfully current and the simulation authority helper succeeds.
        """
        try:
            from product.decision_simulation_gate import current_startup_id, status

            # If the dedicated market worker is replacing the saved scan right
            # now, projecting the old one is guaranteed churn. Let the scan
            # finish and let the next supervisor tick build exactly one board.
            if self._market_scan_in_flight():
                return

            gate = dict(status() or {})
            if gate.get("discovery_ready"):
                self._ensure_decision_simulation_authority()
                return

            # A fresh persisted market scan already contains the expensive market
            # work. If learning changed the effective selection-policy/thesis
            # identity after that scan, refresh only the deterministic decision
            # projection. Key the durable job to both identities so repeated ticks
            # are idempotent and a later thesis change gets its own projection.
            scan_id = str(gate.get("scan_scanned_at") or "")
            long_term_id = str(gate.get("long_term_scanned_at") or "")
            thesis_hash = str(
                gate.get("current_thesis_hash")
                or gate.get("thesis_hash")
                or ""
            )
            if gate.get("scan_fresh") and scan_id and thesis_hash:
                evolution_fp = str(gate.get("current_evolution_policy_fingerprint") or "")
                self.jobs.enqueue(
                    SCH.DISCOVERY_REFRESH,
                    idempotency_key=SCH.discovery_refresh_key(
                        scan_id,
                        long_term_id,
                        thesis_hash,
                        evolution_fp,
                    ),
                    input_snapshot_id=scan_id,
                    critical=True,
                )
                return

            startup_id = current_startup_id()
            if not startup_id:
                return
            from product.readiness import official_history

            history = dict(official_history() or {})
            # Discovery may use the latest official session while the next archive is
            # still inside its explicit publication-grace window. Requiring
            # current here deadlocked weekend/off-session startup even though
            # the canonical freshness policy truthfully marked that history as
            # usable_for_scan. Never bypass a genuinely stale history gate.
            official_usable = bool(history.get("usable_for_scan"))
            identity = str(self.deps.active_snapshot_id() or "").strip()
            if not official_usable:
                # Discovery may bootstrap from the *verified current* Kite
                # snapshot when the public NSE archive lags. Scheduling a scan
                # is safe here: actual scan publication still validates the
                # immutable active snapshot and exact bar-date provenance.
                # Do not schedule stale snapshots or fabricated fallback bars.
                if not identity:
                    return
                info = dict(self.deps.active_snapshot_info() or {})
                if (
                    str(info.get("snapshot_id") or "") != identity
                    or str(info.get("source") or "").lower() != "kite"
                ):
                    return
                latest = str(info.get("latest_date") or "")[:10]
                from research.intelligence.data.nse_calendar import snapshot_freshness
                if not latest or not snapshot_freshness(latest).get("fresh"):
                    return
            else:
                latest = str(
                    history.get("available_session")
                    or history.get("latest_date")
                    or ""
                )[:10]
                if not latest:
                    return
            if not identity:
                identity = f"market:official_nse:{latest}"
            self.jobs.enqueue(
                SCH.MARKET_SCAN,
                idempotency_key=f"startup_discovery_scan:{startup_id}:{identity}",
                input_snapshot_id=identity,
            )
        except Exception as exc:
            self._incident(
                "DECISION_DISCOVERY_ERROR",
                f"Decision Simulation discovery repair failed: {type(exc).__name__}: {exc}",
            )
            return

    @staticmethod
    def _news_bucket(now_ist, market_open: bool) -> str:
        size = 5 if market_open else 20
        minute = now_ist.hour * 60 + now_ist.minute
        bucket = minute - minute % size
        return f"{bucket // 60:02d}{bucket % 60:02d}"

    def _enqueue_closed_market_replan(
        self,
        *,
        stage: dict | None,
        next_batch: dict | None,
        session_date: str,
    ):
        """Schedule one bounded research replan for an exhausted/stalled evidence state.

        The goal is not to manufacture busy work. When historical replay has no
        runnable batch, QuantTerm gets exactly one research pass for that durable
        evidence state. If nothing material changes, the idempotency key prevents
        an infinite loop. Only a changed request/evidence state or failure reason
        creates another pass; thesis changes produced by research do not.
        """
        stage = dict(stage or {})
        nxt = dict(next_batch or {})
        reason = str(nxt.get("reason") or "historical_scheduler_stalled")
        thesis_hash = str(stage.get("thesis_hash") or "")
        if not thesis_hash:
            try:
                from product.trading_thesis import manifest as thesis_manifest

                thesis_hash = str((thesis_manifest() or {}).get("thesis_hash") or "")
            except Exception:
                thesis_hash = ""
        processed = list(stage.get("processed_sessions") or [])
        request = {}
        try:
            from research.autonomy.evidence_acquisition import open_request_for_lane

            request = dict(open_request_for_lane("HISTORICAL_REPLAY") or {})
        except Exception:
            request = {}
        request_id = str(request.get("request_id") or "")

        # A request that asks historical replay for more samples cannot remain
        # OPEN once every currently settleable historical session is consumed.
        # Close it as PLATEAUED and hand the question back to research planning.
        if request and reason in {
            "historical_backlog_caught_up",
            "realized_information_gain_plateau",
            "no_eligible_information_gain",
            "strategy_replay_parity_unverified",
        }:
            try:
                from research.autonomy.evidence_progress import mark_historical_source_exhausted

                mark_historical_source_exhausted(
                    request,
                    reason=reason,
                    eligible_sessions=nxt.get("eligible_sessions"),
                    processed_sessions=nxt.get("processed_sessions", len(processed)),
                )
            except Exception as exc:
                self._incident(
                    "EVIDENCE_EXHAUSTION_WRITE_FAILED",
                    f"Could not persist historical evidence exhaustion: {type(exc).__name__}: {exc}",
                )

        state_token = json.dumps(
            {
                "phase": str(stage.get("phase") or ""),
                "batch_id": str(stage.get("batch_id") or ""),
                "processed": len(processed),
                "last_error": str(stage.get("last_error") or ""),
                "reason": reason,
                "eligible": nxt.get("eligible_sessions"),
                "sessions_total": nxt.get("sessions_total"),
            },
            sort_keys=True,
            default=str,
        )
        return self.jobs.enqueue(
            SCH.RESEARCH_CYCLE,
            idempotency_key=SCH.historical_replan_key(
                request_id=request_id,
                reason=reason,
                state_token=state_token,
            ),
            input_snapshot_id=request_id or thesis_hash or str(session_date or ""),
        )

    def _ensure_us_market_pipeline(self, now_ist) -> None:
        """Schedule one durable US scan/paper pass per 15-minute US slot.

        Scheduling authority stays here; execution runs on the dedicated
        market-operations US lane. US is PAPER only and has no live broker path.
        """
        if os.environ.get("QT_US_MARKET_ENABLED", "1").strip().lower() in {"0", "false", "off", "no"}:
            return
        try:
            from zoneinfo import ZoneInfo
            from data.us_data import us_market_open
            from operations.market_ops import LANES, US_MARKET_SCAN
            from operations.store import OperationStore, PENDING, RUNNING, SUCCEEDED
            from core.runtime_paths import logs_dir
            from core.market_scope import us_new_entries_allowed

            if not us_market_open(now_ist):
                return
            # India-only mode: no US universe scan and no new US entries, but
            # existing US paper positions are still supervised and settled.
            mode = "SCAN_AND_TRADE" if us_new_entries_allowed() else "SUPERVISE_ONLY"
            now_et = now_ist.astimezone(ZoneInfo("America/New_York"))
            minute = (now_et.minute // 15) * 15
            slot = f"{now_et.date().isoformat()}T{now_et.hour:02d}:{minute:02d}"
            store = OperationStore(logs_dir() / "market_ops" / "jobs.db")
            latest = dict(store.latest(US_MARKET_SCAN) or {})
            latest_payload = dict(latest.get("payload") or {})
            if str(latest_payload.get("slot") or "") == slot and (
                str(latest.get("status") or "") in {PENDING, RUNNING, SUCCEEDED}
                # The scan itself landed; rescanning this slot cannot repair the
                # paper step and would rerun the whole universe back to back.
                # A failed supervision pass retries next slot, not every tick.
                or str(latest.get("error_code") or "") in {
                    "US_PAPER_FEED_FAILED", "US_PAPER_SUPERVISION_FAILED",
                }
            ):
                return
            scope = str(os.environ.get("QT_US_SCAN_SCOPE") or "S&P 500").strip() or "S&P 500"
            store.enqueue(
                US_MARKET_SCAN,
                lane=LANES[US_MARKET_SCAN],
                requested_by="autonomy",
                payload={
                    "slot": slot,
                    "session_date": now_et.date().isoformat(),
                    "scope": scope,
                    "mode": mode,
                    "paper_only": True,
                    "live_locked": True,
                },
                deduplicate=True,
            )
        except Exception as exc:
            self._incident(
                "US_MARKET_SCHEDULER_ERROR",
                f"US paper-market scheduler: {type(exc).__name__}: {exc}",
            )


    def _ensure_fo_market_pipeline(self, now_ist, holidays) -> None:
        """Schedule one PAPER-only NSE F&O scan/mark per canonical market slot.

        The autonomy supervisor remains the sole scheduling authority. Intraday
        slots reuse the canonical 15-minute NSE scan cadence; one closing slot
        marks existing option positions after entries are already disabled.
        """
        if os.environ.get("QT_FO_DIRECTIONAL_ENABLED", "1").strip().lower() in {
            "0", "false", "off", "no",
        }:
            return
        try:
            from operations.market_ops import FNO_REFRESH, LANES
            from operations.store import (
                OperationStore, PENDING, RUNNING, SUCCEEDED, FAILED, BLOCKED,
            )
            from core.runtime_paths import logs_dir
            from research.intelligence.data import nse_calendar as CAL

            if not CAL.is_session(now_ist.date(), holidays):
                return

            slot = ""
            if SCH.in_scan_window(now_ist, holidays):
                slot = str(SCH.scan_slot(now_ist, holidays) or "")
            else:
                minute = now_ist.hour * 60 + now_ist.minute
                if (15 * 60 + 30) <= minute <= (15 * 60 + 40):
                    slot = "closing-1530"
            if not slot:
                return

            store = OperationStore(logs_dir() / "market_ops" / "jobs.db")
            latest = dict(store.latest(FNO_REFRESH) or {})
            latest_payload = dict(latest.get("payload") or {})
            attempted_states = {PENDING, RUNNING, SUCCEEDED, FAILED, BLOCKED}
            if (
                str(latest_payload.get("slot") or "") == slot
                and str(latest_payload.get("session_date") or "") == now_ist.date().isoformat()
                and str(latest.get("status") or "") in attempted_states
            ):
                return

            store.enqueue(
                FNO_REFRESH,
                lane=LANES[FNO_REFRESH],
                requested_by="autonomy",
                payload={
                    "slot": slot,
                    "session_date": now_ist.date().isoformat(),
                    "paper_only": True,
                    "live_locked": True,
                },
                deduplicate=True,
            )
        except Exception as exc:
            self._incident(
                "FNO_MARKET_SCHEDULER_ERROR",
                f"F&O paper-market scheduler: {type(exc).__name__}: {exc}",
            )

    def enqueue_due(self, now_ist=None):
        """Keep QuantTerm productive in both live and closed-market regimes.

        Cash market / entry window:
            AUTH -> DATA_REFRESH -> MARKET_SCAN -> real PAPER_CYCLE.

        Market closed (including weekends/holidays):
            current forward-paper settlement -> learning -> research, once/session;
            plus durable historical batches:
            PIT replay -> virtual historical paper -> learning -> research -> next batch.

        Historical evidence is explicitly HISTORICAL_REPLAY and cannot satisfy
        real-forward promotion requirements.
        """
        now_ist = now_ist or self.deps.now_ist()
        holidays = self.deps.holidays()
        self._release_stale_official_blocks()

        # US paper-market work is independent of NSE session state. The same
        # supervisor schedules it, while market-ops executes it on an isolated
        # lane so a US scan cannot block NSE paper/history learning.
        self._ensure_us_market_pipeline(now_ist)

        # Special sessions have their own hours. Run only official-data and
        # settlement work on this path, after publication can be verified.
        day = now_ist.date()
        if SCH.verified_special_cash_session(day, holidays):
            if now_ist.time() >= SCH.SPECIAL_ARCHIVE_POLL_START:
                Supervisor._enqueue_special_settlement(self, day, now_ist)
            return
        previous = day - timedelta(days=1)
        if SCH.verified_special_cash_session(previous, holidays):
            Supervisor._enqueue_special_settlement(self, previous, now_ist)

        # NSE F&O uses the same canonical 15-minute session clock as cash
        # discovery, but executes on its own PAPER-only market-ops lane.
        self._ensure_fo_market_pipeline(now_ist, holidays)

        # Never let historical backfill compete with the live cash session.
        if SCH.market_is_open(now_ist, holidays):
            if not SCH.in_scan_window(now_ist, holidays):
                self._ensure_scan_matches_snapshot()
                return
            session_date = now_ist.date().isoformat()
            self._revive_blocked_auth(session_date)
            self.jobs.enqueue(
                SCH.AUTH_HEALTH,
                idempotency_key=f"auth:{session_date}",
                critical=True,
            )
            data_job = self._enqueue_daily_foundation(now_ist, session_date)
            if getattr(data_job, "status", None) == JS.SUCCEEDED:
                snap = self._snapshot_token(
                    getattr(data_job, "output_snapshot_id", None),
                    None,
                )
                slot = str(SCH.scan_slot(now_ist, holidays) or "")
                self._ensure_snapshot_pipeline(
                    snap,
                    slot=slot,
                    session_date=session_date if slot else "",
                )

            # Discovery repair is independent of broker auth. A fresh persisted
            # scan may already exist while a long-term refresh or learned-thesis
            # change invalidates only its immutable decision projection. Each
            # 15-minute intraday scan slot is independently idempotent, so this
            # repair path never suppresses the next live scan→paper transaction.
            try:
                from product.decision_simulation_gate import status as decision_status

                gate = dict(decision_status() or {})
            except Exception:
                gate = {}
            if gate.get("discovery_ready") or (
                gate.get("scan_fresh") and gate.get("scan_scanned_at")
            ):
                self._ensure_startup_trade_discovery()
            return

        if os.environ.get("QT_OUTCOME_DISCOVERY_CHECKPOINT"):
            from research.autonomy.outcome_discovery import configured_checkpoint

            try:
                discovery = configured_checkpoint()
            except (ValueError, FileNotFoundError):
                discovery = None
            if discovery is not None and self._resource_budget().get("historical_replay_allowed"):
                from research.autonomy.discovery_programme import scheduler_key

                try:
                    key = scheduler_key()
                    if not key and os.environ.get("QT_FRONTIER_ARCHIVE"):
                        from research.autonomy.frontier_discovery import scheduler_key as frontier_key
                        key = frontier_key()
                except ValueError as exc:
                    self._incident("DISCOVERY_PROGRAMME_BLOCKED", str(exc))
                else:
                    if key:
                        self.jobs.enqueue(SCH.RESEARCH_CYCLE, idempotency_key=key)
                if os.environ.get("QT_ECONOMIC_RECEIPT"):
                    from research.autonomy.economic_readiness import configured_job
                    try:
                        economic = configured_job(discovery)
                    except (ValueError, FileNotFoundError) as exc:
                        self._incident("ECONOMIC_DATA_BLOCKED", str(exc))
                    else:
                        if economic:
                            self.jobs.enqueue(SCH.RESEARCH_CYCLE, idempotency_key=economic[0])

        # Closed market starts by finding today's best available trades from the
        # latest completed official session. Once fresh discovery is ready, the
        # supervisor automatically authorizes paper/history simulation.
        self._ensure_startup_trade_discovery()
        self._ensure_scan_matches_snapshot()
        self._ensure_closed_market_auth(now_ist)

        # Closed market: keep official completed-session data current once the
        # exchange publication window opens. These jobs never auto-chain a scan.
        self._maybe_weekly_backtest(now_ist, holidays)
        if SCH.in_eod_window(now_ist, holidays):
            session_date = now_ist.date().isoformat()
            self.jobs.enqueue(
                SCH.BHAVCOPY_UPDATE,
                idempotency_key=SCH.eod_bhavcopy_key(session_date),
            )
            self.jobs.enqueue(
                SCH.DATA_REFRESH,
                idempotency_key=SCH.eod_data_refresh_key(session_date),
                critical=True,
            )
            self._enqueue_reference_upkeep(session_date)
        else:
            self._enqueue_missed_eod_catchup(now_ist, holidays)

        # First preserve the genuine forward-paper learning loop once per session.
        # A BLOCKED outcome job does not prevent historical backfill from running.
        last_session = SCH.last_completed_session_date(now_ist, holidays)
        if last_session:
            self._enqueue_post_market_grind(now_ist, session_date=last_session)

        # Historical/present decision simulation is automatically authorized
        # only after fresh best-trade discovery. Existing forward positions may
        # still settle above, but no new historical learning work starts before
        # that freshness/discovery contract succeeds.
        if not self._ensure_decision_simulation_authority():
            return

        # F&O historical walk-forward: an independent, self-contained
        # scheduling path. It shares the equity path's resource-governor gate
        # (heavy historical replay yields to due/running current-market work)
        # but nothing else -- no phase state machine, no shared idempotency
        # keys, no early return. Any failure here is isolated: it can never
        # prevent the equity historical/learning/research scheduling below
        # from running, and it produces only COUNTERFACTUAL evidence that
        # cannot move ranking or touch live money (product.fno_evidence /
        # product.fno_historical_walkforward). The idempotency key folds in
        # today's date plus the checkpoint's own cursor so a tick that made
        # no progress (UP_TO_DATE) never spawns a duplicate job, while a
        # cursor that genuinely advanced gets a fresh key and keeps draining
        # the backlog across the same closed-market window.
        try:
            budget = self._resource_budget()
            if budget.get("historical_replay_allowed"):
                from product.fno_historical_loop import status as fno_walkforward_status

                fno_status = fno_walkforward_status()
                cursor_token = str(fno_status.get("cursor_date") or "start")
                self.jobs.enqueue(
                    SCH.FNO_HISTORICAL_WALKFORWARD,
                    idempotency_key=SCH.fno_walkforward_key(
                        f"{now_ist.date().isoformat()}:{cursor_token}"
                    ),
                )
        except Exception:
            pass

        # Then run historical virtual-paper batches whenever the cash market is
        # closed. Each batch has a durable cursor and cannot silently repeat.
        try:
            from product.historical_paper_loop import pending_stage, peek_next_batch

            stage = pending_stage()
            phase = str(stage.get("phase") or "IDLE")
            batch_id = str(stage.get("batch_id") or "")

            if phase == "AWAITING_LEARNING" and batch_id:
                # The worker may have finished and persisted this phase just
                # before a process restart, before the polling job got one last
                # chance to record SUCCEEDED. State is authoritative: retire
                # that stale poll row so it can never re-run an already-finished
                # historical batch after the cursor moves on.
                try:
                    completed_poll = self.jobs.find_by_type_and_key(
                        SCH.HISTORICAL_PAPER_CYCLE,
                        SCH.historical_paper_key(batch_id),
                    )
                    if (
                        completed_poll is not None
                        and completed_poll.status in {JS.PENDING, JS.BLOCKED}
                    ):
                        self.jobs.complete(
                            completed_poll.job_id,
                            JS.SKIPPED_IDEMPOTENT,
                            result_summary="historical worker completed before supervisor poll reconciliation",
                        )
                except Exception:
                    pass
                learning = self.jobs.enqueue(
                    SCH.LEARNING_CYCLE,
                    idempotency_key=SCH.historical_learning_key(batch_id),
                    input_snapshot_id=batch_id,
                )
                if self._finished_earlier(learning):
                    # Learning for this batch already succeeded in an earlier
                    # run; the deterministic key will never run it again.
                    from product.historical_paper_loop import mark_learning_complete
                    mark_learning_complete(batch_id)
                else:
                    self._retry_if_failed(learning, SCH.LEARNING_CYCLE,
                                          SCH.historical_learning_key(batch_id), batch_id)
                return
            if phase == "AWAITING_RESEARCH" and batch_id:
                research = self.jobs.enqueue(
                    SCH.RESEARCH_CYCLE,
                    idempotency_key=SCH.historical_research_key(batch_id),
                    input_snapshot_id=batch_id,
                )
                if self._finished_earlier(research):
                    from product.historical_paper_loop import mark_research_complete
                    mark_research_complete(batch_id)
                else:
                    self._retry_if_failed(research, SCH.RESEARCH_CYCLE,
                                          SCH.historical_research_key(batch_id), batch_id)
                return

            # Learning/research may consume already-produced evidence, but heavy
            # historical replay yields to due/running current-market work.
            budget = self._resource_budget()
            if not budget.get("historical_replay_allowed"):
                return

            if phase == "RUNNING" and batch_id:
                self.jobs.enqueue(
                    SCH.HISTORICAL_PAPER_CYCLE,
                    idempotency_key=SCH.historical_paper_key(batch_id),
                    input_snapshot_id=batch_id,
                )
                return
            if phase == "FAILED":
                # Do not skip the failed batch or advance its cursor. But also do
                # not leave a healthy supervisor silently IDLE for hours: surface
                # the failure and allow one bounded research replan on the evidence
                # that already exists.
                self._incident(
                    "HISTORICAL_PIPELINE_FAILED",
                    f"Historical replay is failed: {stage.get('last_error') or 'unknown error'}",
                )
                self._enqueue_closed_market_replan(
                    stage=stage,
                    next_batch={
                        "available": False,
                        "reason": "historical_phase_failed",
                    },
                    session_date=last_session or now_ist.date().isoformat(),
                )
                return


            handled, nxt = self._schedule_replay_batch(peek_next_batch)
            if handled:
                return

            # No runnable historical batch is still a meaningful scheduler
            # state. Give the Research Director one idempotent chance to close,
            # reframe or redirect the evidence request instead of emitting hours
            # of DATA_READY/IDLE heartbeats with no work due.
            self._enqueue_closed_market_replan(
                stage=stage,
                next_batch=nxt,
                session_date=last_session or now_ist.date().isoformat(),
            )
        except Exception as exc:
            self._incident(
                "HISTORICAL_SCHEDULER_ERROR",
                f"Closed-market historical scheduler: {type(exc).__name__}: {exc}",
            )


    _OFFICIAL_BLOCKERS = frozenset({
        JOBS.DEP_DATA, JOBS.DEP_OFFICIAL, JOBS.DEP_OUTCOME_DATA, "DATA_READY",
    })

    def _release_stale_official_blocks(self) -> None:
        """Old jobs blocked on generic DATA_READY can proceed on official bars."""
        try:
            from product.readiness import official_history

            hist = official_history()
        except Exception:
            hist = {}
        if not hist.get("current"):
            return
        for dep in self._OFFICIAL_BLOCKERS:
            try:
                self.jobs.unblock_dependency(dep)
            except Exception:
                continue

    def _official_retry_ready(self) -> bool:
        """True when official completed-session data could plausibly have landed.

        Official-data blockers are structural: the exchange has not published
        the session yet. Requeueing them on every 15-second tick re-ran the job
        thousands of times a day against a condition that cannot change until
        the next publication window.
        """
        until = float(getattr(self, "_official_retry_not_before", 0.0) or 0.0)
        return time.time() >= until

    def _defer_official_retry(self) -> None:
        try:
            delay = float(
                SCH.seconds_until_official_data_boundary(
                    self.deps.now_ist(),
                    self.deps.holidays() if hasattr(self.deps, "holidays") else None,
                )
            )
        except Exception:
            delay = 300.0
        self._official_retry_not_before = time.time() + max(60.0, delay)

    def _requeue_if_official_blocked(self, job):
        if job is None:
            return job
        if getattr(job, "status", None) == JS.BLOCKED and str(getattr(job, "blocked_on", "") or "") in self._OFFICIAL_BLOCKERS:
            if not self._official_retry_ready():
                # Still BLOCKED, truthfully, until the next publication window.
                return job
            try:
                self.jobs.requeue(job.job_id)
                self._defer_official_retry()
                return self.jobs.get(job.job_id)
            except Exception:
                return job
        return job

    def _enqueue_special_settlement(self, day, now_ist) -> None:
        if SCH.special_archive_available(day):
            job = self.jobs.enqueue(SCH.OUTCOME_RESOLUTION,
                                    idempotency_key=f"{SCH.forward_outcome_key(day.isoformat())}:special", critical=True)
            if getattr(job, "status", None) == JS.BLOCKED and job.blocked_on == JOBS.DEP_OUTCOME_DATA:
                self.jobs.requeue(job.job_id)
        else:
            bucket = now_ist.strftime("%Y-%m-%dT%H")
            self.jobs.enqueue(SCH.BHAVCOPY_UPDATE, idempotency_key=f"bhavcopy_update:{day}:special:{bucket}")

    def _enqueue_post_market_grind(self, now_ist=None, session_date: str | None = None) -> None:
        """Settle / learn / research after the cash session without a second scan."""
        now_ist = now_ist or self.deps.now_ist()
        holidays = self.deps.holidays()
        session_date = session_date or SCH.last_completed_session_date(now_ist, holidays)
        if not session_date:
            return
        self._release_stale_official_blocks()

        # Do not manufacture a failure while the exchange's completed-session
        # bar is not available yet. That is a structural publication wait, not
        # stale/corrupt runtime data. EOD refresh and historical learning may
        # continue; forward settlement starts only when its required session is
        # actually present.
        try:
            from product.readiness import official_history

            hist = official_history()
            available = str(
                hist.get("available_session")
                or hist.get("latest_date")
                or ""
            )[:10]
            if not available or available < str(session_date)[:10]:
                return
        except Exception:
            return

        if logs_path("product", SCH.RELATIVE_STRENGTH_REGISTRATION).is_file():
            self.jobs.enqueue(
                SCH.RELATIVE_STRENGTH_SHADOW,
                idempotency_key=f"relative_strength_shadow:{session_date}",
                critical=False,
            )

        outcome = self._requeue_if_official_blocked(self.jobs.enqueue(
            SCH.OUTCOME_RESOLUTION,
            idempotency_key=SCH.forward_outcome_key(session_date),
            critical=True,
        ))
        if getattr(outcome, "status", None) != JS.SUCCEEDED:
            return
        learning = self.jobs.enqueue(
            SCH.LEARNING_CYCLE,
            idempotency_key=SCH.forward_learning_key(session_date),
        )
        if getattr(learning, "status", None) == JS.SUCCEEDED:
            self.jobs.enqueue(
                SCH.RESEARCH_CYCLE,
                idempotency_key=SCH.forward_research_key(session_date),
            )
            # Evolution Engine: grade Challenger shadow decisions + re-check
            # promotion eligibility, once per session, after real learning
            # has run. Never gates/blocks the forward learning path above.
            self.jobs.enqueue(
                SCH.TOURNAMENT_CYCLE,
                idempotency_key=SCH.tournament_cycle_key(session_date),
            )

    def _snapshot_token(
        self,
        snapshot_id: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        """Stable identity for one authoritative data state.

        Prefer the genuine snapshot id. If the canonical refresh succeeded from
        an authoritative session without a broker snapshot, derive a namespaced
        token from its latest official/live session date. This token is identity
        only; it never pretends an official session is a broker snapshot.
        """
        sid = str(snapshot_id or self.deps.active_snapshot_id() or "").strip()
        if sid:
            return sid
        meta = dict(metadata or {})
        latest = str(
            meta.get("latest_date")
            or meta.get("session_date")
            or meta.get("available_session")
            or ""
        )[:10]
        if not latest:
            return ""
        source = str(meta.get("source") or "official_market").strip().lower()
        safe_source = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in source)
        return f"market:{safe_source}:{latest}"

    @staticmethod
    def _automatic_paper_identity(idempotency_key: str) -> tuple[bool, str, str]:
        """Return (automatic, session_date, slot) for automatic paper jobs."""
        key = str(idempotency_key or "")
        if key.startswith("snapshot_paper:"):
            return True, "", ""
        if key.startswith("snapshot_slot_paper:"):
            # snapshot_slot_paper_key(snapshot, session_date, slot) can be parsed
            # from the right even when the snapshot id contains colons.
            parts = key.rsplit(":", 2)
            if len(parts) == 3:
                return True, parts[-2], parts[-1]
        return False, "", ""

    def _pipeline_complete(
        self,
        snapshot_id: str,
        *,
        slot: str = "",
        session_date: str = "",
    ) -> bool:
        """Whether this exact automatic scan→paper transaction is complete.

        The official completed-session snapshot can stay unchanged throughout the
        cash session. Intraday opportunity state does not: live quotes, volume and
        breakout state evolve. Therefore completion is scoped to the deterministic
        15-minute scan slot when one is supplied, not to the whole daily snapshot.
        """
        snap = str(snapshot_id or "")
        owner_state = getattr(self, "owner_state", {}) or {}
        if not snap:
            return False
        if slot:
            return bool(
                snap == str(owner_state.get("completed_snapshot_id") or "")
                and str(slot) == str(owner_state.get("completed_scan_slot") or "")
                and str(session_date or "") == str(owner_state.get("completed_session_date") or "")
            )
        return snap == str(owner_state.get("completed_snapshot_id") or "")

    def _mark_snapshot_complete(
        self,
        snapshot_id: str,
        *,
        slot: str = "",
        session_date: str = "",
    ) -> None:
        snap = str(snapshot_id or "")
        if not snap:
            return
        if not hasattr(self, "owner_state") or self.owner_state is None:
            self.owner_state = {}
        now = self.deps.now_ist()
        self.owner_state["completed_snapshot_id"] = snap
        self.owner_state["completed_snapshot_at"] = (
            now.isoformat() if hasattr(now, "isoformat") else str(now)
        )
        self.owner_state["completed_session_date"] = str(
            session_date or now.date().isoformat()
        )
        self.owner_state["completed_scan_slot"] = str(slot or "")
        if hasattr(self, "_save_owner_state"):
            self._save_owner_state()

        # Legacy snapshot-only transactions may safely retire any pending rows
        # for that immutable snapshot. Slot-scoped intraday transactions must not
        # cancel a later 15-minute slot that may already have been queued.
        if slot:
            return
        try:
            self.jobs.cancel_pending_by_prefix(
                "news_refresh:",
                "market_scan:",
                "paper_cycle:",
                f"snapshot_scan:{snap}",
                f"snapshot_paper:{snap}",
                summary=f"snapshot {snap} terminal paper cycle completed",
            )
        except Exception:
            pass

    def _has_open_paper_positions(self) -> bool:
        try:
            payload = json.loads(
                logs_path("intelligence", "intel_book.json").read_text(encoding="utf-8")
            )
            return bool(payload.get("open") or payload.get("open_positions"))
        except Exception:
            return False

    AUTH_RETRY_S = 300.0

    BACKTEST_MAX_AGE_S = 6 * 24 * 3600

    BACKTEST_OVERDUE_S = 13 * 24 * 3600
    # A launched run that ends without saving (an exception, a thin store)
    # leaves the file old; without this the closed-market tick would relaunch
    # it every 15 s for the rest of the window.
    BACKTEST_RETRY_S = 6 * 3600

    @classmethod
    def _backtest_window_open(cls, now_ist, holidays=None, *, age_s: float | None = None) -> bool:
        """When the weekly calibration may run.

        The normal slot is the weekend from Saturday 09:00 IST (Friday's
        official archive is in by then). Saturday alone was not enough: on the
        owner's Mac the host slept lid-closed on battery from Thursday night to
        Sunday evening (2026-11-12 -> 2026-11-15), so the one Saturday chance
        passed and calibration stayed 86 days old. Any non-session day after
        that point (Sunday, an exchange holiday) also qualifies, and a run that
        is overdue by two cadences may use a weeknight 20:00-05:00 IST, well
        clear of the EOD window and the morning scan.
        """
        weekday, hour = now_ist.weekday(), now_ist.hour
        if weekday == 5:
            return hour >= 9
        if not SCH._is_session_day(now_ist, holidays):
            return True
        overdue = age_s is None or age_s >= cls.BACKTEST_OVERDUE_S
        return overdue and (hour >= 20 or hour < 5)

    @staticmethod
    def _legacy_calibration(path: Path, SB) -> bool:
        """True when the saved report predates the current sampler or schema."""
        try:
            report = json.loads(path.read_text(encoding="utf-8") or "{}")
        except Exception:
            return False
        return isinstance(report, dict) and (
            report.get("sampling") != getattr(SB, "SAMPLING", None)
            or report.get("report_schema") != getattr(SB, "REPORT_SCHEMA", None)
        )

    def _maybe_weekly_backtest(self, now_ist, holidays=None) -> bool:
        """Weekly refresh of the scanner's walk-forward signal calibration.

        logs/signal_backtest.json drives the scanner's score calibration; the
        idle trigger that refreshed it stopped (last run 2026-08-05), so scores
        were weighted by an 80-day-old backtest. Runs at most weekly, only in
        the closed-market window from ``_backtest_window_open``, in a
        background thread, and never on an unloaded history store.
        """
        # Cheap clock gate first (an unknown age is treated as overdue, the
        # most permissive case) so session-day ticks never stat the file.
        if not Supervisor._backtest_window_open(now_ist, holidays):
            return False
        launched = float(getattr(self, "_backtest_launched_at", 0.0) or 0.0)
        if launched and time.time() - launched < Supervisor.BACKTEST_RETRY_S:
            return False
        try:
            from scan import signal_backtest as SB

            if (SB.get_state() or {}).get("running"):
                return False
            out = Path(SB._OUT)
            age_s = time.time() - out.stat().st_mtime if out.exists() else None
            if age_s is not None and Supervisor._legacy_calibration(out, SB):
                # Built by the old alphabetical-prefix sampler (A-D names
                # only): due now, whatever its age.
                age_s = None
            if age_s is not None and age_s < self.BACKTEST_MAX_AGE_S:
                return False
            if not Supervisor._backtest_window_open(now_ist, holidays, age_s=age_s):
                return False
            from data.bhavcopy_store import store_symbols
            if len(store_symbols()) < SB.MIN_SYMBOLS_TO_SAVE:
                from data.bhavcopy_runtime import ensure_loaded
                ensure_loaded()
                if len(store_symbols()) < SB.MIN_SYMBOLS_TO_SAVE:
                    return False
            SB.run_in_background()
            self._backtest_launched_at = time.time()
            return True
        except Exception:
            return False

    def _enqueue_reference_upkeep(self, session_date: str) -> None:
        """Once per EOD: refresh corporate actions and the official index store.

        Both handlers exist (the CA one runs in the background), but their
        recurring rows were retired in a scheduler upgrade and nothing enqueued
        them again: on the owner's Mac ca_events.json was last refreshed
        2026-09-18 (splits/bonuses since then were not back-adjusted) and the
        index store stopped at 2026-10-04 (regime/benchmark context). Daily
        idempotency keys keep this to one run per session.
        """
        for job_type, key in (
            (SCH.CORPORATE_ACTIONS, f"corporate_actions:{session_date}"),
            (SCH.INDEX_WARMUP, f"index_warmup:{session_date}"),
        ):
            try:
                self.jobs.enqueue(job_type, idempotency_key=key)
            except Exception:
                continue

    #: Batches recorded per tick when the loop re-proposes batches an earlier
    #: run finished (222 such batches existed on the owner's Mac).
    REPLAY_RECONCILE_MAX = 50

    _FINISHED_OK = frozenset({JS.SUCCEEDED, JS.SKIPPED_IDEMPOTENT})
    _FINISHED_BAD = frozenset({JS.PERMANENT_FAILED, JS.CANCELLED, "FAILED"})

    def _finished_earlier(self, job) -> bool:
        """An idempotent enqueue handed back a job that already succeeded."""
        return str(getattr(job, "status", "") or "") in self._FINISHED_OK

    def _schedule_replay_batch(self, peek) -> tuple[bool, dict]:
        """Queue the next historical replay batch; (handled, last peek result).

        A batch the loop proposes whose deterministic job already finished is
        either recorded as processed (it completed in an earlier run) or
        retried under a fresh daily key (it never completed). Without this the
        loop re-proposed one finished batch forever: replay was IDLE on the
        owner's Mac from 2026-11-06 with 1,600+ sessions still unreplayed.
        """
        nxt = dict(peek() or {})
        reconciled = 0
        try:
            while nxt.get("available"):
                bid = str(nxt.get("batch_id") or "")
                if not bid:
                    break
                paper = self.jobs.enqueue(
                    SCH.HISTORICAL_PAPER_CYCLE,
                    idempotency_key=SCH.historical_paper_key(bid),
                    input_snapshot_id=bid,
                )
                outcome = self._replay_batch_outcome(paper, bid)
                if outcome == "COMPLETED_EARLIER" and reconciled < self.REPLAY_RECONCILE_MAX:
                    from product.historical_paper_loop import reconcile_completed_batch

                    reconcile_completed_batch(bid, list(nxt.get("sessions") or []))
                    reconciled += 1
                    nxt = dict(peek() or {})
                    continue
                if outcome == "FAILED_EARLIER":
                    self._retry_if_failed(paper, SCH.HISTORICAL_PAPER_CYCLE,
                                          SCH.historical_paper_key(bid), bid, force=True)
                return True, nxt
            return False, nxt
        finally:
            if reconciled:
                self._incident(
                    "HISTORICAL_REPLAY_RECONCILED",
                    f"Recorded {reconciled} replay batch(es) completed in an earlier run as processed.",
                )

    def _retry_if_failed(self, job, job_type: str, key: str, batch_id: str, *, force: bool = False):
        """Re-run a historical step whose deterministic job ended badly.

        At most once per day per step (the retry key carries the date), so a
        step that keeps failing cannot spin, and retry keys keep their
        hist_* prefix (the handlers and legacy retirement key on it).
        """
        if not force and str(getattr(job, "status", "") or "") not in self._FINISHED_BAD:
            return None
        return self.jobs.enqueue(
            job_type,
            idempotency_key=f"{key}:retry:{self.deps.now_ist().date().isoformat()}",
            input_snapshot_id=batch_id,
        )

    def _replay_batch_outcome(self, paper_job, batch_id: str) -> str:
        """NEW | COMPLETED_EARLIER | FAILED_EARLIER for a replay batch's paper job.

        COMPLETED_EARLIER needs the batch's learning to have succeeded too, so
        a batch whose evidence was never learned is not silently skipped.
        """
        status = str(getattr(paper_job, "status", "") or "")
        if status in self._FINISHED_BAD:
            return "FAILED_EARLIER"
        if status not in self._FINISHED_OK:
            return "NEW"
        try:
            learning = self.jobs.find_by_type_and_key(
                SCH.LEARNING_CYCLE, SCH.historical_learning_key(batch_id),
            )
        except Exception:
            learning = None
        if learning is not None and str(learning.status) == JS.SUCCEEDED:
            return "COMPLETED_EARLIER"
        return "FAILED_EARLIER"

    def _enqueue_missed_eod_catchup(self, now_ist, holidays=None) -> str | None:
        """Recover a completed session whose EOD window the host slept through.

        The official archive is fetched only inside the same-day EOD window
        (18:05-20:00 IST). On the owner's Mac the host slept lid-closed on
        battery from Thursday 2026-11-12 20:05 until Sunday 20:22, so Friday's
        window never ran: Friday's bhavcopy, its outcome resolution, the
        corporate-action and index upkeep all waited for Monday, the desk
        showed Thursday's scan all weekend, and the closed-market tick had no
        path that would ever notice.

        When the last completed session's official archive is still missing
        and that session's own EOD window has passed, enqueue the official
        bhavcopy update and the reference upkeep for that session. The
        bhavcopy key is bucketed by hour, so a still-unpublished archive is
        retried at most hourly and the work stops as soon as the archive
        lands. It never chains a scan (broker data still needs the owner's
        login) and never touches paper or live money.
        """
        try:
            session_date = SCH.last_completed_session_date(now_ist, holidays)
        except Exception:
            return None
        if not session_date:
            return None
        if session_date == now_ist.date().isoformat() and now_ist.time() <= SCH.EOD_WINDOW_END:
            # Today's archive belongs to today's EOD window, not to recovery.
            return None
        try:
            from product.readiness import official_history

            hist = official_history() or {}
        except Exception:
            return None
        available = str(hist.get("available_session") or hist.get("latest_date") or "")[:10]
        if not available or available >= session_date:
            return None
        key = SCH.catchup_bhavcopy_key(session_date, now_ist)
        try:
            self.jobs.enqueue(SCH.BHAVCOPY_UPDATE, idempotency_key=key)
        except Exception:
            return None
        self._enqueue_reference_upkeep(session_date)
        return key

    def _revive_blocked_auth(self, session_date: str) -> bool:
        """Re-check today's broker session after it blocked on CREDENTIAL_UPDATE.

        AUTH_HEALTH blocks on ``CREDENTIAL_UPDATE`` when the morning check runs
        before the owner's daily Zerodha login, and nothing ever emits that
        event. Today's foundation data job waits on the auth dependency and
        every scan->paper slot waits on that job, so a later login left the
        whole session without a paper cycle (owner's Mac 2026-11-11: logged in
        09:33, slots 09:45-10:15 all skipped). Requeue only today's job, at most
        every AUTH_RETRY_S; a success unblocks the dependency chain as usual.

        A provider/network failure is revived the same way. AUTH_HEALTH only
        retries PROVIDER_UNAVAILABLE (credential problems BLOCK instead), and
        ``requeue`` keeps the attempt count, so a brief DNS outage right after
        the Mac woke used up the retry budget in ~90 s and left the day's job
        PERMANENT_FAILED. Nothing re-probed it, AUTH_READY was never emitted and
        the whole session stayed without a scan->paper slot (owner's Mac
        2026-11-18 11:12, NameResolutionError for api.kite.trade). One probe
        every AUTH_RETRY_S is cheap and bounded.
        """
        try:
            job = self.jobs.find_by_type_and_key(SCH.AUTH_HEALTH, f"auth:{session_date}")
        except Exception:
            return False
        if job is None:
            return False
        if job.status == JS.BLOCKED and str(job.blocked_on or "") == "CREDENTIAL_UPDATE":
            since = float(job.blocked_at or job.finished_at or 0.0)
        elif job.status == JS.PERMANENT_FAILED and str(job.error_code or "") != "NO_HANDLER":
            # blocked_at may still hold an earlier CREDENTIAL_UPDATE block.
            since = float(job.finished_at or job.blocked_at or 0.0)
        else:
            return False
        if self.jobs.clock() - since < self.AUTH_RETRY_S:
            return False
        self.jobs.requeue(job.job_id)
        return True

    #: A job that started waiting on AUTH_READY this recently gets a closed-market auth probe.
    CLOSED_MARKET_AUTH_LOOKBACK_S = 36 * 3600

    def _ensure_closed_market_auth(self, now_ist) -> bool:
        """Schedule the day's AUTH_HEALTH probe when the market is closed and a recent job waits
        on AUTH_READY (cycle 11).

        Only the open-market branch scheduled that probe, so a login after the close (or after a
        session the host missed) never released the EOD Kite refresh or the index warm-up until
        the next session opened (owner's Mac 26 Nov: logged in 19:30 IST, both stayed BLOCKED and
        the index store stayed at 23 Nov). The probe is the day's idempotent ``auth:<day>`` job,
        so the existing revival rules bound its retries; its success releases the dependency.
        """
        try:
            cutoff = self.jobs.clock() - self.CLOSED_MARKET_AUTH_LOOKBACK_S
            waiting = [job for job in self.jobs.list(status=JS.BLOCKED, limit=500)
                       if str(job.blocked_on or "") == JOBS.DEP_AUTH
                       and float(job.blocked_at or 0.0) >= cutoff]
        except Exception:
            return False
        if not waiting:
            return False
        day = now_ist.date().isoformat()
        self._revive_blocked_auth(day)
        self.jobs.enqueue(SCH.AUTH_HEALTH, idempotency_key=f"auth:{day}", critical=True)
        return True

    def _paper_for_snapshot(
        self,
        snapshot_id: str,
        *,
        slot: str = "",
        session_date: str = "",
    ) -> None:
        """Enqueue the terminal paper pass for one scan transaction."""
        snap = str(snapshot_id or "")
        if not snap or self._pipeline_complete(
            snap, slot=slot, session_date=session_date
        ):
            return
        now_ist = self.deps.now_ist()
        holidays = self.deps.holidays()
        if not SCH.entries_allowed_by_clock(now_ist, holidays):
            return
        if Supervisor._past_session_slot(session_date, now_ist):
            # Owner's Mac, 2026-12-07: after a four-day sleep the restart ran
            # a 3 Dec slot's management cycle (18 min, every card blocked)
            # before the login refresh. Today's slots manage the book.
            return
        approved = self._ensure_decision_simulation_authority()
        if not approved:
            # Existing paper positions must still be managed truthfully. This
            # distinct idempotency key can never become a new-entry pass and
            # does not mark the scan transaction complete.
            if self._has_open_paper_positions():
                manage_key = (
                    f"snapshot_manage:{snap}:{session_date}:{slot}"
                    if slot else f"snapshot_manage:{snap}"
                )
                self.jobs.enqueue(
                    SCH.PAPER_CYCLE,
                    idempotency_key=manage_key,
                    input_snapshot_id=snap,
                    critical=True,
                )
            return
        paper_key = (
            SCH.snapshot_slot_paper_key(snap, session_date, slot)
            if slot else SCH.snapshot_paper_key(snap)
        )
        paper = self.jobs.enqueue(
            SCH.PAPER_CYCLE,
            idempotency_key=paper_key,
            input_snapshot_id=snap,
            critical=True,
        )
        if getattr(paper, "status", None) == JS.SUCCEEDED:
            self._mark_snapshot_complete(
                snap, slot=slot, session_date=session_date
            )

    def _ensure_snapshot_pipeline(
        self,
        snapshot_id: str,
        *,
        slot: str = "",
        session_date: str = "",
    ) -> None:
        """Enqueue one scan→paper transaction per deterministic intraday slot."""
        snap = str(snapshot_id or "")
        if not snap or self._pipeline_complete(
            snap, slot=slot, session_date=session_date
        ):
            return
        now_ist = self.deps.now_ist()
        holidays = self.deps.holidays()
        if not SCH.entries_allowed_by_clock(now_ist, holidays):
            return

        scan_key = (
            SCH.snapshot_slot_scan_key(
                snap,
                session_date or now_ist.date().isoformat(),
                slot,
            )
            if slot else SCH.snapshot_scan_key(snap)
        )
        scan = self.jobs.enqueue(
            SCH.MARKET_SCAN,
            idempotency_key=scan_key,
            input_snapshot_id=snap,
        )
        # A recovered/reused scan may already be terminal; continue directly to
        # paper without scheduling another scan.
        if getattr(scan, "status", None) == JS.SUCCEEDED:
            self._paper_for_snapshot(
                snap, slot=slot, session_date=session_date
            )

    def _enqueue_paper_after_scan(self, scan_job) -> None:
        if str(getattr(scan_job, "job_type", "") or "") != SCH.MARKET_SCAN:
            return
        key = str(getattr(scan_job, "idempotency_key", "") or "")
        slot = ""
        session_date = ""
        if key.startswith("snapshot_scan:"):
            pass
        elif key.startswith("snapshot_slot_scan:"):
            # snapshot_slot_scan_key(snapshot, session_date, slot) is safe to
            # parse from the right even when snapshot ids contain colons.
            parts = key.rsplit(":", 2)
            if len(parts) != 3:
                return
            session_date, slot = parts[-2], parts[-1]
        else:
            # Manual RUN_SCAN_NOW is scan-only. Only automatic transactions
            # continue into PAPER_CYCLE.
            return
        active_fn = getattr(self.deps, "active_snapshot_id", None)
        active = active_fn() if callable(active_fn) else ""
        snap = str(
            getattr(scan_job, "input_snapshot_id", None)
            or active
            or ""
        )
        self._paper_for_snapshot(
            snap, slot=slot, session_date=session_date
        )

    def _ensure_scan_matches_snapshot(self) -> None:
        """Outside the entry window, rescan (scan only) when the snapshot moved.

        Every activation of a new snapshot -- the morning Zerodha login, a
        manual Refresh Data, the EOD refresh -- invalidates the saved scan by
        identity (SNAPSHOT_ID_MISMATCH) and the desk withholds all cards. Only
        the EOD refresh queued a rescan, so a login at 09:11 left the desk
        empty until the 09:30 slot scan finished (owner's Mac, 2026-11-12).
        Uses the same scan-only ``eod:scan:<snapshot>`` identity, so it is
        idempotent per snapshot, survives the tick cleanup, and never chains
        into a paper cycle. Checked once per snapshot identity.
        """
        try:
            active = str(self.deps.active_snapshot_id() or "")
        except Exception:
            return
        if not active or active == getattr(self, "_scan_match_checked", ""):
            return
        if self._market_scan_in_flight():
            return
        try:
            from product.scan_store import load_scan
            saved = str((load_scan() or {}).get("source_snapshot_id") or "")
        except Exception:
            return
        if saved != active:
            info_fn = getattr(self.deps, "active_snapshot_info", None)
            if callable(info_fn):
                try:
                    info = dict(info_fn() or {})
                    latest = str(info.get("latest_date") or "")[:10]
                    from research.intelligence.data.nse_calendar import snapshot_freshness
                    if str(info.get("snapshot_id") or "") == active and latest and not snapshot_freshness(latest).get("fresh"):
                        # A stale snapshot would only be BLOCKED at publication.
                        self._scan_match_checked = active
                        return
                except Exception:
                    pass
            self.jobs.enqueue(
                SCH.MARKET_SCAN,
                idempotency_key=f"eod:scan:{active}",
                input_snapshot_id=active,
            )
        self._scan_match_checked = active

    def _enqueue_scan_after_refresh(
        self,
        refresh_job,
        output_snapshot_id: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        if str(getattr(refresh_job, "job_type", "") or "") != SCH.DATA_REFRESH:
            return
        key = str(getattr(refresh_job, "idempotency_key", "") or "")
        if key.startswith("data_refresh:") and key.endswith(":eod"):
            # Refreshing at EOD can supersede the day's scan. Rebuild scan only:
            # do NOT implicitly enqueue real-time paper entries after hours.
            snap = str(self._snapshot_token(
                output_snapshot_id or getattr(refresh_job, "output_snapshot_id", None),
                metadata,
            ) or "")
            if snap:
                try:
                    from product.scan_store import load_scan
                    existing = dict(load_scan() or {})
                except Exception:
                    existing = {}
                if str(existing.get("source_snapshot_id") or "") != snap:
                    self.jobs.enqueue(
                        SCH.MARKET_SCAN,
                        idempotency_key=f"eod:scan:{snap}",
                        input_snapshot_id=snap,
                    )
            return
        if not key.startswith("data_refresh:"):
            # Manual REFRESH_DATA_NOW remains data-only.
            return
        snap = self._snapshot_token(
            output_snapshot_id or getattr(refresh_job, "output_snapshot_id", None),
            metadata,
        )
        now_ist = self.deps.now_ist()
        slot = str(SCH.scan_slot(now_ist, self.deps.holidays()) or "")
        self._ensure_snapshot_pipeline(
            snap,
            slot=slot,
            session_date=now_ist.date().isoformat() if slot else "",
        )


    def _process_controls(self):
        for control in self.controls.pending():
            try:
                ctype = control.control_type
                now = self.deps.now_ist()
                session = now.date().isoformat()
                snap = str(self.deps.active_snapshot_id() or "none")
                if ctype == CTRL.ENABLE_PAPER_AUTO:
                    self.owner_state["paper_auto_enabled"] = True
                    self.owner_state["new_entries_paused"] = False
                    self.failures.discard(H.OWNER_PAUSED)
                    try:
                        from research.auto_research.scheduler import get_brain
                        brain = get_brain(); brain.enable_paper_auto(); brain.engage_paper_autonomy()
                    except Exception:
                        pass
                elif ctype == CTRL.PAUSE_NEW_PAPER_ENTRIES:
                    self.owner_state["new_entries_paused"] = True
                    self.failures.add(H.OWNER_PAUSED)
                elif ctype == CTRL.RESUME_NEW_PAPER_ENTRIES:
                    self.owner_state["new_entries_paused"] = False
                    self.failures.discard(H.OWNER_PAUSED)
                elif ctype == CTRL.OBSERVE_ONLY_TODAY:
                    # Operator intent only. Paper decisions and learning continue.
                    # Live money stays locked regardless.
                    today = now.date().isoformat()
                    current = str(self.owner_state.get("observe_only_date") or "")
                    self.owner_state["observe_only_date"] = "" if current == today else today
                elif ctype == CTRL.CLEAR_OBSERVE_ONLY:
                    self.owner_state["observe_only_date"] = ""
                elif ctype == CTRL.REFRESH_DATA_NOW:
                    self.jobs.enqueue(SCH.DATA_REFRESH,
                                      idempotency_key=f"manual:data:{session}", critical=True)
                elif ctype == CTRL.RUN_SCAN_NOW:
                    self.jobs.enqueue(SCH.MARKET_SCAN,
                                      idempotency_key=f"manual:scan:{snap}:{control.control_id}")
                elif ctype == CTRL.RUN_CYCLE_NOW:
                    try:
                        from product.decision_simulation_gate import approve
                        approval = dict(approve() or {})
                    except Exception as exc:
                        raise ValueError(f"decision simulation approval failed: {exc}")
                    if not approval.get("accepted"):
                        # Discovery can legitimately be between immutable identities
                        # after a new scan or an effective thesis-policy change. Keep
                        # the already-accepted operator control durable and pending;
                        # queue the prerequisite repair and consume this control only
                        # after the canonical projection is current. This prevents a
                        # one-tick race from turning an accepted request into a lost
                        # paper cycle, while still failing closed on execution.
                        self._ensure_startup_trade_discovery()
                        continue
                    self.jobs.enqueue(
                        SCH.PAPER_CYCLE,
                        idempotency_key=f"manual:cycle:{snap}:{control.control_id}",
                        critical=True,
                    )
                elif ctype == CTRL.REFRESH_NEWS_NOW:
                    self.jobs.enqueue(SCH.NEWS_REFRESH,
                                      idempotency_key=f"manual:news:{control.control_id}")
                elif ctype == CTRL.RUN_RESEARCH_NOW:
                    self.jobs.enqueue(SCH.RESEARCH_CYCLE,
                                      idempotency_key=f"manual:research:{control.control_id}")
                elif ctype == CTRL.RUN_LONG_TERM_SCAN_NOW:
                    self.jobs.enqueue(SCH.LONG_TERM_SCAN,
                                      idempotency_key=f"manual:long-term:{control.control_id}")
                elif ctype == CTRL.REFRESH_LONG_TERM_NOW:
                    self.jobs.enqueue(SCH.LONG_TERM_REFRESH,
                                      idempotency_key=f"manual:long-term-refresh:{control.control_id}")
                elif ctype == CTRL.TRACK_LONG_TERM_IDEA:
                    try:
                        value = json.loads(control.value or "{}")
                    except Exception:
                        value = {}
                    symbol = str(value.get("symbol", "") if isinstance(value, dict) else "").upper()
                    from product.long_term_store import load_long_term_scan
                    payload = load_long_term_scan() or {}
                    row = next((dict(r) for r in payload.get("records", [])
                                if str(r.get("symbol", "")).upper() == symbol), None)
                    if not row or row.get("classification") not in (
                            "QUALITY_COMPOUNDER", "GARP_CANDIDATE"):
                        raise ValueError("symbol is not in the eligible current long-term shortlist")
                    from core.long_term_tracker import record_picks
                    record_picks([{**row, "score": row.get("combined_score"),
                                   "thesis": "; ".join(row.get("quality_factors", [])[:3])}])
                elif ctype == CTRL.RUN_LEARNING_NOW:
                    self.jobs.enqueue(SCH.LEARNING_CYCLE,
                                      idempotency_key=f"manual:learning:{control.control_id}")
                elif ctype == CTRL.RUN_HISTORICAL_REPLAY:
                    from product.autonomous_learning import maybe_run_closed_market_replay
                    maybe_run_closed_market_replay(now=now, force=True)
                elif ctype == CTRL.HALT_AUTONOMY:
                    self.owner_state["halted"] = True
                    self.owner_state["new_entries_paused"] = True
                    self.failures.add(H.OWNER_PAUSED)
                    self._transition(ST.HALTED, "owner_halt", "Owner halted autonomy.", control.control_id)
                elif ctype == CTRL.RESUME_AUTONOMY:
                    self.owner_state["halted"] = False
                    self._transition(ST.STARTING, "owner_resume", "Owner resumed autonomy.", control.control_id)
                self._save_owner_state(); self._save_failures()
                self.controls.finish(control.control_id, result="applied")
            except Exception as exc:
                self.controls.finish(control.control_id, ok=False, result=str(exc))
                self._incident("CONTROL_FAILED", f"{control.control_type}: {exc}")


    def _desired_live_symbols(self) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()

        def add(items) -> None:
            for raw in items or []:
                symbol = str(raw or "").upper()
                if symbol and symbol not in seen:
                    seen.add(symbol)
                    ordered.append(symbol)

        try:
            from product.scan_store import load_scan, watchlist_rows
            payload = load_scan()
            try:
                from research.autonomy.telegram_notifications import live_sniper_symbols
                add(live_sniper_symbols(payload, limit=40))
            except Exception:
                pass
            add(str(r.get("symbol", "")).upper() for r in watchlist_rows(payload, limit=60))
        except Exception:
            pass
        try:
            book = json.loads(logs_path("intelligence", "intel_book.json").read_text())
            add(str(p.get("symbol", "")).upper() for p in book.get("open", []))
        except Exception:
            pass
        return ordered[:80]

    def _manage_live_feed(self, now_ist) -> None:
        # Only the production dependency set owns a real feed. Injected tests stay network-free.
        if not isinstance(self.deps, JOBS.Deps):
            return
        if SCH.market_is_open(now_ist, self.deps.holidays()):
            symbols = self._desired_live_symbols()
            health = self.live_feed.start(symbols) if symbols else self.live_feed.health()
            if symbols and (health.get("last_error") or not health.get("connected")):
                self.failures.add(H.LIVE_FEED_STALE)
            elif health.get("symbols_ticking", 0) > 0:
                self.failures.discard(H.LIVE_FEED_STALE)
            if hasattr(self.deps, "observe_live_breakouts"):
                try:
                    self.deps.observe_live_breakouts()
                except Exception:
                    pass
        elif not SCH.market_is_open(now_ist, self.deps.holidays()):
            self.live_feed.stop()
        self._save_failures()

    def tick(self, now_ist=None):
        self.jobs.reclaim_expired()
        # A dead old worker may have left RUNNING recurring work. Reclaim first,
        # then retire those rows before anything can lease them again.
        self._retire_legacy_recurring_work()
        self._retire_obsolete_data_refresh_work()
        self._process_controls()
        current = now_ist or self.deps.now_ist()
        self._manage_live_feed(current)
        if hasattr(self.deps, "drain_telegram_alerts"):
            try:
                self.deps.drain_telegram_alerts(min_interval_s=45.0)
            except Exception:
                pass
        if self.owner_state.get("halted"):
            self.heartbeat()
            return None
        self.enqueue_due(current)
        if self._stop:
            # A stop (a SIGTERM is a cooperative stop) arrived while this tick prepared:
            # lease nothing new. Started now, a long job would be SIGKILLed mid-run after the
            # host's grace, and an interrupted paper cycle is retired as failed on restart.
            # The job stays pending for the next owner (cycle-9 item 2).
            self.heartbeat()
            return None
        job = self.jobs.lease_due(self.owner, lease_seconds=300.0)
        if job is not None and self._stop:
            # The stop arrived inside the lease: the job is reserved, not started. Return it
            # (cycle-9 review A6); a stop after this point lets the job run, cooperatively.
            self.jobs.release_unstarted(job.job_id, self.owner)
            self.heartbeat()
            return None
        self._check_overdue()
        if job is None:
            self._reconcile_idle_state()
            self.heartbeat()
            return None
        self._execute(job)
        # Non-data jobs must not leave a stale DATA_REFRESHING activity label.
        if job.job_type != SCH.DATA_REFRESH:
            self._reconcile_idle_state()
        self.heartbeat()
        return job

    def _refresh_activity_active(self) -> bool:
        """True only when a data refresh is running or actually due now.

        A future-scheduled DATA_REFRESH is the normal recurring schedule. Treating
        those PENDING rows as live activity latched DATA_REFRESHING forever.
        """
        now = float(self.clock())
        for job in self.jobs.list(limit=1000):
            if job.job_type != SCH.DATA_REFRESH:
                continue
            if job.status == JS.RUNNING:
                return True
            if job.status == JS.PENDING and float(job.scheduled_for or 0.0) <= now:
                return True
        return False

    def _reconcile_idle_state(self) -> None:
        """Repair transient labels from durable queue/failure truth.

        PAPER_ACTIVE remains a policy/capability state and is not collapsed merely
        because no job runs this instant. DATA_REFRESHING, STARTING and RESEARCHING
        are transient activity labels: once their authoritative work disappears,
        the supervisor must converge instead of leaving a stale UI/runtime claim.
        """
        if self.owner_state.get("halted"):
            return
        current = self.state.state
        activity_truth = self._activity_truth()
        activity = str(activity_truth.get("activity") or "IDLE")

        if current == ST.RESEARCHING:
            try:
                from research.autonomy.runtime_truth import research_activities
                research_active = activity in research_activities()
            except Exception:
                research_active = activity in {"HISTORICAL_REPLAY", "LEARNING", "RESEARCH"}
            if research_active:
                return
            if activity == "DATA_REFRESH":
                self._transition(
                    ST.DATA_REFRESHING,
                    "activity_reconcile",
                    "Research work ended; official-data refresh is now the authoritative active work.",
                    "activity_truth",
                )
                return
            if activity == "FORWARD_PAPER":
                self._transition(
                    ST.PAPER_ACTIVE,
                    "activity_reconcile",
                    "Research work ended; a real forward-paper cycle is now the authoritative active work.",
                    "activity_truth",
                )
                return
            self._transition(
                ST.OBSERVING,
                "activity_reconcile",
                "Research work ended; no due or running research job remains.",
                "activity_truth",
            )
            return

        if (
            activity == "FORWARD_PAPER"
            and current in (ST.OBSERVING, ST.DATA_READY, ST.DATA_REFRESHING, ST.STARTING)
        ):
            self._transition(
                ST.PAPER_ACTIVE,
                "activity_reconcile",
                "A real forward-paper cycle is the authoritative active work.",
                "activity_truth",
            )
            return

        if current not in (ST.DATA_REFRESHING, ST.STARTING):
            return
        if self._refresh_activity_active():
            if current == ST.STARTING:
                self._transition(
                    ST.DATA_REFRESHING,
                    "idle_reconcile",
                    "Boot finished and a data refresh is running or due.",
                    "idle_tick",
                )
            return
        if H.SNAPSHOT_STALE in self.failures:
            self._transition(
                ST.DATA_BLOCKED,
                "idle_reconcile",
                "No data refresh is active and the accepted market snapshot is stale.",
                "idle_tick",
            )
            return
        self._transition(
            ST.DATA_READY,
            "idle_reconcile",
            "No data refresh is active; the last accepted market data remains ready.",
            "idle_tick",
        )

    def _execute(self, job):
        handler = JOBS.HANDLERS.get(job.job_type)
        if handler is None:
            self.jobs.complete(job.job_id, JS.PERMANENT_FAILED, error_code="NO_HANDLER",
                               error_message=f"no handler for {job.job_type}")
            self._incident("NO_HANDLER", f"No handler for job {job.job_type}", job)
            return
        ctx = JOBS._Ctx(
            self.deps,
            active_failures=self.failures,
            owner_paused=self.owner_state.get("new_entries_paused", False),
            root=self.root,
            job=job,
        )
        ctx.dialogue = self.dialogue
        if job.job_type == SCH.DATA_REFRESH and str(job.idempotency_key or "").endswith(":eod"):
            ctx.required_session_date = self.deps.now_ist().date().isoformat()
        try:
            result = handler(ctx)
        except Exception as exc:
            self._retry_or_fail(job, error_code="HANDLER_EXCEPTION", error_message=str(exc))
            self._incident("HANDLER_EXCEPTION", f"{job.job_type}: {exc}", job)
            return

        self.failures |= set(result.failures)
        self.failures -= set(result.clears)
        self._save_failures()

        if result.status == JS.RETRYABLE_FAILED:
            self._retry_or_fail(job, error_code=result.error_code, error_message=result.error_message,
                                summary=result.summary)
            self._incident(result.error_code or "RETRYABLE", result.summary or result.error_message, job)
        elif result.status == JS.BLOCKED:
            dependency = result.blocked_on or "MANUAL_REVIEW"
            self.jobs.block(job.job_id, dependency=dependency,
                            reason=result.error_message or result.summary,
                            dependency_version=result.dependency_version or None,
                            result_summary=result.summary)
            self._incident("BLOCKED", result.summary, job)
        else:
            self.jobs.complete(job.job_id, result.status, result_summary=result.summary,
                               output_snapshot_id=result.output_snapshot_id,
                               error_code=result.error_code, error_message=result.error_message)
            if result.status in {JS.SUCCEEDED, JS.SKIPPED_IDEMPOTENT}:
                try:
                    self.incidents.recover_for_job(
                        job,
                        note=f"{job.job_type} completed with {result.status}",
                    )
                except Exception:
                    pass
            if (
                job.job_type == SCH.DISCOVERY_REFRESH
                and result.status in {JS.SUCCEEDED, JS.SKIPPED_IDEMPOTENT}
            ):
                # Discovery jobs are keyed to immutable scan/evidence identity.
                # Long-term/thesis evidence can legitimately advance between
                # enqueue and lease. A stale job may therefore retire as
                # SKIPPED_IDEMPOTENT, but that must never leave a healthy
                # off-session supervisor IDLE waiting for some later tick to
                # rediscover the replacement identity. Re-evaluate immediately:
                # this either queues the current canonical discovery key or, if
                # a matching projection already exists, records autonomous
                # Decision Simulation authority for the current startup.
                self._ensure_startup_trade_discovery()

            if result.status == JS.SUCCEEDED:
                for dependency in result.unblocks:
                    self.jobs.unblock_dependency(dependency)
                self._enqueue_scan_after_refresh(
                    job,
                    result.output_snapshot_id,
                    result.metadata,
                )
                self._enqueue_paper_after_scan(job)
                automatic_paper, paper_session, paper_slot = (
                    self._automatic_paper_identity(str(job.idempotency_key or ""))
                    if job.job_type == SCH.PAPER_CYCLE else (False, "", "")
                )
                if job.job_type == SCH.PAPER_CYCLE and automatic_paper:
                    snap = str(
                        getattr(job, "input_snapshot_id", None)
                        or self.deps.active_snapshot_id()
                        or ""
                    )
                    self._mark_snapshot_complete(
                        snap,
                        slot=paper_slot,
                        session_date=paper_session,
                    )

                # Challenger research is a distinct non-critical job. It is
                # enqueued only after the PAPER handler has returned SUCCEEDED,
                # which means the canonical PAPER path has already crossed its
                # durable-book-save boundary. Critical work remains higher
                # priority in JobStore.lease_due().
                if job.job_type == SCH.PAPER_CYCLE:
                    evo_work_id = str(
                        (result.metadata or {}).get("evolution_deferred_work_id") or ""
                    )
                    evo_status = str(
                        (result.metadata or {}).get("evolution_deferred_work_status") or ""
                    )
                    if evo_work_id and evo_status == "READY":
                        self.jobs.enqueue(
                            SCH.TOURNAMENT_CYCLE,
                            idempotency_key=SCH.evolution_deferred_key(evo_work_id),
                            input_snapshot_id=evo_work_id,
                            critical=False,
                        )
                key = str(job.idempotency_key or "")
                if job.job_type == SCH.LEARNING_CYCLE and key.startswith("hist_learning:"):
                    batch_id = str(getattr(job, "input_snapshot_id", None) or key.split(":", 1)[1])
                    from product.historical_paper_loop import mark_learning_complete

                    mark_learning_complete(batch_id)
                elif job.job_type == SCH.RESEARCH_CYCLE and key.startswith("hist_research:"):
                    batch_id = str(getattr(job, "input_snapshot_id", None) or key.split(":", 1)[1])
                    from product.historical_paper_loop import mark_research_complete

                    mark_research_complete(batch_id)

        target = self._gated_state(result.state_hint)
        automatic_paper, _paper_session, _paper_slot = (
            self._automatic_paper_identity(str(job.idempotency_key or ""))
            if job.job_type == SCH.PAPER_CYCLE else (False, "", "")
        )
        if (
            job.job_type == SCH.PAPER_CYCLE
            and result.status == JS.SUCCEEDED
            and automatic_paper
        ):
            # One slot transaction is terminal after its paper decision pass.
            # Durable positions stay intact; the next deterministic scan slot
            # may schedule a fresh scan→paper transaction.
            target = ST.OBSERVING
        # A successful auth probe proves only broker-session health. It must not
        # move an already productive desk into OBSERVING or a fake data-refresh.
        if (
            job.job_type == SCH.AUTH_HEALTH
            and result.status == JS.SUCCEEDED
            and self.state.state in (
                ST.DATA_READY, ST.OBSERVING, ST.PAPER_ACTIVE, ST.RESEARCHING,
                ST.DEGRADED, ST.DATA_REFRESHING,
            )
        ):
            target = self.state.state
        if target and target != self.state.state:
            self._transition(target, reason=job.job_type,
                             explanation=result.summary or job.job_type, trigger=job.job_id,
                             snapshot_id=result.output_snapshot_id)

    def _gated_state(self, hint):
        if self.owner_state.get("halted"):
            return ST.HALTED
        # Official post-market work is not a broker outage. Productive hints stand.
        if hint in (ST.OBSERVING, ST.RESEARCHING, ST.PAPER_ACTIVE, ST.DATA_READY, ST.DATA_REFRESHING):
            return hint
        # Broker login is an execution exception card, not overall autonomy health.
        if hint == ST.AUTH_REQUIRED or H.AUTH_MISSING in self.failures or H.AUTH_EXPIRED in self.failures:
            current = getattr(self.state, "state", None) or ST.STARTING
            if current in (ST.HALTED, ST.DATA_BLOCKED, ST.DEGRADED):
                return current
            if current in (ST.OBSERVING, ST.RESEARCHING, ST.PAPER_ACTIVE, ST.DATA_READY, ST.DATA_REFRESHING):
                return current
            return ST.OBSERVING
        if H.SNAPSHOT_STALE in self.failures:
            return ST.DATA_BLOCKED
        return hint

    def _retry_or_fail(self, job, *, error_code, error_message, summary=""):
        automatic_paper, _paper_session, _paper_slot = (
            self._automatic_paper_identity(str(job.idempotency_key or ""))
            if job.job_type == SCH.PAPER_CYCLE else (False, "", "")
        )
        if job.job_type == SCH.PAPER_CYCLE and automatic_paper:
            # Automatic paper execution is a once-per-slot mutation. Never
            # replay it after an exception: duplicate entry mutations are worse
            # than missing one slot. The next 15-minute slot can try afresh.
            self.jobs.complete(
                job.job_id,
                JS.PERMANENT_FAILED,
                result_summary=summary or "automatic paper cycle failed; not retried",
                error_code=error_code,
                error_message=error_message,
            )
            return
        eod_pending = error_code in {"EOD_DATA_PENDING", "SHADOW_ARCHIVE_PENDING"}
        max_attempts = 12 if eod_pending else _MAX_ATTEMPTS
        if job.attempt >= max_attempts:
            self.jobs.complete(job.job_id, JS.PERMANENT_FAILED, error_code=error_code,
                               error_message=error_message, result_summary=summary)
            return
        backoff = 300.0 if eod_pending else min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2 ** job.attempt))
        self.jobs.reschedule_retry(job.job_id, when=self.clock() + backoff,
                                   error_code=error_code, error_message=error_message)

    def _check_overdue(self):
        # Historical PENDING rows from while the desk was down are queue, not an
        # outage. Give this process one grace window to run them before paging.
        started = self._started_at
        if started is not None and (self.clock() - float(started)) < 3600.0:
            return
        overdue = self.jobs.overdue_critical(grace_seconds=3600.0)
        if overdue and self.state.state not in (ST.DEGRADED, ST.HALTED):
            names = ", ".join(sorted({j.job_type for j in overdue}))
            self._incident("CRITICAL_OVERDUE", f"Critical jobs overdue: {names}", overdue[0])
            self._transition(ST.DEGRADED, "critical_overdue",
                             f"A critical job is overdue: {names}.", "overdue_check")

    def _incident(self, code, message, job=None):
        """Persist one deduplicated incident dossier and append audit dialogue only on change."""
        try:
            dossier = self.incidents.upsert(
                code=str(code or ""),
                message=str(message or ""),
                job=job,
                activity_truth=self._activity_truth(),
                resource_governor=self._resource_budget(),
                active_failures=sorted(self.failures),
            )
        except Exception:
            dossier = {
                "incident_id": "",
                "occurrence_count": 1,
                "materially_changed": True,
                "recovery_action": "",
                "job": {
                    "job_type": getattr(job, "job_type", ""),
                    "job_id": getattr(job, "job_id", ""),
                },
            }

        if dossier.get("materially_changed"):
            evidence = {
                "incident_id": dossier.get("incident_id", ""),
                "error_code": code,
                "job_type": (dossier.get("job") or {}).get("job_type", ""),
                "job_id": (dossier.get("job") or {}).get("job_id", ""),
                "occurrence_count": dossier.get("occurrence_count", 1),
                "progress": dossier.get("progress") or {},
                "recovery_action": dossier.get("recovery_action", ""),
                "activity": (dossier.get("activity_truth") or {}).get("activity", ""),
                "resource_decision": (dossier.get("resource_governor") or {}).get("decision", ""),
            }
            self.dialogue.append(
                Record(
                    record_type=OPERATIONAL_INCIDENT,
                    producer="supervisor",
                    claim=message,
                    evidence=evidence,
                    decision=code,
                )
            )
            if hasattr(self.deps, "notify_incident"):
                try:
                    self.deps.notify_incident(code, message)
                except Exception:
                    pass
        return dossier

    def run(self, *, interval_s=15.0, sleep_fn=None, max_iterations=None):
        import time
        sleep_fn = sleep_fn or time.sleep
        count = 0
        while not self._stop:
            self.tick()
            count += 1
            if max_iterations is not None and count >= max_iterations:
                break
            sleep_fn(interval_s)

    def stop(self):
        self._stop = True

    def shutdown(self):
        self._stop = True
        self._running = False
        self._state_persist.save(self.state)
        self._write_status()
        self.live_feed.stop()
        self.controls.close()
        self.jobs.close()
        self.lock.release()
