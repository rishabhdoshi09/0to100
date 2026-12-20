"""First-class autonomy job handlers over QuantTerm's canonical subsystems.

Handlers are dependency-injected for deterministic tests.  Production wiring is Streamlit-free,
paper-only and never imports a broker execution path.  BLOCKED jobs name the dependency that can
requeue them; provider failure is never translated into "no opportunity".
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from research.autonomy import job_store as JS
from research.autonomy import schedules as SCH

# The old report-only historical replay is never an automatic scheduler cascade.
# Autonomous closed-market work now uses the separate durable HISTORICAL_PAPER_CYCLE lane.
LEGACY_CLOSED_MARKET_REPLAY_POLICY = "explicit_replay_only"
from research.autonomy import supervisor_state as ST
from research.autonomy import health as H
from research.autonomy import auth as AUTH
from core.runtime_paths import logs_dir

DEP_AUTH = "AUTH_READY"
DEP_DATA = "DATA_READY"
DEP_OFFICIAL = "OFFICIAL_MARKET_DATA_READY"
DEP_BROKER = "BROKER_LIVE_DATA_READY"
DEP_OUTCOME_DATA = "OUTCOME_DATA_READY"
DEP_SCAN = "SCAN_READY"
DEP_OUTCOMES = "OUTCOMES_RESOLVED"
DEP_LEARNING = "LEARNING_READY"
DEP_CA_SOURCE = "CORPORATE_ACTIONS_SOURCE"
DEP_UNIVERSE_SOURCE = "UNIVERSE_HISTORY_SOURCE"


@dataclass
class JobResult:
    status: str
    summary: str = ""
    output_snapshot_id: str | None = None
    error_code: str = ""
    error_message: str = ""
    failures: set = field(default_factory=set)
    clears: set = field(default_factory=set)
    state_hint: str | None = None
    new_entries_allowed: bool = True
    blocked_on: str = ""
    dependency_version: str = ""
    unblocks: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


class _Ctx:
    def __init__(
        self,
        deps,
        *,
        active_failures=(),
        owner_paused=False,
        root=None,
        job=None,
    ):
        self.deps = deps
        self.active_failures = set(active_failures or ())
        self.owner_paused = bool(owner_paused)
        self.root = Path(root) if root else None
        self.job = job


class Deps:
    """Production dependency wiring.  Tests inject a smaller duck-typed object."""

    def __init__(self, root=None, live_feed=None):
        from research.autonomy import default_root
        self.root = Path(root or default_root())
        self.live_feed = live_feed
        self.repo_root = Path(__file__).resolve().parents[2]
        self.logs = logs_dir()
        self.logs.mkdir(parents=True, exist_ok=True)
        from research.autonomy.telegram_notifications import TelegramNotifier
        self.telegram = TelegramNotifier(self.root)

    def now_ist(self):
        from research.intelligence.data import nse_calendar as CAL
        return CAL._now_ist()

    def holidays(self):
        try:
            from research.intelligence.data import nse_calendar as CAL
            return CAL.load_holidays()
        except Exception:
            return set()

    def auth_health(self):
        return AUTH.probe_auth()

    def session_valid(self) -> bool:  # compatibility for existing tests/callers
        return self.auth_health().valid

    def activate(self):
        from research.intelligence.data.kite_activation import activate
        from research.intelligence.data.snapshot_store import SnapshotStore
        return activate(
            store=SnapshotStore(self.logs / "snapshots"),
            history_dir=self.logs / "kite_history",
            progress_path=self.logs / "kite_history" / "progress.json",
            start_worker=False,
            run_cycle=False,
        )

    def active_snapshot_id(self):
        try:
            from research.intelligence.data.snapshot_store import SnapshotStore
            return SnapshotStore(self.logs / "snapshots").get_active_snapshot()
        except Exception:
            return None

    def active_snapshot_info(self) -> dict:
        try:
            from research.intelligence.data.snapshot_store import SnapshotStore
            store = SnapshotStore(self.logs / "snapshots")
            sid = store.get_active_snapshot()
            if not sid:
                return {}
            manifest = json.loads((Path(store.root) / sid / "manifest.json").read_text(encoding="utf-8"))
            return {"snapshot_id": sid, "latest_date": str(manifest.get("last_trading_date") or ""),
                    "source": str(manifest.get("source") or "")}
        except Exception:
            return {}

    def refresh_instruments(self):
        from research.intelligence.data.kite_activation import KiteDataClient
        from data.fno_universe import build_fno_universe
        client = KiteDataClient.from_config()
        rows = [dict(r) for r in (list(client.instruments("NSE")) + list(client.instruments("NFO")))]
        if not rows:
            raise RuntimeError("instrument master returned no rows")
        cache = self.logs / "instruments_cache.csv"
        cache.parent.mkdir(parents=True, exist_ok=True)
        fields = sorted({str(k) for row in rows for k in row})
        from core.atomic_io import atomic_write_text, atomic_write_with

        def _fill(fh) -> None:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fields})

        # market_ops writes the same cache: never share a temporary file.
        atomic_write_with(cache, _fill, newline="")
        report = build_fno_universe(rows, as_of=self.now_ist().date(), source="zerodha_kite")
        exclusions_path = self.root / "instrument_exclusions.json"
        atomic_write_text(exclusions_path, json.dumps([
            {"underlying": x.underlying, "stage": x.stage, "reason": x.reason,
             "observed_at": self.now_ist().isoformat()}
            for x in report.exclusions
        ], indent=2))
        return {"rows": len(rows), "fno_underlyings": report.mapped_underlyings,
                "exclusions": len(report.exclusions), "source": report.source}

    def update_bhavcopy(self):
        from data import bhavcopy_store as BS
        symbols = BS.build_store()
        return {"symbols": int(symbols), "ready": bool(BS.is_ready()), "source": "official_nse"}

    def corporate_actions_status(self):
        from data import corporate_actions as CA
        return CA.refresh_events()

    def universe_history_status(self):
        from data.nse_universe import refresh_universe_history
        return refresh_universe_history(as_of=self.now_ist().date())

    def live_market_ready(self):
        from data.nse_live import live_session_ready
        info = live_session_ready()
        if info.get("ready"):
            print(
                f"[KITE] latest session ready · {int(info.get('symbols') or 0)} symbols · "
                f"{info.get('source') or 'kite'} · {info.get('session_date') or ''}",
                flush=True,
            )
        return info

    def warm_indices(self):
        from data.index_store import build_index_store
        return {"indices": int(build_index_store()), "source": "official_nse"}

    def run_scan(self):
        from product.scan_progress import finish_progress, write_progress
        from scan.market_scan_service import run_whole_market_scan
        last_print = 0.0

        def progress(current, total=0, **_kw):
            nonlocal last_print
            payload = write_progress(
                current=int(current or 0),
                total=int(total or 0),
                stage="SCANNING",
                source="autonomy",
            )
            now = time.time()
            if int(current or 0) in (0, 1) or int(current or 0) == int(total or 0) or now - last_print >= 5:
                remain = str(payload.get("eta_label") or "").strip()
                extra = f" · {remain} left" if remain else ""
                print(
                    f"[SCAN] {int(current or 0)}/{int(total or 0)} · "
                    f"{payload.get('pct') or 0:.0f}%{extra}",
                    flush=True,
                )
                last_print = now

        write_progress(current=0, total=0, stage="STARTING", source="autonomy")
        try:
            report = run_whole_market_scan(
                progress_callback=progress,
                snapshot_id=str(self.active_snapshot_id() or ""),
                save=True,
            )
            payload = dict(getattr(report, "payload", {}) or {})
            summary = dict(payload.get("summary", {}) or {})
            finish_progress(
                records=len(payload.get("records") or []),
                setups=int(summary.get("with_any_setup") or 0),
            )
            return report
        except Exception:
            finish_progress(error="scan_failed")
            raise

    def notify_scan(self, payload, *, phase=""):
        sent = self.telegram.notify_scan(payload, phase=phase) or {}
        try:
            sent = dict(sent)
            sent["desk"] = self.telegram.drain_desk_alerts()
        except Exception:
            pass
        try:
            from product.daily_desk import on_scan
            sent["daily_desk"] = on_scan(payload, notifier=self.telegram)
        except Exception:
            pass
        return sent

    def run_long_term_scan(self, *, refresh_fundamentals=False):
        from scan.long_term_service import run_long_term_scan
        return run_long_term_scan(refresh_fundamentals=refresh_fundamentals, save=True)

    def notify_long_term(self, payload):
        return self.telegram.notify_long_term(payload)

    def observe_live_breakouts(self):
        try:
            from product.scan_store import load_scan
            out = self.telegram.observe_live_breakouts(load_scan(), self.live_feed) or {}
            confirmed = int(out.get("confirmed") or 0)
            if confirmed > 0:
                print(f"[SNIPER] Telegram sent {confirmed} breakout alert(s)", flush=True)
            self._log_sniper(out)
            return out
        except Exception as exc:
            print(f"[SNIPER] observe failed: {type(exc).__name__}: {exc}", flush=True)
            return {"confirmed": 0}

    def _log_sniper(self, out: dict) -> None:
        now = time.time()
        last = float(getattr(self, "_sniper_log_at", 0.0) or 0.0)
        if now - last < 60.0 and int(out.get("confirmed") or 0) == 0:
            return
        self._sniper_log_at = now
        health = {}
        try:
            health = self.live_feed.health() if self.live_feed is not None else {}
        except Exception:
            health = {}
        telegram = "ON" if self.telegram.configured() else "OFF"
        err = str(health.get("last_error") or "").strip()
        if "sendMessage" in err:
            err = "websocket connecting"
        extra = f" · feed={err}" if err else ""
        reason = str(out.get("reason") or "idle")
        if reason == "no_live_ticks" and telegram == "ON":
            reason = "no_live_ticks · waiting for Kite LTP or websocket"
        print(
            f"[SNIPER] telegram {telegram} · watching {int(out.get('watching') or 0)} · "
            f"ticks {int(out.get('fresh') or health.get('symbols_ticking') or 0)} · "
            f"armed {int(out.get('armed') or 0)} · {reason}{extra}",
            flush=True,
        )

    def drain_telegram_alerts(self, *, min_interval_s: float = 45.0):
        from product.scan_store import load_scan
        from research.autonomy.telegram_notifications import sniper_symbols
        if not self.telegram.configured():
            now = time.time()
            last = float(getattr(self, "_tg_off_log_at", 0.0) or 0.0)
            if now - last >= 60.0:
                self._tg_off_log_at = now
                print("[TELEGRAM] OFF · set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env", flush=True)
            return {"setup": 0, "prebreakout": 0, "reason": "not_configured"}
        payload = load_scan()
        desk: dict = {}
        try:
            desk = self.telegram.drain_desk_alerts() or {}
        except Exception:
            desk = {}
        if not payload:
            print("[TELEGRAM] no saved scan to alert yet — keep autonomy running", flush=True)
            return {"setup": 0, "prebreakout": 0, "reason": "no_scan", "desk": desk}
        watch = sorted(sniper_symbols(payload))
        sent = self.telegram.drain_last_scan(payload, min_interval_s=min_interval_s) or {}
        sent = dict(sent)
        sent["desk"] = desk
        reason = str(sent.get("reason") or "").strip()
        quiet = reason in {"retry_wait", "already_sent", "in_progress", "no_candidates"}
        if min_interval_s == 0 or not quiet:
            print(
                f"[TELEGRAM] last-scan alerts · setups={int(sent.get('setup') or 0)} · "
                f"near-breakout={int(sent.get('prebreakout') or 0)} · "
                f"sniper-watch {len(watch)}"
                + (f" · {', '.join(watch[:8])}" if watch else " · no Watch-for-breakout/Ready names with an entry")
                + (f" · {reason}" if reason else ""),
                flush=True,
            )
        return sent

    def replay_scan_alerts(self):
        return self.drain_telegram_alerts(min_interval_s=0.0)

    def notify_online(self):
        result = self.telegram.notify_online()
        if result == "sent":
            print("[TELEGRAM] autonomy-online message sent", flush=True)
            return True
        if result == "already_sent":
            print("[TELEGRAM] autonomy-online already sent today", flush=True)
            return True
        if not self.telegram.configured():
            print("[TELEGRAM] OFF · set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env", flush=True)
            return False
        err = ""
        try:
            err = str(getattr(self.telegram._engine(), "last_error", "") or "").strip()
        except Exception:
            err = ""
        print("[TELEGRAM] autonomy-online send failed" + (f" · {err}" if err else ""), flush=True)
        return False

    def notify_incident(self, code, message):
        return self.telegram.notify_incident(code, message)

    def run_paper_cycle(self, entries_allowed: bool, entry_block_reason="",
                        session_phase="intraday", capability_failures=()):
        from research.auto_research.scheduler import get_brain
        live = self.live_feed
        brain = get_brain()
        # Intelligence cycle still manages exits / evidence. New paper entries are
        # taken from the recommendation selection authority, not strategy-registry signals.
        result = brain.run_intelligence_cycle_day(
            new_entries_allowed=False,
            entry_block_reason=("RECO_SELECTION_AUTHORITY" if entries_allowed else entry_block_reason),
            session_phase=session_phase,
            capability_failures=capability_failures,
            fresh_live_symbols=(live.fresh_symbols() if live is not None else ()),
        )
        # No second paper mutation after an unverified/failed intelligence
        # cycle. The recommendation runner is a separate entry producer and
        # must not turn upstream failure into a new opening opportunity.
        if not isinstance(result, dict):
            result = {"status": "FAILED_SAFE", "error": "invalid intelligence cycle response"}
        upstream_status = str(result.get("status") or "").upper()
        if upstream_status not in {"OK", "NO_ACTION", "ALREADY_DONE"}:
            result["reco_autopilot"] = {
                "error": f"INTELLIGENCE_CYCLE_BLOCKED: {upstream_status or 'UNKNOWN'}",
                "status": "BLOCKED_UPSTREAM",
            }
            result["eligibility"] = "BLOCKED_SAFETY"
            result["new_entries_allowed"] = False
            self.telegram.notify_paper_cycle(result, book=brain.intel_book)
            return result

        reco = {}
        try:
            from product.paper_autopilot import run_reco_paper_cycle
            # Permission-read failure is UNKNOWN, never equivalent to ON.
            try:
                paper_on = bool(brain.is_paper_auto_enabled())
            except Exception as exc:
                result["reco_autopilot"] = {
                    "error": f"PAPER_AUTO_AUTHORITY_UNAVAILABLE: {type(exc).__name__}",
                    "status": "BLOCKED_SAFETY",
                }
                result["status"] = "FAILED_SAFE"
                result["eligibility"] = "BLOCKED_SAFETY"
                result["new_entries_allowed"] = False
                self.telegram.notify_paper_cycle(result, book=brain.intel_book)
                return result
            reco = run_reco_paper_cycle(
                book=brain.intel_book,
                as_of=str((result or {}).get("as_of_date") or ""),
                entries_allowed=bool(entries_allowed),
                entry_block_reason=entry_block_reason,
                session_phase=session_phase,
                paper_enabled=paper_on,
                durable_book_save=brain._save_intel_book,
            )
            if isinstance(result, dict):
                opened = list(result.get("positions_opened") or [])
                opened.extend(list(reco.get("positions_opened") or []))
                result["positions_opened"] = opened
                result["reco_autopilot"] = {
                    "taken": reco.get("taken") or [],
                    "rejections": reco.get("rejections") or [],
                    "waits": reco.get("waits") or [],
                    "final_decision": reco.get("final_decision"),
                    "eligibility": reco.get("eligibility"),
                    "cycle_reasons": reco.get("cycle_reasons") or [],
                    "reason_counts": reco.get("reason_counts") or {},
                    "summary": reco.get("summary") or "",
                }
                if reco.get("positions_opened"):
                    result["eligibility"] = "TRADED"
                elif result.get("eligibility") in {"NO_ELIGIBLE_TRADE", "", None}:
                    result["eligibility"] = reco.get("eligibility") or result.get("eligibility")
            evolution_meta = dict(reco.get("evolution") or {})
            # Compatibility fallback for injected/legacy PAPER functions that
            # do not accept/use the canonical immediate durability callback.
            # The real production run_reco_paper_cycle saves before returning.
            if evolution_meta.get("paper_book_durable_saved") is None:
                try:
                    saved = brain._save_intel_book()
                    save_ok = saved is not False
                except Exception:
                    save_ok = False
                if not save_ok:
                    work_id = str(evolution_meta.get("deferred_work_id") or "")
                    if work_id:
                        from product.evolution import deferred_work as evolution_deferred
                        evolution_deferred.mark_abandoned(
                            work_id,
                            "PAPER_BOOK_PERSISTENCE_FAILED_AFTER_MUTATION",
                        )
                    raise RuntimeError(
                        "paper position mutated in memory but durable intel_book save failed"
                    )
                work_id = str(evolution_meta.get("deferred_work_id") or "")
                if work_id:
                    from product.evolution import deferred_work as evolution_deferred
                    evolution_deferred.mark_ready(work_id)
                    evolution_meta["deferred_work_status"] = "READY"
                evolution_meta["paper_book_durable_saved"] = True

            if isinstance(result, dict) and evolution_meta:
                result.setdefault("reco_autopilot", {})["evolution"] = evolution_meta
        except Exception as exc:
            if isinstance(result, dict):
                result.setdefault("reco_autopilot", {})
                result["reco_autopilot"]["error"] = str(exc)[:300]
        self.telegram.notify_paper_cycle(result, book=brain.intel_book)
        return result

    def resolve_outcomes(self, session_date: str, capability_failures=()):
        from research.auto_research.scheduler import get_brain
        brain = get_brain()
        result = brain.run_intelligence_cycle_day(
            date=session_date, new_entries_allowed=False,
            entry_block_reason="EOD_MANAGEMENT_ONLY", session_phase="eod",
            capability_failures=capability_failures,
        )
        # No learning, soak or Telegram success after an unrestored paper book,
        # invalid cycle or durability failure. A returned failure is just as
        # authoritative as a raised exception; the outer job must report it.
        upstream_status = str(
            result.get("status") if isinstance(result, dict) else ""
        ).upper()
        if upstream_status not in {"OK", "NO_ACTION", "ALREADY_DONE"}:
            blocked = dict(result) if isinstance(result, dict) else {}
            blocked["status"] = upstream_status or "FAILED_SAFE"
            blocked["eligibility"] = "BLOCKED_SAFETY"
            blocked["new_entries_allowed"] = False
            blocked.setdefault("error", "paper outcome cycle is unavailable")
            return blocked
        try:
            from product.paper_learning_loop import ingest_closed_book
            learned = ingest_closed_book(brain.intel_book)
            if isinstance(result, dict):
                result["paper_learning"] = learned
        except Exception as exc:
            if isinstance(result, dict):
                result["paper_learning"] = {"error": str(exc)[:200]}
        try:
            from product.forward_soak import settle_and_report
            soak = settle_and_report(str(session_date), book=brain.intel_book)
            if isinstance(result, dict):
                result["forward_soak"] = soak
        except Exception as exc:
            if isinstance(result, dict):
                result["forward_soak"] = {"error": str(exc)[:200]}
        self.telegram.notify_paper_cycle(result, book=brain.intel_book)
        return result

    def run_learning(self, session_date: str, dialogue=None):
        from research.autonomy.research_loop import run_learning
        from research.auto_research.scheduler import get_brain
        return run_learning(get_brain(), session_date=session_date, dialogue=dialogue)

    def run_research(self, session_date: str, dialogue=None):
        from research.autonomy.research_loop import run_research_cycle
        from research.auto_research.scheduler import get_brain
        return run_research_cycle(get_brain(), session_date=session_date, dialogue=dialogue)

    def refresh_news(self):
        from news.curator_service import get_news_curator_service
        return get_news_curator_service().refresh_now()

    def news_health(self):  # legacy compatibility
        try:
            from news.curator_service import get_news_curator_service
            service = get_news_curator_service()
            return {"running": service.running, "error": service.last_error}
        except Exception as exc:
            return {"running": False, "error": str(exc)}


def _auth_health(deps):
    if hasattr(deps, "auth_health"):
        return deps.auth_health()
    valid = bool(deps.session_valid())
    return AUTH.AuthHealth(AUTH.SESSION_VALID if valid else AUTH.TOKEN_MISSING, "test")


def _paper_entry_allowed_for(*failures: str) -> bool:
    return H.capabilities(set(failures))["new_paper_entries"] != H.BLOCKED


def run_auth_health(ctx) -> JobResult:
    health = _auth_health(ctx.deps)
    if health.status == AUTH.SESSION_VALID:
        return JobResult(JS.SUCCEEDED, "AUTH_READY", clears={H.AUTH_MISSING, H.AUTH_EXPIRED,
                         H.BROKER_PROVIDER_UNAVAILABLE}, state_hint=ST.OBSERVING,
                         unblocks=(DEP_AUTH,), metadata=health.as_dict())
    if health.status == AUTH.PROVIDER_UNAVAILABLE:
        failure = H.BROKER_PROVIDER_UNAVAILABLE
        return JobResult(JS.RETRYABLE_FAILED, "Zerodha provider temporarily unavailable",
                         error_code=health.error_code or "PROVIDER_UNAVAILABLE",
                         error_message=health.reason, failures={failure},
                         state_hint=ST.DEGRADED,
                         new_entries_allowed=_paper_entry_allowed_for(failure))
    failure = H.AUTH_MISSING if health.status == AUTH.TOKEN_MISSING else H.AUTH_EXPIRED
    return JobResult(JS.BLOCKED, health.reason or "daily Zerodha login required",
                     error_code=health.error_code, failures={failure},
                     clears={H.BROKER_PROVIDER_UNAVAILABLE}, state_hint=ST.AUTH_REQUIRED,
                     new_entries_allowed=_paper_entry_allowed_for(failure),
                     blocked_on="CREDENTIAL_UPDATE", metadata=health.as_dict())


def run_instrument_refresh(ctx) -> JobResult:
    if not _auth_health(ctx.deps).valid:
        return JobResult(JS.BLOCKED, "auth required before instrument refresh",
                         failures={H.AUTH_MISSING}, state_hint=ST.AUTH_REQUIRED,
                         blocked_on=DEP_AUTH, new_entries_allowed=False)
    try:
        info = ctx.deps.refresh_instruments()
        return JobResult(JS.SUCCEEDED,
                         f"instrument master current · {info.get('rows', 0)} rows · "
                         f"{info.get('fno_underlyings', 0)} F&O underlyings",
                         clears={H.AUTH_MISSING, H.AUTH_EXPIRED, H.BROKER_PROVIDER_UNAVAILABLE},
                         unblocks=(DEP_AUTH,), metadata=info)
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "instrument refresh failed",
                         error_code="INSTRUMENT_REFRESH_ERROR", error_message=str(exc))


def _live_market(ctx) -> dict:
    if hasattr(ctx.deps, "live_market_ready"):
        try:
            return dict(ctx.deps.live_market_ready() or {})
        except Exception:
            return {}
    return {}


def _kite_live_ready_result(ctx, *, sid=None, quality=None, live=None) -> JobResult | None:
    live = dict(live or _live_market(ctx) or {})
    if not live.get("ready"):
        return None
    quality = dict(quality or {})
    latest = str(live.get("session_date") or quality.get("latest_date") or "")
    source = str(live.get("source") or "kite_quotes").strip().lower()
    safe_source = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in source)
    data_identity = str(sid or "").strip() or (
        f"market:{safe_source}:{latest[:10]}" if latest else ""
    )
    unblocks = [DEP_DATA, DEP_CA_SOURCE, DEP_UNIVERSE_SOURCE]
    if latest:
        unblocks.append(f"EOD_DATA_READY:{latest}")
    return JobResult(
        JS.SUCCEEDED,
        f"Kite latest session ready · {int(live.get('symbols') or 0)} symbols · "
        f"{live.get('source') or 'kite_quotes'}",
        output_snapshot_id=data_identity or None,
        clears={H.SNAPSHOT_STALE, H.AUTH_MISSING, H.AUTH_EXPIRED,
                H.BROKER_PROVIDER_UNAVAILABLE, H.PROVIDER_UNAVAILABLE,
                H.OPTIONS_HISTORY_INCOMPLETE},
        state_hint=ST.DATA_READY,
        unblocks=tuple(unblocks),
        metadata={
            **quality,
            **live,
            "latest_date": latest or live.get("session_date", ""),
            "data_identity": data_identity,
        },
    )


def run_data_refresh(ctx) -> JobResult:
    if not _auth_health(ctx.deps).valid:
        return JobResult(JS.BLOCKED, "auth required before data refresh",
                         failures={H.AUTH_MISSING}, state_hint=ST.AUTH_REQUIRED,
                         blocked_on=DEP_AUTH, new_entries_allowed=False)
    try:
        report = ctx.deps.activate()
    except Exception as exc:
        kite = _kite_live_ready_result(ctx)
        if kite is not None:
            return kite
        return JobResult(JS.RETRYABLE_FAILED, "data refresh error", error_code="ACTIVATE_ERROR",
                         error_message=str(exc), failures={H.SNAPSHOT_STALE}, state_hint=ST.DATA_BLOCKED)
    ok = report.status("GENUINE_SNAPSHOT_ACTIVE") == "PASS" if hasattr(report, "status") else False
    if ok:
        sid = getattr(report, "active_pointer", None) or getattr(report, "snapshot_id", None)
        quality = dict(getattr(report, "quality", {}) or {})
        latest = ""
        date_range = quality.get("date_range")
        if isinstance(date_range, (list, tuple)) and date_range:
            latest = str(date_range[-1])
        if not latest and hasattr(ctx.deps, "active_snapshot_info"):
            latest = str((ctx.deps.active_snapshot_info() or {}).get("latest_date") or "")
        required = str(getattr(ctx, "required_session_date", "") or "")
        if required and latest < required:
            live = _live_market(ctx)
            if live.get("ready") and str(live.get("session_date") or "") >= required:
                kite = _kite_live_ready_result(ctx, sid=sid, quality={**quality, "latest_date": latest}, live=live)
                if kite is not None:
                    return kite
            return JobResult(JS.RETRYABLE_FAILED,
                             f"EOD data pending · active snapshot latest={latest or 'unknown'} · required={required}",
                             output_snapshot_id=sid, error_code="EOD_DATA_PENDING",
                             error_message="the completed session is not yet present in the active snapshot",
                             failures={H.SNAPSHOT_STALE}, state_hint=ST.DATA_REFRESHING,
                             new_entries_allowed=False, metadata={**quality, "latest_date": latest,
                                                                 "required_date": required})
        unblocks = [DEP_DATA, DEP_CA_SOURCE, DEP_UNIVERSE_SOURCE]
        if latest:
            unblocks.append(f"EOD_DATA_READY:{latest}")
        return JobResult(JS.SUCCEEDED, "genuine snapshot active", output_snapshot_id=sid,
                         clears={H.SNAPSHOT_STALE, H.AUTH_MISSING, H.AUTH_EXPIRED,
                                 H.BROKER_PROVIDER_UNAVAILABLE, H.PROVIDER_UNAVAILABLE,
                                 H.OPTIONS_HISTORY_INCOMPLETE}, state_hint=ST.DATA_READY,
                         unblocks=tuple(unblocks), metadata={**quality, "latest_date": latest})
    kite = _kite_live_ready_result(
        ctx,
        sid=getattr(report, "active_pointer", None) or getattr(report, "snapshot_id", None),
        quality=dict(getattr(report, "quality", {}) or {}),
    )
    if kite is not None:
        return kite
    blocker = getattr(report, "blocker", "") or "snapshot not forward-eligible"
    return JobResult(JS.BLOCKED, f"data not ready: {blocker}", failures={H.SNAPSHOT_STALE},
                     state_hint=ST.DATA_BLOCKED, new_entries_allowed=False,
                     blocked_on=DEP_AUTH if "session" in blocker.lower() else "DATA_SOURCE")


def run_bhavcopy_update(ctx) -> JobResult:
    key = str(getattr(getattr(ctx, "job", None), "idempotency_key", "") or "")
    prefix, _, hour = key.rpartition(":special:")
    if prefix.startswith("bhavcopy_update:") and hour:
        try:
            day = date.fromisoformat(prefix.removeprefix("bhavcopy_update:"))
            now = ctx.deps.now_ist()
            if (day > now.date() or (day == now.date() and now.time() < SCH.SPECIAL_ARCHIVE_POLL_START)
                    or not SCH.verified_special_cash_session(day, ctx.deps.holidays())):
                raise ValueError("Special session is not verified for official archive retrieval")
            from data import bhavcopy_store as BS

            if BS._download_day(day, retries=0, verified_special=True):
                return JobResult(JS.SUCCEEDED, f"Official special-session archive ready for {day}")
            return JobResult(JS.BLOCKED, f"Official special-session archive unavailable for {day}",
                             blocked_on="BHAVCOPY_SOURCE")
        except Exception as exc:
            return JobResult(JS.RETRYABLE_FAILED, "Special-session archive retrieval failed",
                             error_code="BHAVCOPY_ERROR", error_message=str(exc)[:240])
    try:
        info = ctx.deps.update_bhavcopy()
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "official bhavcopy update failed",
                         error_code="BHAVCOPY_ERROR", error_message=str(exc))
    if not info.get("ready"):
        return JobResult(JS.BLOCKED, "official bhavcopy history is not yet sufficient",
                         blocked_on="BHAVCOPY_SOURCE", metadata=info)
    universe = {}
    if hasattr(ctx.deps, "universe_history_status"):
        try:
            universe = dict(ctx.deps.universe_history_status() or {})
        except Exception:
            universe = {}
    clears = set()
    if universe.get("survivorship_complete"):
        clears.add(H.UNIVERSE_INCOMPLETE)
    return JobResult(JS.SUCCEEDED, f"official bhavcopy ready · {info.get('symbols', 0)} symbols",
                     clears=clears, unblocks=(DEP_UNIVERSE_SOURCE,),
                     metadata={**info, "universe": universe})


def run_corporate_actions(ctx) -> JobResult:
    try:
        info = ctx.deps.corporate_actions_status()
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "corporate-action validation failed",
                         error_code="CA_VALIDATION_ERROR", error_message=str(exc),
                         failures={H.CA_INCOMPLETE})
    if not info.get("available"):
        return JobResult(JS.BLOCKED,
                         "official corporate-action table unavailable; affected historical research remains blocked",
                         failures={H.CA_INCOMPLETE}, blocked_on=DEP_CA_SOURCE, metadata=info)
    return JobResult(JS.SUCCEEDED, f"corporate actions loaded · {info.get('symbols', 0)} symbols",
                     clears={H.CA_INCOMPLETE, H.OPTIONS_HISTORY_INCOMPLETE}, metadata=info)


def run_universe_history(ctx) -> JobResult:
    try:
        info = ctx.deps.universe_history_status()
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "universe-history validation failed",
                         error_code="UNIVERSE_HISTORY_ERROR", error_message=str(exc),
                         failures={H.UNIVERSE_INCOMPLETE})
    if not info.get("survivorship_complete"):
        return JobResult(JS.BLOCKED, info.get("note") or "point-in-time universe unavailable",
                         failures={H.UNIVERSE_INCOMPLETE}, blocked_on=DEP_UNIVERSE_SOURCE,
                         metadata=info)
    return JobResult(JS.SUCCEEDED, f"point-in-time universe ready · {len(info.get('symbols', []))} symbols",
                     clears={H.UNIVERSE_INCOMPLETE}, metadata=info)


OUTCOME_LOOKBACK_DAYS = 200


def run_index_warmup(ctx) -> JobResult:
    try:
        # Sector labels ride along with the nightly reference upkeep; the
        # refresh limits itself to once a week and never raises.
        from data.nse_industry import refresh_industry_map
        refresh_industry_map()
    except Exception:
        pass
    try:
        info = ctx.deps.warm_indices()
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "index warm-up failed", error_code="INDEX_WARMUP_ERROR",
                         error_message=str(exc))
    if int(info.get("indices", 0)) <= 0:
        # The index store is built from Kite when Kite credentials exist, so
        # without the day's Zerodha session it cannot build. That is a broker
        # wait, not a system fault: on the owner's Mac (2026-11-15) the
        # missed-EOD catch-up ran it while logged out, it burned five retries,
        # went PERMANENT_FAILED and Home showed "Automation: Problem" although
        # the next login rebuilt the store. Block on the auth dependency
        # instead; the next successful auth check unblocks it.
        if _index_store_needs_broker() and not _auth_health(ctx.deps).valid:
            return JobResult(JS.BLOCKED, "index store waits for the daily Zerodha login",
                             blocked_on=DEP_AUTH, metadata={"reason": "KITE_SESSION_REQUIRED"})
        return JobResult(JS.RETRYABLE_FAILED, "official index store unavailable",
                         error_code="INDEX_DATA_UNAVAILABLE")
    return JobResult(JS.SUCCEEDED, f"index store warm · {info.get('indices')} indices", metadata=info)


def _index_store_needs_broker() -> bool:
    try:
        from data.index_store import _kite_authoritative
        return bool(_kite_authoritative())
    except Exception:
        return False


def _run_long_term(ctx, *, refresh_fundamentals: bool) -> JobResult:
    try:
        report = ctx.deps.run_long_term_scan(refresh_fundamentals=refresh_fundamentals)
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "long-term scan failed",
                         error_code="LONG_TERM_SCAN_ERROR", error_message=str(exc))
    if hasattr(report, "ok") and not report.ok:
        if getattr(report, "status", "") == "NO_CANDIDATES":
            payload = getattr(report, "payload", {}) or {}
        else:
            return JobResult(JS.RETRYABLE_FAILED, "long-term scan unavailable",
                             error_code=getattr(report, "error_code", "LONG_TERM_SCAN_ERROR"),
                             error_message=getattr(report, "error_message", ""))
    else:
        payload = getattr(report, "payload", report or {}) or {}
    summary = dict(payload.get("summary", {}) or {})
    telegram = {}
    if hasattr(ctx.deps, "notify_long_term"):
        try:
            telegram = ctx.deps.notify_long_term(payload) or {}
        except Exception:
            telegram = {"error": "notification_failed"}
    return JobResult(
        JS.SUCCEEDED,
        (f"long-term scan complete · {summary.get('quality_compounder', 0)} compounders · "
         f"{summary.get('garp_candidate', 0)} GARP · {summary.get('coverage_pct', 0)}% covered"),
        metadata={**summary, "telegram": telegram,
                  "fundamentals_refreshed": bool(refresh_fundamentals)},
    )


def run_long_term_scan_job(ctx) -> JobResult:
    return _run_long_term(ctx, refresh_fundamentals=False)


def run_long_term_refresh_job(ctx) -> JobResult:
    return _run_long_term(ctx, refresh_fundamentals=True)


def _official_ready(ctx=None) -> dict:
    if ctx is not None and hasattr(ctx.deps, "official_history"):
        try:
            return dict(ctx.deps.official_history() or {})
        except Exception:
            return {"current": False}
    try:
        from product.readiness import official_history

        return official_history()
    except Exception:
        return {"current": False}


def run_discovery_refresh(ctx) -> JobResult:
    """Re-project the current persisted scan under the current thesis identity.

    This job never fetches market data and never opens a paper/live position. It
    exists because historical/forward learning may legitimately change the
    effective selection-policy fingerprint after a scan was published. Reusing
    an old discovery projection under that new identity would be false; rerunning
    the whole market scan would be wasteful and can create an endless scan loop.
    """
    try:
        from product.scan_store import load_scan

        scan = dict(load_scan() or {})
    except Exception as exc:
        return JobResult(
            JS.RETRYABLE_FAILED,
            "current market scan could not be loaded for discovery refresh",
            error_code="DISCOVERY_SCAN_READ_ERROR",
            error_message=str(exc)[:300],
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
        )

    scan_id = str(scan.get("scanned_at") or "")
    if not scan_id or not list(scan.get("records") or []):
        return JobResult(
            JS.BLOCKED,
            "current market scan required before decision discovery refresh",
            blocked_on=DEP_SCAN,
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
        )

    # A queued projection is authority for one immutable input identity only.
    # If a newer scan/long-term overlay/thesis exists by lease time, retire this
    # row without writing and let the supervisor enqueue the new canonical key.
    job = getattr(ctx, "job", None)
    requested_scan_id = str(getattr(job, "input_snapshot_id", "") or "")
    if requested_scan_id and requested_scan_id != scan_id:
        return JobResult(
            JS.SKIPPED_IDEMPOTENT,
            "decision discovery refresh superseded by a newer market scan",
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
            metadata={
                "requested_scan_scanned_at": requested_scan_id,
                "current_scan_scanned_at": scan_id,
                "live_money_unchanged": True,
            },
        )

    requested_key = str(getattr(job, "idempotency_key", "") or "")
    if requested_key:
        try:
            from product.long_term_store import load_long_term_scan
            from product.trading_thesis import manifest as thesis_manifest

            long_term_id = str((load_long_term_scan() or {}).get("scanned_at") or "")
            thesis_hash = str((thesis_manifest() or {}).get("thesis_hash") or "")
            from product.decision_discovery_store import current_evolution_policy_fingerprint
            evolution_fp = current_evolution_policy_fingerprint()
            current_key = SCH.discovery_refresh_key(
                scan_id, long_term_id, thesis_hash, evolution_fp,
            )
        except Exception as exc:
            return JobResult(
                JS.RETRYABLE_FAILED,
                "current discovery identity could not be resolved",
                error_code="DISCOVERY_IDENTITY_ERROR",
                error_message=str(exc)[:300],
                state_hint=ST.OBSERVING,
                new_entries_allowed=False,
            )
        if requested_key != current_key:
            return JobResult(
                JS.SKIPPED_IDEMPOTENT,
                "decision discovery refresh superseded by newer evidence identity",
                state_hint=ST.OBSERVING,
                new_entries_allowed=False,
                metadata={
                    "requested_identity": requested_key,
                    "current_identity": current_key,
                    "live_money_unchanged": True,
                },
            )

    try:
        from product.desk_scan_overlays import SAVED, persist_recommendations_and_discovery

        projection = dict(persist_recommendations_and_discovery(scan, persist_ledger=False) or {})
    except Exception as exc:
        return JobResult(
            JS.RETRYABLE_FAILED,
            "decision discovery refresh failed",
            error_code="DISCOVERY_PROJECTION_ERROR",
            error_message=str(exc)[:300],
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
        )

    if str(projection.get("decision_discovery") or "") != SAVED:
        err = dict(projection.get("decision_discovery_error") or {})
        return JobResult(
            JS.RETRYABLE_FAILED,
            "decision discovery refresh did not persist a canonical projection",
            error_code=str(err.get("error_code") or "DISCOVERY_PROJECTION_ERROR"),
            error_message=str(err.get("error_message") or "decision discovery projection unavailable")[:300],
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
            metadata=projection,
        )

    thesis_hash = str(projection.get("decision_discovery_thesis_hash") or "")
    return JobResult(
        JS.SUCCEEDED,
        "decision discovery refreshed for current scan/thesis identity",
        state_hint=ST.OBSERVING,
        new_entries_allowed=False,
        metadata={
            **projection,
            "scan_scanned_at": scan_id,
            "thesis_hash": thesis_hash,
            "live_money_unchanged": True,
        },
    )


def run_market_scan(ctx) -> JobResult:
    snap = ctx.deps.active_snapshot_id()
    official = _official_ready(ctx)
    live = {} if snap or official.get("current") else _live_market(ctx)
    if not snap and not official.get("current") and not live.get("ready"):
        return JobResult(JS.BLOCKED, "official completed-session history required before market scan",
                         failures={H.SNAPSHOT_STALE}, blocked_on=DEP_OFFICIAL,
                         state_hint=ST.DATA_BLOCKED, new_entries_allowed=False)
    if not snap and live.get("ready"):
        print(
            f"[SCAN] using latest Kite session · {int(live.get('symbols') or 0)} symbols · "
            f"{live.get('source') or 'kite_quotes'}",
            flush=True,
        )
    try:
        report = ctx.deps.run_scan()
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "scan failed to load market data",
                         error_code="SCAN_ERROR", error_message=str(exc), state_hint=ST.OBSERVING)
    if hasattr(report, "ok"):
        if not report.ok:
            return JobResult(JS.RETRYABLE_FAILED, "whole-market scan failed",
                             error_code=report.error_code or "SCAN_ERROR",
                             error_message=report.error_message, state_hint=ST.OBSERVING)
        payload = report.payload
    else:
        payload = report or {}
    if isinstance(ctx.deps, Deps):
        # No projections, alerts, or paper handoff from stale OHLCV.
        from product.scan_store import scan_source_status
        verified, reason = scan_source_status(payload)
        if not verified:
            return JobResult(
                JS.RETRYABLE_FAILED,
                "scan source is stale or unverified",
                error_code=reason,
                error_message="Scan no longer matches active Kite snapshot.",
                failures={H.SNAPSHOT_STALE},
                state_hint=ST.OBSERVING,
                new_entries_allowed=False,
            )
    summary = dict(payload.get("summary", {}))
    n = int(summary.get("with_any_setup", 0) or 0)

    # Persist the complete startup trade-discovery projection as part of the
    # scan transaction. Decision Simulation GET/POST then remains a cheap,
    # deterministic read path instead of rebuilding the desk/ranking engine
    # inside an HTTP request.
    discovery_projection: dict = {}
    if isinstance(ctx.deps, Deps):
        try:
            from product.decision_discovery_store import save as save_discovery
            from product.decision_service import decision_board
            from product.long_term_store import load_long_term_scan
            from product.recommendations_store import save_recommendations
            from product.recommendations_workspace import build_recommendations_workspace
            from product.trading_thesis import manifest as thesis_manifest

            long_term = dict(load_long_term_scan() or {})
            workspace = build_recommendations_workspace(
                scan_payload=payload,
                long_term_payload=long_term,
                refresh_technicals=False,
                settle_cases=False,
                deep_confirm=False,
                persist_ledger=False,
            )
            save_recommendations(workspace)
            board = dict(decision_board(workspace=workspace, limit=40) or {})
            thesis_hash = str(thesis_manifest().get("thesis_hash") or "")
            save_discovery(
                board,
                scan_scanned_at=str(payload.get("scanned_at") or ""),
                long_term_scanned_at=str(long_term.get("scanned_at") or ""),
                thesis_hash=thesis_hash,
            )
            discovery_projection = {
                "status": "READY",
                "scan_scanned_at": str(payload.get("scanned_at") or ""),
                "thesis_hash": thesis_hash,
                "best_trades": len(list(board.get("best_trades") or [])),
                "decision_count": len(list(board.get("decisions") or [])),
            }
        except Exception as exc:
            return JobResult(
                JS.RETRYABLE_FAILED,
                "scan completed but startup trade discovery projection failed",
                error_code="DISCOVERY_PROJECTION_ERROR",
                error_message=str(exc)[:300],
                state_hint=ST.OBSERVING,
                metadata={**summary, "discovery_projection": {"status": "ERROR", "error": str(exc)[:240]}},
            )

    telegram = {}
    if hasattr(ctx.deps, "notify_scan"):
        try:
            phase = SCH.session_phase(ctx.deps.now_ist(), ctx.deps.holidays())
            telegram = ctx.deps.notify_scan(payload, phase=phase) or {}
            print(
                f"[TELEGRAM] scan alerts · setups={int(telegram.get('setup') or 0)} · "
                f"near-breakout={int(telegram.get('prebreakout') or 0)}"
                + (f" · {telegram.get('reason')}" if telegram.get("reason") else ""),
                flush=True,
            )
        except Exception:
            telegram = {"error": "notification_failed"}
            print("[TELEGRAM] scan alert send failed", flush=True)
    clears = {H.SNAPSHOT_STALE} if official.get("current") or live.get("ready") else set()
    return JobResult(JS.SUCCEEDED,
                     f"scan complete · {n} setups · {summary.get('momentum', 0)} momentum",
                     clears=clears, state_hint=ST.OBSERVING, unblocks=(DEP_SCAN,),
                     metadata={**summary, "telegram": telegram,
                               "discovery_projection": discovery_projection})


def _entry_reason(now, holidays, ctx) -> tuple[bool, str, str]:
    phase = SCH.session_phase(now, holidays)
    if SCH.verified_special_cash_session(now.date(), holidays):
        return False, "SPECIAL_SESSION_SETTLEMENT_ONLY", phase
    if not SCH.entries_allowed_by_clock(now, holidays):
        return False, "ENTRY_WINDOW_CLOSED", phase
    caps = H.capabilities(ctx.active_failures | ({H.OWNER_PAUSED} if ctx.owner_paused else set()))
    if caps["new_paper_entries"] == H.BLOCKED:
        return False, "CAPABILITY_BLOCKED", phase
    return True, "", phase


def _paper_market_data_source(ctx) -> tuple[bool, str]:
    """Return whether paper has a trusted source already accepted by market scan.

    Paper fills consume the persisted recommendation/scan prices.  A Kite-created
    snapshot is one valid provenance source, not a structural requirement.  Current
    official NSE completed-session history is equally valid for the paper path; an
    explicitly ready live source is the final fallback.  Broker probing is skipped
    entirely when either durable source is available.
    """
    snapshot_id = ctx.deps.active_snapshot_id()
    if snapshot_id:
        return True, f"snapshot:{snapshot_id}"
    official = _official_ready(ctx)
    if official.get("current"):
        return True, str(official.get("source") or "official_nse")
    live = _live_market(ctx)
    if live.get("ready"):
        return True, str(live.get("source") or "live_market")
    return False, "unavailable"


def _accepts_full_paper_cycle_signature(fn) -> bool:
    """True when ``fn`` can take the four-argument canonical paper-cycle call.

    Legacy injected fakes accept only ``entries_allowed``. Deciding that by
    inspection keeps the decision side-effect free: the previous probe called
    the real cycle and treated any TypeError as an arity mismatch, so a genuine
    TypeError raised after a paper position had already been persisted caused
    the entire cycle -- management pass and canonical executor -- to run a
    second time.
    """
    import inspect

    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        # Un-introspectable callable: prefer the full call, which is canonical.
        return True
    parameters = list(signature.parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        return True
    positional = [
        p for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    # ``fn`` is already bound, so ``self`` is not counted here.
    return len(positional) >= 4


def run_paper_cycle(ctx) -> JobResult:
    now = ctx.deps.now_ist()
    holidays = ctx.deps.holidays()
    entries_ok, reason, phase = _entry_reason(now, holidays, ctx)
    key = str(getattr(getattr(ctx, "job", None), "idempotency_key", "") or "")
    management_only = key.startswith("snapshot_manage:")
    automatic_entry = key.startswith("snapshot_paper:")
    if management_only:
        entries_ok = False
        reason = "SIMULATION_APPROVAL_REQUIRED"
    # snapshot_paper:* is created only by Supervisor._paper_for_snapshot after
    # the current scan/thesis discovery identity has been approved. That durable
    # job is the authority record for exactly one paper-only mutation. Re-reading
    # the mutable startup gate here created a TOCTOU race: the supervisor could
    # authorize/enqueue the job, then the handler could see a transient cache
    # replacement or test seam and retire the job as SKIPPED_IDEMPOTENT. Trust
    # the durable internal job identity; live-money authority remains governed
    # by the independent execution interlock.
    data_ready, data_source = _paper_market_data_source(ctx)
    data_failure = ""
    # Source availability is insufficient: a previously published
    # recommendation may still carry prices from a superseded Kite snapshot.
    # The canonical paper cycle must agree with the *validated* saved scan.
    # Management and settlement remain available even if new entries are
    # blocked. Legacy injected unit-test dependency objects retain their
    # existing paper-mode contract.
    if entries_ok and isinstance(ctx.deps, Deps):
        try:
            from product.scan_store import load_scan
            from product.recommendations_store import load_recommendations

            source_scan = dict(load_scan() or {})
            source_reco = dict(load_recommendations() or {})
            scan_instant = str(source_scan.get("scanned_at") or "")
            reco_instant = str(source_reco.get("scan_scanned_at") or "")
            if not scan_instant or reco_instant != scan_instant:
                data_failure = "STALE_SCAN_SNAPSHOT"
                entries_ok = False
                reason = data_failure
        except Exception:
            data_failure = "SCAN_SOURCE_UNVERIFIED"
            entries_ok = False
            reason = data_failure
    if not data_ready:
        # Missing trustworthy market data is still a hard paper-entry block.
        # Surface it as a data/provider failure, never as "no eligible trade"
        # and never as an entry-window or capability code.
        entries_ok = False
        data_failure = "NO_DATA_SNAPSHOT"
        reason = data_failure
    try:
        # Arity is resolved by inspection, never by calling and catching TypeError.
        # The canonical cycle opens real paper positions before it can raise, so a
        # TypeError from INSIDE the cycle is indistinguishable from a signature
        # mismatch under a try/except probe -- and the retry re-ran the whole
        # cycle, producing a second paper position from one job run.
        if _accepts_full_paper_cycle_signature(ctx.deps.run_paper_cycle):
            result = ctx.deps.run_paper_cycle(entries_ok, reason, phase, ctx.active_failures)
        else:
            result = ctx.deps.run_paper_cycle(entries_ok)
    except Exception as exc:
        # PAPER_CYCLE is a mutation boundary. Once execution starts, an exception
        # cannot prove that zero paper mutations happened. Never replay the same
        # exactly-once slot after an unknown partial mutation; the next 15-minute
        # slot is the safe autonomous retry boundary.
        return JobResult(
            JS.PERMANENT_FAILED,
            "paper cycle failed with uncertain mutation state; slot retired fail-closed",
            error_code="PAPER_CYCLE_UNCERTAIN_MUTATION",
            error_message=str(exc),
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
        )
    # The production dependency may report BLOCKED_RECOVERY, FAILED_SAFE or
    # BLOCKED_DURABILITY without raising. These are NOT successful paper
    # cycles, regardless of whether a recommendation runner was skipped.
    if isinstance(ctx.deps, Deps):
        core_status = str((result or {}).get("status") or "").upper()
        if core_status not in {"OK", "NO_ACTION", "ALREADY_DONE"}:
            return JobResult(
                JS.PERMANENT_FAILED,
                f"paper intelligence cycle blocked ({core_status or 'UNKNOWN'}); slot retired safely",
                error_code="PAPER_CYCLE_UPSTREAM_UNSAFE",
                error_message=str((result or {}).get("error") or core_status)[:240],
                state_hint=ST.OBSERVING,
                new_entries_allowed=False,
                metadata={"intelligence_status": core_status or "UNKNOWN"},
            )
    eligibility = (result or {}).get("eligibility", "")
    if data_failure:
        eligibility = "DATA_UNAVAILABLE"
        if isinstance(result, dict):
            result = dict(result)
            result["eligibility"] = eligibility
            result["entry_block_reason"] = data_failure
            result["failure_class"] = "DATA_OR_PROVIDER"
    hint = ST.PAPER_ACTIVE if entries_ok else ST.OBSERVING
    metadata = {"eligibility": eligibility, "entry_block_reason": reason,
                "session_phase": phase, "market_data_source": data_source,
                "management_only": management_only,
                "failure_class": "DATA_OR_PROVIDER" if data_failure else ""}
    reco = dict((result or {}).get("reco_autopilot") or {})
    evolution_meta = dict(reco.get("evolution") or {})
    evolution_work_id = str(evolution_meta.get("deferred_work_id") or "")
    if evolution_work_id:
        metadata["evolution_deferred_work_id"] = evolution_work_id
        metadata["evolution_deferred_work_status"] = str(
            evolution_meta.get("deferred_work_status") or ""
        )
    reco_error = str(reco.get("error") or "").strip()
    if reco_error:
        # Deps.run_paper_cycle deliberately captures recommendation-autopilot
        # exceptions so exit-management results are not lost. The job boundary
        # must still report execution failure, never a false SUCCEEDED/no-trade.
        metadata["reco_autopilot_error"] = reco_error
        return JobResult(
            JS.PERMANENT_FAILED,
            "paper recommendation autopilot failed; slot retired fail-closed",
            error_code="PAPER_AUTOPILOT_ERROR",
            error_message=reco_error,
            state_hint=ST.OBSERVING,
            new_entries_allowed=False,
            metadata=metadata,
        )
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from product.paper_self_feed import ingest_paper_cycle

            feed = ingest_paper_cycle(
                result or {},
                as_of=now.date().isoformat(),
                slot=phase,
            )
            metadata["self_feed"] = {
                "taken": len(feed.get("taken") or []),
                "skipped": len(feed.get("skipped") or []),
                "sepa_best": len(feed.get("sepa_best") or []),
                "candidate_tests": len(feed.get("candidate_tests") or []),
            }
        except Exception:
            pass
    taken_n = len(reco.get("taken") or [])
    rejected_n = len(reco.get("rejections") or [])
    wait_n = len(reco.get("waits") or [])
    reason_counts = dict(reco.get("reason_counts") or {})
    if not reason_counts:
        for item in [*(reco.get("rejections") or []), *(reco.get("waits") or [])]:
            code = str((item or {}).get("reason_code") or "UNKNOWN")
            reason_counts[code] = reason_counts.get(code, 0) + 1
    reason_counts = dict(sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])))
    metadata["reason_counts"] = reason_counts

    eligible_n = reco.get("eligible_count")
    seen_n = reco.get("candidates_seen")
    summary = (
        f"paper cycle: {eligibility or 'no-op'}"
        f" · taken={taken_n} rejected={rejected_n} wait={wait_n}"
    )
    if seen_n is not None:
        summary += f" seen={int(seen_n or 0)}"
    if eligible_n is not None:
        summary += f" eligible={int(eligible_n or 0)}"
    if reason_counts and not taken_n:
        top = list(reason_counts.items())[:3]
        summary += " · reasons " + ", ".join(f"{code}={count}" for code, count in top)
        samples = []
        for item in [*(reco.get("rejections") or []), *(reco.get("waits") or [])]:
            symbol = str((item or {}).get("symbol") or "").strip().upper()
            code = str((item or {}).get("reason_code") or "").strip()
            detail = str((item or {}).get("detail") or "").strip()
            if not symbol or not code:
                continue
            sample = f"{symbol}:{code}"
            if detail and code == "EMPIRICAL_GATE_FAILED":
                sample += f"({detail[:80]})"
            if sample not in samples:
                samples.append(sample)
            if len(samples) >= 3:
                break
        if samples:
            summary += " · examples " + ", ".join(samples)
    if data_failure:
        summary = f"paper cycle: DATA_UNAVAILABLE ({data_failure})"
    return JobResult(JS.SUCCEEDED, summary,
                     state_hint=hint, new_entries_allowed=entries_ok,
                     metadata=metadata)


def settle_signal_log(result) -> str:
    """Settle surfaced-BUY outcomes (signal_log) from official bars.

    Shared by BOTH outcome handlers. Production installs
    outcome_liveness._run_outcome_resolution_light over run_outcome_resolution
    (98bb38ba, 2026-09-06), and only this function called update_outcomes, so
    no BUY outcome was written from 2026-07-30 until a manual backfill on
    2026-11-19 (the 0bc1f6a3 200-day catch-up landed in the replaced handler).
    The official store is loaded first; an empty store is an error, never
    "every BUY is still open". Best effort: never fails the paper settlement.
    Returns a summary-line note (empty when nothing happened).
    """
    try:
        from data import bhavcopy_runtime, bhavcopy_store

        try:
            bhavcopy_runtime.ensure_loaded(rebuild_from_local=False)
        except Exception:
            pass
        if not bhavcopy_store.is_ready():
            # Without official bars every BUY would look "still open". Say so.
            if isinstance(result, dict):
                result["signal_outcomes_error"] = "OFFICIAL_STORE_NOT_LOADED"
            return " · signal_log ERROR (official store not loaded)"
        from core.signal_outcome_tracker import update_outcomes
        # 200-day window: settled rows are skipped, so this only catches up open ones.
        summary = update_outcomes(lookback_days=OUTCOME_LOOKBACK_DAYS)
    except Exception as exc:
        if isinstance(result, dict):
            result["signal_outcomes_error"] = f"{type(exc).__name__}: {exc}"[:240]
        return " · signal_log ERROR"
    if not isinstance(summary, dict):
        return ""
    if isinstance(result, dict):
        result["signal_outcomes"] = summary
    problem = summary.get("fatal_error") or summary.get("write_error")
    if problem and isinstance(result, dict):
        result["signal_outcomes_error"] = str(problem)[:240]
    written = int(summary.get("written") or 0)
    stuck = int(summary.get("stuck_past_horizon") or 0)
    if not (written or stuck or problem):
        return ""
    return f" · signal_log {written} settled/{stuck} stuck" + (" · signal_log ERROR" if problem else "")


def run_outcome_resolution(ctx) -> JobResult:
    now = ctx.deps.now_ist()
    holidays = ctx.deps.holidays() if hasattr(ctx.deps, "holidays") else None
    session_date = SCH.last_completed_session_date(now, holidays) or now.date().isoformat()
    official = _official_ready(ctx)
    available = str(official.get("available_session") or official.get("latest_date") or "")[:10]
    if not official.get("current") and (not available or available < session_date):
        return JobResult(
            JS.BLOCKED,
            f"official completed-session bars required before outcome resolution ({available or 'none'} < {session_date})",
            blocked_on=DEP_OUTCOME_DATA,
            failures={H.SNAPSHOT_STALE},
        )
    level = str(official.get("level") or "")
    if level in ("VENDOR_PROVISIONAL", "REJECTED"):
        # Dual-stage EOD (owner directive 20 Dec 2026): outcomes settle and learning learns on CONFIRMED closes only.
        # A provisional (evening last-trade) close is finalized from the official close after 09:20 IST.
        return JobResult(
            JS.BLOCKED,
            f"confirmed closes required before outcome settlement and learning ({available} is {level})",
            blocked_on=DEP_OUTCOME_DATA,
            failures={H.SNAPSHOT_STALE},
        )
    result: dict = {}
    resolve_error = ""
    try:
        if hasattr(ctx.deps, "resolve_outcomes"):
            result = ctx.deps.resolve_outcomes(session_date, ctx.active_failures) or {}
        else:
            result = ctx.deps.run_paper_cycle(False) or {}
    except Exception as exc:
        resolve_error = str(exc)[:240]
        result = {"paper_book_error": resolve_error}
    official_settle: dict = {}
    try:
        # Settlement is deliberately narrow. Do not call autonomous_loop.advance_loop
        # here: that legacy helper also re-evaluates committee/research/paper and
        # turns one OUTCOME_RESOLUTION job into a hidden second autonomy cycle.
        from product.autonomous_loop import settle_official_outcomes

        official_settle = settle_official_outcomes(session_date)
    except Exception as exc:
        official_settle = {"error": str(exc)[:240]}
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from product.paper_self_feed import ingest_paper_cycle

            ingest_paper_cycle(result or {}, as_of=session_date, slot="eod")
        except Exception:
            pass
    if isinstance(result, dict):
        result["official_settlement"] = official_settle
    closed = len((result or {}).get("positions_closed", []))
    recorded = len((result or {}).get("outcomes_recorded", []))
    matured = int((official_settle or {}).get("n_settled") or 0)
    if isinstance(result, dict):
        upstream_status = str(result.get("status") or "").upper()
        if upstream_status and upstream_status not in {"OK", "NO_ACTION", "ALREADY_DONE"}:
            return JobResult(
                JS.PERMANENT_FAILED,
                "outcome resolution blocked by unsafe paper state; slot retired",
                error_code="OUTCOME_PAPER_STATE_UNSAFE",
                error_message=str(result.get("error") or upstream_status)[:240],
                failures={H.UNRECONCILED},
                new_entries_allowed=False,
                metadata=result,
            )
    if official_settle.get("error"):
        return JobResult(
            JS.PERMANENT_FAILED,
            "official settlement encountered an error; outcome job cannot succeed",
            error_code="OFFICIAL_SETTLEMENT_ERROR",
            error_message=str(official_settle["error"])[:240],
            failures={H.UNRECONCILED},
            new_entries_allowed=False,
            metadata=result if isinstance(result, dict) else {},
        )
    if resolve_error:
        # resolve_outcomes/run_paper_cycle is this job's entire purpose. Its
        # failure used to be swallowed here and the job still returned
        # JS.SUCCEEDED with a summary literally claiming "outcomes resolved"
        # -- indistinguishable from a genuine day with nothing to resolve.
        # Fail the job for real so it retries and the failure is visible in
        # the supervisor's active-failures set instead of only in metadata.
        return JobResult(
            JS.RETRYABLE_FAILED,
            "outcome resolution failed",
            error_code="OUTCOME_RESOLUTION_ERROR",
            error_message=resolve_error,
            failures={H.UNRECONCILED},
            metadata=result or {},
        )
    # Settle surfaced-BUY outcomes (signal_log) from official bars too; the
    # learning stack (live edge, EV, drift) reads them. Best effort: the paper
    # book settlement above is this job's authority, not the signal ledger.
    signal_note = settle_signal_log(result)
    try:
        from product.daily_desk import on_close
        on_close(notifier=getattr(ctx.deps, "telegram", None))
    except Exception:
        pass
    return JobResult(
        JS.SUCCEEDED,
        f"outcomes resolved · {closed} book closes · {recorded} decoded · {matured} official{signal_note}",
        clears={H.UNRECONCILED},
        unblocks=(f"{DEP_OUTCOMES}:{session_date}",),
        metadata=result or {},
    )


def run_historical_paper_cycle(ctx) -> JobResult:
    """Poll/start one closed-market historical virtual-paper batch."""
    now = ctx.deps.now_ist()
    holidays = ctx.deps.holidays() if hasattr(ctx.deps, "holidays") else None
    if SCH.market_is_open(now, holidays):
        return JobResult(
            JS.SKIPPED_IDEMPOTENT,
            "historical paper deferred while cash market is open",
            state_hint=ST.OBSERVING,
            metadata={"reason": "market_open"},
        )

    expected = str(getattr(getattr(ctx, "job", None), "input_snapshot_id", "") or "")
    try:
        from product.historical_paper_loop import ensure_next_batch_started

        result = ensure_next_batch_started(expected_batch_id=expected)
    except Exception as exc:
        return JobResult(
            JS.RETRYABLE_FAILED,
            "historical paper batch failed to start",
            error_code="HISTORICAL_PAPER_ERROR",
            error_message=str(exc),
            failures={H.LEARNING_FAILED},
            state_hint=ST.DEGRADED,
        )

    status = str(result.get("status") or "").upper()
    if status == "RUNNING":
        return JobResult(
            JS.RETRYABLE_FAILED,
            f"historical paper batch {result.get('batch_id') or expected} running",
            error_code="HISTORICAL_PAPER_IN_PROGRESS",
            error_message="historical replay/virtual-paper worker is still running",
            state_hint=ST.RESEARCHING,
            metadata=result,
        )
    if status == "FAILED":
        return JobResult(
            JS.RETRYABLE_FAILED,
            "historical paper batch failed",
            error_code="HISTORICAL_PAPER_ERROR",
            error_message=str(result.get("error") or "unknown historical paper failure"),
            failures={H.LEARNING_FAILED},
            state_hint=ST.DEGRADED,
            metadata=result,
        )
    if status == "OBSOLETE_THESIS":
        # This job belongs to an older effective selection thesis. It is
        # terminal by identity: do not retry it, do not enqueue learning, and
        # let the next supervisor tick discover the first batch for the current
        # thesis.
        return JobResult(
            JS.SKIPPED_IDEMPOTENT,
            (
                f"historical paper retired: thesis changed "
                f"{result.get('thesis_hash') or '?'}→{result.get('current_thesis_hash') or '?'}"
            ),
            clears={H.LEARNING_FAILED},
            state_hint=ST.OBSERVING,
            metadata=result,
        )
    if status == "IDLE":
        return JobResult(
            JS.SKIPPED_IDEMPOTENT,
            f"historical paper idle: {result.get('reason') or 'no new settleable history'}",
            state_hint=ST.OBSERVING,
            metadata=result,
        )
    return JobResult(
        JS.SUCCEEDED,
        (
            f"historical paper complete · {int(result.get('historical_paper_trades') or 0)} trades · "
            f"{result.get('period_start') or ''}→{result.get('period_end') or ''}"
        ),
        clears={H.LEARNING_FAILED},
        state_hint=ST.RESEARCHING,
        metadata=result,
    )


def run_fno_historical_walkforward(ctx) -> JobResult:
    """Poll/advance one bounded, checkpointed F&O historical walk-forward
    batch. COUNTERFACTUAL evidence only -- never touches live money, never
    competes with PAPER_FORWARD execution for market-hours resources, and a
    failure here is isolated to this job type (not in CRITICAL_JOBS)."""
    now = ctx.deps.now_ist()
    holidays = ctx.deps.holidays() if hasattr(ctx.deps, "holidays") else None
    if SCH.market_is_open(now, holidays):
        return JobResult(
            JS.SKIPPED_IDEMPOTENT,
            "fno historical walkforward deferred while cash market is open",
            state_hint=ST.OBSERVING,
            metadata={"reason": "market_open"},
        )

    try:
        from product.fno_historical_loop import run_next_batch

        result = run_next_batch(now_ist=now)
    except Exception as exc:
        return JobResult(
            JS.RETRYABLE_FAILED,
            "fno historical walkforward batch failed",
            error_code="FNO_WALKFORWARD_ERROR",
            error_message=str(exc),
            failures={H.LEARNING_FAILED},
            state_hint=ST.DEGRADED,
        )

    status = str(result.get("status") or "").upper()
    if status == "OK":
        return JobResult(
            JS.SUCCEEDED,
            (
                f"fno walkforward batch complete · "
                f"{int(result.get('candidates_evaluated') or 0)} candidates · "
                f"{int(result.get('settled') or 0)} settled"
            ),
            clears={H.LEARNING_FAILED},
            state_hint=ST.RESEARCHING,
            metadata=result,
        )
    if status == "PARTIAL_ERROR":
        return JobResult(
            JS.RETRYABLE_FAILED,
            f"fno walkforward batch had per-symbol failures: {result.get('errors')}",
            error_code="FNO_WALKFORWARD_PARTIAL_ERROR",
            error_message="; ".join(str(e) for e in (result.get("errors") or []))[:500],
            failures={H.LEARNING_FAILED},
            state_hint=ST.DEGRADED,
            metadata=result,
        )
    # NO_UNIVERSE / NO_HISTORY / AWAITING_FORWARD_BAR / UP_TO_DATE: nothing
    # new to do right now -- honest no-op, not a failure.
    return JobResult(
        JS.SKIPPED_IDEMPOTENT,
        f"fno walkforward idle: {status or 'no new work'}",
        clears={H.LEARNING_FAILED},
        state_hint=ST.OBSERVING,
        metadata=result,
    )


def run_learning_cycle(ctx) -> JobResult:
    now = ctx.deps.now_ist()
    holidays = ctx.deps.holidays() if hasattr(ctx.deps, "holidays") else None
    job = getattr(ctx, "job", None)
    key = str(getattr(job, "idempotency_key", "") or "")
    historical = key.startswith("hist_learning:")
    batch_id = str(getattr(job, "input_snapshot_id", "") or "") if historical else ""
    session_date = SCH.last_completed_session_date(now, holidays) or now.date().isoformat()
    if historical:
        try:
            from product.historical_paper_loop import pending_stage

            stage = pending_stage()
            sessions = list(stage.get("sessions") or [])
            if batch_id and str(stage.get("batch_id") or "") != batch_id:
                return JobResult(
                    JS.PERMANENT_FAILED,
                    "historical learning batch identity mismatch",
                    error_code="HISTORICAL_LEARNING_IDENTITY_MISMATCH",
                    error_message=f"expected {batch_id}, found {stage.get('batch_id') or 'none'}",
                    failures={H.LEARNING_FAILED},
                    state_hint=ST.DEGRADED,
                )
            if sessions:
                session_date = str(sessions[-1])[:10]
        except Exception as exc:
            return JobResult(
                JS.RETRYABLE_FAILED,
                "historical learning state unavailable",
                error_code="HISTORICAL_LEARNING_STATE_ERROR",
                error_message=str(exc),
                failures={H.LEARNING_FAILED},
                state_hint=ST.DEGRADED,
            )
    try:
        result = ctx.deps.run_learning(session_date, getattr(ctx, "dialogue", None)) or {}
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "learning cycle failed", error_code="LEARNING_ERROR",
                         error_message=str(exc), failures={H.LEARNING_FAILED}, state_hint=ST.DEGRADED)

    memory_error = ""
    if historical:
        result["learning_lane"] = "HISTORICAL_REPLAY"
        result["historical_batch_id"] = batch_id
        # Historical decisions were already settled into the immutable feature
        # store by historical_replay. Do not fold forward-paper memory again here.
        result["settled_memory"] = {
            "skipped": True,
            "reason": "historical_feature_store_is_learning_source",
        }
    elif not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from product.autonomous_loop import consume_learning_memory

            result["settled_memory"] = consume_learning_memory(session_date)
        except Exception as exc:
            memory_error = str(exc)[:200]
            result["settled_memory"] = {"error": memory_error}
        # Measurement, not learning: the scorecard reads the ledgers and records
        # whether decisions are improving. Its failure never fails learning.
        try:
            from product.learning_scorecard import refresh_snapshot

            result["learning_scorecard"] = refresh_snapshot(session_date).get("summary")
        except Exception as exc:
            result["learning_scorecard"] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        # Prospective shadow test of the pre-registered ranking challenger:
        # freezes tonight's ranks before outcomes exist; never trades or ranks.
        try:
            from product.challenger_shadow import nightly as challenger_shadow_nightly

            shadow = challenger_shadow_nightly()
            evaluation = shadow.get("evaluation") or {}
            result["challenger_shadow"] = {
                "recorded": shadow.get("recorded"),
                "missed_marked": shadow.get("missed_marked"),
                "decision": evaluation.get("decision"),
                "session_outcomes": evaluation.get("session_outcomes"),
                "results": evaluation.get("results"),
                "error": shadow.get("error"),
            }
        except Exception as exc:
            result["challenger_shadow"] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    summary = (
        f"learning complete · {result.get('diagnostics', 0)} diagnostics · "
        f"{result.get('paper_closed', 0)} paper trades · "
        f"{result.get('paper_cooldown', 0)} cooldown · "
        f"{result.get('paper_prefer', 0)} preferred"
    )
    if historical:
        challenger = dict(result.get("challenger") or {})
        summary = (
            f"historical learning complete · batch {batch_id} · "
            f"challenger {challenger.get('status') or 'UNKNOWN'} · "
            f"trained_n {int(challenger.get('trained_n') or 0)} · "
            f"historical_n {int(challenger.get('historical_n') or 0)}"
        )
    if memory_error:
        summary = (
            f"learning cycle ran but memory consolidation failed · "
            f"{result.get('diagnostics', 0)} diagnostics"
        )
        return JobResult(
            JS.SUCCEEDED, summary,
            error_code="LEARNING_MEMORY_ERROR", error_message=memory_error,
            failures={H.LEARNING_FAILED}, state_hint=ST.RESEARCHING,
            unblocks=(f"{DEP_LEARNING}:{session_date}",), metadata=result,
        )
    result["closed_market_replay"] = {
        "skipped": True,
        "reason": "historical_replay_has_dedicated_durable_job",
        "next_action": "RESEARCH" if historical else "WAIT_FOR_EXPLICIT_REPLAY_OR_NEW_EVIDENCE",
    }
    return JobResult(JS.SUCCEEDED, summary,
                     clears={H.LEARNING_FAILED}, state_hint=ST.RESEARCHING,
                     unblocks=(f"{DEP_LEARNING}:{session_date}",), metadata=result)

def run_research_cycle(ctx) -> JobResult:
    job = getattr(ctx, "job", None)
    key = str(getattr(job, "idempotency_key", "") or "")
    if key == SCH.OUTCOME_DISCOVERY_KEY or key.startswith((SCH.OUTCOME_PROGRAMME_PREFIX, SCH.OUTCOME_FRONTIER_PREFIX)):
        from research.autonomy.outcome_discovery import configured_checkpoint, run

        try:
            checkpoint = configured_checkpoint()
            if checkpoint is None:
                return JobResult(JS.PERMANENT_FAILED, "isolated discovery is unconfigured",
                                 error_code="DISCOVERY_UNCONFIGURED")
            if key.startswith(SCH.OUTCOME_FRONTIER_PREFIX):
                from research.autonomy.frontier_discovery import configured_archive, run as run_frontier

                archive = configured_archive()
                if archive is None:
                    raise ValueError("Isolated frontier archive is unconfigured")
                result = run_frontier(checkpoint, archive, int(key.removeprefix(SCH.OUTCOME_FRONTIER_PREFIX)))
            else:
                slot = int(key.removeprefix(SCH.OUTCOME_PROGRAMME_PREFIX)) if key != SCH.OUTCOME_DISCOVERY_KEY else None
                result = run(checkpoint, programme_slot=slot)
        except (ValueError, FileNotFoundError) as exc:
            return JobResult(JS.PERMANENT_FAILED, "discovery input refused",
                             error_code="DISCOVERY_INPUT_REFUSED", error_message=str(exc))
        except Exception as exc:
            return JobResult(JS.RETRYABLE_FAILED, "discovery failed",
                             error_code="DISCOVERY_ERROR", error_message=str(exc))
        return JobResult(JS.SUCCEEDED, f"discovery: {result['status']}", metadata=result)

    if key.startswith(SCH.ECONOMIC_READINESS_PREFIX):
        from research.autonomy.economic_readiness import audit, configured_job
        from research.autonomy.outcome_discovery import configured_checkpoint

        try:
            checkpoint = configured_checkpoint()
            planned = configured_job(checkpoint) if checkpoint is not None else None
            if planned is None or planned[0] != key:
                raise ValueError("Economic audit input generation changed")
            result = audit(*planned[1], archive=planned[2], expected_identities=planned[3])
        except ValueError as exc:
            return JobResult(JS.PERMANENT_FAILED, "economic data audit refused",
                             error_code="ECONOMIC_AUDIT_INPUT_REFUSED", error_message=str(exc))
        except Exception as exc:
            return JobResult(JS.RETRYABLE_FAILED, "economic data audit failed",
                             error_code="ECONOMIC_AUDIT_ERROR", error_message=str(exc))
        return JobResult(JS.SUCCEEDED, "economic data audit complete", metadata=result)

    historical = key.startswith("hist_research:")
    batch_id = str(getattr(job, "input_snapshot_id", "") or "") if historical else ""
    historical_stage: dict[str, Any] = {}
    session_date = ctx.deps.now_ist().date().isoformat()
    if historical:
        try:
            from product.historical_paper_loop import pending_stage

            stage = pending_stage()
            historical_stage = dict(stage or {})
            sessions = list(stage.get("sessions") or [])
            if batch_id and str(stage.get("batch_id") or "") != batch_id:
                return JobResult(
                    JS.PERMANENT_FAILED,
                    "historical research batch identity mismatch",
                    error_code="HISTORICAL_RESEARCH_IDENTITY_MISMATCH",
                    error_message=f"expected {batch_id}, found {stage.get('batch_id') or 'none'}",
                    failures={H.LEARNING_FAILED},
                    state_hint=ST.DEGRADED,
                )
            if sessions:
                session_date = str(sessions[-1])[:10]
        except Exception as exc:
            return JobResult(
                JS.RETRYABLE_FAILED,
                "historical research state unavailable",
                error_code="HISTORICAL_RESEARCH_STATE_ERROR",
                error_message=str(exc),
                failures={H.LEARNING_FAILED},
                state_hint=ST.DEGRADED,
            )
    try:
        result = ctx.deps.run_research(session_date, getattr(ctx, "dialogue", None)) or {}
    except Exception as exc:
        return JobResult(JS.RETRYABLE_FAILED, "research cycle failed", error_code="RESEARCH_ERROR",
                         error_message=str(exc), failures={H.LEARNING_FAILED}, state_hint=ST.DEGRADED)
    if historical:
        result["research_lane"] = "HISTORICAL_REPLAY"
        result["historical_batch_id"] = batch_id
        request = dict(historical_stage.get("evidence_request") or {})
        if request:
            try:
                from research.autonomy.evidence_progress import record_historical_batch

                result["evidence_progress"] = record_historical_batch(
                    request,
                    dict(historical_stage.get("last_result") or {}),
                    result,
                )
            except Exception as exc:
                return JobResult(
                    JS.RETRYABLE_FAILED,
                    "historical evidence progress could not be persisted",
                    error_code="EVIDENCE_PROGRESS_WRITE_FAILED",
                    error_message=str(exc),
                    failures={H.LEARNING_FAILED},
                    state_hint=ST.DEGRADED,
                    metadata=result,
                )
    return JobResult(JS.SUCCEEDED, f"research cycle: {result.get('decision', 'no action')}",
                     clears={H.LEARNING_FAILED}, state_hint=ST.OBSERVING, metadata=result)

def run_news_refresh(ctx) -> JobResult:
    try:
        if hasattr(ctx.deps, "refresh_news"):
            report = ctx.deps.refresh_news() or {}
            failed = str(report.get("status", "")).upper() == "ERROR"
            error = report.get("error", "")
        else:
            health = ctx.deps.news_health()
            failed = not health.get("running")
            error = health.get("error", "")
    except Exception as exc:
        failed, error = True, str(exc)
    if failed:
        return JobResult(JS.SUCCEEDED, f"news unavailable: {error}", failures={H.NEWS_UNAVAILABLE})
    return JobResult(JS.SUCCEEDED, "news refresh complete", clears={H.NEWS_UNAVAILABLE})


# Compatibility name retained for older tests.
run_news_health = run_news_refresh


def run_relative_strength_shadow(ctx) -> JobResult:
    from product.relative_strength_shadow import ArchivePending, nightly

    try:
        result = nightly()
    except ArchivePending as exc:
        return JobResult(JS.RETRYABLE_FAILED, "shadow archive pending",
                         error_code="SHADOW_ARCHIVE_PENDING", error_message=str(exc))
    except ValueError as exc:
        return JobResult(JS.PERMANENT_FAILED, "shadow integrity check failed",
                         error_code="SHADOW_INTEGRITY", error_message=str(exc))
    return JobResult(JS.SUCCEEDED, f"relative-strength shadow: {result['status']}", metadata=result)


def run_tournament_cycle(ctx) -> JobResult:
    """Evolution Engine off-hours maintenance: grade every Challenger shadow
    decision whose outcome horizon has elapsed, then re-check scientific
    promotion eligibility for each domain. Pure research/grading work --
    never touches the real paper book, never blocks on market data, and a
    failure here can never fail this job's own ledger entry (it is not in
    CRITICAL_JOBS and must never gate PAPER_CYCLE/MARKET_SCAN)."""
    job = getattr(ctx, "job", None)
    key = str(getattr(job, "idempotency_key", "") or "")
    immediate_work_id = (
        str(getattr(job, "input_snapshot_id", "") or "")
        if key.startswith("evolution_deferred:")
        else ""
    )
    summary_parts: list[str] = []
    try:
        from product.evolution.deferred_work import process_ready_isolated

        deferred = process_ready_isolated(
            limit=1 if immediate_work_id else 2,
            work_ids=[immediate_work_id] if immediate_work_id else None,
        )
        succeeded = sum(1 for row in deferred if row.get("status") == "SUCCEEDED")
        timed_out = sum(1 for row in deferred if row.get("timed_out"))
        failed = sum(
            1 for row in deferred
            if row.get("status") in {"FAILED", "RETRYABLE"}
        )
        summary_parts.append(
            f"deferred={len(deferred)} success={succeeded} timeout={timed_out} failed={failed}"
        )
    except Exception as exc:
        # This is a non-critical research lane.  Even its own isolation
        # wrapper failing must not poison forward PAPER/scan availability.
        summary_parts.append(f"deferred_error={type(exc).__name__}:{exc}")

    # Intraday/near-real-time Challenger evaluation stops here. Grading and
    # promotion require later outcomes and remain in the once-per-session EOD
    # tournament job.
    if immediate_work_id:
        return JobResult(
            JS.SUCCEEDED,
            "tournament cycle: " + ", ".join(summary_parts),
            metadata={
                "evolution_deferred_work_id": immediate_work_id,
                "live_money_unchanged": True,
                "research_only": True,
            },
        )

    try:
        from product.evolution.grading import grade_pending_decisions

        graded = grade_pending_decisions()
        summary_parts.append(f"graded={len(graded)}")
    except Exception as exc:
        summary_parts.append(f"grading_error={exc}")

    try:
        from product.evolution import policy_registry as PR
        from product.evolution.promotion import (
            evaluate_promotion_batch,
            advance_eligible_to_probation,
            retire_qualified_challengers,
        )

        eligible_total = 0
        probation_total = 0
        retired_total = 0
        for domain in PR.DOMAINS:
            batch = evaluate_promotion_batch(domain)
            eligible_total += sum(
                1 for r in batch if r.get("status") == "PROMOTION_ELIGIBLE"
            )
            probation_total += len(
                advance_eligible_to_probation(domain, evaluated_batch=batch)
            )
            retired_total += len(retire_qualified_challengers(domain))
        summary_parts.append(f"promotion_eligible={eligible_total}")
        summary_parts.append(f"probation_started={probation_total}")
        summary_parts.append(f"retired={retired_total}")
    except Exception as exc:
        summary_parts.append(f"promotion_error={exc}")

    try:
        from product.evolution import policy_registry as PR
        from product.evolution.health import daily_health_report

        for domain in PR.DOMAINS:
            daily_health_report(domain)
        summary_parts.append("health_reports_written")
    except Exception as exc:
        summary_parts.append(f"health_report_error={exc}")

    return JobResult(JS.SUCCEEDED, "tournament cycle: " + ", ".join(summary_parts))


HANDLERS = {
    SCH.AUTH_HEALTH: run_auth_health,
    SCH.INSTRUMENT_REFRESH: run_instrument_refresh,
    SCH.DATA_REFRESH: run_data_refresh,
    SCH.BHAVCOPY_UPDATE: run_bhavcopy_update,
    SCH.CORPORATE_ACTIONS: run_corporate_actions,
    SCH.UNIVERSE_HISTORY: run_universe_history,
    SCH.INDEX_WARMUP: run_index_warmup,
    SCH.MARKET_SCAN: run_market_scan,
    SCH.DISCOVERY_REFRESH: run_discovery_refresh,
    SCH.NEWS_REFRESH: run_news_refresh,
    SCH.PAPER_CYCLE: run_paper_cycle,
    SCH.OUTCOME_RESOLUTION: run_outcome_resolution,
    SCH.LEARNING_CYCLE: run_learning_cycle,
    SCH.RESEARCH_CYCLE: run_research_cycle,
    SCH.LONG_TERM_SCAN: run_long_term_scan_job,
    SCH.LONG_TERM_REFRESH: run_long_term_refresh_job,
    SCH.HISTORICAL_PAPER_CYCLE: run_historical_paper_cycle,
    SCH.FNO_HISTORICAL_WALKFORWARD: run_fno_historical_walkforward,
    SCH.TOURNAMENT_CYCLE: run_tournament_cycle,
    SCH.RELATIVE_STRENGTH_SHADOW: run_relative_strength_shadow,
}
