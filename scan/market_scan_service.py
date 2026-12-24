"""Canonical, Streamlit-free whole-market scan service.

The autonomy supervisor and the retail Momentum page call this exact service. UI code may pass a
progress callback, but this module never imports Streamlit or any ``ui.*`` module. A provider failure
is reported as failure; a healthy scan with zero setups is a valid result.
"""
from __future__ import annotations

from contextlib import ExitStack

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Mapping, Any


SUCCEEDED = "SUCCEEDED"
NO_SETUPS = "NO_SETUPS"
DATA_UNAVAILABLE = "DATA_UNAVAILABLE"
FAILED = "FAILED"

try:
    from research.feature002.observe import try_observe_production_scan as _feature002_hook
except Exception:
    _feature002_hook = None


@dataclass(frozen=True)
class MarketScanReport:
    status: str
    payload: dict = field(default_factory=dict)
    # Backward-compatible meaning: stocks that actually reached a scanner decision
    # (technical evaluation or explicit scanner policy gate).
    universe_size: int = 0
    scanned: int = 0
    # Raw approved rows before symbol normalization/deduplication.
    approved_universe: int = 0
    # Distinct NSE symbols requested for this run, including data gaps.
    requested_universe: int = 0
    exclusions: tuple = ()
    source_snapshot_id: str = ""
    error_code: str = ""
    error_message: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (SUCCEEDED, NO_SETUPS)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "payload": self.payload,
            "approved_universe": self.approved_universe,
            "requested_universe": self.requested_universe,
            "universe_size": self.universe_size,
            "scanned": self.scanned,
            "exclusions": list(self.exclusions),
            "source_snapshot_id": self.source_snapshot_id,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def _symbol_list_from_records(payload: Mapping[str, Any] | None, *, setups_only: bool = False) -> list[str]:
    if not isinstance(payload, Mapping):
        return []
    out: list[str] = []
    for row in payload.get("records") or []:
        if not isinstance(row, Mapping):
            continue
        if setups_only:
            signals = row.get("signals") or row.get("reasons") or []
            if not signals:
                continue
        symbol = str(row.get("symbol") or "").strip().upper()
        if symbol:
            out.append(symbol)
    return out


def _reco_symbols(payload: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(payload, Mapping):
        return []
    out: list[str] = []
    categories = payload.get("categories")
    if isinstance(categories, Mapping):
        for rows in categories.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, Mapping):
                    symbol = str(row.get("symbol") or "").strip().upper()
                    if symbol:
                        out.append(symbol)
    out.extend(_symbol_list_from_records(payload))
    return out


def priority_ordered_symbols(
    symbols: list[str],
    *,
    scan_payload: Mapping[str, Any] | None = None,
    reco_payload: Mapping[str, Any] | None = None,
    long_term_payload: Mapping[str, Any] | None = None,
    fno_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
    watchlist: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Scan prior-interest names first, but still walk the entire approved universe."""
    allowed = {str(s).strip().upper() for s in symbols if str(s).strip()}
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(seq: list[str] | tuple[str, ...] | set[str] | None) -> None:
        if not seq:
            return
        for raw in seq:
            symbol = str(raw).strip().upper()
            if symbol in allowed and symbol not in seen:
                seen.add(symbol)
                ordered.append(symbol)

    _add(_symbol_list_from_records(scan_payload, setups_only=True))
    _add(watchlist)
    _add(_reco_symbols(reco_payload))
    _add(_symbol_list_from_records(long_term_payload))
    _add(list(fno_symbols or []))
    _add(sorted(allowed))
    return ordered


def _saved_priority_inputs() -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, Mapping[str, Any] | None, list[str]]:
    scan_payload = None
    reco_payload = None
    long_term_payload = None
    watchlist: list[str] = []
    try:
        from product.scan_store import load_scan, watchlist_rows
        scan_payload = load_scan()
        watchlist = [
            str(row.get("symbol") or "").strip().upper()
            for row in watchlist_rows(scan_payload) or []
            if str(row.get("symbol") or "").strip()
        ]
    except Exception:
        pass
    try:
        from product.recommendations_store import load_recommendations
        reco_payload = load_recommendations()
    except Exception:
        pass
    try:
        from product.long_term_store import load_long_term_scan
        long_term_payload = load_long_term_scan()
    except Exception:
        pass
    return scan_payload, reco_payload, long_term_payload, watchlist


def _default_universe() -> Mapping[str, str]:
    """Return the canonical approved NSE cash universe, with best-effort names.

    Universe membership must come from ``data.nse_universe``, because that layer
    owns the acquisition ladder, symbol policy, provenance, and broker cross-check.
    Reading every Kite row directly here creates a second, broader universe contract:
    the scanner can then report thousands of debt/settlement/other EQ-like instrument
    rows as NO_OHLCV even though the canonical NSE cash universe is healthy.

    Names are metadata only. Missing names never remove a symbol; Kite metadata may
    fill a missing display name, but it must not expand membership.
    """
    from data.nse_universe import get_nse_universe, get_nse_universe_with_names

    symbols = [
        str(s).strip().upper()
        for s in (get_nse_universe() or [])
        if str(s).strip()
    ]
    if not symbols:
        return {}

    try:
        names = {
            str(k).strip().upper(): str(v or "").strip()
            for k, v in dict(get_nse_universe_with_names() or {}).items()
            if str(k).strip()
        }
    except Exception:
        names = {}

    # The canonical universe intentionally decides membership. Broker metadata is
    # allowed only to improve labels for those already-approved symbols.
    try:
        from data.instruments import InstrumentManager

        rows = getattr(InstrumentManager(), "_meta_map", {}) or {}
        for symbol in symbols:
            if names.get(symbol):
                continue
            row = rows.get(symbol)
            if isinstance(row, Mapping):
                name = str(row.get("name") or "").strip()
                if name:
                    names[symbol] = name
    except Exception:
        pass

    return {symbol: names.get(symbol) or symbol for symbol in symbols}


def _default_prefetch(symbols, *, progress=None):
    from scan.bulk_fetcher import prefetch
    return prefetch(symbols, progress=progress)


def _default_scanner():
    from core.eco import workers
    from scan.unified_scanner import UnifiedScanner
    return UnifiedScanner(max_workers=workers(12))


def _default_fno_symbols() -> set[str]:
    from data.fno_universe import current_fno_universe
    return set(current_fno_universe().symbols)


def _active_snapshot_id() -> str:
    try:
        from research.intelligence.data.snapshot_store import SnapshotStore
        return str(SnapshotStore().get_active_snapshot() or "")
    except Exception:
        return ""


def _coverage_exclusions(summary: Mapping[str, Any] | None) -> tuple[str, ...]:
    counts = dict((summary or {}).get("reason_counts") or {})
    return tuple(
        f"{key}={int(value or 0)}"
        for key, value in sorted(counts.items())
        if key not in {"QUALIFIED", "NO_SETUP"} and int(value or 0) > 0
    )


def track_published_buys(payload: Mapping[str, Any], *, today=None) -> int:
    """Log each published BUY into the outcome tracker; return how many.

    Setups the evidence gate withheld are logged too, as SHADOW_SIGNAL_TYPE
    rows resolved by the same rules (not counted in the return value, never in
    the Report Card), so forward evidence keeps flowing when nothing is a BUY.

    Only on NSE sessions (a weekend/holiday rescan of the last session's bars
    would re-log the same trades under a new date). log_signal itself dedupes
    symbol+day, so the two schedulers that can trigger a scan never double-log.
    Never raises: tracking must not affect scan publication.
    """
    try:
        from core.market_clock import today_ist
        from core.signal_outcome_tracker import log_signal
        from research.intelligence.data.nse_calendar import is_session, load_holidays

        if not is_session(today or today_ist(), load_holidays()):
            return 0
        regime = ""
        try:
            from core.regime_engine import compute_regime
            regime = str(getattr(compute_regime(), "market_regime", "") or "")
        except Exception:
            regime = ""
        from core.signal_outcome_tracker import SHADOW_SIGNAL_TYPE

        logged = 0
        for row in payload.get("records") or []:
            if not isinstance(row, Mapping):
                continue
            is_buy = str(row.get("verdict") or "").strip().upper() in {"BUY", "STRONG BUY"}
            # Forward test of the evidence gate itself: a setup it withheld is
            # tracked as a shadow by the same rules, so the record can show
            # whether withheld setups really did worse than published BUYs.
            is_shadow = not is_buy and bool(row.get("edge_gated")) and not bool(row.get("chase_risk"))
            if not (is_buy or is_shadow):
                continue
            try:
                entry = float(row.get("entry") or 0)
                stop = float(row.get("stop") or 0)
                target = float(row.get("target") or 0)
            except (TypeError, ValueError):
                continue
            symbol = str(row.get("symbol") or "").strip().upper()
            if not symbol or entry <= 0 or stop <= 0 or stop >= entry:
                continue
            log_signal(
                symbol=symbol, signal_type="UNIFIED_BUY" if is_buy else SHADOW_SIGNAL_TYPE,
                entry_price=entry, pivot_price=entry, stop_price=stop,
                target_price=target, quality_score=float(row.get("score") or 0),
                accum_score=0.0,
                archetype="|".join(str(s) for s in (row.get("signals") or []) if s),
                regime=regime,
            )
            logged += 1 if is_buy else 0
        return logged
    except Exception as exc:
        try:
            from logger import get_logger
            get_logger(__name__).debug("published_buy_tracking_skipped", error=str(exc)[:200])
        except Exception:
            pass
        return 0


def run_whole_market_scan(
    *,
    universe_provider: Callable[[], Mapping[str, str]] | None = None,
    prefetch_fn: Callable[..., Any] | None = None,
    scanner=None,
    fno_provider: Callable[[], set[str] | list[str] | tuple[str, ...]] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    save: bool = True,
    snapshot_id: str | None = None,
) -> MarketScanReport:
    """Run and optionally persist one deterministic broad-NSE scan.

    A successful run also persists a stock-by-stock coverage ledger. A symbol may
    fail to qualify, be excluded by an explicit policy gate, lack enough data, or
    raise an analysis error, but it may no longer silently disappear.
    """
    # Real wall-clock start of this scan run. Persisted so the product can show
    # how long a scan took and, crucially, keep the run instant separate from
    # the market session its prices came from.
    scan_started_at = datetime.now(timezone.utc)
    # Bind the scan to its data authority before any potentially long prefetch.
    snapshot_at_start = _active_snapshot_id()
    if save and snapshot_id is not None and snapshot_at_start and snapshot_id != snapshot_at_start:
        return MarketScanReport(
            DATA_UNAVAILABLE, error_code="SCAN_SNAPSHOT_CHANGED",
            error_message="Requested snapshot is no longer active.",
            source_snapshot_id=snapshot_id,
        )
    universe_provider = universe_provider or _default_universe
    prefetch_fn = prefetch_fn or _default_prefetch
    scanner = scanner or _default_scanner()
    fno_provider = fno_provider or _default_fno_symbols

    try:
        names = dict(universe_provider() or {})
    except Exception as exc:
        return MarketScanReport(DATA_UNAVAILABLE, error_code="UNIVERSE_ERROR",
                                error_message=str(exc), source_snapshot_id=snapshot_id or "")
    approved_n = len(names)
    symbols = sorted({str(s).strip().upper() for s in names if str(s).strip()})
    requested_n = len(symbols)
    if not symbols:
        return MarketScanReport(
            DATA_UNAVAILABLE,
            universe_size=0,
            scanned=0,
            approved_universe=approved_n,
            requested_universe=0,
            error_code="EMPTY_UNIVERSE",
            error_message="approved NSE universe is empty",
            source_snapshot_id=snapshot_id or "",
        )

    scan_payload, reco_payload, long_term_payload, watchlist = _saved_priority_inputs()
    try:
        fno_for_order = set(fno_provider() or ())
    except Exception:
        fno_for_order = set()
    symbols = priority_ordered_symbols(
        symbols,
        scan_payload=scan_payload,
        reco_payload=reco_payload,
        long_term_payload=long_term_payload,
        fno_symbols=fno_for_order,
        watchlist=watchlist,
    )

    walked_total = 0

    def _on_progress(current, total=0, **kw):
        nonlocal walked_total
        try:
            walked_total = max(walked_total, int(total or 0))
        except (TypeError, ValueError):
            pass
        if progress_callback:
            progress_callback(current, total, **kw)

    audit: dict[str, Any] = {"summary": {}, "ledger": []}
    try:
        try:
            prefetch_fn(symbols, progress=None)
        except TypeError:
            prefetch_fn(symbols)

        from scan.scan_coverage import observe_scanner
        with observe_scanner(scanner, symbols) as probe:
            try:
                results = list(scanner.scan(symbols, progress=_on_progress, prefetch=False) or [])
            except TypeError:
                results = list(scanner.scan(symbols) or [])

        try:
            from scan.bulk_fetcher import cached_symbols
            cached = list(cached_symbols() or [])
        except Exception:
            cached = []
        audit = probe.finalize(results, cached=cached, walked_total=walked_total)
    except Exception as exc:
        return MarketScanReport(
            FAILED,
            universe_size=walked_total,
            scanned=0,
            approved_universe=approved_n,
            requested_universe=requested_n,
            error_code="SCAN_ERROR",
            error_message=str(exc),
            source_snapshot_id=snapshot_id or "",
        )

    if save and _active_snapshot_id() != snapshot_at_start:
        return MarketScanReport(
            DATA_UNAVAILABLE, error_code="SCAN_SNAPSHOT_CHANGED",
            error_message="Active snapshot changed during scanning.",
            source_snapshot_id=snapshot_at_start,
        )

    coverage = dict(audit.get("summary") or {})
    if not results:
        warm: list[str] = []
        try:
            from scan.bulk_fetcher import cached_symbols
            warm = [str(s).upper() for s in (cached_symbols() or [])]
        except Exception:
            warm = []
        if not warm:
            if save:
                try:
                    from scan.scan_coverage import save_audit
                    save_audit(audit)
                except Exception:
                    pass
            return MarketScanReport(
                DATA_UNAVAILABLE,
                universe_size=0,
                scanned=0,
                approved_universe=approved_n,
                requested_universe=requested_n,
                exclusions=_coverage_exclusions(coverage),
                error_code="OHLCV_CACHE_EMPTY",
                error_message="OHLCV cache was empty; the last readable scan was kept.",
                source_snapshot_id=snapshot_id or _active_snapshot_id(),
            )

    fno_symbols = set(fno_for_order)

    from product.scan_store import build_scan_payload, save_scan
    if coverage.get("scanner_instrumented"):
        scanned_n = int(coverage.get("checked") or 0)
    else:
        scanned_n = walked_total or requested_n
    failed_n = coverage.get("failed")
    if failed_n is None:
        checked = coverage.get("checked")
        failed_n = max(0, requested_n - int(checked)) if checked is not None else None
    payload = build_scan_payload(
        names,
        results,
        fno_symbols,
        scanned=scanned_n,
        approved_universe=approved_n,
        started_at=scan_started_at,
        universe_failed=int(failed_n) if failed_n is not None else None,
    )
    # Preserve the established `universe_size == actually checked` API contract
    # while exposing the full requested set separately. This is the distinction
    # the product previously lacked.
    payload["requested_universe"] = requested_n
    try:
        # Replicated lead evidence (PR-2026-12-25-LEADS-ERA): ranks over the scanned universe at the scan session's
        # close; evidence on cards and frozen decisions only, never an entry rule. Optional: never fails a scan.
        from data.bhavcopy_store import get_ohlcv as _leads_loader
        from product.lead_signals import attach_to_records
        payload["lead_evidence"] = attach_to_records(
            payload.get("records") or [], names, _leads_loader,
            session=str((payload.get("provenance") or {}).get("market_session_date") or "") or None)
    except Exception as exc:
        payload["lead_evidence"] = {"status": "ERROR", "error": f"{type(exc).__name__}"}
    try:
        # Provenance of the evidence that judged this scan (one bound snapshot).
        payload["evidence_identity"].update({
            "scanner_evidence_id": str(getattr(scanner, "_evidence_id", "") or ""),
            "provenance": dict(getattr(scanner, "_evidence_provenance", {}) or {}),
            "note": str(getattr(scanner, "_evidence_note", "") or ""),
        })
    except Exception:
        pass
    try:
        # Publication-time certificate: the same authoritative re-verification
        # load_scan() applies to every later reader. The recommendation
        # projection, the immediate Telegram alerts and signal_log tracking are
        # built from THIS in-memory payload, so a calibration that changed
        # between scanner construction and publication must not let them carry
        # a BUY the saved scan will not certify (GPT cross-review C-8).
        from product.scan_store import _evidence_authority, bind_evidence
        bind_evidence(payload, authority=_evidence_authority())
    except Exception:
        pass
    payload["coverage"] = coverage
    payload["coverage_state"] = str(coverage.get("state") or "UNKNOWN")
    if coverage.get("state") == "DEGRADED":
        hard_gap = int(coverage.get("hard_data_unavailable") or 0)
        partial = int(coverage.get("partial_history") or 0)
        errors = int(coverage.get("analysis_errors") or 0)
        parts = []
        if hard_gap:
            parts.append(f"{hard_gap} missing OHLCV")
        if partial:
            parts.append(f"{partial} with <60 daily bars")
        if errors:
            parts.append(f"{errors} analysis errors")
        detail = ", ".join(parts) if parts else "some names not fully evaluated"
        payload["coverage_warning"] = (
            f"Scan coverage is partial: {detail}. "
            "Open Scan Coverage for exact symbols and reasons."
        )
    else:
        payload["coverage_warning"] = ""
    sid = snapshot_id if snapshot_id is not None else snapshot_at_start
    payload["source_snapshot_id"] = sid
    # Publish the authoritative market-session identity together with the scan
    # body, never in a later follow-up write. Readers such as the startup
    # Decision Simulation gate must not observe a new scanned_at paired with a
    # temporarily missing session identity while post-scan overlays are still
    # being persisted.
    provenance = dict(payload.get("provenance") or {})
    try:   # dual-stage EOD: the history level this scan ranked on (VENDOR_PROVISIONAL = preliminary ranking)
        from data.bhavcopy_runtime import official_history_freshness
        _fresh = official_history_freshness(require_store=False)
        provenance["history_level"] = str(_fresh.get("level") or "")
        provenance["history_confirmed"] = _fresh.get("confirmed") is True
        provenance["ranking_stage"] = "PRELIMINARY" if provenance["history_level"] == "VENDOR_PROVISIONAL" else "CONFIRMED"
    except Exception:
        provenance.setdefault("history_level", "UNKNOWN")
    if snapshot_at_start:
        try:
            import json
            from research.intelligence.data.snapshot_store import SnapshotStore

            store = SnapshotStore()
            manifest = json.loads(
                (store.root / snapshot_at_start / "manifest.json").read_text(encoding="utf-8")
            )
            if str(manifest.get("source") or "").lower() == "kite":
                actual_date = str(manifest.get("last_trading_date") or "")[:10]
                expected_date = str(provenance.get("expected_session_date") or "")[:10]
                # Kite is the OHLCV authority when configured. A delayed
                # public NSE archive must not invalidate a genuinely current
                # Kite snapshot; compare its verified last bar with the
                # calendar's required completed session instead.
                input_stale = (
                    not actual_date
                    or not expected_date
                    or actual_date < expected_date
                )
                # Non-publishing scans are diagnostic, not authoritative
                # evidence. Let them inspect data but label its real source/date.
                # Persisted and actionable scans must fail closed.
                if input_stale and save:
                    return MarketScanReport(
                        DATA_UNAVAILABLE, error_code="SCAN_INPUT_STALE",
                        error_message="Kite data is not from the expected NSE session.",
                        source_snapshot_id=snapshot_at_start,
                    )
                provenance["price_source"] = "kite_snapshot"
                provenance["price_data_as_of"] = actual_date
                provenance["market_session_date"] = actual_date
                provenance["data_current"] = not input_stale
                provenance["data_freshness"] = (
                    "KITE_SNAPSHOT_STALE" if input_stale else "KITE_SNAPSHOT_CURRENT"
                )
                provenance["provenance_reason"] = (
                    f"Kite snapshot as of {actual_date or 'unknown'}, expected "
                    f"{expected_date or 'unknown'}"
                ) if input_stale else ""
                payload["provenance"] = provenance
        except Exception as exc:
            return MarketScanReport(
                DATA_UNAVAILABLE, error_code="SCAN_SNAPSHOT_UNVERIFIED",
                error_message=f"Cannot verify snapshot manifest: {type(exc).__name__}",
                source_snapshot_id=snapshot_at_start,
            )
    as_of_session = str(
        provenance.get("price_data_as_of")
        or provenance.get("market_session_date")
        or ""
    )[:10]
    if as_of_session:
        payload["as_of_session"] = as_of_session
        payload["history_latest_date"] = as_of_session

    # A pass that evaluated ZERO symbols is not "a healthy scan with no setups".
    # It is a scan that never happened, and persisting it destroys the last real
    # one: a background pass started before the OHLCV cache is warm silently
    # replaced a full scan with an empty artifact, blanking the desk. A genuine
    # zero-setup scan still has scanned_n > 0 and is saved as before.
    if scanned_n <= 0:
        return MarketScanReport(
            DATA_UNAVAILABLE,
            universe_size=0,
            scanned=0,
            approved_universe=approved_n,
            requested_universe=requested_n,
            exclusions=_coverage_exclusions(coverage),
            error_code="NO_SYMBOL_EVALUATED",
            error_message=("No symbol was evaluated, so the previous scan was kept "
                           "rather than overwritten with an empty result."),
            source_snapshot_id=sid,
        )

    payload["scan_status"] = SUCCEEDED
    # One cross-process critical section for this generation: the scan's
    # sidecars, its recommendation projection and the canonical scan commit
    # together, and the API's background rebuild can never overwrite them
    # with an older generation (product.recommendations_store).
    publication = ExitStack()
    if save:
        try:
            from product.recommendations_store import publication_lock
            publication.enter_context(publication_lock())
        except TimeoutError as exc:
            return MarketScanReport(
                DATA_UNAVAILABLE, error_code="SCAN_PUBLICATION_BUSY",
                error_message=str(exc), source_snapshot_id=sid,
            )
    with publication:
        if save:
            # Scan-derived sidecars (coverage audit, public best setups, long-term
            # overlay, desk recommendations/discovery) are persisted independently
            # of the canonical scan file. Re-verify the data authority right before
            # the first sidecar write so a snapshot rotated during the manifest/
            # payload build cannot leave projections on disk for a scan whose
            # canonical publication is then withheld below.
            if _active_snapshot_id() != snapshot_at_start:
                return MarketScanReport(
                    DATA_UNAVAILABLE, error_code="SCAN_SNAPSHOT_CHANGED",
                    error_message="Active Kite snapshot changed before sidecar publication.",
                    source_snapshot_id=snapshot_at_start,
                )
            try:
                from scan.scan_coverage import save_audit
                save_audit(audit)
            except Exception:
                pass
            try:
                from product.sepa_setup import persist_public_best_setups
                persist_public_best_setups(payload)
            except Exception:
                pass
            try:
                from scan.long_term_service import overlay_long_term_from_market_scan
                overlay = overlay_long_term_from_market_scan(
                    payload, refresh_fundamentals=False, save=True,
                )
                payload["long_term_overlay"] = {
                    "status": overlay.status,
                    "records": len((overlay.payload or {}).get("records") or []),
                    "error_code": overlay.error_code,
                }
            except Exception as exc:
                payload["long_term_overlay"] = {
                    "status": FAILED,
                    "records": 0,
                    "error_code": type(exc).__name__,
                }
            try:
                from product.desk_scan_overlays import persist_desks_from_market_scan
                payload["desk_overlays"] = persist_desks_from_market_scan(payload)
            except Exception as exc:
                payload["desk_overlays"] = {"error": type(exc).__name__}
        summary = dict(payload.get("summary", {}))
        n_setups = int(summary.get("with_any_setup", 0) or 0)
        status = SUCCEEDED if n_setups else NO_SETUPS
        payload["scan_status"] = status
        try:
            # Leaders resting at support (not extended breakouts) from the same
            # official history the scan just used. Never affects publication.
            from scan.pullback_scanner import find_pullbacks
            payload["pullback_candidates"] = find_pullbacks(limit=25)
        except Exception:
            payload["pullback_candidates"] = []
        # The canonical scan becomes visible only after all scan-derived overlays
        # have finished. This prevents readers from observing a half-published scan
        # and keeps scan identity + recommendation projection atomic at the product
        # boundary. save_scan itself uses an atomic file replace.
        if save:
            if _active_snapshot_id() != snapshot_at_start:
                return MarketScanReport(
                    DATA_UNAVAILABLE, error_code="SCAN_SNAPSHOT_CHANGED",
                    error_message="Active Kite snapshot changed before publication.",
                    source_snapshot_id=snapshot_at_start,
                )
            save_scan(payload)
    if save and status == SUCCEEDED:
        # Invariant 7: every published BUY is outcome-tracked. The legacy
        # auto_scan loop that used to do this is not started by the canonical
        # stack, so signal_log (live edge, EV, drift) froze on 2026-07-30.
        track_published_buys(payload)
    if save:
        # Shadow learning must observe only the same fully-published canonical
        # scan readers can see. It never participates in publication success.
        if _feature002_hook is not None:
            try:
                _feature002_hook(payload.get("records") or [])
            except Exception:
                pass
    return MarketScanReport(
        status=status,
        payload=payload,
        approved_universe=approved_n,
        requested_universe=requested_n,
        universe_size=scanned_n,
        scanned=scanned_n,
        exclusions=_coverage_exclusions(coverage),
        source_snapshot_id=sid,
    )
