"""Product-hardening API extensions for the QuantTerm terminal.

This module reuses the authoritative terminal API and adds product-level readiness,
one-click data bootstrap, institutional deployment gates, canonical target-portfolio,
broker-neutral execution evidence projections, and explainable single-stock intelligence.
Run Uvicorn with ``terminal_product_api:app`` so the original endpoints remain unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any

from fastapi import HTTPException, Request

import terminal_api as core
from product.institutional_readiness import build_institutional_readiness
from product.observer_api import install as install_observer_api, observer_payload
from product.product_readiness import build_product_readiness
from product.stock_workspace import build_stock_workspace, clean_symbol
from core.runtime_paths import logs_dir, runtime_root

app = core.app
app.version = "0.11.0"
install_observer_api(app)

try:
    import scan.market_scan_service as _mss
    from research.feature002.observe import try_observe_production_scan
    if getattr(_mss, "_feature002_hook", None) is None:
        _mss._feature002_hook = try_observe_production_scan
except Exception:
    pass

INSTITUTIONAL_CERTIFICATIONS = (
    logs_dir() / "institutional_readiness" / "certifications.json"
)
TARGET_EVENT_STORE = logs_dir() / "intelligence" / "events.jsonl"
OMS_DB = logs_dir() / "oms" / "orders.db"
RISK_DB = logs_dir() / "risk" / "decisions.db"
RECONCILIATION_DB = logs_dir() / "reconciliation" / "reports.db"
PROTECTION_DB = logs_dir() / "protection" / "plans.db"
TCA_DB = logs_dir() / "tca" / "assessments.db"


def _current_product_payloads() -> dict[str, dict[str, Any]]:
    market = core._market_payload()
    scan = core._scan_payload()
    long_term = core._long_term_payload()
    operations = core._operations_payload()
    news = core._news_payload()
    fno = core._fno_payload()
    data = core._data_payload(scan, long_term, operations, fno, news)
    return {
        "market": market,
        "scan": scan,
        "long_term": long_term,
        "operations": operations,
        "news": news,
        "fno": fno,
        "data": data,
    }


def _institutional_capabilities() -> dict[str, bool]:
    """Read explicit capability certifications; absent or malformed entries fail closed."""
    raw = core._json_file(INSTITUTIONAL_CERTIFICATIONS, {})
    certifications = dict(raw.get("certifications", {}) or {}) if isinstance(raw, dict) else {}
    return {
        str(key): True
        for key, value in certifications.items()
        if isinstance(value, dict)
        and value.get("certified") is True
        and bool(value.get("certified_at"))
        and bool(value.get("evidence"))
    }


def _target_portfolio_payload() -> dict[str, Any]:
    """Project the latest canonical target portfolio without inventing missing state."""
    try:
        from research.intelligence.event_store import EventStore

        if not TARGET_EVENT_STORE.exists():
            return {
                "available": False,
                "portfolio": {},
                "positions": [],
                "message": "No target portfolio has been persisted yet.",
            }
        store = EventStore(TARGET_EVENT_STORE)
        portfolio = store.latest_target_portfolio()
        if portfolio is None:
            return {
                "available": False,
                "portfolio": {},
                "positions": [],
                "message": "No target portfolio has been persisted yet.",
            }
        positions = store.target_positions_for(portfolio)
        return {
            "available": True,
            "portfolio": portfolio.as_dict(),
            "positions": [position.as_dict() for position in positions],
            "summary": {
                "current_positions": portfolio.current_position_count,
                "target_positions": portfolio.target_position_count,
                "executable_changes": len(portfolio.executable_position_ids),
                "blocked_changes": len(portfolio.blocked_position_ids),
                "current_open_risk_pct": portfolio.current_open_risk_pct,
                "pending_open_risk_pct": portfolio.pending_open_risk_pct,
                "target_open_risk_pct": portfolio.target_open_risk_pct,
                "available_cash": portfolio.available_cash,
            },
        }
    except Exception as exc:
        return {
            "available": False,
            "portfolio": {},
            "positions": [],
            "message": "Target portfolio projection is unavailable.",
            "error": str(exc),
        }


def _oms_payload() -> dict[str, Any]:
    """Project durable OMS state. This endpoint never creates or advances an order."""
    try:
        if not OMS_DB.exists():
            return {
                "available": False,
                "summary": {"orders": 0, "by_status": {}, "recovery_required": []},
                "orders": [],
                "message": "No durable OMS database exists yet.",
            }
        from execution.oms.store import OmsStore

        store = OmsStore(OMS_DB)
        orders = store.list_orders()
        return {
            "available": True,
            "summary": store.summary(),
            "orders": [order.as_dict() for order in orders[-100:]],
            "broker_connected": False,
            "submission_enabled": False,
            "message": (
                "OMS is in broker-neutral shadow mode; no broker submission path is connected."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "summary": {"orders": 0, "by_status": {}, "recovery_required": []},
            "orders": [],
            "message": "OMS projection is unavailable.",
            "error": str(exc),
        }


def _risk_governor_payload() -> dict[str, Any]:
    """Project persisted governor decisions without claiming reconciled live risk state."""
    try:
        if not RISK_DB.exists():
            return {
                "available": False,
                "summary": {"decisions": 0, "by_action": {}},
                "mode": "SHADOW",
                "authoritative_state_connected": False,
                "message": "No independent Risk Governor decisions have been persisted yet.",
            }
        from risk.governor_store import RiskDecisionStore

        store = RiskDecisionStore(RISK_DB)
        return {
            "available": True,
            "summary": store.summary(),
            "mode": "SHADOW",
            "authoritative_state_connected": False,
            "certified_for_live": False,
            "message": (
                "The governor is deterministic and independent, but remains shadow-only until "
                "broker positions, orders, cash, margin and protection are continuously reconciled."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "summary": {"decisions": 0, "by_action": {}},
            "mode": "SHADOW",
            "authoritative_state_connected": False,
            "message": "Risk Governor projection is unavailable.",
            "error": str(exc),
        }


def _reconciliation_payload() -> dict[str, Any]:
    """Project persisted reconciliation evidence without opening a broker connection."""
    try:
        if not RECONCILIATION_DB.exists():
            return {
                "available": False,
                "summary": {
                    "reports": 0,
                    "by_status": {},
                    "latest_status": "",
                    "entry_freeze_required": True,
                },
                "latest": {},
                "certified_for_live": False,
                "broker_snapshot_connected": False,
                "message": "No reconciliation report database exists yet.",
            }
        from execution.reconciliation.store import ReconciliationReportStore

        store = ReconciliationReportStore(RECONCILIATION_DB)
        latest = store.latest()
        if latest is None:
            return {
                "available": False,
                "summary": store.summary(),
                "latest": {},
                "certified_for_live": False,
                "broker_snapshot_connected": False,
                "message": "No reconciliation report has been persisted yet.",
            }
        return {
            "available": True,
            "summary": store.summary(),
            "latest": latest,
            "certified_for_live": False,
            "broker_snapshot_connected": False,
            "message": (
                "Reconciliation evidence is persisted, but continuous authoritative broker "
                "observation is not certified for live operation."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "summary": {
                "reports": 0,
                "by_status": {},
                "latest_status": "",
                "entry_freeze_required": True,
            },
            "latest": {},
            "certified_for_live": False,
            "broker_snapshot_connected": False,
            "message": "Reconciliation projection is unavailable.",
            "error": str(exc),
        }


def _protection_payload() -> dict[str, Any]:
    """Project exact quantity-aware protection plans without touching exchange state."""
    try:
        if not PROTECTION_DB.exists():
            return {
                "available": False,
                "summary": {
                    "plans": 0,
                    "by_status": {},
                    "fully_protected": 0,
                    "unsafe_plan_ids": [],
                    "entry_freeze_required": True,
                },
                "plans": [],
                "exchange_adapter_connected": False,
                "certified_for_live": False,
                "message": "No protection plan database exists yet.",
            }
        from execution.protection.store import ProtectionStore

        store = ProtectionStore(PROTECTION_DB)
        plans = store.list_plans()
        return {
            "available": True,
            "summary": store.summary(),
            "plans": [plan.as_dict() for plan in plans[-100:]],
            "exchange_adapter_connected": False,
            "certified_for_live": False,
            "message": (
                "Protection plans are durable and quantity-aware, but exchange-side mutation "
                "and continuous verification remain disabled."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "summary": {
                "plans": 0,
                "by_status": {},
                "fully_protected": 0,
                "unsafe_plan_ids": [],
                "entry_freeze_required": True,
            },
            "plans": [],
            "exchange_adapter_connected": False,
            "certified_for_live": False,
            "message": "Protection projection is unavailable.",
            "error": str(exc),
        }


def _tca_payload() -> dict[str, Any]:
    """Project only persisted transaction-cost evidence; never estimate missing fills."""
    try:
        if not TCA_DB.exists():
            return {
                "available": False,
                "summary": {
                    "assessments": 0,
                    "complete_assessments": 0,
                    "total_implementation_shortfall": 0.0,
                    "average_implementation_shortfall_bps": 0.0,
                },
                "assessments": [],
                "live_fill_feed_connected": False,
                "message": "No transaction-cost assessment database exists yet.",
            }
        from execution.tca.store import TcaStore

        store = TcaStore(TCA_DB)
        assessments = store.list_assessments()
        return {
            "available": True,
            "summary": store.summary(),
            "assessments": assessments[-100:],
            "live_fill_feed_connected": False,
            "message": (
                "Only persisted assessments are shown; missing timestamps, fills or fees are "
                "not invented."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "summary": {
                "assessments": 0,
                "complete_assessments": 0,
                "total_implementation_shortfall": 0.0,
                "average_implementation_shortfall_bps": 0.0,
            },
            "assessments": [],
            "live_fill_feed_connected": False,
            "message": "Transaction-cost projection is unavailable.",
            "error": str(exc),
        }


@app.get("/api/product-readiness")
def product_readiness() -> dict[str, Any]:
    payloads = _current_product_payloads()
    try:
        from product.startup_check import scan_session_verdict
        verdict = scan_session_verdict()
    except Exception as exc:
        verdict = ("STALE", f"scan session verdict unavailable: {type(exc).__name__}")
    return build_product_readiness(**payloads, scan_verdict=verdict)


@app.get("/api/institutional-readiness")
def institutional_readiness() -> dict[str, Any]:
    """Expose independent production gates without converting them into one score."""
    payloads = _current_product_payloads()
    return build_institutional_readiness(
        data=payloads["data"],
        market=payloads["market"],
        scan=payloads["scan"],
        paper=core._paper_payload(),
        autonomy=core._autonomy_payload(),
        operations=payloads["operations"],
        capabilities=_institutional_capabilities(),
    )


_SCORECARD_INSTITUTIONAL: dict[str, Any] = {"at": 0.0, "payload": None}


@app.get("/api/learning-scorecard")
def learning_scorecard(refresh: bool = False) -> dict[str, Any]:
    """Learning Effectiveness Scorecard + graduation verdicts (read-only).

    Serves the nightly snapshot written by the learning cycle; ``refresh=true``
    rebuilds from the ledgers (seconds on the USB runtime, so not for polling).
    Graduation is re-evaluated here with institutional readiness (cached 10 min).
    """
    import time as _time
    from product import learning_scorecard as LSC

    card = None if refresh else LSC.load_snapshot()
    source = "nightly_snapshot"
    if card is None:
        card = LSC.build_scorecard()
        source = "computed_now"
    now = _time.monotonic()
    if _SCORECARD_INSTITUTIONAL["payload"] is None or now - _SCORECARD_INSTITUTIONAL["at"] > 600:
        try:
            _SCORECARD_INSTITUTIONAL["payload"] = institutional_readiness()
            _SCORECARD_INSTITUTIONAL["at"] = now
        except Exception:
            _SCORECARD_INSTITUTIONAL["payload"] = None
    card = dict(card)
    card["graduation"] = LSC.graduation(card, institutional=_SCORECARD_INSTITUTIONAL["payload"])
    card["source"] = source
    card["history"] = LSC.load_history()
    return card


@app.get("/api/target-portfolio")
def target_portfolio() -> dict[str, Any]:
    """Return the latest immutable target-versus-current portfolio projection."""
    return _target_portfolio_payload()


def _trade_plan_payload(symbol: str) -> dict[str, Any]:
    """Risk-first plan for a scanned candidate, composed from the authoritative sizer + book-risk +
    market-health functions. Read-only; correlation stays 'unknown' here (no synchronous data fetch)."""
    from product.trade_plan import plan_for_candidate
    sym = str(symbol or "").strip().upper()
    scan = core._scan_payload()
    record = next((r for r in scan.get("records", []) if str(r.get("symbol", "")).upper() == sym), None)
    if record is None:
        return {"available": False, "symbol": sym,
                "message": "No current scan setup for this symbol. Run a fresh Momentum scan first."}
    if not (record.get("entry") and record.get("stop")):
        return {"available": False, "symbol": sym,
                "message": "This candidate has no entry/stop yet — no risk plan can be computed."}
    book = core._json_file(logs_dir() / "intelligence" / "intel_book.json", {})
    try:
        capital = float(book.get("capital") or 0.0)
    except Exception:
        capital = 0.0
    if capital <= 0:
        try:
            from config import settings
            capital = float(settings.trading_capital)
        except Exception:
            capital = 100_000.0
    health = str(core._market_payload().get("health", "")).strip().lower()
    regime_factor = {"healthy": 1.0, "mixed": 0.75, "weak": 0.5}.get(health, 1.0)
    plan = plan_for_candidate(record, capital=capital, regime_factor=regime_factor)
    payload = plan.as_dict()
    payload.update({"available": True, "symbol": sym, "capital": round(capital, 0),
                    "market_health": health or "unknown", "market_risk_factor": regime_factor})
    return payload


@app.get("/api/trade-plan/{symbol}")
def trade_plan(symbol: str) -> dict[str, Any]:
    """Read-only risk-first plan for a scanned candidate: exact shares, ₹ risk, reward:risk,
    invalidation, book open-risk before/after and a market-throttled risk suggestion. No order is
    ever placed."""
    return _trade_plan_payload(symbol)


@app.get("/api/oms")
def oms_status() -> dict[str, Any]:
    """Return read-only durable order lifecycle state."""
    return _oms_payload()


@app.get("/api/risk-governor")
def risk_governor_status() -> dict[str, Any]:
    """Return read-only independent risk-decision state."""
    return _risk_governor_payload()


@app.get("/api/reconciliation")
def reconciliation_status() -> dict[str, Any]:
    """Return the latest persisted broker reconciliation evidence."""
    return _reconciliation_payload()


@app.get("/api/protection")
def protection_status() -> dict[str, Any]:
    """Return durable exchange-protection requirements and verification state."""
    return _protection_payload()


@app.get("/api/tca")
def tca_status() -> dict[str, Any]:
    """Return persisted transaction-cost and execution-latency assessments."""
    return _tca_payload()


@app.get("/api/product-dashboard")
def product_dashboard() -> dict[str, Any]:
    """Compose existing read-only dashboard state with institutional projections."""
    dashboard_payload = core.dashboard()
    dashboard_payload["product_readiness"] = product_readiness()
    dashboard_payload["institutional_readiness"] = institutional_readiness()
    dashboard_payload["target_portfolio"] = target_portfolio()
    dashboard_payload["oms"] = oms_status()
    dashboard_payload["risk_governor"] = risk_governor_status()
    dashboard_payload["reconciliation"] = reconciliation_status()
    dashboard_payload["protection"] = protection_status()
    dashboard_payload["tca"] = tca_status()
    dashboard_payload["broker_observer"] = observer_payload()
    return dashboard_payload


def _market_scan_is_fresh() -> bool:
    """Skip a second whole-market scan when the canonical artifact is still fresh."""
    try:
        from product.desk_pipeline import scan_is_fresh

        return bool(scan_is_fresh())
    except Exception:
        return False


def queue_product_bootstrap(*, requested_by: str = "product_bootstrap") -> dict[str, Any]:
    """Start the next due desk download only. Later steps wait until this one finishes."""
    from operations.store import OperationStore
    from product.desk_pipeline import advance_desk_pipeline

    core._ensure_ops_worker()
    store = OperationStore(core.OPS_DB)
    pipeline = advance_desk_pipeline(store, requested_by=requested_by)
    queued = pipeline.get("queued_kind")
    if queued:
        message = str(pipeline.get("message") or f"Queued {queued} — next desk step starts after this finishes.")
    else:
        message = str(pipeline.get("message") or "Desk data is current.")
    return {
        "accepted": True,
        "message": message,
        "scan_reused": bool(pipeline.get("scan_reused")),
        "sequential": True,
        "queued_kind": queued,
        "operations": list(pipeline.get("operations") or []),
        "pipeline": pipeline,
    }


def _startup_prepare_product() -> None:
    """Put data lanes to work as soon as the API process starts. Fail-open. Skip pytest."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if os.environ.get("QUANTTERM_SKIP_STARTUP_BOOTSTRAP") == "1":
        return
    try:
        queue_product_bootstrap(requested_by="api_startup")
    except Exception:
        pass
    try:
        # Research workspace: have a director view ready before the first visit.
        from product.research_director_status import warm_research_director_status

        warm_research_director_status()
    except Exception:
        pass
    _warm_projections()


def _warm_projections() -> None:
    """Precompute the slow desk screens so the first viewer never waits.

    The decision board is watched: rebuilt whenever a new scan lands. The rest
    are built once in the background and then refreshed stale-while-revalidate.
    """
    try:
        DECISION_BOARD_CACHE.watch(
            ("board", 40), lambda: _build_decision_board(40), identity=_decision_board_identity,
            interval_s=20.0,
        )
    except Exception:
        pass

    def _once() -> None:
        try:
            from product.evolution.api import evolution_lab_board as build_board

            EVOLUTION_LAB_CACHE.get(("board", "EQUITY"), lambda: build_board("EQUITY"))
        except Exception:
            pass
        try:
            from api.runtime import warm_runtime_projections

            warm_runtime_projections()
        except Exception:
            pass
        try:
            from product.due_diligence.suggest import warm_suggest_index

            warm_suggest_index()
        except Exception:
            pass

    threading.Thread(target=_once, name="projection-warm", daemon=True).start()


_startup_bootstrap_lock = threading.Lock()
_startup_bootstrap_thread: threading.Thread | None = None


def _tom_shadow_worker() -> None:
    """Idempotent: register the next H-TOM-01 window before its entry, settle closed ones (every 6 h)."""
    import time
    from datetime import datetime, timedelta, timezone

    from research import tom_shadow

    while True:
        try:
            today = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()
            tom_shadow.run(today)
        except Exception as exc:  # durable retry on the next tick; never crashes the API
            print(f"[TOM SHADOW] {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        time.sleep(6 * 3600)


@app.on_event("startup")
def _tom_shadow_startup() -> None:
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("QT_TOM_SHADOW") != "1":
        return
    threading.Thread(target=_tom_shadow_worker, name="tom-shadow", daemon=True).start()


@app.on_event("startup")
def _product_startup() -> None:
    """Serve the desk before slow cache/freshness work queues its first data lane."""
    global _startup_bootstrap_thread
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if os.environ.get("QUANTTERM_SKIP_STARTUP_BOOTSTRAP") == "1":
        return
    with _startup_bootstrap_lock:
        if _startup_bootstrap_thread is not None:
            return
        worker = threading.Thread(
            target=_startup_prepare_product,
            name="product-startup-bootstrap",
            daemon=True,
        )
        _startup_bootstrap_thread = worker
        try:
            worker.start()
        except Exception:
            _startup_bootstrap_thread = None


@app.get("/api/autonomy-desk")
def autonomy_desk() -> dict[str, Any]:
    """Read-only autonomous-loop projection. Does not enqueue work."""
    from product.autonomous_loop import desk_projection

    return desk_projection()


@app.get("/api/desk-pipeline")
def desk_pipeline_status() -> dict[str, Any]:
    """Read persisted worker snapshot only. Never inspects shortlist coverage."""
    from product.desk_pipeline import load_desk_pipeline_status

    return load_desk_pipeline_status()


@app.post("/api/product-bootstrap")
def product_bootstrap() -> dict[str, Any]:
    """Start the next due desk download only. Later steps wait until this one finishes."""
    try:
        payload = queue_product_bootstrap(requested_by="product_bootstrap")
        payload["readiness"] = product_readiness()
        return payload
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Product bootstrap failed: {exc}") from exc


@app.get("/api/stock-intelligence/{symbol}")
def stock_intelligence(symbol: str) -> dict[str, Any]:
    try:
        return build_stock_workspace(clean_symbol(symbol))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stock intelligence failed: {exc}") from exc


def _market_regime() -> str:
    """The regime label the canonical decision path conditions its evidence on.

    Deliberately empty when the market view is unavailable. An unknown regime
    is honest; labelling it "Unavailable" would make that string a regime of
    its own and quietly split the evidence cells in two.
    """
    try:
        market = core._market_payload() or {}
    except Exception:
        return ""
    if not market.get("available"):
        return ""
    health = str(market.get("health") or "").strip().upper()
    return "" if health in ("", "UNAVAILABLE") else health


@app.get("/api/forward-evidence")
def forward_evidence_board() -> dict[str, Any]:
    """Has the desk earned any market evidence yet, and how much."""
    try:
        from product.forward_evidence_board import build_forward_evidence_board

        # The persisted book, not a live brain: this endpoint must be cheap and
        # must never start the autonomy machinery to answer a question.
        book = core._json_file(logs_dir() / "intelligence" / "intel_book.json", {})
        return build_forward_evidence_board(book=book)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forward evidence failed: {exc}") from exc


def _research_lab_study(name: str, keys: tuple[str, ...]) -> dict[str, Any]:
    path = runtime_root() / "research" / name / "result.json"
    if not path.exists():
        return {"status": "NOT_RUN"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: result file unreadable"}
    out: dict[str, Any] = {"run_utc": data.get("run_utc"), "evidence_class": data.get("evidence_class")}
    for k in keys:
        if k in data:
            out[k] = data[k]
    return out


@app.get("/api/research-lab")
def research_lab() -> dict[str, Any]:
    """Pre-registered studies on permitted data, their verdicts, and the forward shadow ledger."""
    from research import tom_shadow

    return {
        "schema_version": 1,
        "studies": [
            {"id": "H-TS-01", "title": "Trend-following market exposure (Nifty 500, 100/150/200-session SMA)",
             "prereg": "docs/research/h_ts_01_preregistration.md",
             **_research_lab_study("h_ts_01", ("primary_nifty500", "replication_nifty50", "coverage"))},
            {"id": "H-SR-01", "title": "Sector-index momentum rotation (top 3 of 10, 3/6/12-month)",
             "prereg": "docs/research/h_sr_01_preregistration.md",
             **_research_lab_study("h_sr_01", ("variants", "holm_dev", "served", "coverage"))},
            {"id": "H-TOM-01", "title": "Turn-of-the-month flow effect (Nifty 50)",
             "prereg": "docs/research/h_tom_01_preregistration.md",
             **_research_lab_study("h_tom_01", ("primary_nifty50", "replication_nifty500"))},
            {"id": "H-XS-E3-01", "title": "Stock ranking: momentum, composite, ridge, LightGBM · top 30 vs equal-weight (2018–2021)",
             "prereg": "docs/research/h_xs_e3_01_preregistration.md", **_xs_study("h_xs_e3_01", "models", "dev")},
            {"id": "H-XS-E3-02", "title": "Confirmation on untouched 2022–2025: 12-1 and residual momentum top 30",
             "prereg": "docs/research/h_xs_e3_02_preregistration.md", **_xs_study("h_xs_e3_02", "candidates", "")},
        ],
        "shadow": tom_shadow.summary(),
    }


@app.get("/api/daily-desk")
def daily_desk() -> dict[str, Any]:
    """The day's decision desk: top five with lane labels, five decision states, lanes, scorecard. Read-only."""
    try:
        from product import daily_desk as desk
        from product.home_os import build_decision_funnel

        try:
            scan = core._scan_payload()
        except Exception:
            scan = {}
        try:
            directional = core._fo_directional_payload()
        except Exception:
            directional = {}
        try:
            funnel = build_decision_funnel(history_current=True)
        except Exception:
            funnel = {}
        import time
        key = (str((scan or {}).get("scanned_at") or ""), str((directional or {}).get("cache_mtime") or ""))
        now = time.monotonic()
        if _DAILY_DESK_CACHE.get("key") == key and now - float(_DAILY_DESK_CACHE.get("at") or 0.0) < 30.0:
            return _DAILY_DESK_CACHE["value"]
        value = core._json_safe(desk.collect(scan=scan, funnel=funnel, directional=directional))
        _DAILY_DESK_CACHE.update(key=key, at=now, value=value)
        return value
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Daily desk failed: {type(exc).__name__}") from exc


_DAILY_DESK_CACHE: dict[str, Any] = {}


def _xs_study(name: str, block: str, window: str) -> dict[str, Any]:
    root = os.environ.get("QT_UPSTOX_BULK_ROOT", "").strip()
    path = Path(root) / name / "result.json" if root else None
    if path is None or not path.exists():
        return {"status": "NOT_RUN"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: result file unreadable"}
    variants = {}
    for k, v in (data.get(block) or {}).items():
        d = v.get(window) or v
        variants[k] = {"status": v.get("status"), "dev": {
            "excess_annualised": d.get("excess_annual"), "information_ratio": d.get("ic_mean"),
            "holm_p": d.get("holm_p"), "top_cagr": d.get("top_cagr"), "ew_cagr": d.get("ew_cagr"),
            "top_sharpe": d.get("top_sharpe"), "ew_sharpe": d.get("ew_sharpe"), "p": d.get("p"),
            "first": d.get("first"), "last": d.get("last")}}
    return {"run_utc": data.get("run_utc"), "evidence_class": data.get("evidence_class"),
            "coverage": data.get("coverage"), "variants": variants}


def _kite_state_cookie_secure(request: Request) -> bool:
    """Whether the login-state cookie carries ``Secure``.

    Safari does not store a ``Secure`` cookie set by a plain-HTTP response, not even on
    http://127.0.0.1 (Chrome and Firefox treat loopback as trustworthy and keep it). On the
    owner's desk (http://127.0.0.1:5173, proxied to :8765) the cookie was dropped, and every
    callback then failed as ``state_invalid``. ``Secure`` protects a cookie in transit over a
    network. A loopback request never crosses one, so the flag is left off ONLY there. The
    request must be plain HTTP to a loopback host, with no forwarded host or scheme saying
    a proxy sits in front, and public read-only mode must be off. Every other request keeps
    ``Secure``, so a non-loopback plain-HTTP login fails closed in every browser, as before.
    ``HttpOnly``, ``SameSite=Lax``, the path scope, the TTL and the single-use, hashed
    server-side state are unchanged.
    """
    import ipaddress
    from urllib.parse import urlsplit

    def loopback(host: str) -> bool:
        host = (host or "").strip().lower().strip("[]")
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    if request.url.scheme != "http" or os.environ.get("QT_PUBLIC_READ_ONLY", "").strip() not in ("", "0"):
        return True
    if request.headers.get("x-forwarded-proto", "").strip().lower() not in ("", "http"):
        return True
    forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    if forwarded_host:
        try:
            if not loopback(urlsplit("//" + forwarded_host).hostname or ""):
                return True
        except ValueError:
            return True
    # The Host header is the client's to write: a LAN client could send "Host: 127.0.0.1". The
    # connection's peer address is not, so it must be loopback too (host-session review, 8 Dec).
    peer = request.client.host if request.client else ""
    return not (loopback(peer) and peer != "localhost" and loopback(request.url.hostname or ""))


@app.get("/api/kite/login")
def kite_login_redirect(request: Request):
    """Start the daily Zerodha login. Read-only market data; live orders stay hard-locked."""
    from fastapi.responses import RedirectResponse

    from data.kite_client import KiteClient, _fresh_env

    from urllib.parse import quote

    from product import kite_login_state

    if not _fresh_env("KITE_API_KEY") or not _fresh_env("KITE_API_SECRET"):
        raise HTTPException(status_code=409, detail="KITE_API_KEY / KITE_API_SECRET are not configured")
    state = kite_login_state.issue()
    # Kite returns redirect_params verbatim on the callback: binds this login to this attempt.
    url = f"{KiteClient().login_url()}&redirect_params={quote(f'state={state}', safe='')}"
    resp = RedirectResponse(url, status_code=307)
    resp.set_cookie("qt_kite_state", state, max_age=kite_login_state.TTL_SECONDS, httponly=True,
                    secure=_kite_state_cookie_secure(request), samesite="lax", path="/api/kite")
    return resp


@app.get("/api/kite/callback")
def kite_login_callback(request: Request, request_token: str = "", status: str = "", state: str = ""):
    """Kite redirects here after login; exchange the one-time token and persist the session.

    Requires the single-use, 10-minute ``state`` issued by /api/kite/login, echoed by Kite AND
    matching the httponly cookie set on the browser that started the login (replay/CSRF safe).
    """
    from fastapi.responses import RedirectResponse

    from data.kite_client import KiteClient, parse_request_token, persist_access_token
    from product import kite_login_state

    token = parse_request_token(request_token)
    cookie = request.cookies.get("qt_kite_state", "")
    import hmac

    def _done(where: str):
        resp = RedirectResponse(where, status_code=303)
        resp.delete_cookie("qt_kite_state", path="/api/kite")
        return resp

    if not state or not hmac.compare_digest(state, cookie) or not kite_login_state.consume(state):
        return _done("/?kite=state_invalid")
    if status.lower() != "success" or not token:
        return _done("/?kite=login_failed")
    try:
        persist_access_token(KiteClient().generate_session(token))
    except Exception as exc:
        print(f"[KITE LOGIN] {type(exc).__name__}", flush=True)       # never log the token
        return _done("/?kite=exchange_failed")
    try:
        from research.autonomy.controls import REFRESH_DATA_NOW, request_control

        request_control(REFRESH_DATA_NOW, reason="new Zerodha session persisted by web login")
    except Exception:
        pass
    return _done("/?kite=connected")


@app.get("/api/source-permissions")
def source_permissions_status() -> dict[str, Any]:
    """Which data sources may be collected automatically, and what the egress guard refused."""
    from data import egress_guard
    from data import source_permissions as SP

    overrides = SP.owner_overrides()
    return {
        "schema_version": 1,
        "guard": egress_guard.status(),
        "sources": [
            {"source_id": p.source_id, "status": p.status, "hosts": list(p.hosts),
             "automation_allowed": p.status in SP.ALLOWED_STATUSES or p.source_id in overrides,
             "owner_override": p.source_id in overrides, "retention": p.retention, "use": p.use,
             "evidence": p.evidence}
            for p in SP.SOURCES
        ],
        "capabilities": SP.capability_table(),
    }


@app.get("/api/evolution-lab")
def evolution_lab_board(domain: str = "EQUITY") -> dict[str, Any]:
    """Champion vs Challenger tournament board. Reads already-persisted
    policy/shadow-decision stores only -- never scans the market."""
    try:
        from product.evolution.api import evolution_lab_board as build_board

        key = str(domain or "EQUITY").strip().upper() or "EQUITY"
        return EVOLUTION_LAB_CACHE.get(("board", key), lambda: build_board(key))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evolution Lab board failed: {exc}") from exc


@app.get("/api/evolution-health")
def evolution_health(domain: str = "EQUITY") -> dict[str, Any]:
    """Compact daily evidence-quality/plumbing health check for the
    Evolution Engine. Read-only against already-persisted stores; a quiet
    day with zero decisions reads as healthy, not as a failure."""
    try:
        from product.evolution.health import daily_health_report

        return daily_health_report(domain, persist=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evolution health report failed: {exc}") from exc


@app.get("/api/evolution-auto-promotion-readiness")
def evolution_auto_promotion_readiness(policy_id: str, domain: str = "EQUITY") -> dict[str, Any]:
    """Separate, additional-evidence PAPER_AUTO_PROMOTION_READY readiness
    check for one challenger. Informational only -- never enables automatic
    promotion; AUTO_PROMOTION_ENABLED is reported but untouched."""
    try:
        from product.evolution.auto_promotion_readiness import evaluate_auto_promotion_readiness

        return evaluate_auto_promotion_readiness(domain, policy_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Auto-promotion readiness check failed: {exc}") from exc


@app.get("/api/evolution-explain")
def evolution_explain(policy_id: str, domain: str = "EQUITY") -> dict[str, Any]:
    """One-click scientific explainability for a promotion candidate: exact
    manifests, paired snapshot IDs, regime/sector distribution, evidence
    integrity, lifecycle/probation dates -- "why does this policy deserve
    PAPER authority" without reading source code."""
    try:
        from product.evolution.explain import explain_promotion_candidate

        return explain_promotion_candidate(domain, policy_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evolution explain failed: {exc}") from exc


from product.projection_cache import ProjectionCache, file_identity  # noqa: E402

#: The board changes when a scan lands or the regime label moves; it took
#: 15-35 s per request on the owner's Mac because every GET re-enriched and
#: re-froze every card. Precomputed by a watcher; evidence that settles later
#: is picked up within ``fresh_s``.
DECISION_BOARD_CACHE = ProjectionCache("decision_board", fresh_s=300.0)
EVOLUTION_LAB_CACHE = ProjectionCache("evolution_lab", fresh_s=300.0)


def _decision_board_identity() -> tuple:
    from product.recommendations_store import DEFAULT_RECO_PATH
    from product.scan_store import DEFAULT_SCAN_PATH, evidence_authority_key

    # The board re-verifies BUYs against the current scan and evidence authority
    # (C-8): the cache must turn over when either changes, not only the recos.
    return (file_identity(DEFAULT_RECO_PATH), file_identity(DEFAULT_SCAN_PATH), evidence_authority_key(),
            _market_regime())


def _build_decision_board(limit: int) -> dict[str, Any]:
    from product.decision_service import decision_board

    return decision_board(market_state=_market_regime(), limit=limit)


@app.get("/api/decisions")
def decisions_board(limit: int = 40) -> dict[str, Any]:
    """The canonical ranked decision board. Reads the saved scan, never runs one."""
    try:
        from product.decision_service import recertify_board

        cap = max(1, min(int(limit or 40), 500))
        # The enrichment is cached; the BUY certificate is not. Every response,
        # including a stale one served while a rebuild runs or fails, is checked
        # against the current scan and evidence authority (overnight review E-01).
        return recertify_board(DECISION_BOARD_CACHE.get(
            ("board", cap), lambda: _build_decision_board(cap), identity=_decision_board_identity,
        ))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Decision board failed: {exc}") from exc


@app.get("/api/decisions/{symbol}/why")
def decision_why_endpoint(symbol: str) -> dict[str, Any]:
    """WHY THIS DECISION, rendered from the decision record itself."""
    try:
        from product.decision_service import decision_why

        return decision_why(clean_symbol(symbol), market_state=_market_regime())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Decision explanation failed: {exc}") from exc


@app.get("/api/due-diligence/framework-audit")
def due_diligence_framework_audit(framework: str = "") -> dict[str, Any]:
    """Static capability table. Cache-only — never scrapes, never scores a company."""
    try:
        from product.due_diligence.framework_audit import audit_all_frameworks, audit_framework

        fid = str(framework or "").strip()
        if fid:
            return audit_framework(fid)
        return audit_all_frameworks()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Framework audit failed: {exc}") from exc


@app.get("/api/due-diligence/{symbol}")
def due_diligence(symbol: str) -> dict[str, Any]:
    """Second-stage research on a scanner candidate. Cache and files only — never scrapes."""
    try:
        from product.due_diligence import build_due_diligence

        return build_due_diligence(clean_symbol(symbol))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Due diligence failed: {exc}") from exc


_PLAN_ODDS_CACHE: dict[tuple, dict[str, Any] | None] = {}


@app.get("/api/plan-odds/{symbol}")
def plan_odds_endpoint(symbol: str, entry: float, stop: float, target: float) -> dict[str, Any]:
    """No-edge odds for a LONG plan from the stock's own daily moves (read-only)."""
    try:
        sym = clean_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        from data.bhavcopy_store import get_ohlcv
        from product.plan_odds import plan_odds

        bars = get_ohlcv(sym)
        as_of = str(bars.index[-1])[:10] if bars is not None and len(bars) else ""
        key = (sym, round(float(entry), 2), round(float(stop), 2), round(float(target), 2), as_of)
        if key not in _PLAN_ODDS_CACHE:
            if len(_PLAN_ODDS_CACHE) > 2048:
                _PLAN_ODDS_CACHE.clear()
            _PLAN_ODDS_CACHE[key] = plan_odds(sym, entry, stop, target, bars=bars)
        odds = _PLAN_ODDS_CACHE[key]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Plan odds failed: {type(exc).__name__}") from exc
    if odds is None:
        return {"available": False, "symbol": sym,
                "reason": "Needs a long plan (stop < entry < target) and at least 120 official sessions."}
    return {"available": True, **odds}


@app.get("/api/stock-research/{symbol}")
def stock_research(symbol: str) -> dict[str, Any]:
    """Alias of due-diligence. Same StockResearchEngine, still cache-only — never scrapes."""
    return due_diligence(symbol)


@app.get("/api/stock-investigator/suggest")
def stock_investigator_suggest(q: str = "", limit: int = 8) -> dict[str, Any]:
    """Typeahead for the manual Stock Investigator. Does not fetch fundamentals."""
    try:
        from product.due_diligence import suggest_tickers

        cap = max(1, min(int(limit or 8), 20))
        matches = suggest_tickers(q, limit=cap)
        return {
            "query": q,
            "matches": matches,
            "engine": "StockResearchEngine",
            "places_orders": False,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Investigator suggest failed: {exc}") from exc


@app.post("/api/due-diligence/{symbol}/acquire")
def acquire_due_diligence(symbol: str, mode: str = "missing_or_stale", async_job: bool = False) -> dict[str, Any]:
    """Download missing/stale datasets (or all, if mode=all), persist, then rebuild Investigate from files.

    ``async_job=true`` queues a durable DUE_DILIGENCE_ACQUIRE operation so the desk
    can show progress and auto-refresh. Default stays synchronous for callers that
    expect the rebuilt report in the same response.
    """
    try:
        from product.due_diligence import build_due_diligence
        from product.due_diligence.acquire import acquire_symbol

        clean = clean_symbol(symbol)
        force_all = str(mode or "").lower() in {"all", "force", "refresh_all"}
        if async_job:
            from operations.market_ops import DUE_DILIGENCE_ACQUIRE, LANES
            from operations.store import OperationStore
            import terminal_api as core
            store = OperationStore(core.OPS_DB)
            try:
                store.recover_dead_running()
            except Exception:
                pass
            for item in store.active():
                payload = item.get("payload") or {}
                if item.get("kind") != DUE_DILIGENCE_ACQUIRE:
                    continue
                if str(payload.get("symbol") or "").upper() == clean:
                    core._ensure_ops_worker(wait=False)
                    return {
                        "accepted": True,
                        "symbol": clean,
                        "mode": "all" if force_all else "missing_or_stale",
                        "async": True,
                        "operation_id": item.get("operation_id"),
                        "operation_status": item.get("status"),
                        "created": False,
                        "places_orders": False,
                    }
            operation, created = store.enqueue(
                DUE_DILIGENCE_ACQUIRE,
                lane=LANES[DUE_DILIGENCE_ACQUIRE],
                requested_by="terminal",
                payload={"symbol": clean, "force": force_all, "mode": "all" if force_all else "missing_or_stale"},
                priority=100,
                deduplicate=False,
            )
            core._ensure_ops_worker(wait=False)
            return {
                "accepted": True,
                "symbol": clean,
                "mode": "all" if force_all else "missing_or_stale",
                "async": True,
                "operation_id": operation.get("operation_id"),
                "operation_status": operation.get("status"),
                "created": created,
                "places_orders": False,
            }
        acquired = acquire_symbol(clean, force=force_all)
        return {
            "accepted": True,
            "symbol": clean,
            "mode": "all" if force_all else "missing_or_stale",
            "acquire": acquired,
            "report": build_due_diligence(clean),
            "places_orders": False,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Investigate acquire failed: {exc}") from exc


@app.post("/api/stock-intelligence/{symbol}/refresh-fundamentals")
def refresh_stock_fundamentals(symbol: str) -> dict[str, Any]:
    try:
        from fundamentals.fetcher import get_deep_fundamentals

        clean = clean_symbol(symbol)
        data = get_deep_fundamentals(clean, force_refresh=True)
        return {
            "accepted": True,
            "symbol": clean,
            "sections": {
                "about": bool(data.get("about")),
                "quarterly_results": len(data.get("quarterly_results", []) or []),
                "profit_loss": len(data.get("profit_loss", []) or []),
                "balance_sheet": len(data.get("balance_sheet", []) or []),
                "cash_flow": len(data.get("cash_flow", []) or []),
                "shareholding": len(data.get("shareholding", []) or []),
                "peer_comparison": len(data.get("peer_comparison", []) or []),
            },
            "workspace": build_stock_workspace(clean),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Fundamental refresh failed: {exc}") from exc
