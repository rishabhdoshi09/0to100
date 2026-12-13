"""
🔌 Production providers — wire the growth loop to REAL market data, honestly.

The brain's daily loop needs three data hooks. In tests these are injected (deterministic);
in production they come from here, reading the canonical stores the rest of QuantTerm uses:

  • backtest_evaluator(spec, split) -> EvidenceReport   (in-sample, from bhavcopy history)
  • daily_bars(date)               -> {symbol: (o,h,l,c)} (the exact forward-test session)
  • signals_for(paper_strategy, date) -> [signal dicts]  (entries from the strategy's rules)

Every one degrades HONESTLY: with no research-grade data on disk they return empty / invalid
rather than fabricating prices or evidence. `is_synthetic` is False only when the numbers
came from real history — so the discovery gate treats a no-data run as unavailable, never as
a passing strategy. Pure reads; no live broker order path.
"""
from __future__ import annotations

from research.strategy_studio.discovery import EvidenceReport
from core.runtime_paths import logs_dir


def ensure_production_paper_pipeline() -> bool:
    """Idempotently route the production singleton through OMS/Risk/Protection/TCA.

    ``get_brain`` imports this provider module only for production wiring. Directly constructed
    test brains and scratch backtests retain the plain PaperBook. The wrapper cannot submit to a
    real broker; all external-looking IDs are simulated and explicitly paper-prefixed.
    """
    try:
        from pathlib import Path
        from research.auto_research import scheduler as SCH

        brain = getattr(SCH, "_BRAIN", None)
        if brain is None:
            return False
        if bool(getattr(brain.intel_book, "institutional_execution_enabled", False)):
            return True

        from execution.oms.store import OmsStore
        from execution.paper_book_adapter import InstitutionalPaperBookAdapter
        from execution.paper_pipeline import PaperExecutionPipeline
        from execution.protection.store import ProtectionStore
        from execution.tca.store import TcaStore
        from risk.governor_store import RiskDecisionStore

        logs = logs_dir()
        pipeline = PaperExecutionPipeline(
            oms_store=OmsStore(logs / "oms" / "orders.db"),
            risk_store=RiskDecisionStore(logs / "risk" / "decisions.db"),
            protection_store=ProtectionStore(logs / "protection" / "plans.db"),
            tca_store=TcaStore(logs / "tca" / "assessments.db"),
            event_store=brain.event_store,
        )
        brain.intel_book = InstitutionalPaperBookAdapter(
            brain.intel_book,
            pipeline=pipeline,
            runtime_state=brain.runtime_state,
        )
        return True
    except Exception as exc:
        # This is a safety capability, not optional decoration. Preserve the reason so the
        # supervisor/board can refuse new PAPER risk instead of silently using a weaker path.
        try:
            from research.auto_research import scheduler as SCH

            brain = getattr(SCH, "_BRAIN", None)
            if brain is not None:
                brain.state.last_error = f"institutional paper pipeline: {exc}"
        except Exception:
            pass
        return False


# ── backtest (in-sample evidence from real history) ──────────────────────────────

_PROVIDER_CACHE: dict = {}
VALIDATION_CRITERIA = {"n_trades": {">=": 30}, "net_expectancy_R": {">": 0},
                       "p_value": {"<": 0.05}, "verified": {"==": 1}}


def research_provider():
    """The pinned, verified research snapshot (SnapshotBarProvider) or None. Cached per snapshot."""
    try:
        from research.intelligence.data.provider import SnapshotBarProvider
        from research.intelligence.data.snapshot_store import SnapshotStore
        from core.runtime_paths import logs_path
        store = SnapshotStore(logs_path("snapshots"))
        sid = store.get_active_snapshot()
        if not sid:
            return None
        if sid not in _PROVIDER_CACHE:
            snap = store.open_snapshot(sid)                # verifies before opening
            if snap is None:
                return None
            _PROVIDER_CACHE.clear()
            _PROVIDER_CACHE[sid] = SnapshotBarProvider(snap)
        return _PROVIDER_CACHE[sid]
    except Exception:
        return None


def _invalid_report(reason: str) -> EvidenceReport:
    import logging
    logging.getLogger(__name__).warning("backtest_evaluator refused: %s", reason)
    return EvidenceReport(invalid_data=True, is_synthetic=False, verdict="INCONCLUSIVE")


def backtest_evaluator(spec, split: str, *, provider=None, registry=None) -> EvidenceReport:
    """Canonical per-spec evidence (P0 gap 1): the spec's OWN rules on a REGISTERED split, gated,
    pre-registered, evaluated and independently verified before anything counts as evidence.

    1. split: development or validation only; the untouched test (reserved holdout) and unknown
       splits are refused by the canonical evaluator;
    2. settled-hypothesis gate: the idea, its dataset lineage and period must not already be
       settled, and a validation (CONFIRMATORY) look needs data its idea never consumed;
    3. a validation look is pre-registered in the Experiment Registry BEFORE it is computed, and
       spent once: a second look at the same definition is refused;
    4. evaluate (canonical semantics + realistic PaperBook) → verify (independent recomputation);
       an unverified evaluation is invalid evidence, and the registered look records the failure.
    Without a pinned research snapshot it returns invalid (no data), never a fabricated report."""
    from research.auto_research import canonical_evaluator as CE
    from research.auto_research import evidence_verifier as VER
    from research.knowledge_ledger import gate as GATE
    if split not in CE.SPLITS:
        return CE.evaluate(spec, split, None).report          # refusal: unknown / protected split
    ok, why = CE.SEM.check_spec(spec)
    if not ok:
        return _invalid_report(f"{getattr(spec, 'strategy_id', '?')} not executable: {why}")
    prov = provider if provider is not None else research_provider()
    if prov is None:
        return _invalid_report("no pinned research snapshot")
    proposal = GATE.spec_proposal(spec, split=split, snapshot_id=str(getattr(prov, "snapshot_id", "")))
    decision = GATE.check(proposal)
    if not decision.allowed:
        return _invalid_report(f"{spec.strategy_id} on {split}: {decision.code}: "
                               + "; ".join(decision.reasons))
    reg = registry
    if reg is None:
        from research import registry as reg
    hid = None
    if proposal.stage == GATE.CONFIRMATORY:
        window = {"stage": "CONFIRMATORY", "gate": proposal.as_dict(), "split": split,
                  "splits_hash": CE.splits_hash(), "evaluator_version": CE.EVALUATOR_VERSION,
                  "semantics_version": CE.SEM.SEMANTICS_VERSION}
        try:
            hid = reg.register_hypothesis(f"Validation · {spec.strategy_id}", VALIDATION_CRITERIA,
                                          window, description=str(getattr(spec, "name", "")),
                                          code_hash=spec.config_hash())
        except GATE.SettledHypothesis as exc:
            return _invalid_report(str(exc))
        row = reg.get_experiment(hid) or {}
        if row.get("result"):
            return _invalid_report(f"validation look for {spec.strategy_id} already spent ({hid})")
    evaluation = CE.evaluate(spec, split, prov)
    verification = VER.verify(spec, evaluation, prov)
    report = evaluation.report
    if not verification.ok:
        report = _invalid_report(f"{spec.strategy_id} on {split} failed verification: "
                                 + "; ".join(verification.mismatches[:3]))
    if hid is not None:
        metrics = {"n_trades": evaluation.report.n_trades,
                   "net_expectancy_R": evaluation.report.net_expectancy_R,
                   "p_value": evaluation.report.p_value,
                   "verified": 1 if verification.ok else 0,
                   "provenance": evaluation.provenance(),
                   "verification": verification.as_dict()}
        reg.record_result(hid, metrics)
    _archive(spec, split, evaluation, verification)
    return report


def _archive(spec, split, evaluation, verification) -> None:
    """Keep the full ledger of every evaluation (private runtime store), best-effort."""
    try:
        import json
        d = logs_dir() / "research" / "evaluations"
        d.mkdir(parents=True, exist_ok=True)
        prov = evaluation.provenance()
        name = f"{spec.strategy_id}_{split}_{prov['ledger_sha256'][:12]}.json"
        (d / name).write_text(json.dumps({
            "provenance": prov, "report": evaluation.report.as_dict(),
            "verification": verification.as_dict(), "signals": evaluation.signals,
            "trades": evaluation.trades}, sort_keys=True, default=str))
    except Exception:
        pass


def _universe(provider) -> list:
    try:
        return list(provider.symbols())
    except Exception:
        return []


# ── forward-test data (the exact completed session) ─────────────────────────────

def daily_bars(date: str) -> dict:
    """Return exact-session official NSE bars for PAPER marking.

    The old provider looked for a non-existent ``bhav_for_date`` function and then
    expected uppercase NSE CSV column names from a normalized frame. In production
    that silently returned ``{}``, so autonomous PAPER positions could fail to age or
    close even though the official bhavcopy was on disk.

    This reads only the requested session's already-downloaded canonical bhavcopy. It
    never substitutes the latest day, never calls a live provider, and therefore cannot
    leak future prices into a forward/PIT decision. Four-field OHLC is returned so gap
    exits are modeled by ``PaperBook.mark``.
    """
    out: dict = {}
    try:
        from datetime import datetime
        from data import bhavcopy_store as bs

        day = datetime.strptime(str(date)[:10], "%Y-%m-%d").date()
        reader = getattr(bs, "_read_day", None)
        frame = reader(day) if callable(reader) else None
        if frame is None or len(frame) == 0:
            return {}
        for row in frame.itertuples(index=False):
            sym = getattr(row, "symbol", None)
            op = getattr(row, "open", None)
            hi = getattr(row, "high", None)
            lo = getattr(row, "low", None)
            cl = getattr(row, "close", None)
            if not sym or any(value is None for value in (op, hi, lo, cl)):
                continue
            values = tuple(float(value) for value in (op, hi, lo, cl))
            if any(value != value for value in values):
                continue
            out[str(sym).strip().upper()] = values
    except Exception:
        return {}
    return out


# ── forward-test signals (entries from a strategy's rules) ───────────────────────

def current_regime() -> str:
    """Return the deterministic market regime after production PAPER safety wiring.

    Failure to install the institutional PAPER pipeline is treated as RISK_OFF. This is a
    capability failure, not a market opinion, but the conservative posture guarantees the old
    direct-book path cannot silently take new production PAPER risk.
    """
    if not ensure_production_paper_pipeline():
        return "RISK_OFF"
    try:
        from core import macro_pulse
        mp = macro_pulse.assess() if hasattr(macro_pulse, "assess") else {}
        if str(mp.get("stance", "")).upper() in ("RISK_OFF", "DEFENSIVE"):
            return "RISK_OFF"
    except Exception:
        pass
    try:
        from scan import breadth as B
        b = B.compute() if hasattr(B, "compute") else {}
        if str(b.get("state", "")).upper() == "NARROW":
            return "RISK_OFF"
    except Exception:
        pass
    return "RISK_ON"


def signals_for(paper_strategy, date: str, *, provider=None) -> list:
    """Paper entries for a researched strategy on `date`, from its OWN rules (P0 gap 1).

    Canonical semantics on the pinned research snapshot, point-in-time: only symbols with a bar ON
    `date` are in the universe, and a snapshot whose latest session is not `date` is stale, so it
    returns nothing rather than trade yesterday's setup. Every signal is verified against the spec
    (hash + semantics version) before it leaves. A refused spec returns nothing, with the reason
    logged. Never reads scanner results."""
    import logging
    log = logging.getLogger(__name__)
    from research.intelligence import strategy_runtime as RT
    spec = getattr(paper_strategy, "spec", paper_strategy)
    prov = provider if provider is not None else research_provider()
    if prov is None:
        return []
    day = str(date)[:10]
    latest = prov.latest_available_date()
    if latest != day:
        log.warning("signals_for %s: snapshot latest session %s is not %s (stale) - no entries",
                    getattr(spec, "strategy_id", "?"), latest, day)
        return []
    universe = {s: prov.bars(s, day) for s in prov.universe(day)}
    if not universe:
        return []
    try:
        bench = prov.benchmark(day)
    except Exception:
        bench = None
    try:
        fired = RT.signals(spec, day, universe, benchmark=bench)
        for sig in fired:
            RT.verify_signal(spec, sig)
    except RT.UnsupportedStrategy as exc:
        log.warning("signals_for %s refused (%s): %s", getattr(spec, "strategy_id", "?"),
                    exc.code, exc)
        return []
    return fired
