"""
🔬 Canonical per-spec evaluator: research → verification → paper on ONE semantics (P0 gap 1).

Replaces the fail-closed ``providers.backtest_evaluator`` stub. A candidate is evaluated by its OWN
rules through ``research/strategy_studio/semantics.py`` (the module the paper runtime executes),
filled and costed by the same realistic ``PaperBook`` the paper runtime uses, on a REGISTERED split
only. Every signal the spec fired is logged (taken, or refused by the book with its reason), so the
independent verifier (``evidence_verifier.py``) can recompute the whole run from raw bars.

Registered splits (``SPLITS``, frozen; ``splits_hash()`` identifies them):

    development   data start .. 2024-10-31   discovery / screening (multiplicity counted upstream)
    validation    2024-11-01 .. 2025-10-31   second look for survivors of development
    untouched_test  ≥ 2025-11-01             PROTECTED: the reserved holdout. Always refused here;
                                             opening it is an owner decision, outside this module

The 2025-11-01 boundary is the reservation already enforced by the outcome/frontier discovery
programmes (observation keys ≥ 2025-11-01 are refused there); the 2025-11..2026-11 window carries
the disclosed learning-test exposure (results ledger: EXPOSURE-HOLDOUT-2025-11).

Split discipline: entries only when the spec's whole holding period fits inside the split, so no
trade's outcome is read from after the split end; a position still open at the split end (missing
bars) is closed at its last in-split close and labelled ``SPLIT_END``.

Fill model (shared with the paper runtime, not new): entry at the signal bar's close with the
book's slippage; exits gap-aware in ``PaperBook.mark`` from the next session on; costs by
``india_cash_costs``. Gross R excludes fees but includes slippage.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

from research.strategy_studio import semantics as SEM
from research.strategy_studio.discovery import EvidenceReport

EVALUATOR_VERSION = 1
HOLDOUT_START = "2025-11-01"
SPLITS = {
    "development": {"start": None, "end": "2024-10-31"},
    "validation": {"start": "2024-11-01", "end": "2025-10-31"},
}
PROTECTED_SPLITS = {
    "untouched_test": {"start": HOLDOUT_START, "end": None,
                       "reason": "reserved holdout (≥ 2025-11-01); opening it is an owner decision"},
}

# Registered execution configuration (the paper book's house limits). Part of the evaluation's identity:
# the verifier replays with these values and refuses an evaluation that used others.
EXECUTION = {"capital": 1_000_000.0, "slippage_bps": 3.0, "risk_per_trade_pct": 0.01,
             "max_position_pct": 0.10, "max_total_risk_pct": 0.05, "max_positions": 5,
             "max_new_entries_per_session": 1, "cost_model": "india_cash_costs"}
# One new entry per strategy per session, exactly as the paper runtime (target_portfolio takes the
# strategy's first signal in canonical order); the other signals that session are recorded REFUSED.
PER_SESSION_REFUSAL = "per-session entry limit (paper takes one signal per strategy per session)"

# refusal codes (EvidenceReport stays invalid; the reason travels in CanonicalEvaluation.refusal)
UNKNOWN_SPLIT = "UNKNOWN_SPLIT"
HOLDOUT_PROTECTED = "HOLDOUT_PROTECTED"
NO_DATA = "NO_DATA"
NOT_EXECUTABLE = "NOT_EXECUTABLE"


def splits_hash() -> str:
    blob = json.dumps({"splits": SPLITS, "protected": PROTECTED_SPLITS, "v": EVALUATOR_VERSION,
                       "execution": EXECUTION}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class CanonicalEvaluation:
    report: EvidenceReport
    split: str
    strategy_id: str = ""
    strategy_hash: str = ""
    semantics_version: int = SEM.SEMANTICS_VERSION
    splits_hash: str = field(default_factory=splits_hash)
    snapshot_id: str = ""
    start: str = ""
    end: str = ""
    sessions: list = field(default_factory=list)       # entry-eligible decision dates evaluated
    signals: list = field(default_factory=list)        # every signal fired: taken / refused(reason)
    trades: list = field(default_factory=list)         # closed trades (dicts), chronological
    execution: dict = field(default_factory=dict)      # the house limits this run used
    refusal: str = ""

    def ledger_hash(self) -> str:
        blob = json.dumps({"signals": self.signals, "trades": self.trades}, sort_keys=True,
                          default=str).encode()
        return hashlib.sha256(blob).hexdigest()

    def provenance(self) -> dict:
        return {"evaluator_version": EVALUATOR_VERSION, "split": self.split,
                "strategy_id": self.strategy_id, "strategy_hash": self.strategy_hash,
                "semantics_version": self.semantics_version, "splits_hash": self.splits_hash,
                "snapshot_id": self.snapshot_id, "start": self.start, "end": self.end,
                "execution": self.execution, "ledger_sha256": self.ledger_hash(), "refusal": self.refusal}


def _invalid(spec, split, code, detail="") -> CanonicalEvaluation:
    rep = EvidenceReport(invalid_data=True, is_synthetic=False, verdict="INCONCLUSIVE")
    return CanonicalEvaluation(report=rep, split=split,
                               strategy_id=str(getattr(spec, "strategy_id", "")),
                               strategy_hash=(spec.config_hash() if hasattr(spec, "config_hash") else ""),
                               refusal=f"{code}: {detail}".rstrip(": "))


def split_bounds(split: str) -> tuple[str | None, str]:
    """(start, end) of a registered, evaluable split. Raises KeyError / PermissionError."""
    if split in PROTECTED_SPLITS:
        raise PermissionError(PROTECTED_SPLITS[split]["reason"])
    b = SPLITS[split]
    return b["start"], b["end"]


def provider_symbols(provider) -> list:
    for attr in ("symbols",):
        fn = getattr(provider, attr, None)
        if callable(fn):
            return list(fn())
    snap = getattr(provider, "snapshot", None)
    if snap is not None and callable(getattr(snap, "symbols", None)):
        return list(snap.symbols())
    return []


def load_panel(provider, end: str) -> tuple[dict, list, list]:
    """({symbol: bars through end}, benchmark bars through end, sorted trading dates ≤ end)."""
    hist = {}
    dates = set()
    for sym in provider_symbols(provider):
        bars = list(provider.bars(sym, end) or [])
        if bars:
            hist[sym] = bars
            dates.update(b.date for b in bars)
    try:
        bench = list(provider.benchmark(end) or [])
    except Exception:
        bench = []
    return hist, bench, sorted(d for d in dates if d <= end)


def _p_value_clustered(trades: list) -> float:
    """One-sided p for mean net R > 0, trades clustered by entry date (same-day trades co-move)."""
    by_day: dict = {}
    for t in trades:
        by_day.setdefault(t["signal_date"], []).append(t["net_R"])
    xs = [sum(v) / len(v) for v in by_day.values()]
    k = len(xs)
    if k < 2:
        return 1.0
    m = sum(xs) / k
    var = sum((x - m) ** 2 for x in xs) / (k - 1)
    if var <= 0:
        return 0.0 if m > 0 else 1.0
    t = m / math.sqrt(var / k)
    return 0.5 * math.erfc(t / math.sqrt(2.0))


def _summarise(trades: list, sessions: int, max_dd: float, synthetic: bool,
               min_trades: int = 30) -> EvidenceReport:
    n = len(trades)
    if n == 0:
        return EvidenceReport(n_trades=0, is_synthetic=synthetic, verdict="INCONCLUSIVE")
    net = [t["net_R"] for t in trades]
    gross = [t["gross_R"] for t in trades]
    net_m, gross_m = sum(net) / n, sum(gross) / n
    syms: dict = {}
    months: dict = {}
    for t in trades:
        syms[t["symbol"]] = syms.get(t["symbol"], 0) + 1
        months[t["signal_date"][:7]] = months.get(t["signal_date"][:7], 0.0) + t["net_R"]
    worst = min(months.items(), key=lambda kv: kv[1])[0] if months else ""
    best_m = max(months.values()) if months else 0.0
    one_period = net_m > 0 and (sum(net) - best_m) <= 0
    p = _p_value_clustered(trades)
    if n < min_trades:
        verdict = "INCONCLUSIVE"
    elif net_m > 0 and p < 0.05:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return EvidenceReport(
        n_trades=n, n_symbols=len(syms), gross_expectancy_R=round(gross_m, 6),
        net_expectancy_R=round(net_m, 6), cost_drag_R=round(gross_m - net_m, 6),
        p_value=round(p, 6), max_drawdown=round(max_dd, 6),
        turnover=round(n / max(1, sessions), 6), max_symbol_share=round(max(syms.values()) / n, 6),
        worst_period=worst, depends_on_few_trades=n < min_trades, depends_on_one_period=one_period,
        invalid_data=False, is_synthetic=synthetic, verdict=verdict)


def evaluate(spec, split: str, provider, *, cost_model="default", slippage_bps: float | None = None,
             capital: float | None = None) -> CanonicalEvaluation:
    """Evaluate `spec` by its own rules on a registered split of `provider`'s point-in-time data."""
    from research.auto_research.paper_book import PaperBook
    from research.intelligence import strategy_runtime as RT
    if split not in SPLITS and split not in PROTECTED_SPLITS:
        return _invalid(spec, split, UNKNOWN_SPLIT, f"{split!r} is not a registered split")
    try:
        start, end = split_bounds(split)
    except PermissionError as exc:
        return _invalid(spec, split, HOLDOUT_PROTECTED, str(exc))
    ok, why = SEM.check_spec(spec)
    if not ok:
        return _invalid(spec, split, NOT_EXECUTABLE, why)
    if provider is None:
        return _invalid(spec, split, NO_DATA, "no pinned research snapshot")
    execution = dict(EXECUTION)
    if slippage_bps is not None:
        execution["slippage_bps"] = float(slippage_bps)
    if capital is not None:
        execution["capital"] = float(capital)
    if cost_model == "default":
        from research.auto_research.costs import india_cash_costs
        cost_model = india_cash_costs
    else:
        execution["cost_model"] = getattr(cost_model, "__name__", str(cost_model))
    hist, bench, dates = load_panel(provider, end)
    in_split = [d for d in dates if (start is None or d >= start) and d <= end]
    if not hist or not in_split:
        return _invalid(spec, split, NO_DATA, f"no bars in {split} ({start}..{end})")
    warm = SEM.required_history(spec)
    first_ok = dates[min(len(dates) - 1, warm)] if len(dates) > warm else None
    if first_ok is None:
        return _invalid(spec, split, NO_DATA, f"needs {warm} sessions of history")
    index = {sym: {b.date: i for i, b in enumerate(bars)} for sym, bars in hist.items()}
    bench_index = {b.date: i for i, b in enumerate(bench)}
    hold = int(getattr(spec, "max_holding_days", 10) or 10)
    book = PaperBook(capital=execution["capital"], risk_per_trade_pct=execution["risk_per_trade_pct"],
                     max_position_pct=execution["max_position_pct"],
                     max_total_risk_pct=execution["max_total_risk_pct"],
                     max_positions=execution["max_positions"], slippage_bps=execution["slippage_bps"],
                     cost_model=cost_model)
    ev = CanonicalEvaluation(report=EvidenceReport(), split=split, strategy_id=spec.strategy_id,
                             strategy_hash=spec.config_hash(),
                             snapshot_id=str(getattr(provider, "snapshot_id", "") or ""),
                             start=in_split[0], end=in_split[-1], execution=execution)
    sig_by_key: dict = {}
    for k, d in enumerate(in_split):
        bars = {}
        for (_sid, sym) in list(book.open):
            i = index.get(sym, {}).get(d)
            if i is not None:
                b = hist[sym][i]
                bars[sym] = (b.open, b.high, b.low, b.close)
        if bars:
            book.mark(bars, d)
        remaining = len(in_split) - 1 - k
        if d < first_ok or remaining < hold + 1:
            continue                                   # warm-up, or exit could leave the split
        ev.sessions.append(d)
        uni = {sym: hist[sym][:index[sym][d] + 1] for sym in hist if d in index[sym]}
        bi = bench_index.get(d)
        bsub = bench[:bi + 1] if bi is not None else None
        try:
            fired = RT.signals(spec, d, uni, benchmark=bsub)
        except RT.UnsupportedStrategy as exc:
            return _invalid(spec, split, NOT_EXECUTABLE, str(exc))
        for n_sig, sig in enumerate(fired):
            RT.verify_signal(spec, sig)
            row = {"date": d, "symbol": sig["symbol"], "entry": sig["entry"], "stop": sig["stop"],
                   "target": sig["target"], "strategy_hash": sig["strategy_hash"],
                   "semantics_version": sig["semantics_version"]}
            if n_sig >= int(execution["max_new_entries_per_session"]):
                row["status"], row["reason"] = "REFUSED", PER_SESSION_REFUSAL
                ev.signals.append(row)
                continue
            n_ref = len(book.refusals)
            pos = book.open_position(spec.strategy_id, sig["symbol"], float(sig["entry"]),
                                     float(sig["stop"]), float(sig["target"]), d,
                                     int(sig.get("max_hold", hold)),
                                     semantics_version=SEM.SEMANTICS_VERSION,
                                     strategy_hash=spec.config_hash())
            if pos is None:
                row["status"] = "REFUSED"
                row["reason"] = book.refusals[-1][1] if len(book.refusals) > n_ref else "refused"
            else:
                row["status"] = "TAKEN"
                sig_by_key[(sig["symbol"], d)] = sig
            ev.signals.append(row)
    for key, pos in list(book.open.items()):           # only if bars were missing
        sym = pos.symbol
        last = [b for b in hist.get(sym, []) if b.date <= in_split[-1]]
        if last:
            book._close(key, pos, float(last[-1].close), "SPLIT_END", last[-1].date)
    for t in book.closed:
        r_unit = max(1e-9, t.entry_price - t.stop_price)
        sig = sig_by_key.get((t.symbol, t.entry_date), {})
        ev.trades.append({
            "symbol": t.symbol, "signal_date": t.entry_date, "entry_price": round(t.entry_price, 6),
            "signal_entry": sig.get("entry"), "stop": t.stop_price, "target": sig.get("target"),
            "exit_date": t.exit_date, "exit_price": round(t.exit_price, 6),
            "exit_reason": t.exit_reason, "qty": t.qty,
            "cost": round((t.exit_price - t.entry_price) * t.qty - t.pnl, 6), "pnl": round(t.pnl, 6),
            "net_R": round(t.realized_R, 6),
            "gross_R": round((t.exit_price - t.entry_price) / r_unit, 6),
            "strategy_hash": t.strategy_hash, "semantics_version": t.semantics_version})
    synthetic = bool(getattr(provider, "is_synthetic", False))
    ev.report = _summarise(ev.trades, len(ev.sessions), book._max_dd(), synthetic)
    return ev
