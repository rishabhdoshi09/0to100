"""
⚙️ Per-strategy rule→signal evaluator for the PAPER runtime.

P0 (13 Dec 2026): a strategy is executed by its OWN rules through the one canonical semantics
(``research/strategy_studio/semantics.py``), the same module the backtest, verifier and forward
shadow use. Family names no longer select behaviour: two specs in the same family with different
rules now trade differently, and a spec whose rules cannot be executed exactly is refused.

Fills, slippage, costs and gap-through-stop stay in the realistic PaperBook; this module only
decides WHEN to enter and with which stop/target. It never falls back to scanner signals.
"""
from __future__ import annotations

from dataclasses import dataclass

from research.strategy_studio import semantics as SEM


class UnsupportedStrategy(Exception):
    """The spec cannot be executed exactly (reason code in ``code``) — fail loud, never fall back."""

    def __init__(self, message: str, code: str = SEM.UNSUPPORTED_RULE):
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float | None = None          # absent ⇒ volume rules refuse (UNAVAILABLE_DATA)


def _bars_through(history, as_of):
    """The sublist of `history` up to AND INCLUDING the bar dated `as_of`, or (None, None) if the
    symbol has no bar that day (⇒ not in the tradable universe on `as_of`)."""
    return SEM.bars_through(history, as_of)


def is_executable(spec) -> tuple[bool, str]:
    """(True, '') when every rule of the spec has an exact canonical meaning; else (False, reason)."""
    return SEM.check_spec(spec)


def is_supported(spec_or_family) -> bool:
    """Spec: executable by its own rules. A bare family name no longer means anything executable,
    so it returns False (callers must pass the spec)."""
    if isinstance(spec_or_family, str):
        return False
    return is_executable(spec_or_family)[0]


def is_cross_sectional(spec_or_family) -> bool:
    return SEM.is_cross_sectional(spec_or_family)


def supported_families() -> list:
    """Kept for display: execution is decided by rules, not families."""
    return []


def _refuse(exc: SEM.RuleRefused):
    raise UnsupportedStrategy(str(exc), exc.code) from exc


def signals(spec, as_of_date: str, universe_data: dict, benchmark=None) -> list:
    """Entries the spec fires on `as_of_date`, by its own rules (canonical semantics). Each signal
    carries strategy_id, strategy_hash (spec.config_hash()) and semantics_version. Raises
    UnsupportedStrategy (with a reason code) when the spec cannot be executed exactly."""
    try:
        return SEM.evaluate_universe(spec, as_of_date, universe_data, benchmark)
    except SEM.RuleRefused as exc:
        _refuse(exc)


def entries_for(spec, symbol: str, history: list) -> list:
    """Every entry a single-symbol spec fires over `history`, chronologically and point-in-time.
    Cross-sectional specs need the whole universe: use `signals()`."""
    if SEM.is_cross_sectional(spec):
        raise UnsupportedStrategy(
            f"spec {spec.strategy_id} is cross-sectional — use signals(spec, as_of, universe)")
    out = []
    try:
        for i in range(len(history)):                   # serial + chronological, by contract
            sig = SEM.evaluate_single(spec, history, i, symbol=symbol)
            if sig is not None:
                out.append(sig)
    except SEM.RuleRefused as exc:
        _refuse(exc)
    return out


def verify_signal(spec, signal: dict) -> None:
    """Refuse a signal not produced by this spec under the current semantics (hash/version)."""
    try:
        SEM.verify_signal(spec, signal)
    except SEM.RuleRefused as exc:
        _refuse(exc)
