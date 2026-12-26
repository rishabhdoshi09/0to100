"""Why a candidate was not taken: six kinds of restriction, kept apart (22 Dec 2026).

A paper rejection used to be one reason code with no statement of what kind of restriction it was, so an unproven
preference (a watch tier, a setup with no reproduced history yet) looked as binding as a data-integrity failure, and
the exploration lane could not tell which blocks it was allowed to challenge. Every reason code now maps to one class:

    DATA_INTEGRITY            the inputs cannot be trusted (stale, missing, unconfirmed, invalid)      never challenged
    LIQUIDITY_EXECUTION       the trade is not executable as planned (trigger not traded, liquidity)   never challenged
    PORTFOLIO_CAPITAL         the account cannot take it (caps, duplicates, slots, capital)            never challenged
    STATISTICALLY_ESTABLISHED measured evidence against it (>= 30 independent outcomes)               never challenged
    EXPERIMENTAL_ASSUMPTION   a design rule not yet tested (regime stand-down, DD fail)                tested in research
    UNPROVEN_PREFERENCE       a preference with no evidence either way (tier, history pending)         the exploration lane may test it

The exploration lane (product.paper_autopilot._exploration_picks) may only challenge UNPROVEN_PREFERENCE; a learned
policy block resting on fewer than 30 outcomes is treated as unproven there. Unknown codes are DATA_INTEGRITY:
anything unrecognised fails closed.
"""
from __future__ import annotations

from typing import Any, Mapping

DATA_INTEGRITY = "DATA_INTEGRITY"
LIQUIDITY_EXECUTION = "LIQUIDITY_EXECUTION"
PORTFOLIO_CAPITAL = "PORTFOLIO_CAPITAL"
STATISTICALLY_ESTABLISHED = "STATISTICALLY_ESTABLISHED"
EXPERIMENTAL_ASSUMPTION = "EXPERIMENTAL_ASSUMPTION"
UNPROVEN_PREFERENCE = "UNPROVEN_PREFERENCE"
CLASSES = (DATA_INTEGRITY, LIQUIDITY_EXECUTION, PORTFOLIO_CAPITAL, STATISTICALLY_ESTABLISHED,
           EXPERIMENTAL_ASSUMPTION, UNPROVEN_PREFERENCE)

_BY_CODE = {
    # inputs
    "INVALID_SYMBOL": DATA_INTEGRITY, "DATA_UNAVAILABLE": DATA_INTEGRITY, "ANALYSIS_ERROR": DATA_INTEGRITY,
    "STALE_RECOMMENDATION": DATA_INTEGRITY, "MARKET_NOT_READY": DATA_INTEGRITY, "PREVIOUS_CLOSE_UNCONFIRMED": DATA_INTEGRITY,
    "PRELIMINARY_RANKING": DATA_INTEGRITY, "EVIDENCE_WITHDRAWN": DATA_INTEGRITY, "UNRECONCILED": DATA_INTEGRITY,
    "DECISION_FINGERPRINT_FAILED": DATA_INTEGRITY, "BROKER_LOGIN_REQUIRED": DATA_INTEGRITY, "SCAN_NOT_CURRENT": DATA_INTEGRITY,
    "STALE_CRITICAL_EVIDENCE": DATA_INTEGRITY, "HISTORICAL_GENERATION_MISMATCH": DATA_INTEGRITY,
    "HISTORICAL_GATE_ERROR": DATA_INTEGRITY, "PAPER_TRADING_DISABLED": DATA_INTEGRITY,
    # executability
    "WAIT_FOR_ENTRY": LIQUIDITY_EXECUTION, "ENTRY_TOO_EXTENDED": LIQUIDITY_EXECUTION, "NO_VALID_ENTRY": LIQUIDITY_EXECUTION,
    "INVALID_STOP": LIQUIDITY_EXECUTION, "LIQUIDITY_FAILED": LIQUIDITY_EXECUTION, "LOW_LIQUIDITY": LIQUIDITY_EXECUTION,
    "OUTSIDE_ENTRY_WINDOW": LIQUIDITY_EXECUTION, "NO_TRIGGER": LIQUIDITY_EXECUTION,
    # account
    "DUPLICATE_POSITION": PORTFOLIO_CAPITAL, "MAX_POSITIONS": PORTFOLIO_CAPITAL, "MAX_PORTFOLIO_RISK": PORTFOLIO_CAPITAL,
    "SECTOR_CAP": PORTFOLIO_CAPITAL, "CORRELATION_CAP": PORTFOLIO_CAPITAL, "PER_NAME_CAP": PORTFOLIO_CAPITAL,
    "INSUFFICIENT_CAPITAL": PORTFOLIO_CAPITAL, "PORTFOLIO_BLOCK": PORTFOLIO_CAPITAL, "PORTFOLIO_GATE_ERROR": PORTFOLIO_CAPITAL,
    "EXPLORATION_QUOTA_UNAVAILABLE": PORTFOLIO_CAPITAL, "BLOCKED_RISK": PORTFOLIO_CAPITAL, "BLOCKED_PORTFOLIO": PORTFOLIO_CAPITAL,
    # measured evidence
    "EMPIRICAL_GATE_FAILED": STATISTICALLY_ESTABLISHED, "EVIDENCE_POLICY_BLOCK": STATISTICALLY_ESTABLISHED,
    # design rules not yet tested
    "REGIME_STANDDOWN": EXPERIMENTAL_ASSUMPTION, "DD_GATE_FAILED": EXPERIMENTAL_ASSUMPTION,
    "BUSINESS_QUALITY_FAIL": EXPERIMENTAL_ASSUMPTION, "FINANCIAL_QUALITY_FAIL": EXPERIMENTAL_ASSUMPTION,
    "REGIME_INCOMPATIBLE": EXPERIMENTAL_ASSUMPTION, "PARTICIPATION_ABSTAIN": EXPERIMENTAL_ASSUMPTION,
    # no evidence either way
    "LOW_QUALITY_SETUP": UNPROVEN_PREFERENCE, "HISTORICAL_EVIDENCE_PENDING": UNPROVEN_PREFERENCE,
    "WATCH_ONLY": UNPROVEN_PREFERENCE, "NO_PROVEN_EDGE": UNPROVEN_PREFERENCE, "INSUFFICIENT_EVIDENCE": UNPROVEN_PREFERENCE,
    "INSUFFICIENT_INDEPENDENT_EVIDENCE": UNPROVEN_PREFERENCE,
}

#: The desk's own evidence floor: fewer independent outcomes make no claim.
ESTABLISHED_MIN_N = 30


def classify(reason_code: Any, *, sample_size: int | None = None) -> str:
    """The restriction class of one reason code. A measured-evidence code with fewer than 30 outcomes is unproven."""
    code = str(reason_code or "").strip().upper()
    cls = _BY_CODE.get(code, DATA_INTEGRITY)
    if cls == STATISTICALLY_ESTABLISHED and sample_size is not None and sample_size < ESTABLISHED_MIN_N:
        return UNPROVEN_PREFERENCE
    return cls


def explain_minus(item: str) -> str:
    """Honest wording for a 'why not' line: the history-first system gate is not a learned policy."""
    if str(item).strip().lower() == "learned policy block":
        return "history-first gate: this setup has no reproduced historical evidence yet (not a learned policy)"
    return item


def summarise(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of rejections by restriction class (and by code inside each class)."""
    out: dict[str, Any] = {c: {"count": 0, "codes": {}} for c in CLASSES}
    for row in rows:
        code = str(row.get("reason_code") or "")
        cls = classify(code)
        out[cls]["count"] += 1
        out[cls]["codes"][code] = out[cls]["codes"].get(code, 0) + 1
    return out
