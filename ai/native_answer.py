"""Deterministic, data-only replies for features that used an external language model (JARVIS chat).

QuantTerm makes no external LLM calls (owner directive 20 Dec 2026, core/llm_policy.py). Instead of free text
from a model, this states what QuantTerm's own data says, with the numbers it has, and says UNAVAILABLE for
what it cannot know. It never invents a view: missing data is reported as missing, never as neutral.
"""
from __future__ import annotations

from typing import Any, Mapping

from core.llm_policy import UNAVAILABLE

_LIST_KEYS = ("setups", "top_setups", "candidates", "positions", "open_positions", "sectors", "watchlist")
_SCALAR_KEYS = ("regime", "posture", "market_regime", "portfolio_risk", "open_risk_pct", "verdict", "breadth")
_ROW_FIELDS = ("symbol", "sector", "score", "grade", "verdict", "entry", "stop", "target", "pnl_pct", "r_multiple")


def _row(item: Any) -> str:
    if isinstance(item, Mapping):
        parts = [f"{k}={item[k]}" for k in _ROW_FIELDS if item.get(k) not in (None, "")]
        return ", ".join(parts) or "(no fields)"
    return str(item)


def answer(prompt: str, context: Mapping[str, Any] | None = None, *, max_items: int = 5) -> str:
    """A reproducible summary of ``context`` relevant to ``prompt`` (same inputs, same text)."""
    lines = ["Native answer (QuantTerm data only; no language model)."]
    ctx = dict(context or {})
    if not ctx:
        lines.append("No live context was supplied, so there is nothing to report. " + UNAVAILABLE)
        return "\n".join(lines)
    for key in _SCALAR_KEYS:
        if key in ctx:
            value = ctx[key]
            lines.append(f"{key}: {value if value not in (None, '') else 'UNAVAILABLE'}")
    for key in _LIST_KEYS:
        if key in ctx:
            items = list(ctx[key] or [])
            if not items:
                lines.append(f"{key}: none")
                continue
            lines.append(f"{key} ({len(items)}):")
            lines.extend(f"  - {_row(item)}" for item in items[:max_items])
    words = {w.strip("?.,!").upper() for w in str(prompt or "").split()}
    named = [k for k in ctx if isinstance(k, str) and k.upper() in words]
    for key in named:
        lines.append(f"{key}: {ctx[key]}")
    lines.append("Free-form reasoning is " + UNAVAILABLE.split(":", 1)[0].lower()
                 + ": external language models are disabled in QuantTerm.")
    return "\n".join(lines)
