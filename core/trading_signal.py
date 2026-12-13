"""The TradingSignal record shared by the legacy risk manager and the optional LLM layer.

Moved here from ``llm/signal_validator.py`` (13 Dec 2026, P6 LLM-path isolation): ``risk/__init__``
imports ``risk.risk_manager``, which imported this class from ``llm.signal_validator``. That loaded the
``llm`` package, its DeepSeek client and the OpenAI SDK whenever anything imported
``risk.position_sizer`` (invariant 5's sizer). The class is plain data; ``llm.signal_validator``
re-exports it, so existing imports keep working. Field names and defaults are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class TradingSignal:
    symbol: str
    action: str          # BUY | SELL | HOLD
    confidence: float
    time_horizon: str
    position_size: float  # fraction of capital
    reasoning: str
    risk_level: str
    rejected: bool = False
    rejection_reason: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    # Tracks which LLM had final say: "deepseek" | "claude_validated" | "claude_override"
    llm_decision_maker: str = "deepseek"

    def is_actionable(self) -> bool:
        return not self.rejected and self.action in ("BUY", "SELL")
