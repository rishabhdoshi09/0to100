"""QuantTerm makes no external language-model calls (owner directive, 20 Dec 2026).

This is not configurable. No environment variable, flag, key or source override re-enables an external LLM
for any part of QuantTerm: the desk, JARVIS chat, the trade coach, reports, legacy pages or background jobs.
External AI remains a development tool outside QuantTerm only.

Credentials already in the host .env are left exactly where they are. They are never read for use, printed or
deleted. Features that used a model now answer from QuantTerm's own data and statistics, or say UNAVAILABLE.

Two independent layers enforce the rule:
  * network: data.source_permissions marks every LLM provider PROHIBITED (with domain suffixes), and the egress
    guard installed in every QuantTerm process refuses PROHIBITED hosts even under QT_SOURCE_ALLOW;
  * client: the LLM client classes call ``refuse()`` / return ``UNAVAILABLE`` before any network attempt.
"""
from __future__ import annotations

EXTERNAL_LLM_ALLOWED = False

UNAVAILABLE = "UNAVAILABLE: external language models are disabled in QuantTerm; native analysis only."


class ExternalLLMDisabled(RuntimeError):
    """Raised instead of contacting an external language model."""


def external_llm_allowed() -> bool:
    """Always False. Kept as a function so callers have one place to ask."""
    return EXTERNAL_LLM_ALLOWED


def refuse(feature: str) -> None:
    """Raise ExternalLLMDisabled for ``feature``. Never contacts the network."""
    raise ExternalLLMDisabled(f"{feature}: {UNAVAILABLE}")


class DisabledLLMClient:
    """Drop-in for an OpenAI/Anthropic SDK client object. Any call through it raises ExternalLLMDisabled.

    ``client.chat.completions.create(...)`` and ``client.messages.create(...)`` resolve attribute by attribute and
    refuse at the call, so callers' existing error handling takes its non-LLM path. Nothing is ever sent.
    """

    def __init__(self, feature: str = "external LLM") -> None:
        self._feature = feature

    def __getattr__(self, name: str) -> "DisabledLLMClient":
        if name.startswith("__"):
            raise AttributeError(name)
        return DisabledLLMClient(self._feature)

    def __call__(self, *args, **kwargs):
        refuse(self._feature)
