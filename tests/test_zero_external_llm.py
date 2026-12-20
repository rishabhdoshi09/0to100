"""Zero external LLM calls anywhere in QuantTerm (owner directive 20 Dec 2026, core/llm_policy.py).

Layers proven here:
  * registry: every LLM provider (and its domain) is PROHIBITED and no QT_SOURCE_ALLOW override re-enables it;
  * runtime: with the egress guard installed (as every QuantTerm process does) a request to a provider fails
    before any socket is opened, even with the override set;
  * clients: the LLM client classes and helpers return UNAVAILABLE / None or raise ExternalLLMDisabled with
    sockets forbidden, and the product-path features (coach, daily pulse, JARVIS) answer natively;
  * static: no source file constructs an OpenAI/Anthropic SDK client, and every call that names a provider
    endpoint is preceded by core.llm_policy.refuse() in the same function.
Credentials are never read here (all env values are fakes).
"""
from __future__ import annotations

import ast
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LLM_IDS = ("deepseek_api", "anthropic_api", "openai_api", "google_ai_api", "groq_api", "mistral_api",
           "openrouter_api", "together_api", "cohere_api", "perplexity_api", "xai_api", "huggingface_api")
LLM_URLS = ("https://api.deepseek.com/v1/chat/completions", "https://api.anthropic.com/v1/messages",
            "https://api.openai.com/v1/embeddings", "https://eu.api.openai.com/v1/x", "https://claude.ai/api",
            "https://generativelanguage.googleapis.com/v1beta/models", "https://api.groq.com/openai/v1",
            "https://api.mistral.ai/v1", "https://openrouter.ai/api/v1", "https://api.together.xyz/v1",
            "https://api.cohere.com/v1", "https://api.perplexity.ai/chat", "https://api.x.ai/v1",
            "https://api-inference.huggingface.co/models/x", "https://huggingface.co/x")
PROVIDER_HOST_MARKERS = ("api.deepseek.com", "api.anthropic.com", "api.openai.com", "generativelanguage.googleapis",
                         "api.groq.com", "api.mistral.ai", "openrouter.ai", "api.together.xyz", "api.cohere",
                         "api.perplexity.ai", "api.x.ai", "api-inference.huggingface.co")


@pytest.fixture
def no_sockets(monkeypatch):
    def refuse_connect(*args, **kwargs):
        raise AssertionError("an external connection was attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    monkeypatch.setattr(socket, "create_connection", refuse_connect)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-key-never-used")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-never-used")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-never-used")


def test_policy_is_not_configurable(monkeypatch):
    from core import llm_policy as LP
    monkeypatch.setenv("QT_EXTERNAL_LLM", "1")
    assert LP.external_llm_allowed() is False and LP.EXTERNAL_LLM_ALLOWED is False
    with pytest.raises(LP.ExternalLLMDisabled):
        LP.refuse("test")
    with pytest.raises(LP.ExternalLLMDisabled):
        LP.DisabledLLMClient("x").chat.completions.create(model="m", messages=[])


@pytest.mark.parametrize("url", LLM_URLS)
def test_every_provider_is_prohibited_even_under_owner_override(url):
    from data import source_permissions as SP
    allow_all = frozenset(LLM_IDS) | {"nse_web"}
    ok, sid, status, _ = SP.decision(url, allow=allow_all)
    assert not ok and status == SP.PROHIBITED and sid in LLM_IDS, (url, sid, status)


def test_prohibited_sources_cover_every_llm_id_and_permitted_sources_still_work():
    from data import source_permissions as SP
    prohibited = {p.source_id for p in SP.SOURCES if p.status == SP.PROHIBITED}
    assert prohibited == set(LLM_IDS)
    for url in ("https://api.telegram.org/botX/sendMessage", "https://api.kite.trade/quote", "https://api.upstox.com/v2/x"):
        assert SP.decision(url, allow=frozenset())[0], url


def test_installed_guard_refuses_providers_before_any_socket():
    """A fresh interpreter with the guard installed and every LLM id in QT_SOURCE_ALLOW: still refused, no connect."""
    code = f"""
import socket, sys
def boom(*a, **k):
    raise SystemExit("CONNECT_ATTEMPTED")
socket.socket.connect = boom
socket.create_connection = boom
from data import egress_guard
egress_guard.install()
import requests, urllib.request
for url in {LLM_URLS!r}:
    try:
        requests.post(url, json={{}}, timeout=2)
    except egress_guard.EgressPermissionBlocked:
        pass
    else:
        raise SystemExit("NOT_BLOCKED " + url)
    try:
        urllib.request.urlopen(url, timeout=2)
    except egress_guard.EgressPermissionBlocked:
        pass
    else:
        raise SystemExit("NOT_BLOCKED_URLLIB " + url)
print("ALL_BLOCKED")
"""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(ROOT), "PYTHONPATH": str(ROOT),
           "QT_SOURCE_ALLOW": ",".join(LLM_IDS), "DEEPSEEK_API_KEY": "fake", "ANTHROPIC_API_KEY": "fake"}
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0 and "ALL_BLOCKED" in proc.stdout, proc.stdout + proc.stderr


def test_llm_clients_never_contact_a_provider(no_sockets):
    from core.llm_policy import ExternalLLMDisabled
    from llm.deepseek_client import DeepSeekClient, DeepSeekDual
    from llm.claude_client import ClaudeClient
    from ai import llm_health
    assert DeepSeekClient().get_signal("context") is None
    with pytest.raises(ExternalLLMDisabled):
        DeepSeekDual(api_key="fake").chat([{"role": "user", "content": "hi"}])
    claude = ClaudeClient()
    assert claude.available is False and claude.get_signal("context") is None
    assert llm_health.available() is False


def test_dual_engine_and_chat_fall_back_without_a_model(no_sockets):
    from llm import dual_chat
    from llm.dual_engine import DualLLMEngine
    assert dual_chat._v3_sync([{"role": "user", "content": "x"}]) is None
    signal = DualLLMEngine().get_signal("context", "TEST")
    assert str(getattr(signal, "action", "HOLD")).upper() in ("HOLD", "NONE", "")


def test_jarvis_answers_natively_from_its_context(no_sockets):
    from ai.dual_llm_service import DualLLMService
    svc = DualLLMService.__new__(DualLLMService)       # no init side effects needed for ask()
    context = {"regime": "TRENDING_BULL", "setups": [{"symbol": "ABC", "score": 71, "entry": 100.0, "stop": 95.0}],
               "positions": []}
    text, maker, detail = svc.ask("What are today's setups?", context)
    assert maker == "native" and detail == ""
    assert "ABC" in text and "TRENDING_BULL" in text and "positions: none" in text and "language model" in text
    assert svc.ask("anything", None)[0].count("UNAVAILABLE") >= 1     # no context: says so, never a guess
    assert svc.ask("x", context) == svc.ask("x", context)             # deterministic


def test_coach_and_daily_pulse_are_native(no_sockets, monkeypatch):
    from reports import trade_coach, daily_pulse
    monkeypatch.setattr(trade_coach, "gather_stats", lambda days: {"n_trades": 9, "insights": ["Risk per trade varied 3x"]})
    review = trade_coach.build_coach_review(28)
    assert "9 trades" in review and "Risk per trade varied 3x" in review
    assert daily_pulse._deepseek_analysis("prompt") == ""

    class M:
        symbol, price, change_pct, rsi, volume_ratio, signal = "ABC", 1234.5, 2.345, 61.2, 1.83, "BREAKOUT"
    note = daily_pulse._native_stock_note(M)
    assert "+2.3%" in note and "RSI 61" in note and "1.8×" in note and "BREAKOUT" in note

    class Missing:
        symbol = "XYZ"
    assert "UNAVAILABLE" in daily_pulse._native_stock_note(Missing)


def _source_files():
    skip = {"tests", "node_modules", ".git", "frontend", "__pycache__", "venv", ".venv"}
    for path in ROOT.rglob("*.py"):
        if not any(part in skip for part in path.relative_to(ROOT).parts):
            yield path


def test_no_source_constructs_an_llm_sdk_client():
    offenders = []
    for path in _source_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in {"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic", "AzureOpenAI"}:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, offenders


def test_every_provider_endpoint_call_is_refused_first():
    offenders = []
    for path in _source_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            refuse_lines = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
                            and (getattr(n.func, "id", "") == "refuse" or getattr(n.func, "attr", "") == "refuse")]
            for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                literals = [a.value for a in ast.walk(call) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if any(m in lit for lit in literals for m in PROVIDER_HOST_MARKERS):
                    if not any(line < call.lineno for line in refuse_lines):
                        offenders.append(f"{path.relative_to(ROOT)}:{call.lineno}")
    assert not offenders, offenders
