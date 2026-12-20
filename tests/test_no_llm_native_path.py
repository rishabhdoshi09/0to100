"""P6 LLM-path isolation: QuantTerm's native intelligence never depends on a language model.

Owner directive 13 Dec 2026 (discovery audit addendum 1): no GPT, Claude, DeepSeek, external LLM APIs or
embedded LLMs inside QuantTerm's intelligence. The blueprint's P6 asks for proof by a dependency and
call-path audit plus a network-unavailable test. LLM code still exists for optional, owner-facing
features (JARVIS chat, the trade-coach polish, legacy Streamlit pages); the registry's ``deepseek_api``
entry is PERMITTED for those only.

Found and fixed on 13 Dec 2026:
- ``import risk.position_sizer`` loaded ``llm.deepseek_client`` and the OpenAI SDK (risk/__init__ ->
  risk_manager -> llm.signal_validator.TradingSignal -> llm/__init__). TradingSignal moved to
  ``core/trading_signal.py``.
- the stock workspace's XGBoost signal searched news through ``news.semantic_index``, which embeds the
  query with OpenAI when a key is configured. It now uses ``news.keyword_match`` (the same keyword
  match the index already fell back to without a key).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: the canonical product path (CLAUDE.md "Background daemons" and the native research loop)
CANONICAL_ENTRIES = (
    "terminal_product_api", "terminal_product_api_parallel", "api.app", "report_api", "operations.market_ops", "research.autonomy.supervisor",
    "research.autonomy.jobs", "product.host_supervisor", "product.host_entrypoint", "product.paper_autopilot",
    "scan.market_scan_service", "scan.unified_scanner", "core.brain", "core.decision_journal",
    "risk.position_sizer", "risk.portfolio_risk", "research.harness", "gauntlet", "core.evidence_levels",
    # the native research loop (P0-P4, 13-14 Dec): semantics, evaluator, verifier, gate, discovery, confirmation
    "research.strategy_studio.semantics", "research.auto_research.canonical_evaluator",
    "research.auto_research.evidence_verifier", "research.knowledge_ledger.gate", "research.knowledge_ledger.ingest",
    "research.native_discovery.engine", "research.native_discovery.search", "research.native_discovery.confirm",
    "research.intelligence.data.research_snapshot",
    # the prospective half (14 Dec): the shadow research ledgers the research supervisor runs, incl. v5's lanes
    "research.prospective.shadow_research", "research.prospective.shadow_research_v4",
    "research.prospective.shadow_research_v5", "research.prospective.ops_supervisor",
    "research.native_discovery.lifecycle", "research.native_discovery.lifecycle_demo",
    "research.prospective.shadow_research_auto",
)

LLM_PACKAGES = ("llm", "ai", "agents")
LLM_MODULES = ("news.semantic_index", "reports.trade_coach", "reports.daily_pulse")
LLM_LIBRARIES = ("openai", "anthropic", "deepseek", "langchain", "litellm", "transformers", "llama_cpp",
                 "google.generativeai", "cohere", "mistralai", "ollama")

#: lazy edges that are reachable statically but never executed by the canonical stack, with the proof test
ALLOWED_LAZY_EDGES = {
    # scan.auto_scan is the legacy worker (not started by the canonical stack, CLAUDE.md). core.brain imports
    # it lazily for get_results/get_breadth only; trade_coach is imported inside _maybe_push_weekly_coach,
    # which only the legacy _worker loop calls (test_weekly_coach_is_reachable_only_from_the_legacy_worker).
    ("scan.auto_scan", "reports.trade_coach"),
}


def _is_llm(module: str) -> bool:
    top = module.split(".")[0]
    return (top in LLM_PACKAGES or module in LLM_MODULES or any(module.startswith(m + ".") for m in LLM_MODULES)
            or any(module == lib or module.startswith(lib + ".") for lib in LLM_LIBRARIES))


def _modfile(name: str):
    p = ROOT.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def _imports(path: Path, modname: str) -> set[str]:
    """Every import in the file, module-level or lazy (inside functions), resolved to absolute names."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    pkg = modname if path.name == "__init__.py" else modname.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".") if pkg else []
                if node.level > 1:
                    parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join([*parts, base] if base else parts)
            out.add(base)
            out.update(f"{base}.{a.name}" if base else a.name for a in node.names)
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "import_module"
              and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            out.add(node.args[0].value)
    return out


def _closure(entries):
    """(local modules reached, {offending module: importer chain}) over all imports, lazy ones included."""
    parent: dict[str, str | None] = {e: None for e in entries}
    queue = list(entries)
    offenders: dict[str, list[str]] = {}
    while queue:
        mod = queue.pop(0)
        f = _modfile(mod)
        if f is None:
            continue
        parts = mod.split(".")
        for i in range(1, len(parts)):                     # importing a.b.c runs a/__init__ and a/b/__init__
            pkg = ".".join(parts[:i])
            if pkg not in parent and _modfile(pkg):
                parent[pkg] = mod
                queue.append(pkg)
        for imp in _imports(f, mod):
            target = imp if _modfile(imp) else (imp.rpartition(".")[0] if _modfile(imp.rpartition(".")[0]) else imp)
            if (mod, target) in ALLOWED_LAZY_EDGES:
                continue
            if _is_llm(target) or _is_llm(imp):
                chain, x = [target], mod
                while x:
                    chain.append(x)
                    x = parent.get(x)
                offenders.setdefault(target, chain)
                continue
            if _modfile(target) and target not in parent:
                parent[target] = mod
                queue.append(target)
    return set(parent), offenders


def test_no_import_path_from_the_canonical_stack_reaches_an_llm():
    reached, offenders = _closure(CANONICAL_ENTRIES)
    assert len(reached) > 300, "the audit must actually walk the product (sanity)"
    assert not offenders, {k: " <- ".join(v) for k, v in offenders.items()}


def test_the_audit_detects_an_llm_path_negative_control():
    """The same walk from a module known to use DeepSeek must report it (the audit is not vacuous)."""
    _, offenders = _closure(("llm.dual_engine",))
    assert offenders, "llm.dual_engine imports the DeepSeek client; the walk must flag it"
    _, offenders = _closure(("scan.auto_scan",))
    assert not offenders                                     # only through the allowed legacy edge
    edges_off = dict.fromkeys(ALLOWED_LAZY_EDGES)
    try:
        ALLOWED_LAZY_EDGES.clear()
        _, offenders = _closure(("scan.auto_scan",))
        assert "reports.trade_coach" in offenders
    finally:
        ALLOWED_LAZY_EDGES.update(edges_off)


def test_weekly_coach_is_reachable_only_from_the_legacy_worker():
    tree = ast.parse((ROOT / "scan" / "auto_scan.py").read_text(encoding="utf-8"))
    callers = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_maybe_push_weekly_coach":
                    callers.add(fn.name)
    assert callers == {"_worker"}, callers
    imports_of_trade_coach = [
        fn.name for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(fn) if isinstance(node, ast.ImportFrom) and node.module == "reports.trade_coach"]
    assert imports_of_trade_coach == ["_maybe_push_weekly_coach"]
    # nothing on the canonical path starts the legacy worker
    reached, _ = _closure(CANONICAL_ENTRIES)
    for mod in reached:
        f = _modfile(mod)
        if f is None or mod == "scan.auto_scan":
            continue
        src = f.read_text(encoding="utf-8")
        for needle in ("auto_scan.start(", "auto_scan._worker", "from scan.auto_scan import start",
                       "from scan.auto_scan import _worker", "_maybe_push_weekly_coach"):
            assert needle not in src, f"{mod} reaches the legacy worker: {needle}"


@pytest.mark.parametrize("module", CANONICAL_ENTRIES + ("main",))
def test_importing_the_canonical_stack_loads_no_llm_module(module):
    """Runtime check (module-level imports, executed), with no LLM keys and the network refused."""
    code = (
        "import json, socket, sys\n"
        "def _refuse(*a, **k):\n"
        "    raise OSError('network unavailable (test)')\n"
        "socket.socket.connect = _refuse\n"
        "socket.create_connection = _refuse\n"
        f"import importlib; importlib.import_module({module!r})\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=240)
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert not [m for m in loaded if _is_llm(m)], [m for m in loaded if _is_llm(m)][:20]


def test_native_news_lookup_has_no_language_model():
    src = (ROOT / "news" / "keyword_match.py").read_text(encoding="utf-8")
    assert not [m for m in _imports(ROOT / "news" / "keyword_match.py", "news.keyword_match") if _is_llm(m)]
    assert "embedding" not in src.replace("embeds the\nquery", "")


def test_trading_signal_is_plain_data_and_still_reexported():
    from core.trading_signal import TradingSignal
    from llm.signal_validator import TradingSignal as Reexported
    assert Reexported is TradingSignal
    assert not [m for m in _imports(ROOT / "core" / "trading_signal.py", "core.trading_signal") if _is_llm(m)]


def test_deepseek_registry_entry_is_prohibited_and_never_overridable():
    """Owner directive 20 Dec 2026 supersedes the 13 Dec optional-feature allowance: zero external LLM calls."""
    from data import source_permissions as SP
    (p,) = [p for p in SP.SOURCES if p.source_id == "deepseek_api"]
    assert p.status == SP.PROHIBITED and p.use.lower().startswith("none")
    assert p.capabilities == ("language_model",)
    assert not SP.decision("https://api.deepseek.com/v1/chat/completions", allow=frozenset({"deepseek_api"}))[0]
    # no data capability may be served by a language model, and every language-model source is prohibited
    assert all(q.status == SP.PROHIBITED for q in SP.SOURCES if "language_model" in q.capabilities)
