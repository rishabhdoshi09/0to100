"""Adversarial static scan: no code path may reach the broker except through KiteClient's interlock."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"tests", "node_modules", "frontend", ".git", "runtime_data", "logs"}


def _py_files():
    for p in ROOT.rglob("*.py"):
        if not SKIP.intersection(p.relative_to(ROOT).parts):
            yield p


def test_kiteconnect_is_constructed_only_inside_the_guarded_client():
    offenders = []
    for p in _py_files():
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if name == "KiteConnect" and p.relative_to(ROOT).as_posix() != "data/kite_client.py":
                    offenders.append(f"{p.relative_to(ROOT)}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module == "kiteconnect":
                if any(a.name == "KiteConnect" for a in node.names) and p.relative_to(ROOT).as_posix() != "data/kite_client.py":
                    offenders.append(f"{p.relative_to(ROOT)}:{node.lineno} import")
    assert offenders == []


def test_no_raw_mutating_http_call_targets_the_broker():
    offenders = []
    for p in _py_files():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if "kite.trade" in line or "kite.zerodha.com" in line:
                window = line
                if re.search(r"requests\.(post|put|delete|patch)|method\s*=\s*['\"](POST|PUT|DELETE|PATCH)", window, re.I):
                    offenders.append(f"{p.relative_to(ROOT)}:{i}")
    assert offenders == []


def test_canonical_interlock_is_hard_locked_and_ignores_env(monkeypatch):
    from product.live_execution_interlock import LiveExecutionBlocked, assert_live_execution_allowed, get_live_execution_state

    for k in ("QT_LIVE_ENABLED", "QT_ENABLE_UNSAFE_LEGACY_LIVE", "SQ_PAPER_TRADING"):
        monkeypatch.setenv(k, "1" if k != "SQ_PAPER_TRADING" else "false")
    st = get_live_execution_state()
    assert st.locked is True and st.authorized is False
    try:
        assert_live_execution_allowed("adversarial")
    except LiveExecutionBlocked:
        return
    raise AssertionError("interlock allowed a live mutation")
