"""The three shadow research commands (cloud cycle 2) stay runnable end to end.

Each runs as the host would run it, in a fresh interpreter, on its labelled
synthetic fixture. The output must say FIXTURE; real-data runs need the host's
SSD store copy and are not made here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", ["entry_timing", "residual_momentum", "vol_sizing"])
def test_shadow_cli_runs_on_its_fixture_and_labels_the_output(module, tmp_path):
    out = tmp_path / f"{module}.json"
    env = {k: v for k, v in os.environ.items() if k != "QT_SOURCE_ALLOW"}
    env["QT_RUNTIME_ROOT"] = str(tmp_path / "rt")
    r = subprocess.run([sys.executable, "-m", f"research.{module}", "--fixture", "--out", str(out)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    text = out.read_text(encoding="utf-8")
    assert "FIXTURE" in text
    json.loads(text)                     # a well-formed report


@pytest.mark.parametrize("module", ["entry_timing", "residual_momentum", "vol_sizing"])
def test_shadow_cli_requires_a_data_source(module, tmp_path):
    r = subprocess.run([sys.executable, "-m", f"research.{module}", "--out", str(tmp_path / "x.json")],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and not (tmp_path / "x.json").exists()
