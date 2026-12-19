"""Run from the checkout with python -m tests.run_discovery_controls.

Synthetic planted-signal and noise runs only. Never use their outputs as
market evidence. Redirect stdout to save the two JSON records.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research import registry, scientific_memory
from research.native_discovery import engine
from tests.test_native_discovery import _panel


def run_control(strength):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch.object(registry, "_DB_PATH", str(root / "reg.db")), \
                patch.object(scientific_memory, "_DB_PATH", str(root / "memory.db")):
            panel = _panel(root, n=60, start="2021-01-01", end="2024-10-31",
                           strength=strength, seed=11)
            result = engine.run_search(panel, root / "out", budget=1024,
                                       generations=4, seed=7, n_boot=100)
            return {"source": "SYNTHETIC_ONLY", "strength": strength, **result}


if __name__ == "__main__":
    for strength in (-0.35, 0.0):
        print(json.dumps(run_control(strength), default=str), flush=True)
