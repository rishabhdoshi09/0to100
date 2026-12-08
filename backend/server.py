"""Emergent preview adapter: serves the canonical QuantTerm API (api.app) on :8001."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(Path(__file__).with_name(".env"))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["QT_RUNTIME_ROOT"] = str(ROOT / os.environ["QT_RUNTIME_DIRNAME"])

from data import egress_guard  # noqa: E402

egress_guard.install()

from api.app import app  # noqa: E402,F401
