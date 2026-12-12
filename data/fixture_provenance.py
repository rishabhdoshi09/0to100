"""Provenance of the official-history store: OFFICIAL, or the CI acceptance FIXTURE.

Product Acceptance has two lanes:

* **real data** proves the product on genuine, current NSE history. It needs a
  permitted EOD source and stays BLOCKED until the owner decides D2.
* **fixture** proves the product's *mechanics* (bootstrap, scan, paper cycle,
  restart) on deterministic synthetic history written by
  ``scripts/acceptance_fixture_history.py``. That script drops
  ``FIXTURE_PROVENANCE.json`` into the runtime's logs directory.

Invariant 1 ("no fake data, ever") holds because fixture history is usable only
where it is explicitly authorised: a GitHub Actions runner with
``QT_ACCEPTANCE_FIXTURE=1``. Anywhere else, a runtime that carries the marker
is not ready (``FIXTURE_OUTSIDE_CI``): no scan, no paper cycle, no evidence.
A fixture runtime never downloads real archives either, so the two never mix.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from core.runtime_paths import logs_path

MARKER_NAME = "FIXTURE_PROVENANCE.json"
FIXTURE = "FIXTURE"
OFFICIAL = "OFFICIAL"
OUTSIDE_CI = "FIXTURE_OUTSIDE_CI"
LABEL = "ACCEPTANCE FIXTURE: deterministic synthetic prices, not market data"


def marker_path() -> Path:
    return logs_path(MARKER_NAME)


def authorized(env: Mapping[str, str] | None = None) -> bool:
    """True only on a GitHub Actions runner that opted into the fixture lane."""
    e = os.environ if env is None else env
    return str(e.get("GITHUB_ACTIONS", "")).strip().lower() == "true" and str(
        e.get("QT_ACCEPTANCE_FIXTURE", "")).strip() == "1"


def is_fixture_runtime() -> bool:
    try:
        return marker_path().exists()
    except OSError:
        return False


def state(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    if not is_fixture_runtime():
        return {"provenance": OFFICIAL, "fixture": False, "blocked": False}
    ok = authorized(env)
    detail: dict[str, Any] = {}
    try:
        detail = json.loads(marker_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        detail = {"error": "unreadable fixture marker"}
    return {
        "provenance": FIXTURE,
        "fixture": True,
        "blocked": not ok,
        "reason_code": "" if ok else OUTSIDE_CI,
        "label": LABEL,
        "generator": detail.get("generator", ""),
        "seed": detail.get("seed", ""),
    }
