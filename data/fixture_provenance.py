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


#: in-band label carried by every fixture archive row (no official NSE archive has this column)
INBAND_COLUMN = "QT_PROVENANCE"
INBAND_VALUE = "ACCEPTANCE_FIXTURE"
_INBAND_CACHE: dict[str, tuple[tuple, bool]] = {}


def _newest_archive_is_fixture(folder: Path) -> bool:
    """True when the newest archive in ``folder`` carries the in-band fixture column.

    Cached on the folder's own (inode, mtime), so a scan's thousands of reads cost one stat each.
    """
    st = folder.stat()
    key = (st.st_ino, st.st_mtime_ns)          # a directory's mtime moves when entries are added or removed
    hit = _INBAND_CACHE.get(str(folder))
    if hit and hit[0] == key:
        return hit[1]
    newest, newest_mtime = None, None
    for q in folder.glob("*.csv"):
        try:
            mtime = q.stat().st_mtime
        except FileNotFoundError:          # listed, then removed by a concurrent writer: not in the store
            continue
        if newest_mtime is None or mtime > newest_mtime:
            newest, newest_mtime = q, mtime
    found = False
    if newest is not None:
        with newest.open("r", encoding="latin-1") as fh:
            found = INBAND_COLUMN in fh.readline().upper()
    _INBAND_CACHE[str(folder)] = (key, found)
    return found


def _fixture_evidence_found() -> bool:
    if marker_path().exists():
        return True
    for sub in ("bhav", "indices"):
        folder = logs_path(sub)
        if folder.is_dir() and _newest_archive_is_fixture(folder):
            return True
    return False


def is_fixture_runtime() -> bool:
    """The marker file, or fixture archives themselves (review 12 Dec: deleting or failing to
    copy the marker must not turn synthetic prices into "official" ones). Fails closed: a
    runtime whose provenance cannot be read is treated as a fixture runtime. One OSError is
    retried first (re-review 12 Dec: the store rotating an archive mid-check blocked that call
    on an official runtime); a second one still fails closed."""
    for attempt in (1, 2):
        try:
            return _fixture_evidence_found()
        except OSError:
            if attempt == 2:
                return True
    return True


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
