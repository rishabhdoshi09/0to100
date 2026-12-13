"""Market data layer.

The package exports are loaded lazily: ``import data`` (which every
``from data import x`` performs first) must stay cheap, because the egress guard
(``data.egress_guard``) is imported at start-up by every QuantTerm Python process
and every child interpreter (``data/_egress_site/sitecustomize.py``). Importing the
package installs that guard (below).
"""
from __future__ import annotations

# Every process that loads QuantTerm's data layer enforces the source registry, whatever its
# entry point (13 Dec 2026). Entry points also install explicitly, but a hand-run research
# script reached nse_web without one: `python -m scan.signal_backtest` and
# `python -m gauntlet.momentum` call bhavcopy_store.build_store(), and their import chain
# never installed the guard. This also covers children started with `python -I`/`-E`/`-S`
# or an empty environment (the site hook does not run there) once they import `data`.
# Idempotent; hosts outside the registry are untouched; QT_SOURCE_ALLOW still applies.
from . import egress_guard as _egress_guard

_egress_guard.install()

__all__ = ["KiteClient", "InstrumentManager", "HistoricalDataFetcher"]

_LAZY = {
    "KiteClient": "data.kite_client",
    "InstrumentManager": "data.instruments",
    "HistoricalDataFetcher": "data.historical",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'data' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
