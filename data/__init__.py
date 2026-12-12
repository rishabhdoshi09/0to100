"""Market data layer.

The package exports are loaded lazily: ``import data`` (which every
``from data import x`` performs first) must stay cheap, because the egress guard
(``data.egress_guard``) is imported at start-up by every QuantTerm Python process
and every child interpreter (``data/_egress_site/sitecustomize.py``).
"""
from __future__ import annotations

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
