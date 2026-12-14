"""
📖 Snapshot — read-only, point-in-time accessor over one committed snapshot.

Loads the immutable CSVs once and answers PIT queries. It NEVER returns a bar dated after the
`through` date, never reaches the network, never fabricates data. Bars are returned as
`strategy_runtime.Bar` so the adapters consume them directly.
"""
from __future__ import annotations

import json
import sys
from array import array
from bisect import bisect_right
from pathlib import Path

from research.intelligence.strategy_runtime import Bar


class _Series:
    """One symbol's bars, compact: interned dates plus typed arrays (a few dozen bytes a bar)."""
    __slots__ = ("dates", "o", "h", "l", "c", "v")

    def __init__(self):
        self.dates: list = []
        self.o, self.h, self.l, self.c, self.v = (array("d") for _ in range(5))

    def append(self, d, o, h, l, c, v):
        self.dates.append(d)
        self.o.append(o); self.h.append(h); self.l.append(l); self.c.append(c); self.v.append(v)

    def sort(self):
        if all(self.dates[i] < self.dates[i + 1] for i in range(len(self.dates) - 1)):
            return
        order = sorted(range(len(self.dates)), key=self.dates.__getitem__)
        self.dates = [self.dates[i] for i in order]
        for f in ("o", "h", "l", "c", "v"):
            col = getattr(self, f)
            setattr(self, f, array("d", (col[i] for i in order)))

    def bars(self, k: int) -> list:
        d, o, h, l, c, v = self.dates, self.o, self.h, self.l, self.c, self.v
        return [Bar(d[i], o[i], h[i], l[i], c[i], None if v[i] != v[i] else v[i]) for i in range(k)]


class Snapshot:
    def __init__(self, sdir):
        self.dir = Path(sdir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.snapshot_id = self.manifest["snapshot_id"]
        # Compact, point-in-time storage: per symbol, dates + typed arrays (sorted by date), and a
        # date -> symbols index for universe(). Volume is carried into every Bar (absent -> None).
        self._series: dict[str, _Series] = {}
        self._by_date: dict[str, list] = {}
        intern = sys.intern
        for sym, d, o, h, l, c, v, _series in _rows(self.dir / "bars_equity.csv", 8):
            sym, d = intern(sym), intern(d)
            ser = self._series.get(sym)
            if ser is None:
                ser = self._series[sym] = _Series()
            ser.append(d, float(o), float(h), float(l), float(c), _num(v))
            self._by_date.setdefault(d, []).append(sym)
        for ser in self._series.values():
            ser.sort()
        self._bench_rows = sorted(
            ((n, d, float(o), float(h), float(l), float(c))
             for n, d, o, h, l, c in _rows(self.dir / "index_daily.csv", 6)),
            key=lambda r: r[1])

    # ── point-in-time reads ──────────────────────────────────────────────────────
    def bars(self, symbol: str, through: str, adjustment: str = "raw") -> list:
        ser = self._series.get(symbol.upper())
        if ser is None:
            return []
        return ser.bars(bisect_right(ser.dates, through))            # never past `through`

    def symbols(self) -> list:
        return sorted(self._series)

    def universe(self, on_date: str) -> list:
        """Symbols that actually trade ON `on_date` (point-in-time — no future members)."""
        return sorted(self._by_date.get(on_date, ()))

    def benchmark(self, through: str, name: str | None = None) -> list:
        return [Bar(r[1], r[2], r[3], r[4], r[5]) for r in self._bench_rows
                if r[1] <= through and (name is None or r[0] == name)]

    def has_benchmark(self) -> bool:
        return bool(self._bench_rows)

    def latest_available_date(self) -> str | None:
        return self.manifest.get("last_trading_date")

    def health(self) -> dict:
        return {"has_prices": bool(self._series),
                "has_benchmark": self.has_benchmark(),
                "instrument_count": self.manifest.get("instrument_count", 0),
                "last_trading_date": self.latest_available_date(),
                "date_range": self.manifest.get("date_range"),
                **{k: self.manifest.get(k) for k in
                   ("has_universe_history", "adjustment_consistent",
                    "corporate_action_coverage", "missing_session_rate",
                    "validation_errors", "freshness_days") if k in self.manifest}}

    def coverage_for(self, spec) -> dict:
        """What this snapshot can offer a strategy (used by data-aware registry readiness)."""
        from research.intelligence import strategy_runtime as RT
        cross = RT.is_cross_sectional(spec)
        return {"runtime_supported": RT.is_supported(spec),
                "has_benchmark": self.has_benchmark(),
                "cross_sectional": cross,
                "instrument_count": self.manifest.get("instrument_count", 0)}


def _rows(path: Path, width: int):
    """Stream a snapshot CSV (header skipped) as tuples of `width` strings."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            line = line.rstrip("\n")
            if line:
                parts = line.split(",")
                if len(parts) == width:
                    yield parts


def _num(v: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x
