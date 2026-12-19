"""One cached daily panel (open, high, low, close, volume) built from the held Upstox store, plus index context.

The cache is rebuilt only when the store manifest changes (size and mtime), so a research run on the Mac reads
five parquet files instead of 2,800 compressed responses. Bars that two responses disagree on are dropped.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research.alpha_lab import RESERVE_START

FIELDS = ("open", "high", "low", "close", "volume")


def equity_root() -> Path:
    return Path(os.environ.get("QT_UPSTOX_EQUITY_ROOT") or os.environ.get("QT_UPSTOX_BULK_ROOT") or "/root/qt_upstox")


def context_root() -> Path:
    return Path(os.environ.get("QT_UPSTOX_CONTEXT_ROOT") or str(equity_root()) + "_ctx")


def intraday_root() -> Path:
    return Path(os.environ.get("QT_UPSTOX_INTRADAY_ROOT") or str(equity_root()) + "_intraday")


def cache_dir() -> Path:
    return Path(os.environ.get("QT_ALPHA_LAB_ROOT") or str(equity_root()) + "_alpha") / "panel"


def _stamp(root: Path) -> dict:
    m = root / "manifest.jsonl"
    st = m.stat()
    return {"manifest_bytes": st.st_size, "manifest_mtime_ns": st.st_mtime_ns}


def _series(root: Path, unit: str, interval: int, field: str = "date") -> dict[str, dict[str, tuple]]:
    """instrument_key -> {date or timestamp: (o, h, l, c, v)} from OK windows; disagreeing bars are removed."""
    from data.upstox_client import candles_to_rows
    out: dict[str, dict[str, tuple]] = {}
    bad: dict[str, set] = {}
    with open(root / "manifest.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "OK" or r.get("unit") != unit or r.get("interval") != interval:
                continue
            raw = json.loads(gzip.decompress((root / "raw" / f"{r['raw_sha256']}.json.gz").read_bytes()))
            rows, _ = candles_to_rows((raw.get("data") or {}).get("candles") or [])
            held = out.setdefault(r["instrument_key"], {})
            for row in rows:
                k = str(row[field])[:10] if field == "date" else str(row[field])
                v = (row["open"], row["high"], row["low"], row["close"], row["volume"])
                if k in held and held[k] != v:
                    bad.setdefault(r["instrument_key"], set()).add(k)
                held[k] = v
    for key, ks in bad.items():
        for k in ks:
            out[key].pop(k, None)
    return out


def _frames(series: dict[str, dict[str, tuple]]) -> dict[str, pd.DataFrame]:
    frames = {}
    for i, f in enumerate(FIELDS):
        df = pd.DataFrame({k: pd.Series({d: v[i] for d, v in s.items()}, dtype=float) for k, s in series.items() if s})
        df.index = pd.to_datetime(df.index)
        frames[f] = df.sort_index()
    return frames


def build(root: Path | None = None, out: Path | None = None, *, force: bool = False) -> dict:
    root, out = root or equity_root(), out or cache_dir()
    meta_path = out / "meta.json"
    stamp = _stamp(root)
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in stamp.items()):
            return meta
    frames = _frames(_series(root, "days", 1))
    out.mkdir(parents=True, exist_ok=True)
    last = pd.Timestamp(RESERVE_START) - pd.Timedelta(days=1)
    for f, df in frames.items():
        df[df.index <= last].astype("float32" if f != "volume" else "float64").to_parquet(out / f"{f}.parquet")
    c = frames["close"]
    meta = dict(stamp, symbols=int(c.shape[1]), sessions=int(c.shape[0]), first=str(c.index[0])[:10], last=str(c.index[-1])[:10])
    names = root / "universe.json"
    if names.exists():
        u = json.loads(names.read_text())
        sym = {r["instrument_key"]: r.get("trading_symbol") for r in u.get("live", []) + u.get("suspended", [])}
        susp = sorted(r["instrument_key"] for r in u.get("suspended", []))
        (out / "symbols.json").write_text(json.dumps({"symbol": sym, "suspended": susp}))
        meta["suspended_listed"] = len(susp)
        meta["suspended_served"] = int(sum(1 for k in susp if k in c.columns))
    meta_path.write_text(json.dumps(meta))
    return meta


def load(end: str | None = None, start: str | None = None) -> dict[str, pd.DataFrame]:
    """Wide frames (sessions x instrument_key). Never returns a row at or after the reserved holdout."""
    build()
    limit = pd.Timestamp(RESERVE_START) - pd.Timedelta(days=1)
    hi = min(pd.Timestamp(end), limit) if end else limit
    out = {}
    for f in FIELDS:
        df = pd.read_parquet(cache_dir() / f"{f}.parquet")
        df = df[df.index <= hi]
        out[f] = df[df.index >= pd.Timestamp(start)] if start else df
    return out


def symbols() -> dict:
    p = cache_dir() / "symbols.json"
    return json.loads(p.read_text()) if p.exists() else {"symbol": {}, "suspended": []}


def context(end: str | None = None) -> dict[str, pd.DataFrame]:
    """Daily index context (close and range) by index name, from the separate context store. Empty if not acquired."""
    root = context_root()
    if not (root / "manifest.jsonl").exists():
        return {}
    out = context_root() / "cache"
    stamp = _stamp(root)
    meta_path = out / "meta.json"
    if not (meta_path.exists() and all(json.loads(meta_path.read_text()).get(k) == v for k, v in stamp.items())):
        frames = _frames(_series(root, "days", 1))
        out.mkdir(parents=True, exist_ok=True)
        for f, df in frames.items():
            df.columns = [c.split("|", 1)[1] for c in df.columns]
            df.to_parquet(out / f"{f}.parquet")
        meta_path.write_text(json.dumps(stamp))
    limit = pd.Timestamp(RESERVE_START) - pd.Timedelta(days=1)
    hi = min(pd.Timestamp(end), limit) if end else limit
    res = {}
    for f in ("open", "high", "low", "close"):
        df = pd.read_parquet(out / f"{f}.parquet")
        res[f] = df[df.index <= hi]
    return res


def clean(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Derived fields used everywhere, all point in time: returns, gaps, turnover, and a corporate-action mask.

    A one-day move beyond 45% is treated as a suspected unadjusted corporate action or a bad bar (price bands
    cap ordinary names at 20%): that day's return is unknown (NaN), never zero. The rule looks at no later bar."""
    o, h, low, c, v = (frames[f] for f in FIELDS)
    prev = c.ffill(limit=5).shift(1)
    ret = c / prev - 1
    ca = ret.abs() > 0.45
    ret = ret.mask(ca)
    gap = (o / prev - 1).mask(ca)
    intra = (c / o - 1)
    tv = c * v
    return {"open": o, "high": h, "low": low, "close": c, "volume": v, "ret": ret, "gap": gap, "intra": intra,
            "turnover": tv, "ca": ca, "prev_close": prev,
            "tr": np.maximum(h - low, np.maximum((h - prev).abs(), (low - prev).abs())) / prev}


if __name__ == "__main__":
    print(json.dumps(build(force=True)))
