"""
🗂️ Pinned RESEARCH snapshot (staging) from the held, integrity-verified research panel.

Why it exists (13-14 Dec 2026): the canonical evaluator read the production snapshot, which only the
Kite daily refresh produces (~400 days: 2025-06-25..2026-12-11). The held official history (NSE
bhavcopy panels 2019-10..2025-10, verified and rename-bridged) never reached it, so the development
split (<= 2024-10-31) had zero sessions. This module turns that panel into a validated, content-addressed
snapshot in a STAGING store, pinned there, for research only.

Rules:
- staging only: a production snapshot root (logs/snapshots of the runtime) is refused;
- the reserved holdout is excluded at the source: no row dated on or after 2025-11-01 is written;
- prices are split/bonus BACK-ADJUSTED with the panel's own applied factors (pre-ex prices / F,
  volume x F); dividends are NOT adjusted (disclosed in the manifest);
- an entity's history is cut into separate series at an UNRESOLVED_ACTION, SUSPECT_UNEXPLAINED_MOVE or
  PREV_CLOSE_MISMATCH row: the earlier part becomes '<entity>~<n>', so an unexplained gap can never create a signal;
- every bar passes OHLC sanity (positive, low <= open/close <= high) or is quarantined and counted;
- the benchmark is NIFTY 50 from the held NSE index archive (file-name date authoritative);
- the manifest carries the panel's content hashes, the adjustment policy and the validation report.
Reads held archives only (D2: private research use of held NSE data; no download).
"""
from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path

HOLDOUT_START = "2025-11-01"
# PREV_CLOSE_MISMATCH: the official previous close disagrees with the last held close (often a resumption
# after a long suspension, possibly an unrecorded action) - a discontinuity, so the series is cut there too.
BREAK_STATUSES = frozenset({"UNRESOLVED_ACTION", "SUSPECT_UNEXPLAINED_MOVE", "PREV_CLOSE_MISMATCH"})
SERIES_RANK = {"EQ": 0, "BE": 1, "BZ": 2}


class StagingOnly(ValueError):
    pass


def _refuse_production(store_root: Path) -> None:
    root = Path(store_root).resolve()
    candidates = []
    try:
        from core.runtime_paths import logs_dir
        candidates.append((logs_dir() / "snapshots").resolve())
    except Exception:
        pass
    candidates.append(Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/snapshots").resolve())
    if root in candidates or any(str(root).startswith(str(c) + "/") for c in candidates):
        raise StagingOnly(f"refusing to write a research snapshot into a production store: {root}")


def _index_rows(index_dir: Path, first: str, last: str) -> tuple[list, int]:
    """NIFTY 50 daily bars from held NSE index files; the FILE NAME date is authoritative."""
    rows, skipped = [], 0
    for f in sorted(Path(index_dir).glob("*.csv")):
        s = f.stem
        if len(s) != 8 or not s.isdigit():
            continue
        try:
            d = date(int(s[4:]), int(s[2:4]), int(s[:2])).isoformat()
        except ValueError:
            continue
        if not (first <= d <= last):
            continue
        with open(f, newline="", encoding="latin-1") as fh:
            for r in csv.DictReader(fh):
                if str(r.get("Index Name", "")).strip().upper() != "NIFTY 50":
                    continue
                try:
                    o, h, l, c = (float(r[k]) for k in ("Open Index Value", "High Index Value",
                                                        "Low Index Value", "Closing Index Value"))
                except (KeyError, ValueError):
                    skipped += 1
                    break
                if min(o, h, l, c) > 0 and l <= min(o, c) and max(o, c) <= h:
                    rows.append(("NIFTY", d, o, h, l, c))
                else:
                    skipped += 1
                break
    return rows, skipped


def _segment_bounds(statuses: list) -> list:
    """(suffix, start, end) ranges of one entity's rows, cut at break statuses; the LAST (current)
    segment gets suffix 0, earlier ones 1, 2, ..."""
    cuts = [i for i, st in enumerate(statuses) if st in BREAK_STATUSES and i > 0]
    bounds = [0] + cuts + [len(statuses)]
    parts = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    n = len(parts)
    return [(n - 1 - k, a, b) for k, (a, b) in enumerate(parts)]


def _adjusted_rows(part, quality: dict):
    """Back-adjust one segment (pre-ex prices / F, volume x F) and sanity-check every bar."""
    f = part["factor"].fillna(1.0).astype(float).tolist()
    # cumulative factor of ex-dates strictly AFTER each row
    cum, after = [1.0] * len(f), 1.0
    for i in range(len(f) - 1, -1, -1):
        cum[i] = after
        if f[i] and f[i] > 0 and f[i] != 1.0:
            after *= f[i]
    out = []
    for (d, o, h, l, c, v, ser), k in zip(part[["date", "open", "high", "low", "close", "volume", "series"]]
                                          .itertuples(index=False, name=None), cum):
        o, h, l, c = (round(float(x) / k, 4) for x in (o, h, l, c))
        vol = 0 if v is None or (isinstance(v, float) and math.isnan(v)) else int(round(float(v) * k))
        if not (min(o, h, l, c) > 0 and l <= min(o, c) and max(o, c) <= h):
            quality["quarantined_bars"] += 1
            continue
        out.append((d.date().isoformat() if hasattr(d, "date") else str(d)[:10], o, h, l, c, vol, str(ser)))
    return out


def build(panel_dir, index_dir, store_root, *, activate: bool = True) -> dict:
    import pyarrow.parquet as pq
    from research.intelligence.data.snapshot_store import SnapshotStore

    panel_dir, store_root = Path(panel_dir), Path(store_root)
    _refuse_production(store_root)
    integ = json.loads((panel_dir / "integrity.json").read_text())
    if str(integ.get("reserve_boundary")) != HOLDOUT_START:
        raise ValueError("panel reserve boundary is not the registered holdout start")
    bars = pq.read_table(panel_dir / "bars.parquet",
                         columns=["date", "symbol", "series", "open", "high", "low", "close", "volume",
                                  "ordinary", "entity"]).to_pandas()
    rets = pq.read_table(panel_dir / "returns.parquet", columns=["date", "symbol", "factor", "status"]).to_pandas()
    bars = bars[bars["ordinary"]].merge(rets, on=["date", "symbol"], how="left")
    del rets
    bars = bars[bars["date"] < HOLDOUT_START]
    bars["_rank"] = bars["series"].map(SERIES_RANK).fillna(9)
    bars = bars.sort_values(["entity", "date", "_rank"]).drop_duplicates(["entity", "date"])
    quality = {"quarantined_bars": 0, "segments_cut": 0, "entities": int(bars["entity"].nunique()),
               "input_bars": int(len(bars))}

    bars = bars.reset_index(drop=True)
    positions = bars.groupby("entity", sort=False).indices          # entity -> row positions
    status = bars["status"].tolist()

    def series():
        names = {}                                                    # name -> positions (no copies)
        for ent, idx in positions.items():
            for k, a, b in _segment_bounds([status[i] for i in idx]):
                if k:
                    quality["segments_cut"] += 1
                names[f"{ent}~{k}" if k else str(ent)] = idx[a:b]
        for name in sorted(names):
            rows = _adjusted_rows(bars.iloc[names[name]], quality)
            if rows:
                yield name, rows

    first = bars["date"].min().date().isoformat()
    last = bars["date"].max().date().isoformat()
    index_rows, index_skipped = _index_rows(Path(index_dir), "2019-01-01", last)
    store = SnapshotStore(store_root)
    extra = {
        "source": "research_panel",
        "purpose": "STAGING research snapshot (pinned in staging only; not for production activation)",
        "panel": panel_dir.name, "panel_content_sha256": integ.get("content_sha256"),
        "panel_first": integ.get("first"), "panel_last": integ.get("last"),
        "holdout_excluded_from": HOLDOUT_START,
        "adjustment": "split/bonus back-adjusted with the panel's applied factors; dividends NOT adjusted",
        "series_breaks": sorted(BREAK_STATUSES),
        "has_universe_history": True,
        "survivorship": "full traded ordinary universe on each date, incl. later-delisted names",
        "benchmark": "NIFTY 50 (held NSE index archive)",
    }
    sid = store.commit_snapshot_streaming(series(), index_rows=index_rows, extra_manifest=extra)
    ok, fails = store.verify_snapshot(sid)
    report = {"snapshot_id": sid, "verified": ok, "verify_failures": fails, "first": first, "last": last,
              "index_bars": len(index_rows), "index_files_skipped": index_skipped, **quality,
              "store_root": str(store_root)}
    if ok and activate:
        store.activate_snapshot(sid, actor="research", reason="pinned staging research snapshot")
        report["activated_in_staging"] = True
    return report


def validate(store_root, snapshot_id: str) -> dict:
    """Post-build checks on the committed snapshot: coverage, residual gaps, benchmark alignment."""
    from research.intelligence.data.snapshot import Snapshot
    snap = Snapshot(Path(store_root) / snapshot_id)
    dates = sorted(snap._by_date)
    years: dict = {}
    for d in dates:
        y = years.setdefault(d[:4], {"sessions": 0, "max_symbols": 0})
        y["sessions"] += 1
        y["max_symbols"] = max(y["max_symbols"], len(snap._by_date[d]))
    big_gaps = 0
    for ser in snap._series.values():
        c = ser.c
        for i in range(1, len(c)):
            if c[i - 1] > 0 and abs(c[i] / c[i - 1] - 1) > 0.5:
                big_gaps += 1
    bench = {b.date for b in snap.benchmark("9999-12-31")}
    missing_bench = [d for d in dates if d not in bench]
    return {"sessions": len(dates), "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
            "symbols": len(snap._series), "per_year": years,
            "residual_close_moves_over_50pct": big_gaps,
            "sessions_without_benchmark": len(missing_bench), "first_missing_benchmark": missing_bench[:5],
            "rows_on_or_after_holdout": sum(1 for d in dates if d >= HOLDOUT_START)}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Build a pinned STAGING research snapshot from a held research panel")
    ap.add_argument("--panel", required=True)
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--store-root", required=True)
    ap.add_argument("--no-activate", action="store_true")
    a = ap.parse_args(argv)
    rep = build(a.panel, a.index_dir, a.store_root, activate=not a.no_activate)
    print(json.dumps(rep, indent=1, default=str), flush=True)
    if rep.get("verified"):
        print(json.dumps(validate(a.store_root, rep["snapshot_id"]), indent=1, default=str), flush=True)
    return 0 if rep.get("verified") else 1


if __name__ == "__main__":
    raise SystemExit(main())
