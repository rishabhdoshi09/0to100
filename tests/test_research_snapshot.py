"""Staging research snapshot (14 Dec 2026): held research panel -> pinned, validated snapshot.

Synthetic panel only (labelled synthetic). Covers: the streaming committer is byte- and
id-identical to commit_snapshot; the snapshot reader carries volume (volume rules were refused on
every snapshot before); split/bonus back-adjustment; series cut at unexplained moves; the holdout is
never written; production roots are refused; the result verifies and is pinned in staging only.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from research.intelligence.data import research_snapshot as RS
from research.intelligence.data.snapshot import Snapshot
from research.intelligence.data.snapshot_store import SnapshotStore


def _rows():
    return [("AAA", "2024-01-02", 10.0, 11.0, 9.5, 10.5, 1000, "EQ"),
            ("AAA", "2024-01-03", 10.5, 12.0, 10.0, 11.5, 1200, "EQ"),
            ("BBB", "2024-01-02", 50.0, 51.0, 49.0, 50.5, 300, "BE"),
            ("BBB", "2024-01-03", 50.5, 52.0, 50.0, 51.0, 0, "BE")]


def test_streaming_commit_is_identical_to_commit_snapshot(tmp_path):
    a, b = SnapshotStore(tmp_path / "a"), SnapshotStore(tmp_path / "b")
    idx = [("NIFTY", "2024-01-02", 1.0, 2.0, 0.5, 1.5), ("NIFTY", "2024-01-03", 1.5, 2.0, 1.0, 1.8)]
    sid_a = a.commit_snapshot(_rows(), index_rows=idx, extra_manifest={"source": "t"})
    grouped = [("AAA", [r[1:] for r in _rows() if r[0] == "AAA"]), ("BBB", [r[1:] for r in _rows() if r[0] == "BBB"])]
    sid_b = b.commit_snapshot_streaming(grouped, index_rows=idx, extra_manifest={"source": "t"})
    assert sid_a == sid_b
    for f in ("bars_equity.csv", "index_daily.csv", "manifest.json"):
        assert (a.root / sid_a / f).read_bytes() == (b.root / sid_b / f).read_bytes()
    assert b.verify_snapshot(sid_b) == (True, [])


def test_streaming_commit_refuses_out_of_order_input(tmp_path):
    st = SnapshotStore(tmp_path)
    with pytest.raises(ValueError, match="out of order"):
        st.commit_snapshot_streaming([("BBB", []), ("AAA", [])])
    with pytest.raises(ValueError, match="dates out of order"):
        st.commit_snapshot_streaming([("AAA", [("2024-01-03", 1, 1, 1, 1, 0, "EQ"), ("2024-01-02", 1, 1, 1, 1, 0, "EQ")])])


def test_snapshot_reader_carries_volume_and_reads_point_in_time(tmp_path):
    st = SnapshotStore(tmp_path)
    sid = st.commit_snapshot(_rows())
    snap = Snapshot(tmp_path / sid)
    bars = snap.bars("AAA", "2024-01-02")
    assert [b.date for b in bars] == ["2024-01-02"] and bars[0].volume == 1000
    assert snap.bars("BBB", "2024-12-31")[-1].volume == 0
    assert snap.universe("2024-01-03") == ["AAA", "BBB"] and snap.symbols() == ["AAA", "BBB"]
    assert snap.bars("ZZZ", "2024-12-31") == []


# ── the builder on a synthetic panel ─────────────────────────────────────────────────────────────

def _panel(tmp_path):
    days = pd.bdate_range("2025-09-01", "2025-11-07")
    rows, rets = [], []
    for ent, path in (("SPLITCO", "split"), ("ODDCO", "break"), ("PLAIN", "plain")):
        price = 100.0
        for i, d in enumerate(days):
            factor, status = 1.0, ("FIRST_OBSERVATION" if i == 0 else "OK")
            if path == "split" and i == 20:
                price /= 2.0; factor = 2.0                        # 1:1 bonus, ex-date
            if path == "break" and i == 25:
                price *= 3.0; status = "SUSPECT_UNEXPLAINED_MOVE"
            o, c = price, price * 1.001
            rows.append({"date": d, "symbol": ent, "series": "EQ", "open": o, "high": c * 1.01, "low": o * 0.99,
                         "close": c, "volume": 1000.0, "ordinary": True, "entity": ent})
            rets.append({"date": d, "symbol": ent, "factor": factor, "status": status})
            price = c
    pdir = tmp_path / "panel"; pdir.mkdir()
    pd.DataFrame(rows).to_parquet(pdir / "bars.parquet")
    pd.DataFrame(rets).to_parquet(pdir / "returns.parquet")
    (pdir / "integrity.json").write_text(json.dumps({"reserve_boundary": "2025-11-01", "first": "2025-09-01",
                                                     "last": "2025-11-07", "content_sha256": {"bars.parquet": "x"}}))
    idir = tmp_path / "indices"; idir.mkdir()
    for d in days:
        if d.strftime("%Y-%m-%d") < "2025-11-01":
            (idir / d.strftime("%d%m%Y.csv")).write_text(
                "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value\n"
                f"Nifty 50,{d:%d-%m-%Y},100,101,99,100.5\n")
    return pdir, idir


def test_builder_adjusts_cuts_and_excludes_the_holdout(tmp_path):
    pdir, idir = _panel(tmp_path)
    rep = RS.build(pdir, idir, tmp_path / "staging")
    assert rep["verified"] and rep["activated_in_staging"]
    assert rep["last"] < "2025-11-01"                                     # holdout never written
    store = SnapshotStore(tmp_path / "staging")
    assert store.get_active_snapshot() == rep["snapshot_id"]
    snap = Snapshot(tmp_path / "staging" / rep["snapshot_id"])
    split = snap.bars("SPLITCO", "2025-12-31")
    # back-adjusted: no phantom halving across the ex-date
    assert all(abs(b.close / a.close - 1) < 0.01 for a, b in zip(split, split[1:]))
    # the unexplained move cuts the series: earlier part is its own symbol, no 3x jump inside one series
    assert "ODDCO~1" in snap.symbols() and "ODDCO" in snap.symbols()
    for sym in ("ODDCO", "ODDCO~1"):
        s = snap.bars(sym, "2025-12-31")
        assert all(abs(b.close / a.close - 1) < 0.01 for a, b in zip(s, s[1:]))
    assert all(b.date < "2025-11-01" for sym in snap.symbols() for b in snap.bars(sym, "2099-01-01"))
    assert snap.bars("PLAIN", "2025-12-31")[0].volume == 1000
    assert snap.benchmark("2025-12-31") and snap.manifest["holdout_excluded_from"] == "2025-11-01"
    v = RS.validate(tmp_path / "staging", rep["snapshot_id"])
    assert v["rows_on_or_after_holdout"] == 0 and v["residual_close_moves_over_50pct"] == 0
    assert v["sessions_without_benchmark"] == 0


def test_builder_refuses_a_production_store(tmp_path, monkeypatch):
    pdir, idir = _panel(tmp_path)
    import core.runtime_paths as RP
    monkeypatch.setattr(RP, "logs_dir", lambda: tmp_path / "prodlogs")
    with pytest.raises(RS.StagingOnly):
        RS.build(pdir, idir, tmp_path / "prodlogs" / "snapshots")
