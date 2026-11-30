"""D4 rename bridging: only exact, verifiable renames; never invented terminal values."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research.panel import bridge as br

D = pd.bdate_range("2015-01-01", periods=10)


def _bars(rows, fillers=True):
    """``fillers``: 200 continuing names with moving prices on every day, so NSE-style
    adjacency (PREV_CLOSE chain across >= 200 continuing names) is genuinely proven."""
    if fillers:
        last = max(r[3] for r in rows)
        rows = list(rows) + [(f"F{i:03d}", None, 0, last, [50.0 + k for k in range(last + 1)], 49.0)
                             for i in range(200)]
    out = []
    for sym, isin, i0, i1, closes, prev0 in rows:
        for k, i in enumerate(range(i0, i1 + 1)):
            c = closes[k]
            pc = prev0 if k == 0 else closes[k - 1]
            out.append({"date": D[i], "symbol": sym, "series": "EQ", "isin": isin, "prev_close": pc,
                        "open": c, "high": c, "low": c, "close": c, "volume": 1, "turnover_lacs": 500.0})
    return pd.DataFrame(out)


def _returns(bars):
    b = bars.sort_values(["symbol", "date"]).copy()
    b["last"] = b.groupby("symbol")["close"].shift(1)
    first = b["last"].isna()
    return pd.DataFrame({"date": b["date"], "symbol": b["symbol"],
                         "ret": np.where(first, np.nan, b["close"] / b["last"] - 1),
                         "gap_ret": np.where(first, np.nan, b["open"] / b["last"] - 1),
                         "intraday": 0.0, "factor": 1.0, "dividend": 0.0,
                         "span": np.where(first, np.nan, 1.0),
                         "status": np.where(first, "FIRST_OBSERVATION", "OK")}).reset_index(drop=True)


NOACT = {"factors": pd.DataFrame(columns=["symbol", "ex_date", "factor", "mapping"]),
         "dividends": pd.DataFrame(columns=["symbol", "ex_date", "amount", "mapping"]),
         "unresolved": pd.DataFrame(columns=["symbol", "ex_date", "mapping"])}


def test_exact_rename_is_bridged_and_chained_entities_follow():
    bars = _bars([("OLD", "INE001A01011", 0, 2, [100, 101, 102], 99),
                  ("MID", "INE001A01011", 3, 4, [104, 105], 102),       # PREV_CLOSE chains to OLD's close
                  ("NEW", "INE001A01011", 5, 7, [106, 107, 108], 105),
                  ("KEEP", "INE009Z01011", 0, 7, [50] * 8, 50)])
    b, r, ren, term = br.bridge_frames(bars, _returns(bars), NOACT)
    assert list(ren["verdict"]) == ["BRIDGED", "BRIDGED"]
    row = r[(r.symbol == "MID") & (r.date == D[3])].iloc[0]
    assert row["status"] == "RENAME_BRIDGED" and row["ret"] == pytest.approx(104 / 102 - 1)
    assert set(b.loc[b.symbol.isin(["OLD", "MID", "NEW"]), "entity"]) == {"OLD"}
    assert set(b.loc[b.symbol == "KEEP", "entity"]) == {"KEEP"}
    assert term.empty                                   # nothing ends without a successor


def test_rename_on_an_action_day_is_not_bridged():
    bars = _bars([("OLD", "INE001A01011", 0, 2, [100, 101, 102], 99),
                  ("NEW", "INE001A01011", 3, 5, [51, 52, 53], 102)])
    acts = dict(NOACT, factors=pd.DataFrame({"symbol": ["NEW"], "ex_date": [D[3]], "factor": [2.0],
                                             "mapping": ["BACKWARD"]}))
    _, r, ren, term = br.bridge_frames(bars, _returns(bars), acts)
    assert ren["verdict"].tolist() == ["RENAME_ACTION_CONFLICT"]
    assert r[(r.symbol == "NEW") & (r.date == D[3])]["status"].iloc[0] == "FIRST_OBSERVATION"
    assert term["symbol"].tolist() == ["OLD"] and term["terminal_value"].tolist() == ["UNKNOWN"]


def test_non_adjacent_or_unchained_or_suspect_renames_are_refused():
    gap = _bars([("A", "INE001A01011", 0, 1, [100, 101], 99), ("B", "INE001A01011", 4, 5, [101, 102], 101),
                 ("KEEP", "INE009Z01011", 0, 7, [50] * 8, 50)])
    assert br.find_renames(gap, NOACT)["verdict"].tolist() == ["SAME_ISIN_NONADJACENT"]
    unchained = _bars([("A", "INE001A01011", 0, 1, [100, 101], 99), ("B", "INE001A01011", 2, 3, [80, 81], 95)])
    assert br.find_renames(unchained, NOACT)["verdict"].tolist() == ["PREV_CLOSE_DOES_NOT_CHAIN"]
    jump = _bars([("A", "INE001A01011", 0, 1, [100, 101], 99), ("B", "INE001A01011", 2, 3, [200, 201], 101)])
    assert br.find_renames(jump, NOACT)["verdict"].tolist() == ["SUSPECT_UNEXPLAINED_MOVE"]


def test_two_successors_are_ambiguous():
    bars = _bars([("A", "INE001A01011", 0, 2, [100, 101, 102], 99),
                  ("B", "INE001A01011", 3, 4, [103, 104], 102), ("C", "INE001A01011", 3, 4, [103, 104], 102)])
    assert set(br.find_renames(bars, NOACT)["verdict"]) == {"AMBIGUOUS_SUCCESSION"}


def test_delisted_series_gets_no_assumed_proceeds():
    bars = _bars([("GONE", "INE002B01011", 0, 3, [10, 11, 12, 13], 10), ("KEEP", "INE009Z01011", 0, 7, [50] * 8, 50)])
    _, r, _, term = br.bridge_frames(bars, _returns(bars), NOACT)
    t = term.set_index("symbol").loc["GONE"]
    assert t["terminal_value"] == "UNKNOWN" and t["last_close"] == 13
    assert r[r.symbol == "GONE"]["ret"].notna().sum() == 3      # no invented exit return


def _write_parent(tmp_path, bars):
    p = tmp_path / "parent"
    p.mkdir()
    bars.to_parquet(p / "bars.parquet", index=False)
    _returns(bars).to_parquet(p / "returns.parquet", index=False)
    for k, f in NOACT.items():
        f.to_parquet(p / f"actions_{k}.parquet", index=False)
    integ = {"panel_sha256": "x", "builder_sha256": "y", "first": "2015-01-01", "last": "2015-01-12",
             "reserve_boundary": "2025-11-01",
             "content_sha256": {n: br._sha(p / n) for n in br.PANEL_FILES}}
    (p / "integrity.json").write_text(json.dumps(integ))
    return p


def test_build_is_write_once_verifies_parent_and_preserves_every_other_row(tmp_path):
    bars = _bars([("OLD", "INE001A01011", 0, 2, [100, 101, 102], 99), ("NEW", "INE001A01011", 3, 7, [103] * 5, 102)])
    parent = _write_parent(tmp_path, bars)
    rep = br.build(parent, tmp_path / "child")
    assert rep["unchanged_rows_verified"] is True and rep["renames"] == {"BRIDGED": 1}
    assert rep["parent"]["content_sha256"]["bars.parquet"] == br._sha(parent / "bars.parquet")
    with pytest.raises(FileExistsError):
        br.build(parent, tmp_path / "child")
    (parent / "returns.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        br.build(parent, tmp_path / "child2")


def test_parent_without_recorded_hashes_needs_explicit_opt_in(tmp_path):
    bars = _bars([("OLD", "INE001A01011", 0, 2, [100, 101, 102], 99), ("NEW", "INE001A01011", 3, 7, [103] * 5, 102)])
    parent = _write_parent(tmp_path, bars)
    integ = json.loads((parent / "integrity.json").read_text())
    integ.pop("content_sha256")
    (parent / "integrity.json").write_text(json.dumps(integ))
    with pytest.raises(ValueError):
        br.build(parent, tmp_path / "c1")
    rep = br.build(parent, tmp_path / "c2", allow_unrecorded=True)
    assert rep["parent"]["content_hash_recorded_at_build"] is False
    assert rep["parent"]["content_sha256"]["bars.parquet"] == br._sha(parent / "bars.parquet")


def test_successor_whose_first_row_lacks_the_isin_is_still_bridged_at_its_first_row():
    # TATAGLOBAL -> TATACONSUM, 27 Feb 2020: the new ticker's first row has no ISIN yet.
    bars = _bars([("OLD", "INE001A01011", 0, 2, [100, 101, 102], 99), ("NEW", "INE001A01011", 3, 6, [103, 104, 105, 106], 102),
                  ("KEEP", "INE009Z01011", 0, 7, [50] * 8, 50)])
    bars.loc[(bars.symbol == "NEW") & (bars.date == D[3]), "isin"] = None
    b, r, ren, _ = br.bridge_frames(bars, _returns(bars), NOACT)
    row = ren.iloc[0]
    assert row["verdict"] == "BRIDGED" and row["new_first"] == D[3] and row["new_isin_lag_sessions"] == 1
    assert r[(r.symbol == "NEW") & (r.date == D[3])]["status"].iloc[0] == "RENAME_BRIDGED"
    assert b.loc[(b.symbol == "NEW") & (b.date == D[3]), "isin"].isna().all()      # never filled in


def test_isin_that_arrives_too_late_is_not_used(monkeypatch):
    monkeypatch.setattr(br, "ISIN_LAG_MAX", 5)
    bars = _bars([("OLD", "INE001A01011", 0, 1, [100, 101], 99), ("NEW", "INE001A01011", 2, 9, [102] * 8, 101)])
    bars = pd.concat([bars, _bars([("KEEP", "INE009Z01011", 0, 9, [50] * 10, 50)], fillers=False)])
    bars.loc[(bars.symbol == "NEW") & (bars.date < D[8]), "isin"] = None            # ISIN only after 6 sessions
    assert br.find_renames(bars, NOACT).empty
    assert br.ISIN_LAG_MAX == 5


# ---------------------------------------------------------------- review QT-C5 (cycle 5)
def test_missing_archive_cannot_be_bridged_as_one_session():
    """QT-C5-03: positions in surviving archive dates are not session adjacency."""
    from research.panel.fullpanel import verify_adjacency

    isin = "INE001A01011"
    rows = [("OLD", isin, 0, 0, [100], 99), ("NEW", isin, 2, 2, [101], 100)]
    rows += [(f"K{i}", None, 0, 2, [50, 51, 52], 49) for i in range(200)]
    bars = _bars(rows, fillers=False)
    bars = bars[bars.date != D[1]].copy()
    assert not verify_adjacency(bars)["adjacent"].iloc[0]
    assert not br.find_renames(bars, NOACT)["verdict"].eq("BRIDGED").any()


def test_parent_verification_rejects_replaced_action_table(tmp_path):
    """QT-C5-06: every recorded parent artifact is checked, action tables included."""
    parent = _write_parent(tmp_path, _bars([("A", "INE001A01011", 0, 1, [100, 101], 99)]))
    action = parent / "actions_dividends.parquet"
    pd.DataFrame({"symbol": ["A"], "ex_date": [D[1]], "amount": [1.0], "mapping": ["BACKWARD"]}).to_parquet(action, index=False)
    obj = json.loads((parent / "integrity.json").read_text())
    obj["content_sha256"][action.name] = br._sha(action)
    (parent / "integrity.json").write_text(json.dumps(obj))
    NOACT["dividends"].to_parquet(action, index=False)
    with pytest.raises(ValueError, match="actions_dividends"):
        br.verify_parent(parent)


def test_bridge_accepts_parent_datetime64_dates():
    """QT-C5-12 (did not reproduce): kept as a regression on the builder's date dtype."""
    isin = "INE001A01011"
    bars = _bars([("OLD", isin, 0, 0, [100], 99), ("NEW", isin, 1, 1, [101], 100)])
    bars["date"] = bars["date"].astype("datetime64[ns]")
    assert br.find_renames(bars, NOACT)["verdict"].tolist() == ["BRIDGED"]
