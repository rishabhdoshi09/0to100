"""v6 forward lanes (18 Dec 2026): delivery on DalalOS (lagged one session), the native delivery expression, and the
published NSE momentum score; frozen before any outcome; no authority."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research.native_discovery import primitives as PR
from research.native_discovery import search as SR
from research.prospective import shadow_research_v6 as V
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze

N = 40
ISINS = [f"INE{i:03d}A01011" for i in range(N)]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(V, "code_sha256", lambda: "6" * 64)


def _wide(rows=300, deliv_names=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-10-01", periods=rows)
    ret = pd.DataFrame(rng.normal(0.0004, 0.02, (rows, N)), index=idx, columns=ISINS)
    gap = pd.DataFrame(rng.normal(0, 0.005, (rows, N)), index=idx, columns=ISINS)
    vol = pd.DataFrame(rng.lognormal(12, 0.4, (rows, N)), index=idx, columns=ISINS)
    dl = pd.DataFrame(rng.uniform(20, 70, (rows, N)), index=idx, columns=ISINS)
    dl.iloc[:, deliv_names:] = np.nan
    return {"ret": ret, "gap_ret": gap, "intraday": ret - gap, "volume": vol, "deliv_pct": dl}


def test_the_frozen_lanes_and_no_authority():
    assert set(V.SPEC["lanes"]) == {"D1_delivery_long", "X1_gp_delivery_avoid", "M1_nse_momentum_score_long"}
    assert V.SPEC["schema"].endswith("/6") and V.SPEC["first_session"] == "2026-12-18"
    assert V.SPEC["lanes"]["D1_delivery_long"]["definition_hash"] == "729bcb72ad6057ea"
    assert SR.parse(V.SPEC["lanes"]["X1_gp_delivery_avoid"]["expr"])                   # round-trips the grammar
    assert all(l.get("input_lag_sessions") == 1 for l in V.SPEC["lanes"].values() if l["universe"] == "delivery")
    assert V.SPEC["authority"].startswith("none")


def test_all_three_lanes_predict_on_their_own_universes(tmp_path, monkeypatch):
    wide = _wide()
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins, sym=None: wide)
    c = _collector(tmp_path)
    _freeze(c, "2026-12-18")
    rep = V.run(c, tmp_path / "v6", now=EVENING("2026-12-18"))
    assert rep["statuses"]["2026-12-18"] == {k: "PREDICTED" for k in V.SPEC["lanes"]}
    p = json.loads((tmp_path / "v6" / "predictions" / "2026-12-18.json").read_text())
    d1 = p["lanes"]["D1_delivery_long"]
    assert set(r["isin"] for r in d1["rows"]) <= set(ISINS[:30])                         # delivery names only
    assert len(p["lanes"]["X1_gp_delivery_avoid"]["avoided"]) > 0                         # AVOID overlay recorded


def test_same_day_delivery_never_moves_a_score():
    a = _wide()
    b = {k: v.copy() for k, v in a.items()}
    b["deliv_pct"].iloc[-1, :30] = 99.0                                                    # session t's delivery
    fz = {"rows": [{"isin": i, "symbol": i, "eligible": True, "features": {"mom_12_1": 0.1}} for i in ISINS]}
    sa, sb = V.lane_scores(fz, a), V.lane_scores(fz, b)
    for lid in ("D1_delivery_long", "X1_gp_delivery_avoid"):
        pd.testing.assert_series_equal(sa[lid], sb[lid])
    b["deliv_pct"].iloc[-2, :30] = 99.0                                                    # t-1 does move it
    assert not V.lane_scores(fz, b)["D1_delivery_long"].equals(sa["D1_delivery_long"])


def test_without_delivery_the_delivery_lanes_say_so_and_momentum_still_predicts():
    w = _wide()
    del w["deliv_pct"]
    fz = {"rows": [{"isin": i, "symbol": i, "eligible": True, "features": {"mom_12_1": 0.1}} for i in ISINS]}
    s = V.lane_scores(fz, w)
    assert s["D1_delivery_long"] == s["X1_gp_delivery_avoid"] == V.DATA_UNAVAILABLE
    assert isinstance(s["M1_nse_momentum_score_long"], pd.Series)


def test_thin_delivery_coverage_predicts_nothing():
    w = _wide(deliv_names=4)
    fz = {"rows": [{"isin": i, "symbol": i, "eligible": True, "features": {"mom_12_1": 0.1}} for i in ISINS]}
    assert V.lane_scores(fz, w)["D1_delivery_long"] == "FEATURES_UNAVAILABLE"


def test_delivery_frame_reads_seed_and_accepted_sessions_up_to_the_session(tmp_path):
    (tmp_path / "seed" / "rows").mkdir(parents=True)
    (tmp_path / "sessions").mkdir()
    (tmp_path / "seed" / "rows" / "AAA.json").write_text(json.dumps({"symbol": "AAA", "rows": [
        {"trade_date": "2026-12-16", "series": "EQ", "deliv_pct": 40.0},
        {"trade_date": "2026-12-17", "series": "EQ", "deliv_pct": 41.0},
        {"trade_date": "2026-12-17", "series": "BE", "deliv_pct": 100.0}]}))
    (tmp_path / "sessions" / "2026-12-17.json").write_text(json.dumps({"rows": {"AAA": {"deliv_pct": 42.0}}}))
    (tmp_path / "sessions" / "2026-12-18.json").write_text(json.dumps({"rows": {"AAA": {"deliv_pct": 50.0}}}))
    f = V.delivery_frame("2026-12-17", {"INEAAA": "AAA"}, root=tmp_path)
    assert list(f.index.strftime("%Y-%m-%d")) == ["2026-12-16", "2026-12-17"]              # nothing after the session
    assert f.loc["2026-12-17", "INEAAA"] == 42.0                                           # the accepted forward value


def test_nse_momentum_score_is_the_documented_formula():
    w = _wide()
    lr = np.log1p(w["ret"])
    sig = lr.iloc[-252:].std(ddof=1) * np.sqrt(252)
    a, b = lr.iloc[-126:].sum() / sig, lr.iloc[-252:].sum() / sig
    z = lambda x: (x - x.mean()) / x.std(ddof=1)
    pd.testing.assert_series_equal(V.nse_momentum_score(w["ret"]).sort_index(), ((z(a) + z(b)) / 2).sort_index(),
                                   check_names=False)
