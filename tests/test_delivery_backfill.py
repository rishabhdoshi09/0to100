"""Delivery backfill (18 Dec 2026): PIT universe, resumable capped download, data-quality gates, sealed panel."""
import json

import numpy as np
import pandas as pd
import pytest

from research import delivery_backfill as B
from research import delivery_economics as E
from tests.test_native_discovery import _panel


@pytest.fixture()
def panel(tmp_path):
    p = _panel(tmp_path, n=60, start="2016-10-03", end="2019-08-30")
    bars = pd.read_parquet(p / "bars.parquet")
    bars["series"] = "EQ"; bars["isin"] = "INE" + bars["symbol"]; bars["close"] = 100.0
    bars["deliv_qty"] = np.nan; bars["deliv_pct"] = np.nan
    bars["volume"] = bars["volume"].round()
    bars.to_parquet(p / "bars.parquet")
    return p


def _vendor_from(panel, *, drop_frac=0.0, bad_close=0.0, seed=1):
    rng = np.random.default_rng(seed)
    b = pd.read_parquet(panel / "bars.parquet")
    b = b[(b["date"] >= B.WINDOW_FROM) & (b["date"] <= B.WINDOW_TO)].copy()
    b = b.sample(frac=1 - drop_frac, random_state=seed) if drop_frac else b
    pct = rng.uniform(20, 70, len(b)).round(2)
    v = pd.DataFrame({"date": pd.to_datetime(b["date"]), "symbol": b["symbol"], "series": "EQ",
                      "close": b["close"] + (rng.random(len(b)) < bad_close) * 5.0, "volume": b["volume"],
                      "deliv_qty": (b["volume"] * pct / 100).round(), "deliv_pct": pct})
    v["deliv_pct"] = (100 * v["deliv_qty"] / v["volume"]).round(2)
    return v


def test_universe_is_point_in_time_and_hashed(panel):
    u = B.universe(panel, min_turnover_lacs=25)
    assert len(u["symbols"]) == 60 and len(u["sha256"]) == 64
    assert set(u["last_isin"]) == set(u["symbols"])


def test_download_is_capped_resumable_and_falls_back_to_isin(panel, tmp_path):
    calls = []

    class FakeClient:
        def get(self, path, params, worst_case):
            calls.append(path)
            key = path.rsplit("/", 1)[1]
            rows = [] if key == "S000" else [{"trade_date": "2017-01-02", "series": "EQ", "close": 1.0, "volume": 1,
                                             "deliv_qty": 1, "deliv_pct": 100.0}]
            return 200, {"data": {"results": rows, "has_more": False}}, {}
        def spent(self):
            return len(calls)
    u = {"symbols": ["S000", "S001"], "last_isin": {"S000": "INES000", "S001": "INES001"}}
    r1 = B.download(FakeClient(), u, tmp_path / "dl")
    assert calls == ["/security-history/S000", "/security-history/INES000", "/security-history/S001"]
    assert r1["no_eq_rows"] == [] and json.loads((tmp_path / "dl/rows/S000.json").read_text())["queried_as"] == "INES000"
    B.download(FakeClient(), u, tmp_path / "dl")               # resumable: nothing requested again
    assert len(calls) == 3


def test_clean_vendor_data_passes_every_gate(panel):
    u = B.universe(panel, min_turnover_lacs=25)
    dq = B.validate(panel, _vendor_from(panel), u)
    assert dq["verdict"] == "PASS", dq["checks"]


@pytest.mark.parametrize("kw,gate", [({"drop_frac": 0.05}, "D1_coverage"), ({"bad_close": 0.02}, "D2_identity")])
def test_coverage_or_identity_failures_block_the_look(panel, kw, gate):
    u = B.universe(panel, min_turnover_lacs=25)
    dq = B.validate(panel, _vendor_from(panel, **kw), u)
    assert dq["verdict"] == "BLOCKED" and dq["checks"][gate] is False


def test_market_wide_gaps_are_counted_not_imputed(panel, tmp_path):
    u = B.universe(panel, min_turnover_lacs=25)
    v = _vendor_from(panel)
    days = sorted(v["date"].unique())[100:112]                 # 12 sessions without delivery
    v.loc[v["date"].isin(days), ["deliv_qty", "deliv_pct"]] = np.nan
    dq = B.validate(panel, v, u)
    assert len(dq["D3_gap_sessions"]) == 12 and dq["checks"]["D3_max_gap_sessions"] is False
    with pytest.raises(RuntimeError, match="not PASS"):
        B.build_panel(panel, v, tmp_path / "merged", dq=dq)


def test_the_built_panel_carries_vendor_delivery_and_nothing_imputed(panel, tmp_path):
    u = B.universe(panel, min_turnover_lacs=25)
    v = _vendor_from(panel)
    dq = B.validate(panel, v, u)
    B.build_panel(panel, v, tmp_path / "merged", dq=dq)
    m = pd.read_parquet(tmp_path / "merged/bars.parquet")
    inside = (m["date"] >= B.WINDOW_FROM) & (m["date"] <= B.WINDOW_TO)
    assert m.loc[inside, "deliv_pct"].notna().all() and m.loc[~inside, "deliv_pct"].isna().all()
    assert json.loads((tmp_path / "merged/MANIFEST.json").read_text())["dq_verdict"] == "PASS"


def test_economics_rewards_a_planted_signal_and_charges_costs():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2017-01-02", periods=300); syms = [f"S{i:03d}" for i in range(100)]
    sig = pd.DataFrame(rng.normal(size=(300, 100)), index=dates, columns=syms)
    fwd = 0.01 * sig + pd.DataFrame(rng.normal(0, 0.03, size=(300, 100)), index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    t = E.books(sig, elig, fwd, list(dates[::10]), sign=1, one_way_cost=0.00228)
    s = E.summarise(t)
    assert s["top_minus_base"]["mean"] > 0 and s["top_minus_base"]["p_one_sided"] < 0.05
    assert s["top"]["turnover_per_rebalance"] > s["base"]["turnover_per_rebalance"]
    t2 = E.books(-sig, elig, fwd, list(dates[::10]), sign=1)
    assert E.summarise(t2)["top_minus_base"]["mean"] < 0
