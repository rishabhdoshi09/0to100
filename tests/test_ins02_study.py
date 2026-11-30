"""H-INS-02 runner on synthetic worlds only (no market outcome is read)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from research.events import ins02_study as s2

N_SYM, N_DAYS = 160, 1440


def _world(effect=0.0, seed=5, category="Director"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=N_DAYS)            # ends before 2019-09-30
    syms = [f"S{i:03d}" for i in range(N_SYM)]
    r = rng.normal(0.0002, 0.012, size=(N_DAYS, N_SYM))
    pit = []
    for k in range(300, N_DAYS - 125, 4):
        j = int(rng.integers(0, N_SYM))
        d_pub = dates[k - 1]                                       # disseminated the evening before entry
        pit.append({"symbol": syms[j], "date": d_pub.strftime("%d-%b-%Y") + " 19:30",
                    "acqfromDt": (d_pub - pd.Timedelta(days=2)).strftime("%d-%b-%Y"),
                    "acqtoDt": (d_pub - pd.Timedelta(days=2)).strftime("%d-%b-%Y"),
                    "intimDt": d_pub.strftime("%d-%b-%Y"), "secVal": "5000000", "secAcq": "1000",
                    "acqMode": "Market Purchase", "tdpTransactionType": "Buy", "personCategory": category,
                    "secType": "Equity Shares", "acqName": f"P{k}", "did": str(k)})
        r[k:k + 120, j] += effect / 120
    close = 100 * np.cumprod(1 + r, axis=0)
    opn = np.vstack([np.full((1, N_SYM), 100.0), close[:-1]])
    df = pd.DataFrame({"date": np.repeat(dates, N_SYM), "symbol": np.tile(syms, N_DAYS), "ret": r.ravel(),
                       "open": opn.ravel(), "close": close.ravel()})
    df["intraday"] = df["close"] / df["open"] - 1
    df["gap_ret"], df["status"], df["factor"], df["dividend"], df["span"] = 0.0, "OK", 1.0, 0.0, 1.0
    bars = df[["date", "symbol", "open", "close"]].assign(turnover_lacs=1500.0, ordinary=True, series="EQ")
    bars["low"] = np.minimum(bars["open"], bars["close"]) * 0.995
    bars["isin"] = "INE" + bars["symbol"].str[1:] + "A01011"
    return df.drop(columns=["open", "close"]), bars, pit, dates


def _files(tmp_path, effect=0.0, category="Director"):
    rets, bars, pit, dates = _world(effect, category=category)
    panel = tmp_path / "panel"
    panel.mkdir()
    rets.to_parquet(panel / "returns.parquet", index=False)
    bars.to_parquet(panel / "bars.parquet", index=False)
    pit_path = tmp_path / "pit_2015.json"
    pit_path.write_text(json.dumps({"data": pit}))
    ix = tmp_path / "ix"
    ix.mkdir()
    lvl = 10000 * np.cumprod(np.full(len(dates), 1.0002))
    pd.DataFrame({"Index Name": "Nifty 500", "Index Date": dates.strftime("%d-%m-%Y"), "Open Index Value": lvl,
                  "Closing Index Value": lvl, "Div Yield": 1.2}).to_csv(ix / "idx.csv", index=False)
    return panel, [pit_path], ix


def _authorize(out, panel, pits, ix=None):
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out.mkdir(exist_ok=True)
    ix = ix if ix is not None else panel.parent / "ix"
    (out / "authorization.json").write_text(json.dumps({
        "protocol_sha256": s2.protocol_sha256(),
        "inputs": {"returns.parquet": sha(panel / "returns.parquet"), "bars.parquet": sha(panel / "bars.parquet"),
                   **{f"pit/{p.name}": sha(p) for p in pits},
                   "index_dir_manifest_sha256": s2.index_dir_manifest_sha256(ix)}}))


def test_refuses_without_authorization_on_tampered_inputs_and_spends_once(tmp_path):
    panel, pits, ix = _files(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(PermissionError):
        s2.run(out.mkdir() or out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    _authorize(out, panel, pits)
    pits[0].write_text(pits[0].read_text().replace("5000000", "6000000", 1))           # changed after authorization
    with pytest.raises(PermissionError, match="does not match"):
        s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    assert not (out / "claim.lock").exists()                                          # refused BEFORE the claim
    _authorize(out, panel, pits)
    s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    with pytest.raises(PermissionError, match="claimed or spent"):
        s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)


def test_planted_director_effect_advances_both_families_under_holm(tmp_path):
    panel, pits, ix = _files(tmp_path, effect=0.12)
    out = tmp_path / "out"
    _authorize(out, panel, pits)
    res = s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    for fam in ("A_all_insiders", "B_director_kmp_only"):
        assert res["families"][fam]["verdict"] == "ADVANCE_TO_PROSPECTIVE_CONFIRMATION", res["families"][fam]
    assert res["holm"] == {"A_all_insiders": True, "B_director_kmp_only": True}


def test_null_world_does_not_advance_and_promoter_events_never_enter_family_b(tmp_path):
    panel, pits, ix = _files(tmp_path, effect=0.0, category="Promoters")
    out = tmp_path / "out"
    _authorize(out, panel, pits)
    res = s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    assert res["families"]["A_all_insiders"]["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"
    assert res["families"]["B_director_kmp_only"]["verdict"] == "UNDERPOWERED"
    assert res["families"]["B_director_kmp_only"]["evaluated_events"] == 0


def test_preflight_counts_only_and_refuses_outcomes_past_the_window(tmp_path):
    from research.events import insider
    rets, bars, pit, dates = _world()
    ix = tmp_path / "ix"
    ix.mkdir()
    lvl = np.full(len(dates), 10000.0)
    pd.DataFrame({"Index Name": "Nifty 500", "Index Date": dates.strftime("%d-%m-%Y"), "Open Index Value": lvl,
                  "Closing Index Value": lvl, "Div Yield": 1.2}).to_csv(ix / "idx.csv", index=False)
    frame = insider._frame_from_rows(pit)
    out = s2.preflight(rets, bars, frame, ix)
    assert out["families"]["A_all_insiders"]["schedule"].get("SCHEDULED", 0) > 0
    assert set(out["families"]) == {"A_all_insiders", "B_director_kmp_only"} and not list(tmp_path.glob("**/claim.lock"))
    late = rets.assign(date=rets["date"] + pd.Timedelta(days=200))                  # would cross 2019-09-30
    with pytest.raises(ValueError, match="past 2019-09-30"):
        s2.preflight(late, bars.assign(date=bars["date"] + pd.Timedelta(days=200)), frame, ix)


def test_holm_bounds():
    assert s2.holm_bounds({"A": 0.001, "B": -0.002}, {"A": 0.002, "B": 0.0005}) == {"A": True, "B": True}
    assert s2.holm_bounds({"A": -0.001, "B": -0.002}, {"A": 0.002, "B": 0.0005}) == {"A": False, "B": False}
    assert s2.holm_bounds({"A": 0.001, "B": -0.002}, {"A": 0.002, "B": -0.001}) == {"A": True, "B": False}


def test_funding_index_survives_the_2015_rename(tmp_path):
    dates = pd.bdate_range("2015-11-02", periods=6)
    old = pd.DataFrame({"Index Name": "CNX 500", "Index Date": dates[:3].strftime("%d-%m-%Y"),
                        "Open Index Value": [100, 101, 102], "Closing Index Value": [101, 102, 103], "Div Yield": 1.0})
    new = pd.DataFrame({"Index Name": "Nifty 500", "Index Date": dates[3:].strftime("%d-%m-%Y"),
                        "Open Index Value": [104, 105, 106], "Closing Index Value": [105, 106, 107], "Div Yield": 1.0})
    old.to_csv(tmp_path / "a.csv", index=False)
    new.to_csv(tmp_path / "b.csv", index=False)
    gap, intra, div = s2.index_legs(tmp_path, dates)
    assert gap[3] == pytest.approx(104 / 103 - 1)                       # across the rename, not NaN
    assert np.isnan(gap[0]) and np.isfinite(intra).all()
    clash = pd.DataFrame({"Index Name": "Nifty 500", "Index Date": dates[:1].strftime("%d-%m-%Y"),
                          "Open Index Value": [100], "Closing Index Value": [999], "Div Yield": 1.0})
    clash.to_csv(tmp_path / "c.csv", index=False)
    with pytest.raises(ValueError, match="disagree"):
        s2.index_legs(tmp_path, dates)


def test_file_name_date_beats_a_month_day_content_date(tmp_path):
    # the real defect: 10042023.csv (10 Apr 2023) labels its rows "04-10-2023"
    april = pd.DataFrame({"Index Name": "Nifty 500", "Index Date": ["04-10-2023"], "Open Index Value": [14700.0],
                          "Closing Index Value": [14790.55], "Div Yield": 1.3})
    october = pd.DataFrame({"Index Name": "Nifty 500", "Index Date": ["04-10-2023"], "Open Index Value": [17050.0],
                            "Closing Index Value": [17123.10], "Div Yield": 1.3})
    april.to_csv(tmp_path / "10042023.csv", index=False)
    october.to_csv(tmp_path / "04102023.csv", index=False)
    dates = pd.DatetimeIndex(["2023-04-10", "2023-10-04"])
    gap, intra, div = s2.index_legs(tmp_path, dates)
    assert intra[0] == pytest.approx(14790.55 / 14700.0 - 1 - s2.FUND_EXPENSE_PER_DAY)
    assert intra[1] == pytest.approx(17123.10 / 17050.0 - 1 - s2.FUND_EXPENSE_PER_DAY)



# ---------------------------------------------------------------- cycle-4 review (QT-04, QT-08)
def test_review_funding_csv_is_bound_before_claim(tmp_path):
    panel, pits, ix = _files(tmp_path)
    out = tmp_path / "out"
    _authorize(out, panel, pits, ix)
    csv = ix / "idx.csv"
    pd.read_csv(csv).assign(**{"Div Yield": 9.0}).to_csv(csv, index=False)
    with pytest.raises(PermissionError, match="index CSVs"):
        s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    assert not (out / "claim.lock").exists()
    twin = tmp_path / "other"
    twin.mkdir()
    (twin / pits[0].name).write_text(pits[0].read_text())
    with pytest.raises(PermissionError, match="share the key"):
        s2.input_paths(panel, pits + [twin / pits[0].name])


def test_review_last_slot_exit_return_reaches_bootstrap(tmp_path, monkeypatch):
    from research import harness
    panel, pits, ix = _files(tmp_path)
    out = tmp_path / "out"
    _authorize(out, panel, pits, ix)

    def slot_book(positions, pg, *legs, control_returns=None):
        book = pd.DataFrame({"ret": 0.0, "n": 0}, index=pg.index)
        book.iloc[-2, 1] = 1
        if control_returns is None:
            book.iloc[-1, 0] = 0.20                 # earned on the day the last slot exits (n already 0)
        return book

    class ReachedBootstrap(Exception):
        pass

    def bootstrap(monthly, **kwargs):
        assert monthly[-1] == pytest.approx(0.20)
        raise ReachedBootstrap

    monkeypatch.setattr(s2.ov, "slot_book", slot_book)
    monkeypatch.setattr(harness, "block_bootstrap_mean_ci", bootstrap)
    with pytest.raises(ReachedBootstrap):
        s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)


# ---------------------------------------------------------------- reporting addendum (not gated)
def test_reporting_addendum_runs_only_after_the_look_and_reproduces_it(tmp_path):
    from research.events import ins02_report as rp
    panel, pits, ix = _files(tmp_path, effect=0.12)
    out = tmp_path / "out"
    _authorize(out, panel, pits, ix)
    with pytest.raises(PermissionError, match="only after"):
        rp.report(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    res = s2.run(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    rep = rp.report(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
    a = rep["families"]["A_all_insiders"]
    assert a["R1_information_mean_with_dividends"] == pytest.approx(res["families"]["A_all_insiders"]["information"]["mean"])
    assert a["R1_information_mean_price_only"] == pytest.approx(a["R1_information_mean_with_dividends"])  # no dividends here
    assert set(a["R3_stress_split"]) == {"stressed_entry", "calm_entry"}
    ex = rep["R2_executable_book"]["summary"]
    assert ex["mean_positions"] <= 5 and ex["trades"] > 0 and rep["R2_executable_book"]["rules"]["max_weight"] == 0.10
    with pytest.raises(FileExistsError):                                      # write-once
        rp.report(out, panel_dir=panel, pit_paths=pits, index_dir=ix)
