"""Adaptive lane outcome integrity (22 Dec 2026).

A. Unknown outcomes (missing or invalid data) are never training labels; they used to settle as unfilled 0R.
B. A settlement window is the exact ten exchange sessions after the signal session; a missing candle never stretches
   it into session eleven.
C. Exactly-once learning across a crash at every persistence boundary of settle().
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from product.adaptive import features as FX
from product.adaptive import service as SV
from product.adaptive.ranker import AdaptiveRanker, Config


def _frames(n=40, T=330, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=T)
    out = {}
    for j in range(n):
        c = 100 * np.exp(np.cumsum(0.0005 * (j - n / 2) / n + 0.015 * rng.standard_normal(T)))
        o = np.concatenate([[c[0]], c[:-1]])
        out[f"S{j:02d}"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                                         "volume": np.full(T, 1e6)}, index=idx)
    return out, [str(d)[:10] for d in idx]


def _scan(frames, session):
    recs = []
    for j, (sym, f) in enumerate(sorted(frames.items())):
        px = float(f["close"][f.index <= session].iloc[-1])
        recs.append({"symbol": sym, "price": px, "entry": px * 1.01, "stop": px * 0.95, "target": px * 1.12, "rsi": 55 + j % 20,
                     "avg_vol20": 1e6, "volume_ratio": 1 + (j % 5) / 5, "above_sma50": j % 2 == 0, "above_sma200": j % 3 == 0,
                     "score": 40 + j, "reward_risk": 1.8, "momentum_5d": 1.0, "change_pct": 0.5, "pivot_distance_pct": 1.0 + j / 10,
                     "upside_pct": 11.0, "downside_pct": 6.0, "breakout_conviction": 50, "status": FX.STATUS[j % 3],
                     "verdict": "WATCH", "edge_gated": j % 4 == 0, "signals": [FX.SIGNALS[j % 16], FX.SIGNALS[(j + 5) % 16]]})
    return {"records": recs, "provenance": {"market_session_date": session}, "scanned_at": session + "T12:00:00Z"}


# ------------------------------------------------------------------------------------------------ B: exact window --
def test_a_missing_candle_never_stretches_the_window_into_session_eleven():
    frames, days = _frames(n=1)
    f = frames["S00"]
    session = days[300]
    win = SV.window_sessions(days, session)
    assert win == days[301:311]
    hole = f.drop(index=pd.Timestamp(days[305]))                         # one candle missing inside the window
    bars, status = SV.bars_window(hole, session, win)
    assert bars is None and status == SV.MISSING_DATA
    assert SV.bars_after(hole, session, calendar=days) is None             # the old head(10) returned days 301..311
    full, status = SV.bars_window(f, session, win)
    assert status == "COMPLETE" and len(full["close"]) == 10
    assert full["close"][-1] == pytest.approx(float(f["close"].iloc[310]))   # ends exactly on session ten
    assert SV.window_sessions(days[:305], session) is None                 # not all ten sessions have happened yet


def test_invalid_bars_and_duplicate_sessions_are_invalid_not_zero():
    frames, days = _frames(n=1)
    f = frames["S00"].copy()
    session, win = days[300], SV.window_sessions(days, days[300])
    bad = f.copy()
    bad.loc[pd.Timestamp(days[303]), "low"] = -1.0
    assert SV.bars_window(bad, session, win)[1] == SV.INVALID_DATA
    nan = f.copy()
    nan.loc[pd.Timestamp(days[303]), "close"] = np.nan
    assert SV.bars_window(nan, session, win)[1] == SV.MISSING_DATA
    dup = pd.concat([f, f.loc[[pd.Timestamp(days[304])]]]).sort_index()
    assert SV.bars_window(dup, session, win)[1] == SV.INVALID_DATA
    assert SV.bars_window(None, session, win)[1] == SV.MISSING_DATA


# ---------------------------------------------------------------------------------------------- A: outcome classes --
def test_outcome_classes_only_valid_outcomes_are_labels():
    frames, days = _frames(n=1)
    f, session = frames["S00"], days[300]
    win = SV.window_sessions(days, session)
    bars, status = SV.bars_window(f, session, win)
    px = float(f["close"].iloc[300])
    assert SV.settle_plan((px * 5, px * 4, px * 6), bars, status=status) == {"filled": False, "y": 0.0, "bars": 10, "status": SV.VALID_NO_FILL}
    hit = SV.settle_plan((float(f["high"].iloc[301]) * 0.999, px * 0.5, px * 3), bars, status=status)
    assert hit["status"] == SV.VALID_FILL and hit["filled"] and np.isfinite(hit["y"])
    for plan, want in (((px, px * 1.1, px * 1.2), SV.INVALID_DATA), ((px, px * 0.9, np.nan), SV.INVALID_DATA), (("x", 1, 2), SV.INVALID_DATA)):
        out = SV.settle_plan(plan, bars, status=status)
        assert out["status"] == want and np.isnan(out["y"]) and not out["filled"]
    for st in (SV.MISSING_DATA, SV.INCOMPLETE_HORIZON, SV.INVALID_DATA):
        out = SV.settle_plan((px * 1.01, px * 0.95, px * 1.1), None, status=st)
        assert out["status"] == st and np.isnan(out["y"])
    assert set(SV.LABELLED) == {SV.VALID_FILL, SV.VALID_NO_FILL}


def test_unknown_outcomes_never_reach_the_learners():
    rng = np.random.default_rng(3)
    n, p = 30, 6
    X, bench = rng.standard_normal((n, p)), rng.standard_normal(n)
    y = rng.standard_normal(n) * 0.5
    unknown = np.zeros(n, dtype=bool)
    unknown[[2, 7, 19]] = True
    a, b = AdaptiveRanker([f"f{i}" for i in range(p)], Config()), AdaptiveRanker([f"f{i}" for i in range(p)], Config())
    a.decide("2025-01-01", [f"s{i}" for i in range(n)], X, bench)
    b.decide("2025-01-01", [f"s{i}" for i in range(n) if not unknown[i]], X[~unknown], bench[~unknown])
    ya = y.copy()
    ya[unknown] = np.nan
    ra, rb = a.feedback("2025-01-01", ya), b.feedback("2025-01-01", y[~unknown])
    assert ra["n"] == rb["n"] == n - 3 and ra["ic"]["benchmark"] == pytest.approx(rb["ic"]["benchmark"])
    assert json.dumps(a.bank.dump(), sort_keys=True) == json.dumps(b.bank.dump(), sort_keys=True)
    # the old behaviour (unknown -> 0R) teaches something different
    c = AdaptiveRanker([f"f{i}" for i in range(p)], Config())
    c.decide("2025-01-01", [f"s{i}" for i in range(n)], X, bench)
    c.feedback("2025-01-01", np.nan_to_num(ya, nan=0.0))
    assert json.dumps(c.bank.dump(), sort_keys=True) != json.dumps(a.bank.dump(), sort_keys=True)
    d = AdaptiveRanker([f"f{i}" for i in range(p)], Config())
    d.decide("2025-01-01", ["x"] * n, X, bench)
    assert d.feedback("2025-01-01", np.full(n, np.nan)) is None and "2025-01-01" not in d.pending
    assert d.journal[-1]["action"] == "NO_LEARNING"


def _settle_setup(tmp_path, drop=()):
    frames, days = _frames()
    session = days[300]
    SV.Service(tmp_path).freeze(_scan(frames, session), history=frames.get)
    for sym in drop:
        frames[sym] = frames[sym].drop(index=pd.Timestamp(days[304]))
    return frames, days, session


def test_missing_bars_are_reported_and_left_out_not_counted_as_zero(tmp_path):
    frames, days, session = _settle_setup(tmp_path, drop=("S03", "S11"))
    before = SV.Service(tmp_path).load().ranker.cohorts
    out = SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])
    assert out["settled"] == 1
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    assert snap["statuses"][3] == snap["statuses"][11] == SV.MISSING_DATA and snap["y"][3] is None and snap["y"][11] is None
    assert snap["window"] == [days[301], days[310]] and snap["admissible"] is True
    row = SV.Service(tmp_path).forward()["last"][0]
    assert row["unknown"] == 2 and row["outcomes"][SV.MISSING_DATA] == 2 and row["without_bars"] == 2
    assert "statuses" not in row and "y" not in row                    # forward.jsonl stays compact
    assert SV.Service(tmp_path).load().ranker.cohorts == before + 1


def test_a_cohort_with_too_many_unknown_outcomes_teaches_nothing(tmp_path):
    frames, days, session = _settle_setup(tmp_path, drop=tuple(f"S{j:02d}" for j in range(12)))   # 12 of 40 = 30%
    before = SV.Service(tmp_path).load().ranker
    out = SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])
    assert out["settled"] == 1
    after = SV.Service(tmp_path).load().ranker
    assert after.cohorts == before.cohorts and session not in after.pending
    assert after.journal[-1]["action"] == "NO_LEARNING"
    row = SV.Service(tmp_path).forward()["last"][0]
    assert row["admissible"] is False and all(v is None for v in row["arms"].values())


# ------------------------------------------------------------------------------------- C: exactly-once learning --
class Boom(RuntimeError):
    pass


@pytest.mark.parametrize("boundary", ["save", "append_forward", "mark_settled", "state_replace"])
def test_a_crash_at_any_persistence_boundary_learns_exactly_once(tmp_path, monkeypatch, boundary):
    frames, days, session = _settle_setup(tmp_path)
    before = SV.Service(tmp_path).load().ranker.cohorts
    if boundary == "save":
        monkeypatch.setattr(SV.Service, "save", lambda self: (_ for _ in ()).throw(Boom()))
    elif boundary == "append_forward":
        monkeypatch.setattr(SV.Service, "_append_forward", lambda self, row: (_ for _ in ()).throw(Boom()))
    elif boundary == "mark_settled":
        monkeypatch.setattr(SV.Service, "_mark_settled", lambda self, p, s, r: (_ for _ in ()).throw(Boom()))
    else:                                                                # power cut between moving state.json and writing it
        real = SV._write

        def cut(path, data):
            if path.name == "state.json" and (tmp_path / "state.bak.json").exists() and not (tmp_path / "state.json").exists():
                raise Boom()
            return real(path, data)
        monkeypatch.setattr(SV, "_write", cut)
    with pytest.raises(Boom):
        SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])
    monkeypatch.undo()
    out = SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])
    again = SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])
    assert again["settled"] == 0 and not again.get("recovered")
    after = SV.Service(tmp_path).load().ranker
    assert after.cohorts == before + 1, boundary                        # learned once: not zero times, not twice
    assert session not in after.pending
    rows = [json.loads(line) for line in (tmp_path / "forward.jsonl").read_text().splitlines() if line.strip()]
    assert [r["session"] for r in rows] == [session]
    assert json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())["settled"] is True
    if boundary in ("append_forward", "mark_settled"):
        assert out["recovered"] == [session] and out["settled"] == 0
    else:
        assert out["settled"] == 1


def test_state_writes_are_fsynced_atomic_replacements(tmp_path, monkeypatch):
    calls = []
    real = SV.os.fsync
    monkeypatch.setattr(SV.os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    SV._write(tmp_path / "x.json", {"a": 1})
    assert len(calls) >= 2                                              # the file and its directory
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1} and not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------------------ replay labels (seed + fill model) --
def test_replay_labels_mark_missing_windows_unknown_not_zero():
    from research.replay import dataset as DS
    df = pd.DataFrame({"bs_outcome": ["WIN", "NO_FILL", "NO_FILL", "LOSS"], "bs_eff_r": [1.2, np.nan, np.nan, -0.8],
                       "no_outcome": ["NO_FILL"] * 4, "no_eff_r": [np.nan] * 4, "cl_outcome": ["NO_FILL"] * 4, "cl_eff_r": [np.nan] * 4,
                       "window_complete_bars": [True, True, False, None]})
    DS.outcome_labels(df)
    assert df["bs_y"].tolist()[:2] == [1.2, 0.0] and np.isnan(df["bs_y"][2]) and np.isnan(df["bs_y"][3])
    assert df["label_status"].tolist() == ["COMPLETE", "COMPLETE", "MISSING_DATA", "MISSING_DATA"]
    assert df["bs_filled"].tolist()[:2] == [1.0, 0.0] and np.isnan(df["bs_filled"][2])
    legacy = df.drop(columns=["window_complete_bars", "label_status"]).assign(bs_eff_r=[1.2, np.nan, np.nan, -0.8])
    DS.outcome_labels(legacy)
    assert (legacy["label_status"] == "UNVERIFIED_WINDOW").all() and legacy["bs_y"].tolist() == [1.2, 0.0, 0.0, -0.8]


def test_seed_slot_return_leaves_unknown_slots_out():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("bas", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "build_adaptive_seed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._slot_r(np.array([1.0, 0.0, np.nan, 2.0, 0.0])) == pytest.approx(3.0 / 4)
    assert mod._slot_r(np.array([1.0, 0.0, 0.5, 2.0, 0.0])) == pytest.approx(3.5 / 5)
    assert np.isnan(mod._slot_r(np.full(5, np.nan)))
