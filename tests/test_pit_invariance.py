"""Look-ahead and history-dependence checks catch leaks; the live collector's features pass."""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd

from research import pit_invariance as pit


def _data(T=80, N=12, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=T)
    return pd.DataFrame([(d, f"S{i:02d}", float(rng.normal(0, 0.01))) for d in dates for i in range(N)],
                        columns=["date", "symbol", "ret"])


def trailing_20(df, as_of):
    w = df[df["date"] <= as_of].pivot(index="date", columns="symbol", values="ret").iloc[-20:]
    return pd.DataFrame({"mom_20": (1 + w).prod() - 1, "vol_20": w.std()})


def full_sample_zscore(df, as_of):                       # leaks: normalises with the whole sample
    w = df.pivot(index="date", columns="symbol", values="ret")
    z = (w - w.mean()) / w.std()
    return pd.DataFrame({"z": z.loc[as_of]})


def cumulative_index(df, as_of):                         # startup dependence: index since the first row
    w = df[df["date"] <= as_of].pivot(index="date", columns="symbol", values="ret")
    idx = (1 + w).cumprod()
    return pd.DataFrame({"dist_hi_20": idx.iloc[-1] / idx.iloc[-20:].max() - 1, "level": idx.iloc[-1]})


def test_trailing_features_are_clean():
    df = _data()
    dates = sorted(df["date"].unique())[30:70:10]
    assert pit.lookahead_check(trailing_20, df, dates)["clean"]
    assert pit.history_dependence_check(trailing_20, df, dates, lookback_sessions=20)["clean"]


def test_full_sample_normalisation_is_flagged_as_lookahead():
    df = _data()
    rep = pit.lookahead_check(full_sample_zscore, df, sorted(df["date"].unique())[40:41])
    assert not rep["clean"] and rep["dates"][0]["mismatches"]["z"]["count"] == 12


def test_startup_dependent_feature_is_flagged():
    df = _data()
    rep = pit.history_dependence_check(cumulative_index, df, sorted(df["date"].unique())[60:61], 20)
    bad = rep["dates"][0]["mismatches"]
    assert not rep["clean"] and "level" in bad and "dist_hi_20" not in bad   # ratios within the window are fine


def test_compare_frames_reports_rows_and_strings():
    a = pd.DataFrame({"x": [1.0, np.nan], "s": ["EQ", "BE"]}, index=["A", "B"])
    b = pd.DataFrame({"x": [1.0, np.nan], "s": ["EQ", "EQ"]}, index=["A", "B"])
    assert pit.compare_frames(a, a)["equal"]
    out = pit.compare_frames(a, b)
    assert not out["equal"] and out["mismatches"]["s"]["count"] == 1
    assert pit.compare_frames(a, b.drop(index="B"))["only_in_first"] == ["B"]


def test_collector_features_ignore_future_sessions_and_future_actions(tmp_path):
    """The deployed feature code: features for d are identical whether or not the
    store already holds later sessions and a corporate action dated after d."""
    from research.prospective import collector as c
    from tests import test_prospective_eod as t

    d = t.SESSIONS[1]
    future_ex = t.SESSIONS[3] + timedelta(days=12)                # beyond d's own +10-day CA window

    class WithFutureAction(t.FakeSource):
        def api(self, url, params):
            if url == c.CA_URL and self.clock().date() > d:
                return self._f(url, 200, json.dumps([{"symbol": "S001", "series": "EQ", "isin": "INE001A01011",
                                                      "exDate": future_ex.strftime("%d-%b-%Y"),
                                                      "subject": "Bonus 1:1"}]).encode())
            return super().api(url, params)

    roots = {}
    for name, days in (("short", t.SESSIONS[:2]), ("long", t.SESSIONS[:4])):
        hist = t._history_dir(tmp_path / f"h_{name}" if (tmp_path / f"h_{name}").mkdir() is None else tmp_path)
        root = tmp_path / name
        clock = t.Clock(None)
        t._init(root, hist, t.SESSIONS[0], clock)
        for day in days:
            clock.t = t.evening(day)
            c.tick(root, source=WithFutureAction(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
        roots[name] = c.Store(root)
    assert len(roots["long"].ca_rows()) > len(roots["short"].ca_rows())     # the future action is really present
    fa, _ = c.compute_features(roots["short"], d)
    fb, _ = c.compute_features(roots["long"], d)
    cmp = pit.compare_frames(fa, fb)
    assert cmp["equal"], cmp["mismatches"]
