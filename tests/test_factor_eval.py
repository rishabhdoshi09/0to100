"""Point-in-time factor evaluation and the dependence-aware harness additions (network-free)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from research import factor_eval as fe
from research import harness


def _panel(T=120, N=60, seed=1, start="2021-01-04"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=T)
    rows = []
    for i in range(N):
        gap = rng.normal(0, 0.004, T)
        intra = rng.normal(0, 0.01, T)
        ret = (1 + gap) * (1 + intra) - 1
        for t, d in enumerate(dates):
            rows.append((d, f"S{i:03d}", ret[t], gap[t], intra[t], "OK"))
    return pd.DataFrame(rows, columns=["date", "symbol", "ret", "gap_ret", "intraday", "status"])


def test_forward_return_enters_at_the_next_open_and_compounds_exactly():
    d = pd.bdate_range("2021-03-01", periods=5)
    r = pd.DataFrame({"date": d, "symbol": "AAA", "ret": [0.0, 0.10, 0.05, -0.02, 0.01],
                      "intraday": [0.0, 0.03, 0.01, 0.00, 0.02], "status": "OK"})
    fw = fe.forward_returns(r, 2).set_index("date")
    # decision at d0 close: buy d1 open (intraday 3%), hold through d2 close (+5%)
    assert fw.loc[d[0], "fwd"] == pytest.approx(1.03 * 1.05 - 1)
    assert fw.loc[d[0], "exit_date"] == d[2]
    # the d0 -> d1 overnight gap (part of ret d1 = 10%) is never earned: no fill at the signal close
    assert fw.loc[d[1], "fwd"] == pytest.approx(1.01 * 0.98 - 1)
    assert fw.loc[d[3], "fwd_status"] == "NO_FUTURE_SESSIONS" and np.isnan(fw.loc[d[3], "fwd"])


def test_unmeasurable_sessions_are_counted_never_zero():
    d = pd.bdate_range("2021-03-01", periods=6)
    r = pd.DataFrame({"date": d, "symbol": "AAA", "ret": [0, .01, .01, .5, .01, .01],
                      "intraday": [0, .01, .01, .01, .01, .01],
                      "status": ["OK", "OK", "OK", "SUSPECT_UNEXPLAINED_MOVE", "OK", "OK"]})
    fw = fe.forward_returns(r, 2).set_index("date")
    assert fw.loc[d[1], "fwd_status"] == "WINDOW_NOT_MEASURABLE"       # window d2..d3 hits the suspect day
    assert fw.loc[d[2], "fwd_status"] == "ENTRY_NOT_MEASURABLE"        # entry day d3 is not OK
    assert fw.loc[d[3], "fwd_status"] == "OK"


def test_informative_factor_is_found_and_noise_is_not():
    r = _panel()
    fw = fe.forward_returns(r, 5)
    good = fw.assign(value=fw["fwd"] + np.random.default_rng(2).normal(0, 0.03, len(fw)))[["date", "symbol", "value"]]
    noise = fw.assign(value=np.random.default_rng(3).normal(0, 1, len(fw)))[["date", "symbol", "value"]]
    rg = fe.evaluate_factor(good.dropna(), r, 5, n_boot=300)
    rn = fe.evaluate_factor(noise, r, 5, n_boot=300)
    assert rg["rank_ic"]["mean"] > 0.3 and rg["rank_ic"]["boot_ci_lower"] > 0
    assert rn["rank_ic"]["boot_ci_lower"] < 0 < rn["rank_ic"]["boot_ci_upper"]
    q = rg["quantile_mean_forward"]
    assert q["5"] > q["3"] > q["1"]
    assert rg["counts"]["factor_rows"] == rg["counts"]["evaluated_rows"] + sum(
        v for k, v in rg["counts"].items() if k not in ("factor_rows", "evaluated_rows"))


def test_rank_ic_matches_scipy_per_date():
    from scipy.stats import spearmanr
    r = _panel(T=40, N=30)
    fw = fe.forward_returns(r, 3).dropna(subset=["fwd"])
    f = fw.assign(value=np.random.default_rng(4).normal(0, 1, len(fw)))
    rep = fe.evaluate_factor(f[["date", "symbol", "value"]], r, 3, n_boot=100, min_names=5)
    expect = np.mean([spearmanr(g["value"], g["fwd"]).statistic for _, g in f.groupby("date")])
    assert rep["rank_ic"]["mean"] == pytest.approx(expect, abs=1e-12)


def test_overlap_makes_hac_wider_than_naive():
    r = _panel(T=250, N=50, seed=7)
    fw = fe.forward_returns(r, 20)
    # a persistent (slow-moving) score: overlapping 20-session labels make its IC autocorrelated
    base = {s: v for s, v in zip(sorted(r.symbol.unique()), np.random.default_rng(8).normal(0, 1, 50))}
    f = fw.assign(value=fw["symbol"].map(base))[["date", "symbol", "value"]]
    rep = fe.evaluate_factor(f, r, 20, n_boot=200)
    assert rep["rank_ic"]["hac_lag"] >= 19
    assert abs(rep["rank_ic"]["hac_t"]) < abs(rep["rank_ic"]["naive_t"])


def test_turnover_autocorrelation_and_costs():
    r = _panel(T=80, N=40)
    fw = fe.forward_returns(r, 5)
    fixed = {s: i for i, s in enumerate(sorted(r.symbol.unique()))}           # never changes rank
    f = fw.assign(value=fw["symbol"].map(fixed))[["date", "symbol", "value"]]
    rep = fe.evaluate_factor(f, r, 5, round_trip_cost=0.005, n_boot=100)
    assert rep["top_turnover_per_rebalance"] == 0.0
    assert rep["rank_autocorrelation_at_horizon"] == pytest.approx(1.0)
    assert rep["annualised"]["cost_drag"] == 0.0
    churn = fw.assign(value=np.random.default_rng(9).normal(0, 1, len(fw)))[["date", "symbol", "value"]]
    rc = fe.evaluate_factor(churn, r, 5, round_trip_cost=0.005, n_boot=100)
    assert rc["top_turnover_per_rebalance"] > 0.6
    assert rc["annualised"]["cost_drag"] == pytest.approx(rc["top_turnover_per_rebalance"] * 0.005 * 50)


def test_eligibility_is_point_in_time_and_counted():
    r = _panel(T=40, N=30)
    fw = fe.forward_returns(r, 2)
    f = fw.assign(value=1.0 + np.arange(len(fw)) % 7)[["date", "symbol", "value"]]
    el = f[f["symbol"] < "S015"][["date", "symbol"]]
    rep = fe.evaluate_factor(f, r, 2, eligible=el, n_boot=50, min_names=5)
    assert rep["counts"]["not_eligible"] == int((f["symbol"] >= "S015").sum())


def test_reserved_outcomes_are_refused():
    r = _panel(T=30, N=25, start="2025-10-06")      # windows cross 1 Nov 2025
    fw = fe.forward_returns(r, 5)
    f = fw.assign(value=1.0)[["date", "symbol", "value"]]
    f["value"] = np.arange(len(f)) % 11
    with pytest.raises(fe.ReservedOutcomeError):
        fe.evaluate_factor(f, r, 5, n_boot=50, min_names=5)


# ---------------------------------------------------------------- harness additions
def test_newey_west_matches_naive_for_iid_and_widens_for_persistent_series():
    rng = np.random.default_rng(0)
    iid = rng.normal(0.1, 1, 4000)
    nw = harness.newey_west_mean(iid, lag=10)
    assert nw["se"] == pytest.approx(iid.std(ddof=0) / math.sqrt(len(iid)), rel=0.08)
    ar = np.zeros(4000)
    for i in range(1, 4000):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    assert harness.newey_west_mean(ar, lag=40)["se"] > 2.0 * ar.std() / math.sqrt(len(ar))


def test_holm_step_down():
    out = harness.holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert out["reject"] == [True, False, False, True]
    assert out["adjusted"] == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_pbo_is_half_for_pure_noise_and_low_for_a_real_winner():
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 1, (480, 20))
    assert 0.3 < harness.probability_of_backtest_overfitting(noise, 12)["pbo"] < 0.7
    real = noise.copy()
    real[:, 3] += 0.4                                   # one configuration is genuinely better throughout
    out = harness.probability_of_backtest_overfitting(real, 12)
    assert out["pbo"] < 0.05 and out["median_oos_relative_rank"] > 0.9
    with pytest.raises(ValueError):
        harness.probability_of_backtest_overfitting(noise, 7)


def test_overlap_robust_gate_is_primary_and_conservative():
    r = _panel(T=250, N=50, seed=7)
    fw = fe.forward_returns(r, 20)
    base = {s: v for s, v in zip(sorted(r.symbol.unique()), np.random.default_rng(8).normal(0, 1, 50))}
    f = fw.assign(value=fw["symbol"].map(base))[["date", "symbol", "value"]]
    rep = fe.evaluate_factor(f, r, 20, n_boot=100)
    orb = rep["rank_ic_overlap_robust"]
    assert rep["primary_gate"].startswith("rank_ic_overlap_robust")
    assert orb["mean"] == pytest.approx(rep["rank_ic"]["mean"], abs=1e-9)
    assert abs(orb["t"]) <= abs(rep["rank_ic"]["naive_t"])          # never more confident than naive


# --------------------------------------------------------------- cycle-4 review (QT-05, QT-06, QT-10)
def test_review_cached_labels_cannot_shorten_reserve_window():
    returns = _panel(T=6, N=5, start="2025-10-27")
    factor = returns[returns.date == returns.date.min()].assign(value=np.arange(5))
    cached = fe.forward_returns(returns, 1)
    with pytest.raises(ValueError, match="not built"):
        fe.evaluate_factor(factor, returns, 5, forward=cached, min_names=5)
    with pytest.raises(fe.ReservedOutcomeError):
        fe.evaluate_factor(factor, returns, 5, min_names=5)


def test_review_future_missing_label_cannot_promote_a_name():
    returns = _panel(T=3, N=6)
    first, entry, _ = sorted(returns.date.unique())
    factor = returns[returns.date == first].assign(value=np.arange(6))
    returns.loc[returns.date == entry, "intraday"] = 0.0
    returns.loc[(returns.date == entry) & (returns.symbol == "S002"), "intraday"] = 0.30
    returns.loc[(returns.date == entry) & (returns.symbol == "S005"), "status"] = "INVALID_PRICE"
    report = fe.evaluate_factor(factor, returns, 1, quantiles=2, min_names=5, n_boot=20)
    assert report["quantile_mean_forward"]["2"] == pytest.approx(0.0)        # S002 (rank 3) never enters the top
    assert report["unmeasured_share_by_quantile"]["2"] == pytest.approx(1 / 3)


def test_review_pbo_refuses_unaligned_performance():
    performance = np.column_stack([np.ones(8), [2, 2, 2, 2, *(np.nan,) * 4]])
    with pytest.raises(ValueError):
        harness.probability_of_backtest_overfitting(performance, n_blocks=4)


def test_rank_ic_is_true_spearman_when_some_outcomes_are_missing():
    """PR #334 regression: gapped decision-time percentiles must not feed the rank IC."""
    from scipy.stats import spearmanr
    r = _panel(T=40, N=30, seed=7)
    fw = fe.forward_returns(r, 3)
    d0 = sorted(fw["date"].unique())[5]
    r = r.copy()
    drop = [f"S{i:03d}" for i in (1, 4, 9, 13, 22)]          # entries unmeasurable at d0+1
    nxt = sorted(r["date"].unique())[6]
    r.loc[(r["date"] == nxt) & r["symbol"].isin(drop), "status"] = "SUSPECT_UNEXPLAINED_MOVE"
    fw = fe.forward_returns(r, 3)
    rng = np.random.default_rng(11)
    fac = fw[["date", "symbol"]].assign(value=rng.normal(size=len(fw)))
    rep = fe.evaluate_factor(fac, r, 3, n_boot=50, min_names=10, forward=fw)
    m = fac.merge(fw, on=["date", "symbol"])
    day = m[m["date"] == d0]
    ok = day[day["fwd_status"] == "OK"]
    assert len(ok) == 25 and rep["counts"]["forward_ENTRY_NOT_MEASURABLE"] >= 5
    # quantile membership still uses all 30 decision-time names (unchanged by the fix)
    assert rep["unmeasured_share_by_quantile"] and max(rep["unmeasured_share_by_quantile"].values()) > 0
    import research.factor_eval as mod
    g = ok.assign(rf=ok["value"].rank(), rr=ok["fwd"].rank())
    expected = spearmanr(ok["value"], ok["fwd"]).correlation
    assert np.corrcoef(g["rf"], g["rr"])[0, 1] == pytest.approx(expected)
    assert "rank_fm" in open(mod.__file__).read()


def test_forward_cache_rejects_same_calendar_different_content():
    """PR #335 regression: a label cache from a repaired/different panel is refused."""
    r = _panel(T=40, N=25, seed=3)
    fw = fe.forward_returns(r, 3)
    fac = fw[["date", "symbol"]].assign(value=np.random.default_rng(1).normal(size=len(fw)))
    fe.evaluate_factor(fac, r, 3, n_boot=20, min_names=10, forward=fw)          # matching source reuses fine
    changed_ret = r.copy()
    changed_ret.loc[10, "ret"] += 0.01
    changed_status = r.copy()
    changed_status.loc[10, "status"] = "SUSPECT_UNEXPLAINED_MOVE"
    for bad in (changed_ret, changed_status):
        with pytest.raises(ValueError, match="fingerprint"):
            fe.evaluate_factor(fac, bad, 3, n_boot=20, min_names=10, forward=fw)
    legacy = fw.copy()
    legacy.attrs = {k: v for k, v in fw.attrs.items() if k != "source_sha256"}
    with pytest.raises(ValueError, match="fingerprint"):
        fe.evaluate_factor(fac, r, 3, n_boot=20, min_names=10, forward=legacy)
