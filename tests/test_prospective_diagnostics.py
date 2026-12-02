"""Intermediate diagnostics: cross-sectional, overlap-aware, admissible formations only, scheduled looks.
Synthetic and network-free; outcomes are generated from the stored predictions so a planted signal is known."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from research.prospective import diagnostics as D
from research.prospective import shadow_research as R
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze, _outcome

IST = timezone(timedelta(hours=5, minutes=30))
SESSIONS = [str(d.date()) for d in pd.bdate_range("2026-12-01", periods=26)]


@pytest.fixture(autouse=True)
def _fast_identity(monkeypatch):
    monkeypatch.setattr(R, "code_sha256", lambda root=None: "c" * 64)


def _world(tmp_path, signal: float, seed: int = 0, horizons=(1, 5)):
    c, ledger = _collector(tmp_path), tmp_path / "ledger"
    for k, d in enumerate(SESSIONS[:-5]):
        _freeze(c, d, seed=k)
        R.run(c, ledger, now=EVENING(d))
    rng = np.random.default_rng(seed)
    for k, d in enumerate(SESSIONS[:-5]):
        ranks = {r["isin"]: r["rank"] for r in json.loads((ledger / "predictions" / f"{d}.json").read_text())[
            "models"]["R2_residual_momentum"]["rows"]}
        for h in horizons:
            window = SESSIONS[k + 1:k + 1 + h]
            excess = {i: signal * (ranks[i] - 0.5) + float(rng.normal(0, 0.01)) for i in ranks}
            _outcome(c, d, h, window, excess)
    return c, ledger


def test_a_planted_ranking_signal_is_found_with_an_overlap_aware_interval(tmp_path):
    c, ledger = _world(tmp_path, signal=0.02)
    out = D.compute(c, ledger)
    r2 = out["candidates"]["R2_residual_momentum"]["horizons"]
    assert r2["1"]["formations"] == 21 and r2["1"]["rank_ic"]["mean"] > 0.4 and r2["1"]["rank_ic"]["ci_lower"] > 0
    assert r2["1"]["rank_ic"]["bh_q"] < 0.05 and r2["1"]["top_quintile_minus_basket"]["mean"] > 0
    assert r2["5"]["rank_ic"]["n_eff_formations"] == pytest.approx(r2["5"]["formations"] / 5, abs=0.1)
    assert r2["1"]["book_net_minus_basket"]["n"] == 21 and r2["1"]["calibration"]["bins"]
    assert r2["1"]["deterioration"]["recent"]["n"] == 7
    assert out["authority"].startswith("none")


def test_no_signal_gives_an_interval_that_covers_zero(tmp_path):
    c, ledger = _world(tmp_path, signal=0.0, seed=3)
    ic = D.compute(c, ledger)["candidates"]["R2_residual_momentum"]["horizons"]["1"]["rank_ic"]
    assert ic["ci_lower"] < 0 < ic["ci_upper"]


def test_late_or_foreign_predictions_are_not_admitted(tmp_path, monkeypatch):
    c, ledger = _world(tmp_path, signal=0.02, horizons=(1,))
    n = D.compute(c, ledger)["formations_admitted"]
    # a prediction published after its window's first open is inadmissible
    d = SESSIONS[-5]
    _freeze(c, d, seed=99)
    R.run(c, ledger, now=EVENING(SESSIONS[-4]) + timedelta(days=1))
    _outcome(c, d, 1, [SESSIONS[-4]], {f"INE{i:03d}A01011": 0.0 for i in range(40)})
    assert D.compute(c, ledger)["formations_admitted"] == n
    # predictions under another code identity are never pooled
    p = ledger / "predictions" / f"{SESSIONS[0]}.json"
    body = json.loads(p.read_text())
    body["code_sha256"] = "d" * 64
    p.chmod(0o644)
    p.write_text(json.dumps(body))
    assert D.compute(c, ledger)["formations_admitted"] == n - 1


def test_looks_are_scheduled_monthly_and_ledgered(tmp_path):
    c, ledger = _world(tmp_path, signal=0.02, horizons=(1,))
    looks = tmp_path / "looks"
    first = D.look(c, ledger, looks, now=datetime(2027, 1, 4, 18, tzinfo=IST))
    assert first["look"]["k"] == 1 and first["look"]["scheduled"] and "boundary_z" not in first["look"]
    with pytest.raises(ValueError):
        D.look(c, ledger, looks, now=datetime(2027, 1, 20, 18, tzinfo=IST))
    extra = D.look(c, ledger, looks, now=datetime(2027, 1, 20, 18, tzinfo=IST), reason="data-quality: missing basket")
    assert not extra["look"]["scheduled"] and extra["look"]["k"] == 2
    feb = D.look(c, ledger, looks, now=datetime(2027, 2, 1, 18, tzinfo=IST))
    assert feb["look"]["scheduled"] and feb["look"]["k"] == 3
    import hashlib
    led = [json.loads(x) for x in (looks / "looks.jsonl").read_text().splitlines()]
    assert led[0]["output_sha256"] == hashlib.sha256((looks / "look-001.json").read_bytes()).hexdigest()


def test_persistence_needs_no_outcomes(tmp_path):
    c, ledger = _world(tmp_path, signal=0.0, horizons=(1,))
    p = D.persistence(ledger, "R2_residual_momentum")
    assert p["pairs"] == 20 and p["rank_autocorrelation_mean"] is not None and 0 <= p["book_daily_turnover_mean"] <= 1


def test_block_means_are_calibrated_on_overlapping_noise_at_one_look():
    """An overlapping (moving-average) null series must not be called significant more often than alpha at a
    single look, and a real mean must be found. (Across repeated looks only the confirmatory path is controlled.)"""
    rng = np.random.default_rng(7)
    h, fp_bm, n_rep = 20, 0, 300
    for _ in range(n_rep):
        e = rng.normal(0, 0.1, 400 + h)
        x = np.convolve(e, np.ones(h) / h, mode="valid")[:400]        # overlapping, like daily h-session ICs
        fp_bm += (D.block_means_test(x, h)["p_one_sided"] or 1) < 0.05
    assert fp_bm / n_rep < 0.09
    x = np.convolve(rng.normal(0.05, 0.1, 2000 + h), np.ones(h) / h, mode="valid")[:2000]
    assert D.block_means_test(x, h)["p_one_sided"] < 0.01
    assert D.block_means_test(np.arange(10.0), 1)["blocks"] == 10           # h = 1: no overlap, nothing dropped


def test_the_withdrawn_plugin_bound_is_gone_and_was_anti_conservative_under_repeated_looks():
    """Independent review H1: re-estimating sigma at every look crosses far more often than alpha."""
    from research.prospective import robustness as RB
    assert not hasattr(D, "sequential_bound") and not hasattr(D, "boundary_z")
    rng = np.random.default_rng(11)
    crossed = 0
    for _ in range(200):
        bm = rng.normal(0, 0.1, 24)                                       # independent null block means
        crossed += any(RB._plugin_sequential_bound(bm[:k], 1)["crossed"] for k in range(2, 25))
    assert crossed / 200 > 0.07


def _rows(sessions, ends, ics):
    return [{"session": s, "window_end": e, "ic_factor_neutral": v} for s, e, v in zip(sessions, ends, ics)]


def test_confirmatory_uses_non_overlapping_formations_and_never_falls_back():
    """Amendment 3: R2c's information horizon is 20 sessions; non-overlapping selection is by dates alone."""
    d = [str(x.date()) for x in pd.bdate_range("2027-01-01", periods=420)]
    cid = "R2c_information_diffusion"
    h = D.CONFIRMATORY[cid]["h"]
    assert h == 20 and D.CONFIRMATORY[cid]["looks"] == (12, 18, 24)
    rows = _rows(d[:300], [d[i + h] for i in range(300)], [0.05] * 300)
    used = D.nonoverlapping(rows)
    assert [r["session"] for r in used][:4] == [d[0], d[21], d[42], d[63]] and len(used) == 15
    none = D.confirmatory(rows, cid, factor_neutral_available=False)
    assert none["status"].startswith("UNAVAILABLE") and none["family_size"] == D.FAMILY_SIZE
    rng = np.random.default_rng(1)
    out = D.confirmatory(_rows(d[:300], [d[i + h] for i in range(300)], list(rng.normal(0.0, 0.05, 300))), cid,
                         factor_neutral_available=True)
    assert out["status"] == "CONTINUE" and [x["formations"] for x in out["looks_done"]] == [12]
    assert out["calibration"] == "envelope" and out["test_statistic"] == "AJ"


def test_confirmatory_counts_formations_without_a_statistic_instead_of_dropping_them():
    """ChatGPT QT-GS-02: missing observations need an explicit policy and a coverage ledger. A formation whose
    factor-neutral IC could not be computed stays in the series as missing; looks count VALID formations only."""
    d = [str(x.date()) for x in pd.bdate_range("2027-01-01", periods=420)]
    cid = "R2c_information_diffusion"
    ics = list(np.random.default_rng(2).normal(0.0, 0.05, 300))
    used_sessions = {r["session"] for r in D.nonoverlapping(_rows(d[:300], [d[i + 20] for i in range(300)], ics))}
    for i, s in enumerate(d[:300]):
        if s in (d[21], d[63]):
            ics[i] = None                                   # two used formations without a statistic
    out = D.confirmatory(_rows(d[:300], [d[i + 20] for i in range(300)], ics), cid, factor_neutral_available=True)
    assert d[21] in used_sessions and out["formations_without_statistic"] == 2
    first = out["looks_done"][0]
    assert first["formations"] == 12 and first["planned_formations"] == 14
    assert first["missing_share"] == pytest.approx(2 / 14)


def test_statistical_sectors_use_only_past_returns():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2026-01-01", periods=300)
    load = rng.normal(0, 1, (50, 3))
    f = rng.normal(0, 0.01, (300, 3))
    ret = pd.DataFrame(f @ load.T + rng.normal(0, 0.005, (300, 50)), index=idx,
                       columns=[f"INE{i:03d}" for i in range(50)])
    cut = str(idx[260].date())
    a = D.statistical_sectors(ret, cut, k=3)
    later = ret.copy()
    later.iloc[261:] = 99.0                                   # the future changes: loadings must not
    b = D.statistical_sectors(later, cut, k=3)
    assert a.shape == (50, 3) and np.allclose(np.abs(a.to_numpy()), np.abs(b.to_numpy()))
    # the components span the true factor space
    r2 = [np.linalg.lstsq(np.column_stack([np.ones(50), a.to_numpy()]), load[:, j], rcond=None)[1] for j in range(3)]
    assert all(float(x[0]) < 0.5 * float(((load[:, j] - load[:, j].mean()) ** 2).sum()) for j, x in enumerate(r2))


def test_persistence_never_pairs_predictions_from_another_spec_or_code_version(tmp_path):
    """Review L9: a prediction file written by a different code (or spec) version is not paired with its
    neighbours; the files around it are paired with each other instead."""
    c, ledger = _world(tmp_path, signal=0.0, horizons=(1,))
    pf = ledger / "predictions" / f"{SESSIONS[10]}.json"
    body = json.loads(pf.read_text())
    body["code_sha256"] = "d" * 64
    pf.chmod(0o644)                                   # the ledger writes predictions read-only
    pf.write_text(json.dumps(body))
    assert D.persistence(ledger, "R2_residual_momentum")["pairs"] == 19      # 21 files, one excluded: 20 -> 19 pairs


def test_one_session_blocks_use_every_formation():
    """Review L5: 1-session outcome windows of consecutive formations do not overlap, so h = 1 uses every
    formation (it used every other one: half the data for no validity gain)."""
    x = list(np.random.default_rng(0).normal(0, 1, 40))
    assert D.block_means_test(x, 1)["blocks"] == 40 and D.block_means_test(x, 5)["blocks"] == 4
