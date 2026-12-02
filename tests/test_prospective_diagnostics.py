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
    assert first["look"]["k"] == 1 and first["look"]["scheduled"] and first["look"]["boundary_z"] > 9
    with pytest.raises(ValueError):
        D.look(c, ledger, looks, now=datetime(2027, 1, 20, 18, tzinfo=IST))
    extra = D.look(c, ledger, looks, now=datetime(2027, 1, 20, 18, tzinfo=IST), reason="data-quality: missing basket")
    assert not extra["look"]["scheduled"] and extra["look"]["k"] == 2
    feb = D.look(c, ledger, looks, now=datetime(2027, 2, 1, 18, tzinfo=IST))
    assert feb["look"]["scheduled"] and feb["look"]["k"] == 3
    import hashlib
    led = [json.loads(x) for x in (looks / "looks.jsonl").read_text().splitlines()]
    assert led[0]["output_sha256"] == hashlib.sha256((looks / "look-001.json").read_bytes()).hexdigest()
    assert D.boundary_z(24) == pytest.approx(1.96, abs=0.01)


def test_persistence_needs_no_outcomes(tmp_path):
    c, ledger = _world(tmp_path, signal=0.0, horizons=(1,))
    p = D.persistence(ledger, "R2_residual_momentum")
    assert p["pairs"] == 20 and p["rank_autocorrelation_mean"] is not None and 0 <= p["book_daily_turnover_mean"] <= 1


def test_block_means_and_sequential_bound_are_calibrated_on_overlapping_noise():
    """An overlapping (moving-average) null series must not be called significant more often than alpha, and a
    real mean must be found."""
    rng = np.random.default_rng(7)
    h, fp_bm, fp_seq, n_rep = 20, 0, 0, 300
    for _ in range(n_rep):
        e = rng.normal(0, 0.1, 400 + h)
        x = np.convolve(e, np.ones(h) / h, mode="valid")[:400]        # overlapping, like daily h-session ICs
        fp_bm += (D.block_means_test(x, h)["p_one_sided"] or 1) < 0.05
        fp_seq += D.sequential_bound(x, h)["crossed"]
    assert fp_bm / n_rep < 0.09 and fp_seq / n_rep < 0.06
    x = np.convolve(rng.normal(0.05, 0.1, 2000 + h), np.ones(h) / h, mode="valid")[:2000]
    assert D.block_means_test(x, h)["p_one_sided"] < 0.01 and D.sequential_bound(x, h)["crossed"]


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
