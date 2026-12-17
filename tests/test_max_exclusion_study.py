"""MAX exclusion filter study: identical books, after-cost difference, one frozen look. Synthetic data only."""
import json

import numpy as np
import pandas as pd
import pytest

from research import max_exclusion_study as X
from research import registry as REG
from research import scientific_memory as SM
from research.knowledge_ledger import ingest as ING

PREREG = X.REPO / "research" / "preregistered" / "pr_2026_12_17_max5_exclusion_legacy.json"


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    ING.ingest()
    return tmp_path


def _wide(n_dates=400, n=120, planted=-0.02, seed=7):
    """MAX is planted: the top-MAX fifth earns `planted` per 10-session window more than the rest."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n_dates)
    syms = [f"S{i:03d}" for i in range(n)]
    maxv = pd.DataFrame(rng.uniform(0.01, 0.08, size=(n_dates, n)), index=dates, columns=syms)
    noise = rng.normal(0.004, 0.03, size=(n_dates, n))
    top = maxv.rank(axis=1, ascending=False, method="first") <= int(np.ceil(0.2 * n))
    fwd = pd.DataFrame(noise, index=dates, columns=syms) + top.astype(float) * planted
    elig = pd.DataFrame(True, index=dates, columns=syms)
    ret = pd.DataFrame(rng.normal(0.0005, 0.02, size=(n_dates, n)), index=dates, columns=syms)
    return maxv, elig, fwd, ret


def test_books_are_identical_except_the_excluded_fifth():
    maxv, elig, fwd, _ = _wide(n_dates=40)
    t = X.build_books(maxv, elig, fwd, list(maxv.index[::10]), one_way_cost=0.0)
    r = t.iloc[0]
    assert r["base_n"] == 120 and r["filt_n"] == 96 and r["n_excluded"] == 24
    assert r["base_turnover"] == r["filt_turnover"] == 1.0          # the first formation pays a full entry in both


def test_a_missing_outcome_takes_the_formations_worst_gross_in_both_books():
    maxv, elig, fwd, _ = _wide(n_dates=20)
    d = maxv.index[0]
    keep = maxv.loc[d].sort_values().index[0]                      # lowest MAX: in both books
    fwd.loc[d, keep] = np.nan
    t = X.build_books(maxv, elig, fwd, [d], one_way_cost=0.0)
    worst = fwd.loc[d].drop(keep).min()
    base = fwd.loc[d].fillna(worst).mean()
    assert t.iloc[0]["missing_outcomes"] == 1 and t.iloc[0]["base_gross"] == pytest.approx(base)


def test_costs_follow_drift_adjusted_turnover():
    maxv, elig, fwd, _ = _wide(n_dates=40)
    maxv.iloc[:] = np.tile(np.linspace(0.01, 0.08, 120), (40, 1))   # the same names excluded every time
    t = X.build_books(maxv, elig, fwd, list(maxv.index[::10]), one_way_cost=0.01)
    later = t.iloc[1:]
    assert (later["filt_turnover"] < 1.0).all() and (later["filt_cost"] == later["filt_turnover"] * 0.01).all()


def test_a_planted_exclusion_edge_passes_and_a_null_does_not():
    maxv, elig, fwd, _ = _wide(planted=-0.02)
    dec = list(maxv.index[::10])
    good = X.summarise(X.build_books(maxv, elig, fwd, dec), periods_per_year=25.0)
    assert good["verdict"] == "PASS" and good["primary_mean_net_difference_per_period"] > 0
    maxv, elig, fwd, _ = _wide(planted=0.0, seed=11)
    null = X.summarise(X.build_books(maxv, elig, fwd, dec), periods_per_year=25.0)
    assert null["passed"] == 0


def test_too_few_names_skips_a_formation():
    maxv, elig, fwd, _ = _wide(n_dates=20, n=30)
    t = X.build_books(maxv, elig, fwd, [maxv.index[0]], min_names=50)
    assert "fewer than 50" in t.iloc[0]["skipped"]


def test_the_frozen_preregistration_is_intact():
    pre = json.loads(PREREG.read_text())
    for rel, want in pre["code_sha256"].items():
        assert X._sha(X.REPO / rel) == want, f"{rel} changed after the freeze"


def _copy(tmp_path, **sample):
    pre = json.loads(PREREG.read_text())
    pre["id"] = "PR-TEST-EXCLUSION"
    pre["sample"].update(sample)
    p = tmp_path / "pr.json"
    p.write_text(json.dumps(pre))
    return p


def test_one_look_registered_before_data_and_never_again(stores, tmp_path):
    maxv, elig, fwd, ret = _wide(planted=-0.02)
    seen = {}

    def load():
        seen["rows"] = len(REG.list_experiments())
        return maxv, elig, fwd, ret
    before = len(REG.list_experiments())
    out = X.run(_copy(tmp_path), tmp_path / "legacy-panel", _load=load)
    assert seen["rows"] == before + 1                                  # the row exists before any data is read
    assert out["status"] == "PROMOTED" and out["verdict"] == "PASS"
    w = json.loads(REG.get_experiment(out["hypothesis_id"])["data_window"])
    assert w["programme"] == X.PROGRAMME and "primitive" not in w      # never mistaken for an IC confirmation
    with pytest.raises(X.Refused, match="one look only"):
        X.run(_copy(tmp_path), tmp_path / "legacy-panel", _load=load)


def test_drift_and_invalid_windows_are_refused_before_anything_is_written(stores, tmp_path):
    before = len(REG.list_experiments())
    pre = json.loads(PREREG.read_text())
    pre["code_sha256"]["research/max_exclusion_study.py"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(pre))
    with pytest.raises(X.Refused, match="definition drift"):
        X.run(bad, tmp_path, _load=lambda: None)
    with pytest.raises(X.Refused, match="invalid registered window"):
        X.run(_copy(tmp_path, reserve_boundary="2026-01-01"), tmp_path, _load=lambda: None)
    assert len(REG.list_experiments()) == before


def test_the_lifecycle_never_reads_it_as_a_mechanism_confirmation(stores, tmp_path):
    from research.native_discovery import lifecycle as LC
    maxv, elig, fwd, ret = _wide(planted=-0.02)
    out = X.run(_copy(tmp_path), tmp_path / "legacy-panel", _load=lambda: (maxv, elig, fwd, ret))
    assert all(c["hypothesis_id"] != out["hypothesis_id"] for c in LC.confirmations())
