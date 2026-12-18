"""P2/P3 native discovery cycle v1: catalogue priors -> plan -> gate -> counted trial -> screen ->
online FDR -> learn. Synthetic panel (labelled synthetic) with ONE planted mechanism (short-term
reversal) and noise elsewhere; deterministic."""
import json

import numpy as np
import pandas as pd
import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.native_discovery import catalogue as CAT
from research.native_discovery import engine as ENG
from research.native_discovery import fdr as FDR
from research.native_discovery.learning import Learner


def _panel(tmp_path, n=90, start="2022-06-01", end="2024-10-31", strength=-0.35, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    T = len(days)
    r = np.zeros((T, n))
    eps = rng.normal(0, 0.02, size=(T, n))
    for t in range(T):
        past = r[max(0, t - 5):t].sum(axis=0) if t else 0
        r[t] = strength * past / 5 + eps[t]                       # planted short-term reversal
    gap = 0.3 * r
    intra = (1 + r) / (1 + gap) - 1
    syms = [f"S{i:03d}" for i in range(n)]
    rows_r, rows_b = [], []
    for j, s in enumerate(syms):
        for t, d in enumerate(days):
            rows_r.append({"date": d, "symbol": s, "ret": r[t, j] if t else np.nan, "gap_ret": gap[t, j] if t else np.nan,
                           "intraday": intra[t, j], "status": "OK" if t else "FIRST_OBSERVATION"})
            rows_b.append({"date": d, "symbol": s, "volume": float(rng.lognormal(10, 0.3)), "turnover_lacs": 500.0,
                           "deliv_pct": float(rng.uniform(20, 60)), "ordinary": True})
    pdir = tmp_path / "panel"; pdir.mkdir()
    pd.DataFrame(rows_r).to_parquet(pdir / "returns.parquet")
    pd.DataFrame(rows_b).to_parquet(pdir / "bars.parquet")
    (pdir / "integrity.json").write_text(json.dumps({"first": start, "last": end, "reserve_boundary": "2025-11-01",
                                                     "content_sha256": {"returns.parquet": "synthetic"}}))
    return pdir


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    return tmp_path


def test_catalogue_priors_and_p2_ingest_are_idempotent_and_safe(stores):
    pri = CAT.priors()
    assert pri["M-RV-STR"]["class"] == "SEARCHABLE" and pri["M-VOL-LOWVOL"]["class"] == "CONSUMED"
    assert pri["M-FUN-VALUE"]["class"] == "BLOCKED"
    first = CAT.ingest()
    assert first["written"] > 0 and first["conflicts"] == []
    again = CAT.ingest()
    assert again["written"] == 0 and again["already"] == first["written"]
    leads = [b for b in SM.list_beliefs() if b["signal"].startswith("mechanism:")]
    assert leads and all(b["status"] == SM.WATCH for b in leads)          # literature is never ACTIVE


def test_lord_plus_plus_spends_a_place_per_test_and_controls_levels():
    st = FDR.LordState()
    lv1 = st.level()
    assert 0 < lv1 < st.w0
    rej, _ = st.test("t1", 1e-6)
    assert rej and st.rejections == [1]
    assert st.level() > lv1 * 0.5                                         # a discovery earns wealth back
    st.test("t2", 0.9)
    assert st.tests == 2 and len(st.history) == 2
    with pytest.raises(ValueError):
        st.test("t3", float("nan"))


def test_one_cycle_finds_the_planted_mechanism_and_learns(stores, tmp_path):
    pdir = _panel(tmp_path)
    root = tmp_path / "native"
    rep = ENG.run_cycle(pdir, root, budget=7, n_boot=100)
    trials = {t["primitive"]: t for t in rep["trials"]}
    assert set(trials) == {p.name for p in ENG.PR.PRIMITIVES if CAT.priors()[p.mechanism]["class"] == "SEARCHABLE"} - \
        {r["primitive"] for r in rep["refused"]}
    assert trials["reversal_5"]["status"] == "PROMISING"
    assert all(t["round_trip_cost"] == 0.00456 for t in trials.values())
    noise = [t for name, t in trials.items() if name not in ("reversal_5", "max5_of_21", "overnight_mean_21",
                                                                "intraday_mean_21", "same_month_5y")]
    assert all(t["status"] == "INCONCLUSIVE" for t in noise)              # volume / delivery are pure noise
    assert all(t["promotion_eligible"] is False for t in trials.values())
    # every trial is a registered, spent DISCOVERY row with gate identity and a result
    rows = [r for r in REG.list_experiments() if "Native screen" in r["name"]]
    assert len(rows) == len(trials)
    for r in rows:
        w = json.loads(r["data_window"])
        assert w["stage"] == "DISCOVERY" and w["gate"]["end"] == "2024-10-31" and r["result"]
    # learning: the reversal mechanism's posterior rose above its catalogue prior
    learner = Learner(root / "mechanisms.json", CAT.priors())
    assert learner.state["M-RV-STR"].mean > CAT.priors()["M-RV-STR"]["prior_mean"]
    assert FDR.load(root / "lord.json").tests == sum(1 for t in trials.values() if t["p_two_sided"] is not None)
    # memory keeps every outcome, negative and inconclusive included
    prim = [b for b in SM.list_beliefs() if b["signal"].startswith("primitive:")]
    assert len(prim) == len(trials)


def test_a_completed_trial_is_never_rerun(stores, tmp_path):
    pdir = _panel(tmp_path, n=40, start="2023-06-01")
    root = tmp_path / "native"
    first = ENG.run_cycle(pdir, root, budget=2, n_boot=50)
    second = ENG.run_cycle(pdir, root, budget=2, n_boot=50)
    assert not set(first["planned"]) & set(second["planned"])
    assert FDR.load(root / "lord.json").tests <= 4


def test_outcome_windows_never_reach_validation(stores, tmp_path):
    pdir = _panel(tmp_path, n=40, start="2024-01-01")
    rep = ENG.run_cycle(pdir, tmp_path / "native", budget=1, n_boot=50)
    for t in rep["trials"]:
        assert t["last_date"] <= "2024-10-31"


def test_search_selects_on_part_a_and_tests_once_on_part_b(stores, tmp_path):
    pdir = _panel(tmp_path, n=60, start="2021-01-01", end="2024-10-31")
    root = tmp_path / "native"
    rep = ENG.run_search(pdir, root, budget=60, generations=2, seed=3, n_boot=50)
    assert rep["winner"] is not None
    diagnostic = rep["top5_diagnostic"]
    assert diagnostic["direction_from_search"] == np.sign(rep["winner"]["part_a_mean_ic"])
    assert diagnostic["status"] == "DESCRIPTIVE_ONLY"
    assert diagnostic["top5_gross"] - diagnostic["top5_net"] == pytest.approx(.00456)
    assert any(f in rep["winner"]["expr"] for f in ("ret", "gap_ret", "intraday"))   # the planted mechanism
    assert rep["status"] == "PROMISING"
    assert rep["first_date"] >= "2023-01-02" and rep["last_date"] <= "2024-10-31"     # part B only
    assert FDR.load(root / "lord.json").tests == 1                                      # one counted trial
    row = next(r for r in REG.list_experiments() if r["name"].startswith("Native search"))
    w = json.loads(row["data_window"])
    assert w["search"]["evaluated"] == rep["search"]["evaluated"] and w["search"]["part_a_end"] == "2022-12-30"
    assert json.loads(row["result"])["promotion_eligible"] is False


def test_search_on_pure_noise_is_not_promoted(stores, tmp_path):
    pdir = _panel(tmp_path, n=60, start="2021-01-01", end="2024-10-31", strength=0.0, seed=11)
    rep = ENG.run_search(pdir, tmp_path / "native", budget=60, generations=2, seed=5, n_boot=50)
    assert rep.get("status") in (None, "INCONCLUSIVE")                # selection on A does not survive B
