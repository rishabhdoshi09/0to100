"""Upstox shadow ledger: registered before outcomes, never pooled with NSE, every measure, no premature claim."""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from research.prospective import shadow_upstox as su

IST = timezone(timedelta(hours=5, minutes=30))
EVENING = lambda d: datetime.combine(date.fromisoformat(d), datetime.min.time(), IST) + timedelta(hours=19)


def _collector(tmp_path, schema="prospective-eod-upstox/1"):
    c = tmp_path / "collector"
    (c / "freezes").mkdir(parents=True)
    (c / "CONFIG.json").write_text(json.dumps({"schema": schema, "cost_bps_round_trip": 32}))
    return c


def _freeze(c, session, n=40, seed=0, signal=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        f = {k: float(rng.normal()) for k in su.LEARNER_FEATURES}
        f["mom_12_1"] = float(i)                      # B1 ranks names in index order
        f["vol_60"] = float(n - i)                    # D1: low index = high vol = more downside
        if signal is not None:
            f["turnover_ratio_5_20"] = float(signal[i])
        rows.append({"isin": f"INE{i:03d}A01011", "symbol": f"S{i}", "eligible": True, "reasons": [], "features": f})
    rows.append({"isin": "INE999A01011", "symbol": "ILLQ", "eligible": False, "reasons": ["ILLIQUID"], "features": {}})
    body = json.dumps({"session": session, "rows": rows})
    (c / "freezes" / f"{session}.json").write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    with open(c / "chain.jsonl", "a") as fh:                       # committed as the collector commits a freeze
        fh.write(json.dumps({"kind": "FREEZE", "session": session, "sha256": sha}) + "\n")
    (c / "receipts" / "publish").mkdir(parents=True, exist_ok=True)
    (c / "receipts" / "publish" / f"{session}.json").write_text(json.dumps({"freeze_sha256": sha, "on_time": True}))
    _session(c, session)


def _session(c, d):
    (c / "receipts" / "source").mkdir(parents=True, exist_ok=True)
    (c / "receipts" / "source" / f"{d}.json").write_text(json.dumps({"status": "SESSION"}))


def _outcome(c, session, h, window, excess):
    raw = (c / "freezes" / f"{session}.json").read_bytes()
    for w in window:
        _session(c, w)
    d = c / "outcomes" / session
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"isin": k, "status": "OK", "excess": e, "gross": e + 0.001, "net": e + 0.001 - 0.0032}
            for k, e in excess.items()]                                   # as the collector writes them
    rows.append({"isin": "INE040A01011", "status": "NO_ENTRY", "excess": None, "net": None})
    (d / f"h{h:02d}.json").write_text(json.dumps({"status": "MATURED", "freeze_sha256": hashlib.sha256(raw).hexdigest(),
                                                  "window": window, "rows": rows, "basket_gross": 0.001,
                                                  "counts": {"OK": len(excess), "NO_ENTRY": 1}}))


def test_predictions_register_identity_availability_and_an_inactive_learner(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    rep = su.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    assert rep["written"] == ["2026-12-01"] and rep["learner"] == "INACTIVE"
    p = json.loads((tmp_path / "ledger" / "predictions" / "2026-12-01.json").read_text())
    assert p["spec_sha256"] == su.spec_sha256() and p["eligible"] == 40 and p["feature_availability"]["vol_60"] == 40
    d1 = {r["isin"]: r for r in p["models"]["D1_downside_vol_60"]["rows"]}
    assert d1["INE000A01011"]["p_down"] == pytest.approx(0.15) and d1["INE039A01011"]["p_down"] == pytest.approx(0.05)
    assert p["models"][su.LEARNER_ID]["status"] == "INACTIVE" and p["models"][su.LEARNER_ID]["rows"] == []
    assert json.loads((tmp_path / "ledger" / "receipts" / "2026-12-01.json").read_text())["prediction_sha256"]


def test_the_ledger_reads_the_upstox_series_only_and_lives_outside_it(tmp_path):
    nse = _collector(tmp_path, schema="prospective-eod/1")
    _freeze(nse, "2026-12-01")
    with pytest.raises(ValueError, match="never pooled"):
        su.run(nse, tmp_path / "ledger", now=EVENING("2026-12-01"))
    (tmp_path / "up").mkdir()
    c = _collector(tmp_path / "up")
    _freeze(c, "2026-11-30")
    _freeze(c, "2026-12-01")
    with pytest.raises(ValueError, match="outside"):
        su.run(c, c / "ledger", now=EVENING("2026-12-01"))
    rep = su.run(c, tmp_path / "ledger2", now=EVENING("2026-12-01"))
    assert rep["before_spec"] == ["2026-11-30"] and rep["written"] == ["2026-12-01"]
    assert su.run(c, tmp_path / "ledger2", now=EVENING("2026-12-01"))["already"] == ["2026-12-01"]


def test_every_measure_is_reported_and_no_claim_without_a_learner(tmp_path):
    c = _collector(tmp_path)
    for s in ("2026-12-01", "2026-12-02"):
        _freeze(c, s)
    su.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    _outcome(c, "2026-12-01", 1, ["2026-12-02"], {f"INE{i:03d}A01011": (i - 20) / 1000 for i in range(40)})
    su.run(c, tmp_path / "ledger", now=EVENING("2026-12-02"))
    _outcome(c, "2026-12-02", 1, ["2026-12-03"], {f"INE{i:03d}A01011": (i - 20) / 1000 for i in range(40)})
    ev = su.evaluate(c, tmp_path / "ledger")["horizons"]["1"]
    # Same conservative non-overlap rule as the NSE ledger: a freeze is used only strictly after the previous
    # used window's last session, so consecutive daily h=1 formations alternate.
    assert ev["skipped"]["outcome_before_prediction"] == 0 and len(ev["formations"]) == 1
    assert ev["skipped"]["overlap"] == 1
    b1 = ev["formations"][0]["B1_mom_12_1"]
    assert b1["rank_ic"] == pytest.approx(1.0) and b1["brier_skill"] > 0 and b1["expected_excess_skill"] > 0
    assert b1["top_quintile_net_excess"] > 0 and b1["downside_auc"] == pytest.approx(1.0)
    d1 = ev["formations"][0]["D1_downside_vol_60"]
    assert d1["downside_auc"] == pytest.approx(1.0) and d1["downside_brier_skill"] is not None
    assert ev["formations"][0]["missing_outcome_share"] == 0.0 and ev["summary"]["coverage"]["formations"] == 1
    assert ev["calibration_bins"]["B1_mom_12_1"] and ev["claim_status"] == "NOT_PRESPECIFIED"
    ev5 = su.evaluate(c, tmp_path / "ledger")["horizons"]["5"]
    assert ev5["claim_status"] == "NO_ACTIVE_LEARNER" and ev5["learning_claim_allowed"] is False


def test_a_prediction_published_after_the_window_opens_is_never_scored(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    su.run(c, tmp_path / "ledger", now=datetime(2026, 12, 2, 4, 0, tzinfo=timezone.utc))     # 09:30 IST
    _outcome(c, "2026-12-01", 1, ["2026-12-02"], {f"INE{i:03d}A01011": i / 1000 for i in range(40)})
    ev = su.evaluate(c, tmp_path / "ledger")["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["committed_after_window_open"] == 1


def _matured_history(c, months_back_sessions, signal):
    """Freezes with h=5 outcomes over consecutive weeks, every window ending before December."""
    sessions = []
    d = date(2026, 1, 5)
    while len(sessions) < months_back_sessions:
        sessions.append(d)
        d += timedelta(days=7)
    for k, s in enumerate(sessions):
        _freeze(c, str(s), seed=k, signal=signal)
        end = s + timedelta(days=5)
        _outcome(c, str(s), 5, [str(s + timedelta(days=i)) for i in range(1, 6)][:4] + [str(end)],
                 {f"INE{i:03d}A01011": float(signal[i]) / 100 for i in range(40)})
    return sessions


def test_the_learner_waits_for_36_formations_then_fits_only_on_the_past(tmp_path):
    signal = np.linspace(-1, 1, 40)
    c = _collector(tmp_path)
    _matured_history(c, 35, signal)
    _freeze(c, "2026-12-01", signal=signal)
    su.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    p = json.loads((tmp_path / "ledger" / "predictions" / "2026-12-01.json").read_text())
    assert p["models"][su.LEARNER_ID]["status"] == "INACTIVE"

    (tmp_path / "b").mkdir()
    c2 = _collector(tmp_path / "b")
    _matured_history(c2, 40, signal)
    _freeze(c2, "2026-12-01", signal=signal)
    su.run(c2, tmp_path / "ledger2", now=EVENING("2026-12-01"))
    p2 = json.loads((tmp_path / "ledger2" / "predictions" / "2026-12-01.json").read_text())
    l1 = p2["models"][su.LEARNER_ID]
    assert l1["predicted"] == 40 and l1["model_sha256"]
    ranks = {r["isin"]: r["rank"] for r in l1["rows"]}
    assert ranks["INE039A01011"] > ranks["INE000A01011"]           # learned the turnover-ratio signal
    learners = list((tmp_path / "ledger2" / "learners").glob("*.json"))
    assert len(learners) == 1 and all(s < "2026-12-01" for s in json.loads(learners[0].read_text())["trained_on"])


def test_frozen_vs_adaptive_needs_the_minimum_and_both_bounds():
    def pair(lic, b1, b2):
        return {"paired": {"B1_mom_12_1": {"n": 40, "ic_learner": lic, "ic_baseline": b1},
                           "B2_dist_52wh": {"n": 40, "ic_learner": lic, "ic_baseline": b2}}, "rank_ic": lic}
    rows = [{"scoreable": True, su.LEARNER_ID: pair(0.10 + 0.01 * (k % 3), 0.0, 0.01),
             "B1_mom_12_1": {"rank_ic": 0.0}, "B2_dist_52wh": {"rank_ic": 0.01}} for k in range(36)]
    comp, claim = su._frozen_vs_adaptive(rows[:20], 36)
    assert claim == "INSUFFICIENT"
    comp, claim = su._frozen_vs_adaptive(rows, 36)
    assert claim == "LEARNING_ADDS_INFORMATION" and comp["bounds"]["B1_mom_12_1"]["lower_95"] > 0
    worse = [{**r, su.LEARNER_ID: pair(-0.05, 0.0, 0.01)} for r in rows]
    assert su._frozen_vs_adaptive(worse, 36)[1] == "NO_IMPROVEMENT"


def test_f02_claim_compares_identical_names():
    rows = [{"isin": str(i), "rank": (9 - i if i < 10 else i) / 19, "p_beat": 0.5} for i in range(20)]
    models = {b: {"rows": rows[:10]} for b in su.PAIRED_BASELINES}
    models[su.LEARNER_ID] = {"rows": rows}
    outcome = {"rows": [{"isin": str(i), "excess": i / 1000, "net": i / 1000} for i in range(20)]}
    scored = su._score_formation({"freeze_session": "2026-12-01", "eligible": 20, "models": models},
                                 outcome, 5, 0.0, {m: [] for m in models})
    need = su.MIN_FORMATIONS_FOR_CLAIM[5]
    start = date(2026, 12, 1)
    formations = [{**scored, "session": str(start + timedelta(days=7 * k))} for k in range(need)]
    assert su._frozen_vs_adaptive(formations, need)[1] != "LEARNING_ADDS_INFORMATION"



def test_f01_an_unchained_or_late_freeze_is_never_scored(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    su.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    _outcome(c, "2026-12-01", 1, ["2026-12-02"], {f"INE{i:03d}A01011": i / 1000 for i in range(40)})
    assert len(su.evaluate(c, tmp_path / "ledger")["horizons"]["1"]["formations"]) == 1
    (c / "receipts" / "publish" / "2026-12-01.json").write_text(json.dumps({"on_time": False}))
    ev = su.evaluate(c, tmp_path / "ledger")["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["unverified_freeze_or_window"] == 1
