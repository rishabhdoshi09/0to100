"""product.lead_signals: frozen definitions, point in time, evidence only (synthetic frames)."""
import numpy as np
import pandas as pd

from product import lead_signals as LS
from product.decision_adapter import _evidence
from product.forward_evidence import prediction_snapshot
from research.native_discovery import primitives as PR


def _frames(n_sym=80, n_days=70, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-09-01", periods=n_days)
    out = {}
    for i in range(n_sym):
        r = rng.normal(0, 0.02, n_days)
        close = 100 * np.exp(np.cumsum(r))
        opn = close * (1 + rng.normal(0, 0.005, n_days))
        vol = np.full(n_days, 200_000.0 if i < 75 else 10.0)          # 5 illiquid names: ineligible
        out[f"S{i:02d}"] = pd.DataFrame({"date": dates, "open": opn, "high": np.maximum(opn, close) * 1.01,
                                         "low": np.minimum(opn, close) * 0.99, "close": close, "volume": vol})
    return out


def test_matches_frozen_primitives_and_eligibility():
    fr = _frames()
    sc = LS.lead_scores(fr)
    wide = LS._wide(fr)
    for name, _ in LS.LEADS:
        ref = PR.compute(name, wide).iloc[-1]
        assert np.isclose(sc["S03"][name], round(float(ref["S03"]), 6))
    assert sc["S77"]["eligible"] is False and sc["S77"]["quintile"] is None
    qs = [v["quintile"] for v in sc.values() if v["quintile"] is not None]
    assert set(qs) == {1, 2, 3, 4, 5} and sc["S03"]["universe_n"] == 75


def test_point_in_time_ignores_later_bars():
    fr = _frames()
    cut = str(pd.Timestamp(fr["S00"]["date"].iloc[-6]).date())
    a = LS.lead_scores(fr, session=cut)
    trimmed = {k: v[v["date"] <= cut] for k, v in fr.items()}
    b = LS.lead_scores(trimmed)
    assert a["S10"] == b["S10"] and a["S10"]["session"] == cut


def test_too_few_eligible_gives_nothing():
    fr = dict(list(_frames().items())[:30])
    assert LS.lead_scores(fr) == {}


def test_attach_never_raises_and_tags_records():
    fr = _frames()
    recs = [{"symbol": "S01"}, {"symbol": "ZZZ"}]
    summ = LS.attach_to_records(recs, list(fr), lambda s: fr.get(s))
    assert summ["status"] == "OK" and "leads" in recs[0] and "leads" not in recs[1]
    bad = LS.attach_to_records(recs, ["X"], lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bad["status"] in ("UNAVAILABLE", "OK")


def test_card_evidence_and_prediction_record():
    worst = {"quintile": 1, "composite_pct": 0.05, "session": "2026-12-24"}
    b = _evidence({"leads": worst, "dd_status": "PASS"}, "2026-12-24")
    assert any(e.id == "leads:composite" for e in b["CONFLICTING"])
    best = _evidence({"leads": dict(worst, quintile=5), "dd_status": "PASS"}, "x")
    assert any(e.id == "leads:composite" for e in best["SUPPORTING"])
    mid = _evidence({"leads": dict(worst, quintile=3), "dd_status": "PASS"}, "x")
    assert not any(e.id == "leads:composite" for k in mid for e in mid[k])
    snap = prediction_snapshot({"card": {"leads": worst}})
    assert snap["leads"]["quintile"] == 1
    assert prediction_snapshot({"card": {}})["leads"] == {"available": False}
