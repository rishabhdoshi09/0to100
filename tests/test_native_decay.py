"""P5: decay detection and replacement across mechanism families (synthetic, deterministic)."""
import numpy as np

from research import scientific_memory as SM
from research.native_discovery import decay as D


def _mon():
    return D.DecayMonitor(finding="max5_of_21", family="volatility", expected=-0.04, scale=0.02)


def test_a_live_effect_rarely_triggers():
    rng = np.random.default_rng(1)
    false_alarms = 0
    for _ in range(200):
        m = _mon()
        if any(m.observe(float(x)) for x in rng.normal(-0.04, 0.02, size=24)):
            false_alarms += 1
    assert false_alarms / 200 < 0.05                         # about two years of windows, rarely a false alarm


def test_a_vanished_effect_is_detected_quickly():
    rng = np.random.default_rng(2)
    delays = []
    for _ in range(100):
        m = _mon()
        for t, x in enumerate(rng.normal(0.0, 0.02, size=60), 1):
            if m.observe(float(x)):
                delays.append(t)
                break
    assert len(delays) == 100 and np.median(delays) <= 12


def test_sign_is_respected_for_positive_effects():
    m = D.DecayMonitor(finding="delivery_z_60", family="microstructure", expected=0.035, scale=0.02)
    assert not any(m.observe(0.05) for _ in range(30))       # stronger than confirmed is not decay
    m2 = D.DecayMonitor(finding="delivery_z_60", family="microstructure", expected=0.035, scale=0.02)
    assert any(m2.observe(-0.02) for _ in range(30))


def test_replacement_comes_from_another_family():
    leads = [{"name": "max5_of_21", "mechanism": "M-VOL-MAX", "status": "PROMISING", "p_two_sided": 1e-5},
             {"name": "overnight_mean_21", "mechanism": "M-MS-OVERNIGHT", "status": "PROMISING", "p_two_sided": 2e-5},
             {"name": "delivery_z_60", "mechanism": "M-MS-DELIVERY", "status": "PROMISING", "p_two_sided": 2e-9},
             {"name": "same_month_5y", "mechanism": "M-SEA-SAMEMONTH", "status": "INCONCLUSIVE", "p_two_sided": 0.5}]
    fam = {"M-VOL-MAX": "volatility", "M-MS-OVERNIGHT": "microstructure", "M-MS-DELIVERY": "microstructure",
           "M-SEA-SAMEMONTH": "seasonality"}
    post = {"M-VOL-MAX": 0.27, "M-MS-OVERNIGHT": 0.43, "M-MS-DELIVERY": 0.27}
    nom = D.nominate_replacement("microstructure", leads, post, fam)
    assert nom["nominee"] == "max5_of_21" and nom["family"] == "volatility"       # never the same family
    assert D.nominate_replacement("volatility", leads, post, fam)["nominee"] == "overnight_mean_21"
    assert D.nominate_replacement("volatility", [leads[0], leads[3]], post, fam) is None


def test_decay_is_recorded_not_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "m.db"))
    st, sig = "MAX predicts lower returns (confirmatory)", "primitive:max5_of_21:h10:confirmed"
    SM.record_belief(st, sig, status=SM.ACTIVE, confidence="MEDIUM", hypothesis_id="H1")
    m = _mon()
    while not m.observe(0.01):
        pass
    D.mark_decayed(st, sig, m)
    b = SM.get_belief(SM.belief_id(st, sig))
    assert b["drift_status"] == "DECAYING" and b["hypothesis_id"] == "H1"
