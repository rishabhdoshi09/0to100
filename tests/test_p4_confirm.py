"""P4: one frozen confirmatory look, exactly as pre-registered, or a refusal. Synthetic panel."""
import json
import shutil

import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.knowledge_ledger import ingest as ING
from research.native_discovery import confirm as C
from tests.test_native_discovery import _panel

PREREG = C.REPO / "research" / "preregistered" / "pr_2026_12_14_max5_validation.json"


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    ING.ingest()
    return tmp_path


def _report(mean, p2):
    return lambda *a, **k: {"rank_ic_overlap_robust": {"mean": mean, "p_two_sided": p2, "se": 0.01,
                                                       "independent_sessions": 24},
                            "first_date": "2024-10-31", "last_date": "2025-10-17", "annualised": {}}


def test_the_frozen_preregistration_is_intact():
    pre = json.loads(PREREG.read_text())
    for rel, want in pre["definition"]["code_sha256"].items():
        assert C._sha(C.REPO / rel) == want, f"{rel} changed after the freeze"


def test_confirmed_once_and_never_again(stores, tmp_path):
    pdir = _panel(tmp_path, n=30, start="2024-01-01", end="2025-10-31")
    out = C.run(PREREG, pdir, freeze_commit="ac2c016d", _evaluate=_report(-0.04, 0.002))
    assert out["confirmed"] == 1 and out["status"] == "PROMOTED"
    row = REG.get_experiment(out["hypothesis_id"])
    w = json.loads(row["data_window"])
    assert w["stage"] == "CONFIRMATORY" and w["preregistration_sha256"] == C._sha(PREREG)
    assert w["gate"]["start"] == "2024-11-01" and w["gate"]["end"] == "2025-10-31"
    assert any(b["status"] == SM.ACTIVE and b["signal"].endswith(":confirmed") for b in SM.list_beliefs())
    with pytest.raises(C.Refused, match="one look only"):
        C.run(PREREG, pdir, freeze_commit="ac2c016d", _evaluate=_report(-0.04, 0.002))


def test_not_confirmed_is_kept_as_negative_knowledge(stores, tmp_path):
    pdir = _panel(tmp_path, n=30, start="2024-01-01", end="2025-10-31")
    out = C.run(PREREG, pdir, _evaluate=_report(+0.01, 0.4))            # wrong sign: not confirmed
    assert out["confirmed"] == 0 and out["status"] == "REJECTED"
    assert any(b["status"] == SM.REJECTED and b["signal"].endswith(":confirmed") for b in SM.list_beliefs())


def test_an_interrupted_look_stays_spent(stores, tmp_path):
    pdir = _panel(tmp_path, n=30, start="2024-01-01", end="2025-10-31")

    def crash(*a, **k):
        raise RuntimeError("power cut")
    with pytest.raises(RuntimeError):
        C.run(PREREG, pdir, _evaluate=crash)
    with pytest.raises(C.Refused, match="interrupted"):
        C.run(PREREG, pdir, _evaluate=_report(-0.04, 0.002))
    # resuming the SAME registered look needs a written note, and the note is recorded (disclosed)
    out = C.run(PREREG, pdir, _evaluate=_report(-0.04, 0.002),
                resume_interrupted="killed by the resource guard while loading data; no statistic computed")
    assert out["attempt"] == 2 and "resource guard" in out["interruption"]
    assert len([r for r in REG.list_experiments() if "Confirm" in r["name"]]) == 1
    with pytest.raises(C.Refused, match="one look only"):
        C.run(PREREG, pdir, _evaluate=_report(-0.04, 0.002), resume_interrupted="again")


def test_definition_drift_is_refused_before_anything_is_written(stores, tmp_path):
    bad = tmp_path / "pr.json"
    pre = json.loads(PREREG.read_text())
    pre["definition"]["code_sha256"]["research/native_discovery/primitives.py"] = "0" * 64
    bad.write_text(json.dumps(pre))
    before = len(REG.list_experiments())
    with pytest.raises(C.Refused, match="definition drift"):
        C.run(bad, tmp_path, _evaluate=_report(-0.04, 0.002))
    assert len(REG.list_experiments()) == before


def test_a_consumed_window_is_refused_by_the_gate(stores, tmp_path):
    pre = json.loads(PREREG.read_text())
    pre["signature"] = "primitive:reversal_5:h10"
    pre["definition"]["primitive"] = "reversal_5"
    from research.native_discovery import engine as ENG, primitives as PR
    pre["definition"]["definition_hash"] = ENG._definition_hash(PR.BY_NAME["reversal_5"])
    p = tmp_path / "pr_rev.json"
    p.write_text(json.dumps(pre))
    with pytest.raises(C.Refused, match="CONSUMED_PERIOD"):                # 20-session reversal used 2024-08..2025-10
        C.run(p, tmp_path, _evaluate=_report(-0.04, 0.002))
