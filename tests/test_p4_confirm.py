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


def _historical(tmp_path, primitive="reversal_5", sign=1, alpha=0.025, first="2014-03-03",
                last="2017-12-31", reserve="2018-01-01", name="pr_hist.json"):
    from research.native_discovery import engine as ENG, primitives as PR
    pre = json.loads(PREREG.read_text())
    pre["id"] = f"PR-TEST-{primitive}-HIST"
    pre["signature"] = f"primitive:{primitive}:h10"
    pre["definition"]["primitive"] = primitive
    pre["definition"]["definition_hash"] = ENG._definition_hash(PR.BY_NAME[primitive])
    pre["definition"]["sign"] = sign
    pre["decision_rule"] = {"alpha": alpha}
    pre["sample"] = {"first_outcome_on_or_after": first, "last_outcome_on_or_before": last,
                     "reserve_boundary": reserve}
    p = tmp_path / name
    p.write_text(json.dumps(pre))
    return p


def test_a_historical_window_uses_its_own_registered_end(stores, tmp_path):
    """17 Dec: a fully historical confirmation (e.g. 2014-2017) records exactly its own window, and the data
    loaded stops at its registered last outcome day."""
    seen = {}

    def ev(factor, returns, horizon, **k):
        seen["reserve"], seen["last_return"] = k["reserve_boundary"], str(returns["date"].max())[:10]
        return _report(0.03, 0.004)()
    pdir = _panel(tmp_path, n=30, start="2014-01-01", end="2019-09-30")
    out = C.run(_historical(tmp_path), pdir, _evaluate=ev)
    w = json.loads(REG.get_experiment(out["hypothesis_id"])["data_window"])
    assert (w["gate"]["start"], w["gate"]["end"]) == ("2014-03-03", "2017-12-31")
    assert seen["reserve"] == "2018-01-01" and seen["last_return"] <= "2017-12-31"
    assert out["confirmed"] == 1 and out["sign"] == 1 and out["alpha"] == 0.025


@pytest.mark.parametrize("last,reserve", [
    ("", "2018-01-01"),                 # no registered end
    ("2018-01-01", "2018-01-01"),       # end not strictly before the boundary
    ("2017-12-31", "2025-12-01"),       # boundary past the reserved holdout's start
    ("2014-01-01", "2018-01-01"),       # end before the first outcome
])
def test_a_historical_window_without_a_valid_registered_end_is_refused(stores, tmp_path, last, reserve):
    before = len(REG.list_experiments())
    with pytest.raises(C.Refused, match="unregistered reserve boundary"):
        C.run(_historical(tmp_path, last=last, reserve=reserve), tmp_path, _evaluate=_report(0.03, 0.004))
    assert len(REG.list_experiments()) == before


def test_the_lifecycle_belief_names_the_looks_own_period(stores, tmp_path):
    """A forward lane's belief must be the exact statement confirm.py wrote, so a decay marks that belief."""
    from research.native_discovery import lifecycle as LC
    pdir = _panel(tmp_path, n=30, start="2014-01-01", end="2019-09-30")
    out = C.run(_historical(tmp_path), pdir, _evaluate=_report(0.03, 0.004))
    c = next(x for x in LC.confirmations() if x["hypothesis_id"] == out["hypothesis_id"])
    lane = LC._lane_core(c, "L-test", __import__("datetime").datetime(2026, 12, 17))
    belief = next(b for b in SM.list_beliefs() if b["signal"] == lane["belief"]["signal"])
    assert lane["belief"]["statement"] == belief["statement"]
    assert "2014-03-03..2017-12-31" in belief["statement"]
