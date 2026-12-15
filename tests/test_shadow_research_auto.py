"""Forward lanes for lifecycle-confirmed findings: predicted only on freezes committed after registration."""
from __future__ import annotations

import json

import pytest

from research.prospective import shadow_research_auto as A
from research.prospective import shadow_research_v5 as V
from tests.test_prospective_shadow_upstox import _collector, _freeze
from tests.test_shadow_research_v5 import _wide


def _lane(d, lid, registered_at, primitive="reversal_5", sign=1):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{lid}.json").write_text(json.dumps({"lane_id": lid, "primitive": primitive, "sign": sign,
                                               "registered_at": registered_at, "mechanism": "M-RV-STR"}))


@pytest.fixture()
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: _wide())
    c = _collector(tmp_path)
    out = tmp_path / "auto"
    out.mkdir()
    lanes, obs = tmp_path / "life" / "forward" / "lanes", tmp_path / "life" / "forward" / "observations"
    (out / "LANES.json").write_text(json.dumps({"lanes_dir": str(lanes), "observations_dir": str(obs)}))
    return c, out, lanes


def _commit(c, s, at="2026-12-02T19:00:00+05:30"):
    """The shared fixture writes no commit time; every real collector freeze carries one."""
    f = c / "freezes" / f"{s}.json"
    d = json.loads(f.read_text())
    d["committed_at"] = at
    f.write_text(json.dumps(d))


def test_a_session_without_a_lane_is_published_as_such_and_never_backfilled(roots):
    """The ledger runs before its first lane exists (so no developer is needed when one appears): a lane-less
    session gets an explicit on-time NO_ACTIVE_LANE record, and a lane registered later never enters it."""
    c, out, lanes = roots
    _freeze(c, "2026-12-02")
    _commit(c, "2026-12-02")
    rep = A.run(c, out)
    assert rep["written"] == ["2026-12-02"] and rep["no_active_lane"] == ["2026-12-02"]
    pred = json.loads((out / "predictions" / "2026-12-02.json").read_text())
    assert pred["status"] == "NO_ACTIVE_LANE" and pred["lanes"] == {}
    _lane(lanes, "L-x", "2000-01-01T00:00:00+00:00")             # appears after the session was published
    assert A.run(c, out)["already"] == ["2026-12-02"]
    assert json.loads((out / "predictions" / "2026-12-02.json").read_text())["lanes"] == {}


def test_a_lane_is_predicted_on_freezes_committed_after_its_registration(roots):
    c, out, lanes = roots
    _freeze(c, "2026-12-02")
    _commit(c, "2026-12-02")
    _lane(lanes, "L-x", "2000-01-01T00:00:00+00:00")
    rep = A.run(c, out)
    assert rep["written"] == ["2026-12-02"]
    pred = json.loads((out / "predictions" / "2026-12-02.json").read_text())
    lane = pred["lanes"]["L-x"]
    assert pred["spec_sha256"] == A.spec_sha256() and pred["code_sha256"] == A.code_sha256()
    assert lane["status"] in ("PREDICTED", "FEATURES_UNAVAILABLE")
    if lane["status"] == "PREDICTED":
        assert len(lane["book"]) <= A.SPEC["top_k"] and lane["rows"][0]["score"] >= lane["rows"][-1]["score"]
    assert A.run(c, out)["already"] == ["2026-12-02"]             # write-once
    reg = json.loads((out / "SPEC.json").read_text())
    assert reg["first_prediction"] == "2026-12-02"


def test_observe_before_registration_writes_nothing(roots):
    c, out, lanes = roots
    assert A.observe(c, out) == {"status": "NOT_REGISTERED"}
