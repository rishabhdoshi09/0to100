"""research.skills.registry: registration != validation != activation; evidence must exist; no skipping."""
import json

import pytest

from research.skills import registry as R

SPEC = {f: {} for f in R.FIELDS} | {"skill_id": "demo", "title": "Demo", "purpose": "test"}


def _files(tmp_path, *names):
    for n in names:
        (tmp_path / n).write_text("x")
    return [str(tmp_path / n) for n in names]


def test_lifecycle_requires_evidence_and_no_skipping(tmp_path):
    root = tmp_path / "reg"
    R.propose(SPEC, root=root)
    with pytest.raises(R.SkillError):
        R.promote("demo", "EXPERIMENTAL", [], root=root)                    # skipping IMPLEMENTED
    with pytest.raises(R.SkillError):
        R.promote("demo", "IMPLEMENTED", [{"kind": "code", "refs": ["/nonexistent/x.py"]}], root=root)
    code = _files(tmp_path, "m.py", "t.py")
    R.promote("demo", "IMPLEMENTED", [{"kind": "code", "refs": code}], root=root)
    R.promote("demo", "EXPERIMENTAL", [{"kind": "prereg", "refs": _files(tmp_path, "pre.md")}], root=root)
    with pytest.raises(R.SkillError):
        R.promote("demo", "REPLICATED", [{"kind": "replication", "refs": code, "verdict": "NOT_REPLICATED"}], root=root)
    R.promote("demo", "REPLICATED", [{"kind": "replication", "refs": code, "verdict": "REPLICATED"}], root=root)
    with pytest.raises(R.SkillError):                                       # no lower bound > 0
        R.promote("demo", "VALIDATED", [{"kind": "prospective", "refs": code, "net_expectancy_lower_bound": -0.01},
                                        {"kind": "review", "refs": code, "blockers": 0}], root=root)
    with pytest.raises(R.SkillError):                                       # review with blockers
        R.promote("demo", "VALIDATED", [{"kind": "prospective", "refs": code, "net_expectancy_lower_bound": 0.02},
                                        {"kind": "review", "refs": code, "blockers": 1}], root=root)
    R.promote("demo", "VALIDATED", [{"kind": "prospective", "refs": code, "net_expectancy_lower_bound": 0.02},
                                    {"kind": "review", "refs": code, "blockers": 0}], root=root)
    with pytest.raises(R.SkillError):
        R.promote("demo", "ACTIVE", [{"kind": "approval", "refs": code, "approved_by": "agent"}], root=root)
    assert R.active_skills(root) == []
    R.promote("demo", "ACTIVE", [{"kind": "approval", "refs": code, "approved_by": "owner", "deploy_commit": "abc"}], root=root)
    assert [s["skill_id"] for s in R.active_skills(root)] == ["demo"]
    log = [json.loads(x) for x in (root / "transitions.jsonl").read_text().splitlines()]
    assert [e["to"] for e in log] == ["PROPOSED", "IMPLEMENTED", "EXPERIMENTAL", "REPLICATED", "VALIDATED", "ACTIVE"]


def test_unvalidated_skills_never_reach_the_export(tmp_path):
    root = tmp_path / "reg"
    R.propose(SPEC, root=root)
    R.promote("demo", "IMPLEMENTED", [{"kind": "code", "refs": _files(tmp_path, "m.py")}], root=root)
    out = tmp_path / "active.json"
    assert R.export_active(out, root=root) == 0 and json.loads(out.read_text())["skills"] == []


def test_retirement_needs_a_reason_and_is_final(tmp_path):
    root = tmp_path / "reg"
    R.propose(SPEC, root=root)
    with pytest.raises(R.SkillError):
        R.promote("demo", "RETIRED", [], root=root)
    R.promote("demo", "RETIRED", [], root=root, note="negative expectancy")
    with pytest.raises(R.SkillError):
        R.promote("demo", "IMPLEMENTED", [], root=root)


def test_registration_rejects_incomplete_specs_and_duplicates(tmp_path):
    root = tmp_path / "reg"
    with pytest.raises(R.SkillError):
        R.propose({"skill_id": "x"}, root=root)
    R.propose(SPEC, root=root)
    with pytest.raises(R.SkillError):
        R.propose(SPEC, root=root)
