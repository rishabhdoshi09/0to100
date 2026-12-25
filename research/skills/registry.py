"""Native skill registry (25 Dec 2026): registering a capability is distinct from validating or activating it.

Lifecycle (no skipping; RETIRED reachable from any state):
    PROPOSED -> IMPLEMENTED -> EXPERIMENTAL -> REPLICATED -> VALIDATED -> ACTIVE -> RETIRED

Each promotion requires evidence of a specific kind, and every evidence item must reference a file that exists
(pre-registration, result JSON, review report, approval record), so a state can never be claimed by assertion:
    IMPLEMENTED   code    : module path(s) + test file(s)
    EXPERIMENTAL  prereg  : a committed pre-registration / experiment id
    REPLICATED    replication : a result on data NOT used to discover the skill (independent window or era), verdict REPLICATED
    VALIDATED     prospective : prospective or confirmatory result with net economics after costs, lower bound > 0,
                  AND review  : an independent adversarial review that found no blocker
    ACTIVE        approval: the owner's recorded approval + the deploy commit
Unvalidated skills are isolated: export_active() writes only ACTIVE skills, and product/ code never imports research.*.

Catalogue: research/skills/catalog/<skill_id>.json (versioned in git). Transition log: research/skills/transitions.jsonl
(append-only). No external LLM is involved anywhere.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

STATES = ("PROPOSED", "IMPLEMENTED", "EXPERIMENTAL", "REPLICATED", "VALIDATED", "ACTIVE", "RETIRED")
REQUIRED = {"IMPLEMENTED": ("code",), "EXPERIMENTAL": ("prereg",), "REPLICATED": ("replication",),
            "VALIDATED": ("prospective", "review"), "ACTIVE": ("approval",)}
FIELDS = ("skill_id", "title", "purpose", "economic_rationale", "inputs", "acquisition", "logic", "uncertainty",
          "conditions", "failure_modes", "performance", "validation_requirements", "rules")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


class SkillError(ValueError):
    pass


def catalog_dir(root: Path | None = None) -> Path:
    return (root or HERE) / "catalog"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(skill_id: str, root: Path | None = None) -> dict:
    p = catalog_dir(root) / f"{skill_id}.json"
    if not p.exists():
        raise SkillError(f"unknown skill {skill_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def all_skills(root: Path | None = None) -> list[dict]:
    d = catalog_dir(root)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


def _write(skill: dict, root: Path | None = None) -> None:
    from core.atomic_io import atomic_write_text
    d = catalog_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_text(d / f"{skill['skill_id']}.json", json.dumps(skill, indent=1, sort_keys=True) + "\n")


def _log(event: dict, root: Path | None = None) -> None:
    p = (root or HERE) / "transitions.jsonl"
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, sort_keys=True) + "\n")


def propose(spec: dict, root: Path | None = None) -> dict:
    missing = [f for f in FIELDS if f not in spec]
    if missing:
        raise SkillError(f"missing fields: {missing}")
    if (catalog_dir(root) / f"{spec['skill_id']}.json").exists():
        raise SkillError(f"skill {spec['skill_id']} already registered")
    skill = {**spec, "state": "PROPOSED", "version": 1, "evidence": [], "history": [{"state": "PROPOSED", "at": _now()}]}
    _write(skill, root)
    _log({"skill_id": skill["skill_id"], "to": "PROPOSED", "at": _now()}, root)
    return skill


def _check_evidence(items: Iterable[dict], kinds: tuple[str, ...], repo: Path) -> None:
    items = list(items)
    for kind in kinds:
        got = [e for e in items if e.get("kind") == kind]
        if not got:
            raise SkillError(f"promotion needs evidence of kind '{kind}'")
        for e in got:
            refs = e.get("refs") or []
            if not refs:
                raise SkillError(f"evidence '{kind}' must reference at least one file")
            for r in refs:
                if not (Path(r) if Path(r).is_absolute() else repo / r).exists():
                    raise SkillError(f"evidence '{kind}' references a missing file: {r}")
            if kind == "replication" and e.get("verdict") != "REPLICATED":
                raise SkillError("replication evidence must carry verdict REPLICATED")
            if kind == "prospective":
                lb = e.get("net_expectancy_lower_bound")
                if not isinstance(lb, (int, float)) or isinstance(lb, bool) or not lb > 0:
                    raise SkillError("prospective evidence must show a net expectancy lower bound > 0 after costs")
            if kind == "review" and e.get("blockers", 1) != 0:
                raise SkillError("review evidence must report zero blockers")
            if kind == "approval" and not (e.get("approved_by") == "owner" and e.get("deploy_commit")):
                raise SkillError("approval needs approved_by='owner' and the deploy commit")


def promote(skill_id: str, to: str, evidence: list[dict], *, root: Path | None = None, repo: Path | None = None,
            note: str = "") -> dict:
    """Advance one lifecycle step with the required evidence (or retire from any state with a reason)."""
    if to not in STATES:
        raise SkillError(f"unknown state {to}")
    skill = load(skill_id, root)
    cur = skill["state"]
    if cur == "RETIRED":
        raise SkillError("a retired skill is not revived; register a new version")
    if to == "RETIRED":
        if not note:
            raise SkillError("retirement needs a reason")
    else:
        if STATES.index(to) != STATES.index(cur) + 1:
            raise SkillError(f"no skipping: {cur} -> {to}")
        _check_evidence(evidence, REQUIRED[to], repo or REPO)
    skill["evidence"] = list(skill.get("evidence") or []) + [dict(e, recorded_at=_now(), for_state=to) for e in evidence]
    skill["state"] = to
    skill["version"] = int(skill.get("version") or 1) + 1
    skill.setdefault("history", []).append({"state": to, "at": _now(), "note": note})
    _write(skill, root)
    _log({"skill_id": skill_id, "from": cur, "to": to, "at": _now(), "note": note,
          "evidence_kinds": sorted({e.get("kind") for e in evidence})}, root)
    return skill


def active_skills(root: Path | None = None) -> list[dict]:
    return [s for s in all_skills(root) if s.get("state") == "ACTIVE"]


def export_active(path: Path, root: Path | None = None) -> int:
    """The ONLY bridge to decision code: a JSON of ACTIVE skills (none today). Unvalidated skills never reach it."""
    from core.atomic_io import atomic_write_text
    act = active_skills(root)
    atomic_write_text(Path(path), json.dumps({"generated_at": _now(), "skills": act}, indent=1, sort_keys=True))
    return len(act)


def scoreboard(root: Path | None = None) -> list[dict[str, Any]]:
    """Skill | teacher capability | native implementation | evidence coverage | historical | prospective | incremental | status."""
    out = []
    for s in all_skills(root):
        perf = s.get("performance") or {}
        out.append({"skill": s["skill_id"], "teacher_capability": s.get("teacher_capability", ""),
                    "native_implementation": "; ".join(s.get("logic", {}).get("modules", [])) if isinstance(s.get("logic"), dict) else "",
                    "evidence_coverage": s.get("inputs", {}).get("coverage", "") if isinstance(s.get("inputs"), dict) else "",
                    "historical": perf.get("historical", ""), "prospective": perf.get("prospective", "none yet"),
                    "incremental_value": perf.get("incremental", "unmeasured"), "status": s["state"]})
    return out
