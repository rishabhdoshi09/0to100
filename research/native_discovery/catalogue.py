"""P2: the knowledge catalogue as QuantTerm's own priors and memory (no LLM, no text generation).

`docs/research/knowledge_catalogue/catalogue_v1.json` is a literature survey: mechanisms, the
primitives they need, data status, India suitability and QuantTerm's prior tests. Here it becomes:

- `priors()`: one record per mechanism with a numeric prior for planning (a Beta(a, b) pseudo-count
  from India suitability), a status class (SEARCHABLE / CONSUMED / BLOCKED / NOT_SEARCH) and whether
  its primitives can be computed from held data now;
- `ingest()`: each SEARCHABLE mechanism is recorded in Scientific Memory as a WATCH lead ("literature
  only; not tested by QuantTerm") - never ACTIVE, never a verdict. Write-once and ownership-safe like
  the results ledger: a belief owned by anything else is left alone and reported.

The prior is deliberately weak (a few pseudo-observations): the literature orders the search, QuantTerm's
own verified outcomes decide (see `learning.py`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parents[2] / "docs" / "research" / "knowledge_catalogue" / "catalogue_v1.json"

SEARCHABLE = {"FEASIBLE_NOW", "FEASIBLE", "FEASIBLE_NOW_LOW_PRIOR"}
CONSUMED = {"TESTED_OR_IN_TEST", "TESTED_ON_CONSUMED_DATA", "IN_TEST", "REJECTED_AS_TESTED",
            "REJECTED_AS_SELECTION_SOURCE", "PASSED_THEN_DECAYED", "PARTIAL_DUPLICATE", "REGISTERED_PROSPECTIVE"}
BLOCKED = {"BLOCKED_ON_DATA", "BLOCKED_ON_PERMISSION", "PARTIAL_DATA", "PROSPECTIVE_DATA_AVAILABLE"}
_SUITABILITY = {"HIGH": (3.0, 2.0), "MEDIUM": (2.0, 3.0), "LOW": (1.0, 4.0)}


def load(path: str | Path = CATALOGUE) -> dict:
    raw = Path(path).read_bytes()
    cat = json.loads(raw)
    cat["_sha256"] = hashlib.sha256(raw).hexdigest()
    ids = [m["id"] for m in cat.get("mechanisms", [])]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate mechanism id in the catalogue")
    for m in cat["mechanisms"]:
        for k in ("id", "family", "mechanism", "primitives", "status", "india_suitability"):
            if k not in m:
                raise ValueError(f"mechanism {m.get('id')!r} lacks {k}")
    return cat


def status_class(status: str) -> str:
    head = str(status).split(" ")[0].split("(")[0].strip(":").strip()
    if head in SEARCHABLE:
        return "SEARCHABLE"
    if head in CONSUMED:
        return "CONSUMED"
    if head in BLOCKED:
        return "BLOCKED"
    return "NOT_SEARCH"


def priors(cat: dict | None = None) -> dict:
    cat = cat or load()
    out = {}
    for m in cat["mechanisms"]:
        suit = str(m.get("india_suitability", "")).split(" ")[0].upper()
        a, b = _SUITABILITY.get(suit, (1.0, 4.0))
        if "LOW_PRIOR" in str(m["status"]) or "prior downgraded" in str(m["status"]):
            a, b = a * 0.5, b
        out[m["id"]] = {"family": m["family"], "name": m.get("name", ""), "class": status_class(m["status"]),
                        "prior_a": a, "prior_b": b, "prior_mean": a / (a + b),
                        "primitives": list(m.get("primitives", [])),
                        "signature": f"mechanism:{m['id']}"}
    return out


def ingest(cat: dict | None = None) -> dict:
    """Record each SEARCHABLE mechanism as a literature WATCH lead in Scientific Memory."""
    from research import scientific_memory as SM
    cat = cat or load()
    counts = {"written": 0, "already": 0, "conflicts": [], "skipped_not_searchable": 0}
    for m in cat["mechanisms"]:
        if status_class(m["status"]) != "SEARCHABLE":
            counts["skipped_not_searchable"] += 1
            continue
        statement = f"Literature mechanism {m['id']} ({m.get('name', '')}) may carry information in Indian cash equities"
        signal = f"mechanism:{m['id']}"
        owner = f"catalogue:{cat.get('catalogue_id')}:r{cat.get('revision')}"
        existing = SM.get_belief(SM.belief_id(statement, signal))
        if existing is not None:
            if existing.get("hypothesis_id") == owner:
                counts["already"] += 1
            else:
                counts["conflicts"].append(m["id"])
            continue
        SM.record_belief(statement, signal, status=SM.WATCH, confidence="LOW", hypothesis_id=owner,
                         drift_status="", notes="literature only; not tested by QuantTerm; prior for search order")
        counts["written"] += 1
    return counts
