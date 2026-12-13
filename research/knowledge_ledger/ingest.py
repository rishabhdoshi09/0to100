"""P1: ingest the results ledger into the Experiment Registry and Scientific Memory.

Reuses the existing stores (research/registry.py, research/scientific_memory.py); no parallel
lifecycle. Each ledger class maps onto existing statuses:

    REJECTED        registry REJECTED   memory REJECTED (record_negative)
    INCONCLUSIVE    registry REGISTERED memory WATCH   (look spent; not reusable on the same data)
    BLOCKED         registry REGISTERED no belief
    PASSED_DECAYED  registry PROMOTED   memory WATCH   (drift DECAYING)
    EXPLORATORY     registry REGISTERED memory ACTIVE/WATCH per the record's `belief`
    PREDICTION      registry REGISTERED no belief
    EXPOSURE        registry REGISTERED no belief (provenance)

Idempotent and restart-safe: every write is keyed by content (hypothesis id / belief id), so a
second run, or a run after a crash part-way, converges to the same rows. `settled(signature)` lets
a hypothesis generator refuse to re-propose an idea that the ledger already settled, however it is
worded.

Never overwrites independent evidence (P1 acceptance gap 3):
- registry verdicts are write-once and only on HISTORICAL_INGEST rows (`record_historical_verdict`);
  a changed verdict for the same ledger id stops the ingest instead of replacing the old one;
- a belief that already exists and was not written by this ledger record (another hypothesis id,
  e.g. an independent experiment) is left exactly as it is and reported under `conflicts`;
- a belief this ingest already wrote is not re-written (no metadata or timestamp churn).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research import registry as REG
from research import scientific_memory as SM

LEDGER = Path(__file__).resolve().parent / "results_ledger_2026_12.json"
_REGISTRY_STATUS = {"REJECTED": "REJECTED", "INCONCLUSIVE": "REGISTERED", "BLOCKED": "REGISTERED",
                    "PASSED_DECAYED": "PROMOTED", "EXPLORATORY": "REGISTERED", "PREDICTION": "REGISTERED",
                    "EXPOSURE": "REGISTERED"}
_REQUIRED = ("key", "class", "family", "statement", "signature", "rule", "window", "metrics", "scope")


def load(path: str | Path = LEDGER) -> dict:
    raw = Path(path).read_bytes()
    ledger = json.loads(raw)
    ledger["_sha256"] = hashlib.sha256(raw).hexdigest()
    seen = set()
    for r in ledger.get("records", []):
        missing = [k for k in _REQUIRED if k not in r]
        if missing:
            raise ValueError(f"ledger record {r.get('key')!r} lacks {missing}")
        if r["class"] not in _REGISTRY_STATUS:
            raise ValueError(f"ledger record {r['key']!r} has unknown class {r['class']!r}")
        if r["signature"] in seen:
            raise ValueError(f"duplicate signature {r['signature']!r}")
        seen.add(r["signature"])
        _check_window(r)
    return ledger


_USES = {"consumed", "spent", "development", "holdout_used", "reserved", "exposed", "none"}


def _check_window(r: dict) -> None:
    """Structured identity the settled-hypothesis gate needs (ledger schema 2)."""
    import re
    w = r["window"]
    missing = [k for k in ("dataset_id", "lineage", "start", "end", "use") if k not in w]
    if missing:
        raise ValueError(f"ledger record {r['key']!r} window lacks {missing}")
    if w["use"] not in _USES:
        raise ValueError(f"ledger record {r['key']!r} has unknown window use {w['use']!r}")
    for k in ("start", "end"):
        if w[k] is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(w[k])):
            raise ValueError(f"ledger record {r['key']!r} {k} must be YYYY-MM-DD or null")
    if w["start"] and w["end"] and w["start"] > w["end"]:
        raise ValueError(f"ledger record {r['key']!r} window ends before it starts")


def _window(r: dict, ledger_id: str) -> dict:
    w = dict(r["window"])
    w.update({"stage": "HISTORICAL_INGEST", "class": r["class"], "signature": r["signature"],
              "family": r["family"], "ledger": ledger_id})
    return w


def ingest(path: str | Path = LEDGER) -> dict:
    """Write every ledger record. Returns counts; a second run returns the same counts."""
    ledger = load(path)
    lid = ledger["ledger_id"]
    counts = {"records": 0, "registry": 0, "beliefs": 0, "negative": 0, "watch": 0, "active": 0,
              "conflicts": []}
    for r in ledger["records"]:
        hid = REG.register_hypothesis(name=r["key"], success_criteria={"rule": r["rule"]},
                                      data_window=_window(r, lid), description=r["scope"],
                                      code_hash=ledger["_sha256"][:16])
        verdict = {"class": r["class"], "metrics": r["metrics"], "scope": r["scope"],
                   "costs": r.get("costs", ""), "refs": r.get("refs", []), "statement": r["statement"]}
        out = REG.record_historical_verdict(hid, verdict, _REGISTRY_STATUS[r["class"]])
        if out.get("error"):
            raise RuntimeError(f"registry refused {r['key']}: {out}")
        counts["records"] += 1
        counts["registry"] += 1
        notes = f"{r['class']}; scope: {r['scope']}; refs: {', '.join(r.get('refs', []))}"
        kind = _belief_kind(r)
        if kind is None:
            continue
        owner = _belief_owner(r, hid)
        if owner == "independent":
            counts["conflicts"].append(r["key"])        # never touch another experiment's belief
            continue
        if owner == "new":
            if kind == SM.REJECTED:
                SM.record_negative(r["statement"], r["signature"], notes=notes, hypothesis_id=hid)
            elif r["class"] in ("INCONCLUSIVE", "PASSED_DECAYED"):
                SM.record_belief(r["statement"], r["signature"], status=SM.WATCH, confidence="LOW",
                                 drift_status="DECAYING" if r["class"] == "PASSED_DECAYED" else "",
                                 hypothesis_id=hid,
                                 notes=notes + "; look spent - not reusable on the same data")
            else:
                SM.record_belief(r["statement"], r["signature"], status=kind,
                                 confidence=r.get("confidence", "LOW"), hypothesis_id=hid, notes=notes)
        counts["beliefs"] += 1
        counts[{SM.REJECTED: "negative", SM.WATCH: "watch", SM.ACTIVE: "active"}[kind]] += 1
    return counts


def _belief_kind(r: dict) -> str | None:
    """The memory status a ledger record writes, or None (blocked, prediction, exposure)."""
    if r["class"] == "REJECTED":
        return SM.REJECTED
    if r["class"] in ("INCONCLUSIVE", "PASSED_DECAYED"):
        return SM.WATCH
    if r["class"] == "EXPLORATORY" and r.get("belief") in (SM.ACTIVE, SM.WATCH):
        return r["belief"]
    return None


def _belief_owner(r: dict, hid: str) -> str:
    """'new' (no belief yet), 'ours' (written by this ledger record) or 'independent'."""
    existing = SM.get_belief(SM.belief_id(r["statement"], r["signature"]))
    if existing is None:
        return "new"
    return "ours" if existing.get("hypothesis_id") == hid else "independent"


def settled(signature: str) -> dict | None:
    """The ledger verdict for a signature, or None. A generator must not re-propose a REJECTED,
    INCONCLUSIVE (spent) or PASSED_DECAYED idea on the same data."""
    for row in REG.list_experiments():
        try:
            w = json.loads(row.get("data_window") or "{}")
        except (TypeError, ValueError):
            continue
        if w.get("stage") == "HISTORICAL_INGEST" and w.get("signature") == signature:
            return {"class": w.get("class"), "status": row.get("status"), "hypothesis_id": row.get("hypothesis_id"),
                    "scope": row.get("description")}
    return None


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Ingest the results ledger into the registry and scientific memory")
    ap.add_argument("--ledger", default=str(LEDGER))
    a = ap.parse_args(argv)
    print(json.dumps(ingest(a.ledger), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
