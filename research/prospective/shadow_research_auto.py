"""Forward shadow lanes for findings CONFIRMED by the autonomous lifecycle (no authority, no capital).

research/native_discovery/lifecycle.py writes one write-once lane per confirmed primitive
(<lifecycle root>/forward/lanes/<lane_id>.json, with ``registered_at``). This ledger, run by the research
supervisor like v3-v5 (frozen checkout, identity-checked, through the on-time view), predicts every lane on
every collector freeze COMMITTED AFTER that lane's registration - never backfilled - and, as its
``daily-report``, measures each lane's rank IC on non-overlapping admissible formations (v5's admissibility:
chained freeze, on-time receipt, verified 10-session window) into <lifecycle root>/forward/observations/,
which the lifecycle's CUSUM decay monitor reads.

The rules are frozen in SPEC (spec_sha256); the lanes are dated data. Where the lanes live is fixed once per
ledger root in LANES.json. The measure is information (rank IC of the signed score against the executable
10-session gross), the quantity the confirmation tested; it is not a P&L claim and nothing here trades.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from research.native_discovery import primitives as PR
from research.prospective import code_identity as ci
from research.prospective import shadow as base
from research.prospective import shadow_research_v5 as v5
from research.prospective import shadow_upstox as su

ENTRY = "research.prospective.shadow_research_auto"
HORIZON = 10
SPEC = {
    "schema": "research.prospective.shadow-research-auto/1",
    "collector_schema": "prospective-eod-upstox/1",
    "horizon": HORIZON, "top_k": 5, "min_names": 10,
    "primitives_sha256": "be889f080a1c2cfb4a49246dd0f765007cf31329adc995df40ec865427b8c520",
    "lanes": "one per lifecycle-confirmed primitive or expression (search.py grammar; a field the Upstox series lacks "
             "makes the lane FEATURES_UNAVAILABLE), read from LANES.json's lanes_dir; a lane is predicted only on "
             "freezes whose committed_at is after the lane's registered_at (no backfill)",
    "score": "lane sign x primitive value on the freeze session, among the collector's eligible names",
    "measure": "Spearman rank IC of the signed score against the outcome gross (>= 10 names), one per "
               "non-overlapping admissible formation (v5 admissibility); written per lane for decay monitoring",
    "authority": "none: information only; never a BUY, never capital or limits",
}


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def code_sha256() -> str:
    return ci.sha256(ENTRY)


def _where(oroot: Path) -> dict:
    cfg = json.loads((oroot / "LANES.json").read_text())
    return {"lanes": Path(cfg["lanes_dir"]), "observations": Path(cfg["observations_dir"])}


def _lanes(lanes_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(lanes_dir.glob("*.json"))] if lanes_dir.exists() else []


def run(collector_root, out_root, *, store_root=None, now: datetime | None = None) -> dict:
    croot, oroot = Path(collector_root), Path(out_root)
    sroot = Path(store_root) if store_root is not None else croot
    if base._inside(oroot, croot) or base._inside(croot, oroot) or base._inside(oroot, sroot):
        raise ValueError("the research ledger must live outside the collector root")
    if json.loads((croot / "CONFIG.json").read_bytes()).get("schema") != SPEC["collector_schema"]:
        raise ValueError("this ledger reads the Upstox series only")
    clock = (lambda: now) if now is not None else (lambda: datetime.now(timezone.utc))
    lanes = _lanes(_where(oroot)["lanes"])
    spec_path = oroot / "SPEC.json"
    if spec_path.exists():
        reg = json.loads(spec_path.read_text())
        if reg.get("spec_sha256") != spec_sha256() or reg.get("code_sha256") != code_sha256():
            raise ValueError("this ledger was registered under a different spec or code; start a new ledger root")
    report = {"written": [], "already": [], "no_active_lane": [], "lanes": len(lanes)}
    pdir, rdir = oroot / "predictions", oroot / "receipts"
    for f in sorted((croot / "freezes").glob("*.json")):
        session = f.name[:10]
        if (pdir / f"{session}.json").exists():
            report["already"].append(session)
            continue
        raw = f.read_bytes()
        freeze = json.loads(raw)
        committed = str(freeze.get("committed_at") or "")
        active = [L for L in lanes if committed and datetime.fromisoformat(L["registered_at"])
                  < datetime.fromisoformat(committed)]
        present = [h for h in (1, 5, 10, 20, 60) if (croot / "outcomes" / session / f"h{h:02d}.json").exists()]
        out_lanes = {}
        if not active or present:
            # An explicit, on-time record that this session had no lane to predict (or already had an outcome on
            # disk): the supervisor sees a publication, not a miss. A lane registered later never enters it.
            report["no_active_lane"].append(session)
            active = []
        else:
            eligible = [r["isin"] for r in freeze["rows"] if r.get("eligible")]
            wide = v5.wide_frames(sroot, session, eligible)
        for L in active:
            try:
                if L.get("expr"):                         # an expression-search finding (16 Dec)
                    from research.native_discovery import search as SR
                    feat = SR.evaluate(SR.parse(L["expr"]), SR.grammar_inputs(wide))  # noqa: F821
                else:
                    feat = PR.compute(L["primitive"], wide)                           # noqa: F821
                vals = feat.iloc[-1].reindex(eligible)                                # noqa: F821
            except Exception as exc:                          # noqa: BLE001 - recorded, never fatal
                out_lanes[L["lane_id"]] = {"status": "FEATURES_UNAVAILABLE", "error": type(exc).__name__}
                continue
            score = (int(L["sign"]) * vals).dropna()
            if len(score) < SPEC["min_names"]:
                out_lanes[L["lane_id"]] = {"status": "FEATURES_UNAVAILABLE", "scored": int(len(score))}
                continue
            order = score.sort_values(ascending=False)
            out_lanes[L["lane_id"]] = {"status": "PREDICTED", "scored": int(len(score)),
                                       "book": list(order.index[:SPEC["top_k"]]),
                                       "rows": [{"isin": i, "score": float(v)} for i, v in order.items()]}
        if not spec_path.exists():
            for d in (pdir, rdir):
                d.mkdir(parents=True, exist_ok=True)
            spec_path.write_text(json.dumps({"spec": SPEC, "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
                                             "registered_at": clock().isoformat(), "first_prediction": session},
                                            indent=1, sort_keys=True))
        pred = {"schema": SPEC["schema"], "spec_sha256": spec_sha256(), "code_sha256": code_sha256(),
                "freeze_session": session, "freeze_sha256": hashlib.sha256(raw).hexdigest(),
                "computed_at": clock().isoformat(), "outcomes_present_at_prediction": present, "lanes": out_lanes,
                "status": "PREDICTED" if out_lanes else "NO_ACTIVE_LANE"}
        text = json.dumps(pred, sort_keys=True)
        base._write_once(pdir, f"{session}.json", text)
        base._write_once(rdir, f"{session}.json", json.dumps({"session": session, "prediction_sha256":
                                                              hashlib.sha256(text.encode()).hexdigest(),
                                                              "published_at": clock().isoformat()}, sort_keys=True))
        report["written"].append(session)
    return report


def observe(collector_root, out_root) -> dict:
    """Each lane's rank IC per non-overlapping admissible formation, written for the decay monitor."""
    croot, oroot = Path(collector_root), Path(out_root)
    if not (oroot / "SPEC.json").exists():
        return {"status": "NOT_REGISTERED"}
    where = _where(oroot)
    rehearsal = su._rehearsal(croot)
    per: dict[str, list] = {}
    last_end: dict[str, str] = {}
    for pf in sorted((oroot / "predictions").glob("*.json")):
        pred = json.loads(pf.read_text())
        session = pred["freeze_session"]
        of = croot / "outcomes" / session / f"h{HORIZON:02d}.json"
        if rehearsal or not of.exists() or HORIZON in pred["outcomes_present_at_prediction"]:
            continue
        res = json.loads(of.read_text())
        published = base._published_at(oroot, pf)
        if (res.get("freeze_sha256") != pred["freeze_sha256"] or published is None
                or not su._verified_formation(croot, session, pred["freeze_sha256"], res.get("window") or [], HORIZON)
                or published >= base._cutoff(res["window"][0])):
            continue
        gross = {r["isin"]: r["gross"] for r in res["rows"] if r.get("gross") is not None}
        for lid, m in pred["lanes"].items():
            if m.get("status") != "PREDICTED" or session <= last_end.get(lid, ""):
                continue
            score = pd.Series({r["isin"]: r["score"] for r in m["rows"]}, dtype="float64")
            common = [i for i in score.index if i in gross]
            ic = v5._spearman([score[i] for i in common], [gross[i] for i in common])
            if ic is None:
                continue
            last_end[lid] = res["window"][-1]
            per.setdefault(lid, []).append({"session": session, "window_end": res["window"][-1],
                                            "rank_ic": ic, "names": len(common)})
    where["observations"].mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    for lid, rows in per.items():
        atomic_write_text(where["observations"] / f"{lid}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    return {"status": "OK", "lanes_observed": {k: len(v) for k, v in per.items()}}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.shadow_research_auto")
    ap.add_argument("cmd", choices=("run", "daily-report"))
    ap.add_argument("--collector-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--store-root", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = run(a.collector_root, a.out_root, store_root=a.store_root)
    else:                                     # the supervisor's once-per-session report: measure for decay
        out = observe(a.store_root or a.collector_root, a.out_root)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
