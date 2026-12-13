"""
🧪 Native discovery engine, cycle v1 (P2 + P3 screening stage). No LLM: mathematics and statistics only.

One cycle:
1. P2 - the knowledge catalogue becomes priors (catalogue.priors) and literature WATCH leads in
   Scientific Memory (catalogue.ingest, write-once, ownership-safe).
2. Plan - candidate primitives of SEARCHABLE mechanisms, ordered by value of information
   (posterior mean of the mechanism x share of its primitives still untested). Completed trials are
   never re-run.
3. Gate - each candidate is checked by the settled-hypothesis gate as a DISCOVERY look at the
   development window of the IN_EQ_MARKET lineage; a refused candidate is recorded, not run.
4. Register - a counted DISCOVERY trial in the Experiment Registry BEFORE any computation
   (start_discovery marks it spent even if the run is interrupted).
5. Screen - research.factor_eval on the verified panel: point-in-time eligible universe, executable
   10-session forward returns from the next open, outcome windows ending before 2024-11-01
   (validation and holdout unread), overlap-robust inference on the daily rank IC.
6. Decide - LORD++ online FDR (alpha 0.05) over the whole never-ending stream of trials.
7. Learn - registry result (PROMISING / INCONCLUSIVE, never promotion-eligible), a Scientific Memory
   record per primitive (negative and inconclusive outcomes kept), and the mechanism posterior.

A PROMISING primitive is a lead for a pre-registered confirmation on data it has not seen (P4), not
a strategy and not evidence of profit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research.native_discovery import catalogue as CAT
from research.native_discovery import fdr as FDR
from research.native_discovery import primitives as PR
from research.native_discovery.learning import Learner

PROGRAMME = "native-screen-v1"
HORIZON = 10
DEV_END = "2024-10-31"
RESERVE = "2024-11-01"           # development outcome windows must end before validation starts


def _definition_hash(p: PR.Primitive) -> str:
    blob = json.dumps({"primitive": p.name, "lookback": p.lookback, "horizon": HORIZON,
                       "eligibility": "median turnover 20 >= 100 lacs, OK return", "v": 1}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _finite(x):
    """JSON-safe: non-finite numbers become None (unknown), recursively."""
    import math
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _completed(registry) -> dict:
    out = {}
    for row in registry.list_experiments():
        w = json.loads(row.get("data_window") or "{}")
        if w.get("programme") == PROGRAMME:
            out[w.get("primitive")] = row
    return out


def plan(learner: Learner, pri: dict, done: dict) -> list:
    cands = []
    for p in PR.PRIMITIVES:
        if p.name in done or pri.get(p.mechanism, {}).get("class") != "SEARCHABLE":
            continue
        same = [q for q in PR.PRIMITIVES if q.mechanism == p.mechanism]
        untested = sum(1 for q in same if q.name not in done) / len(same)
        cands.append((round(learner.value_of_information(p.mechanism, untested), 6), p.name, p))
    cands.sort(key=lambda c: (-c[0], c[1]))
    return [c[2] for c in cands]


def run_cycle(panel_dir, root, *, budget: int = 3, n_boot: int = 500) -> dict:
    from research import registry
    from research import scientific_memory as SM
    from research.factor_eval import evaluate_factor, forward_returns
    from research.knowledge_ledger import gate as G

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cat = CAT.load()
    pri = CAT.priors(cat)
    report = {"programme": PROGRAMME, "catalogue_sha256": cat["_sha256"], "p2_ingest": CAT.ingest(cat),
              "trials": [], "refused": []}
    learner = Learner(root / "mechanisms.json", pri)
    lord = FDR.load(root / "lord.json")
    todo = plan(learner, pri, _completed(registry))[:budget]
    report["planned"] = [p.name for p in todo]
    if not todo:
        return report
    integ = json.loads((Path(panel_dir) / "integrity.json").read_text())
    returns, wide = PR.load_panel(panel_dir, DEV_END)
    elig = PR.eligible(wide)
    fwd = forward_returns(returns, HORIZON)
    for p in todo:
        proposal = G.Proposal(signature=f"primitive:{p.name}:h{HORIZON}", stage=G.DISCOVERY,
                              dataset_id=Path(panel_dir).name, start=str(integ.get("first")), end=DEV_END,
                              definition_hash=_definition_hash(p),
                              related=(f"mechanism:{p.mechanism}",) + G.MECHANISM_LINKS.get(p.mechanism, ()))
        decision = G.check(proposal)
        if not decision.allowed:
            report["refused"].append({"primitive": p.name, "code": decision.code, "reasons": decision.reasons})
            continue
        window = {"stage": "DISCOVERY", "programme": PROGRAMME, "primitive": p.name, "mechanism": p.mechanism,
                  "horizon": HORIZON, "dev_end": DEV_END, "gate": proposal.as_dict(),
                  "fdr": f"LORD++ alpha {lord.alpha}", "panel_content_sha256": integ.get("content_sha256")}
        hid = registry.register_hypothesis(f"Native screen · {p.name}", {"fdr_rejected": {"==": 1}}, window,
                                           description=p.description, code_hash=_definition_hash(p))
        registry.start_discovery(hid)
        rep = evaluate_factor(PR.to_long(PR.compute(p.name, wide)), returns, HORIZON, eligible=elig,
                              n_boot=n_boot, reserve_boundary=RESERVE, forward=fwd)
        ric = (rep.get("rank_ic_overlap_robust") or {})
        pval = ric.get("p_two_sided")
        if pval is None:
            status, rejected, level = "INCONCLUSIVE", False, None
        else:
            rejected, level = lord.test(hid, float(pval))
            status = "PROMISING" if rejected else "INCONCLUSIVE"
        result = {"status": status, "promotion_eligible": False, "p_two_sided": pval, "lord_level": level,
                  "rank_ic_mean": ric.get("mean"), "rank_ic_se": ric.get("se"),
                  "independent_sessions": ric.get("independent_sessions"),
                  "mean_names_per_date": rep.get("mean_names_per_date"),
                  "first_date": rep.get("first_date"), "last_date": rep.get("last_date"),
                  "top_minus_basket_net_annualised": (rep.get("annualised") or {}).get("top_minus_basket_net"),
                  "counts": rep.get("counts")}
        result = _finite(result)
        registry.record_discovery_result(hid, result)
        learner.record(p.mechanism, hid, rejected)
        statement = (f"Primitive {p.name} ({p.mechanism}) ranks executable {HORIZON}-session forward returns "
                     f"on the development window {integ.get('first')}..{DEV_END}")
        SM.record_belief(statement, f"primitive:{p.name}:h{HORIZON}", status=SM.WATCH, confidence="LOW",
                         hypothesis_id=hid, drift_status="",
                         notes=("discovery lead under LORD++; needs a pre-registered confirmation on unseen data"
                                if rejected else "no information detected at the FDR level; development look spent"))
        report["trials"].append({"primitive": p.name, "mechanism": p.mechanism, "hypothesis_id": hid, **result})
        FDR.save(lord, root / "lord.json")
        learner.save()
    report["mechanism_posteriors"] = {m: round(s.mean, 4) for m, s in learner.state.items()
                                      if pri[m]["class"] == "SEARCHABLE"}
    report["lord"] = {"tests": lord.tests, "rejections": lord.rejections, "alpha": lord.alpha}
    (root / "cycles").mkdir(exist_ok=True)
    (root / "cycles" / f"cycle_{lord.tests:04d}.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="One native discovery cycle (staging runtime root only)")
    ap.add_argument("--panel", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--budget", type=int, default=3)
    a = ap.parse_args(argv)
    rep = run_cycle(a.panel, a.root, budget=a.budget)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
