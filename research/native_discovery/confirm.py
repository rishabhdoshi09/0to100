"""P4: run ONE frozen confirmatory test exactly as pre-registered, or refuse.

Refuses (nothing computed) when:
- the code that defines the test changed since the freeze (SHA-256 of each listed file);
- the primitive's definition hash differs;
- the settled-hypothesis gate refuses the CONFIRMATORY look (consumed window, holdout, identity);
- the look was already spent (the registry row has a result): one look, no re-run.
Order: registry row (with the pre-registration's SHA-256 and freeze commit) BEFORE any data is read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class Refused(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(prereg_path, panel_dir, *, freeze_commit: str = "", n_boot: int = 500, _evaluate=None,
        resume_interrupted: str = "") -> dict:
    """`resume_interrupted`: a written note (when, what interrupted it, that no statistic had been
    computed). Allowed only for this pre-registration's own look that is RUNNING with no result; the
    note and the attempt count are recorded in the result (disclosed). Never re-runs a finished look."""
    from research import registry
    from research import scientific_memory as SM
    from research.knowledge_ledger import gate as G
    from research.native_discovery import engine as ENG
    from research.native_discovery import primitives as PR

    prereg_path = Path(prereg_path)
    pre = json.loads(prereg_path.read_text())
    definition = pre["definition"]
    for rel, want in definition["code_sha256"].items():
        if _sha(REPO / rel) != want:
            raise Refused(f"definition drift: {rel} changed since the freeze")
    expr, prim = None, None
    if definition.get("expr"):
        # an expression-search lead (16 Dec): identity = exact round trip to its signature and definition hash
        from research.native_discovery import search as SR
        try:
            expr = SR.parse(definition["expr"])
        except ValueError as exc:
            raise Refused(f"expression identity: {exc}") from exc
        if str(expr) != definition["expr"] or pre["signature"] != f"expr:{expr.key()}:h10":
            raise Refused("expression identity: the expression does not round-trip to its signature")
        if SR.definition_hash(expr) != definition["definition_hash"]:
            raise Refused("definition drift: expression definition hash differs")
        mechanism, idea = str(pre.get("mechanism") or "X-GP"), str(expr)
        related = tuple(pre.get("related") or ())
    else:
        prim = PR.BY_NAME[definition["primitive"]]
        if ENG._definition_hash(prim) != definition["definition_hash"]:
            raise Refused("definition drift: primitive definition hash differs")
        mechanism, idea = prim.mechanism, prim.name
        related = (f"mechanism:{prim.mechanism}",) + G.MECHANISM_LINKS.get(prim.mechanism, ())
    first, reserve = pre["sample"]["first_outcome_on_or_after"], pre["sample"]["reserve_boundary"][:10]
    if reserve == "2025-11-01":
        last = "2025-10-31"
    else:
        # A fully historical window (17 Dec): its own registered last outcome day, strictly before its own
        # boundary, and the boundary never past the start of the reserved holdout.
        last = str(pre["sample"].get("last_outcome_on_or_before") or "")[:10] or None
        if last is None or not (first <= last < reserve <= G.RESERVED_HOLDOUT[0]):
            raise Refused("unregistered reserve boundary")
    proposal = G.Proposal(signature=pre["signature"], stage=G.CONFIRMATORY, dataset_id=Path(panel_dir).name,
                          start=first, end=last, definition_hash=definition["definition_hash"], related=related)
    # Direction and level are part of the frozen preregistration. Defaults are the first (MAX) look's own rule:
    # a negative IC at one-sided 0.05. An automatically pre-registered look carries the level LORD++ assigned it
    # over the confirmation stream BEFORE any data was read (research.native_discovery.lifecycle).
    sign = int(definition.get("sign", -1))
    alpha = float((pre.get("decision_rule") or {}).get("alpha", 0.05))
    if sign not in (-1, 1) or not 0.0 < alpha < 0.5:
        raise Refused("preregistration carries an invalid sign or alpha")
    window = {"stage": "CONFIRMATORY", "gate": proposal.as_dict(), "preregistration": pre["id"],
              "preregistration_sha256": _sha(prereg_path), "freeze_commit": freeze_commit,
              "programme": "native-confirm-v1", "mechanism": mechanism, "sign": sign, "alpha": alpha,
              **({"expr": idea} if expr is not None else {"primitive": idea})}
    criteria = {"confirmed": {"==": 1}}
    name = f"Confirm · {pre['id']}"
    own = [row for row in registry.list_experiments()
           if json.loads(row.get("data_window") or "{}").get("preregistration") == pre["id"]]
    resumed = None
    if own:
        row = own[0]
        if row.get("result") or row.get("status") != "RUNNING" or not resume_interrupted:
            raise Refused(f"look already spent or interrupted ({row['hypothesis_id']}, {row.get('status')}): "
                          "one look only" + ("" if row.get("result") else
                                             "; an interrupted look resumes only with a disclosed note"))
        hid, resumed = row["hypothesis_id"], resume_interrupted
        decision = G.Decision(True, "RESUMED_REGISTERED_LOOK", [], [f"resumed: {resume_interrupted}"])
    else:
        decision = G.check(proposal)
        if not decision.allowed:
            raise Refused(f"gate: {decision.code}: " + "; ".join(decision.reasons))
        hid = registry.register_hypothesis(name, criteria, window, description=pre["hypothesis"],
                                           code_hash=definition["definition_hash"])
        registry.start_confirmatory(hid)
    # ── only now is data read ─────────────────────────────────────────────────────────────────
    evaluate = _evaluate
    if evaluate is None:
        from research.factor_eval import evaluate_factor as evaluate
    from research.native_discovery import panel_io
    if expr is None:
        returns, wide = panel_io.load_panel_light(panel_dir, last, prim.name)     # proven equal to PR.load_panel
        factor = PR.to_long(PR.compute(prim.name, wide))
        loader = ("native_discovery.panel_io.load_panel_light (tested equal to the frozen primitives.load_panel; "
                  "used for memory headroom)")
    else:
        from research.native_discovery import search as SR
        returns, wide = PR.load_panel(panel_dir, last)
        factor = PR.to_long(SR.evaluate(expr, SR.grammar_inputs(wide)))
        loader = "native_discovery.primitives.load_panel (the frozen full loader: an expression may use any field)"
    dates = sorted(wide["ret"].index)
    start_decision = max(d for d in dates if str(d)[:10] < first)        # its outcome starts at `first`
    factor = factor[factor["date"] >= start_decision]
    rep = evaluate(factor, returns, int(definition["horizon"]), eligible=PR.eligible(wide), n_boot=n_boot,
                   reserve_boundary=reserve)
    ric = rep.get("rank_ic_overlap_robust") or {}
    mean, p2 = ric.get("mean"), ric.get("p_two_sided")
    one_sided = None if p2 is None or mean is None else (p2 / 2 if sign * mean > 0 else 1 - p2 / 2)
    confirmed = int(bool(one_sided is not None and sign * mean > 0 and one_sided < alpha))
    metrics = ENG._finite({"confirmed": confirmed, "rank_ic_mean": mean, "rank_ic_se": ric.get("se"),
                           "p_two_sided": p2, "one_sided_p": one_sided,
                           "independent_sessions": ric.get("independent_sessions"),
                           "first_date": rep.get("first_date"), "last_date": rep.get("last_date"),
                           "mean_names_per_date": rep.get("mean_names_per_date"),
                           # The preregistered IC test makes no execution-cost assumption.
                           # Keep the numerical evaluation unchanged and only disclose gross.
                           "top_minus_basket_gross_annualised": (rep.get("annualised") or {}).get("top_minus_basket_gross"),
                           "top_minus_basket_net_annualised": None,
                           "cost_basis": "unmodelled",
                           "gate": decision.code, "disclosures": decision.disclosures,
                           "sign": sign, "alpha": alpha, "mechanism": mechanism,
                           "attempt": 2 if resumed else 1, "interruption": resumed or None,
                           "loader": loader})
    out = registry.record_result(hid, metrics)
    statement = f"{pre['hypothesis']} (confirmatory, {first}..{last})"
    if confirmed:
        SM.record_belief(statement, pre["signature"] + ":confirmed", status=SM.ACTIVE, confidence="MEDIUM",
                         hypothesis_id=hid, drift_status="",
                         notes=f"{pre['id']}: one frozen look; information finding, not a strategy")
    else:
        SM.record_negative(statement, pre["signature"] + ":confirmed", hypothesis_id=hid,
                           notes=f"{pre['id']}: not confirmed on its one frozen look")
    return {"hypothesis_id": hid, "status": out.get("status"), **metrics}
