"""Feed GENUINE matured collector evidence into the existing economic lifecycle.

No new learning engine: this adapter turns the collector's immutable freezes and
matured outcomes into ``research.autonomy.economic_ranking`` cohorts with source
``PROSPECTIVE_COUNTERFACTUAL``.  That source is accepted by ``estimate`` (payoff,
frequency, uncertainty diagnostics) and refused by ``fit_fixture``/``rank_fixture``,
so real prospective evidence can be measured and compared but carries no
selection, paper or live authority by construction.

Mapping (one row per eligible name of every matured freeze — the frozen full
denominator):
* ``OK``               -> FILLED, gross = bar-simulated next-open-to-close-h return, cost = CONFIG round trip;
* ``NO_ENTRY``         -> UNFILLED (never a loss);
* ``UNRESOLVED_*`` / ``EXIT_UNAVAILABLE`` / a window with a missing session -> MISSING.
Freezes whose horizon has not matured are excluded and counted, never treated as missing.
The estimator forbids overlapping outcome windows (its dependence control), so
formations are selected greedily: a freeze is used only if formed strictly after
the previous selected freeze matured; the rest are reported as ``overlap_skipped``.
Every row stays bound to its freeze and outcome digests in the report.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from research.autonomy import economic_ranking as economic


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cohort_from_collector(root, horizon: int, *, model_version: str = "collector-eod-features-v1"):
    root = Path(root)
    config = (root / "CONFIG.json").read_bytes()
    cost = json.loads(config)["cost_bps_round_trip"] / 10_000
    protocol = economic.Protocol(spec_sha256=_sha(config), horizon=horizon)
    eligible, outcomes, report = [], [], {"matured_sessions": [], "immature_sessions": [], "rows": {},
                                         "bindings": [], "overlap_skipped": []}
    last_matured = date.min
    for f in sorted((root / "freezes").glob("*.json")):
        session = f.name[:10]
        freeze_bytes = f.read_bytes()
        freeze = json.loads(freeze_bytes)
        out = root / "outcomes" / session / f"h{horizon:02d}.json"
        if not out.exists():
            report["immature_sessions"].append(session)
            continue
        out_bytes = out.read_bytes()
        res = json.loads(out_bytes)
        if res.get("freeze_sha256") not in (None, _sha(freeze_bytes)):
            raise ValueError(f"outcome {out} is not bound to freeze {f}")
        day = date.fromisoformat(session)
        window = res.get("window") or []
        matured = date.fromisoformat(window[-1]) if window else day
        if day <= last_matured:
            report["overlap_skipped"].append(session)
            continue
        last_matured = matured
        by_symbol = {r["symbol"]: r for r in res.get("rows", [])}
        for row in (r for r in freeze["rows"] if r["eligible"]):
            sym = row["symbol"]
            eligible.append((sym, day))
            got = by_symbol.get(sym)
            status = got["status"] if got and res.get("status") == "MATURED" else "MISSING_SESSION"
            if status == "OK":
                outcomes.append(economic.Outcome(sym, day, matured, "FILLED", got["gross"], cost))
            elif status == "NO_ENTRY":
                outcomes.append(economic.Outcome(sym, day, matured, "UNFILLED"))
            else:
                outcomes.append(economic.Outcome(sym, day, matured, "MISSING"))
            report["rows"][status] = report["rows"].get(status, 0) + 1
        report["matured_sessions"].append(session)
        report["bindings"].append({"session": session, "freeze_sha256": _sha(freeze_bytes),
                                   "outcome_sha256": _sha(out_bytes)})
    cohort = economic.Cohort("PROSPECTIVE_COUNTERFACTUAL", model_version, protocol, tuple(eligible), tuple(outcomes))
    return cohort, report
