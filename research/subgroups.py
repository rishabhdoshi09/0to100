"""Subgroup discovery over settled counterfactual decisions (22 Dec 2026, directive phase 7C).

Native beam search in the spirit of flemmerich/pysubgroup @ 42d694e758f7 (Apache-2.0; reviewed, not imported): find
conjunctions of decision-time attributes (setup, sector, regime, entry state, reason, tier, ...) whose rejected names
did systematically better or worse afterwards than all rejected names, judged as if taken under the production
rulebook (``later_outcome.counterfactual_R``).

Guards against mining noise:
  * independent decisions only (cycle copies collapsed), REAL_FORWARD_MARKET rulebook rows only;
  * a subgroup needs >= MIN_DECISIONS decisions over >= MIN_SESSIONS sessions;
  * its effect is the session-clustered mean difference (subgroup minus everything else on the same sessions), with a
    t statistic over sessions;
  * every subgroup evaluated counts as a trial: Benjamini-Hochberg at FDR_Q over all of them;
  * a surviving subgroup is a LEAD for prospective shadow tracking, never a trade and never a validated rule.
Only decision-time attributes are used (never anything known after the decision).
"""
from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any, Mapping, Sequence

from product.market_intelligence import settled_decisions

ATTRIBUTES = ("setup", "sector", "regime", "entry_state", "reason_code", "recommendation_tier", "dd_status", "policy_result")
MIN_DECISIONS, MIN_SESSIONS, FDR_Q, MAX_DEPTH, BEAM = 30, 5, 0.10, 2, 25


def _t_two_sided_p(t: float, df: int) -> float:
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), df))
    except Exception:                                   # normal approximation without scipy
        return float(math.erfc(abs(t) / math.sqrt(2)))


def _effect(rows: list[dict], mask: list[bool]) -> dict | None:
    by_in, by_out = defaultdict(list), defaultdict(list)
    for r, m in zip(rows, mask):
        (by_in if m else by_out)[r["_day"]].append(r["_r"])
    days = [d for d in by_in if d in by_out]
    n = sum(len(by_in[d]) for d in by_in)
    if n < MIN_DECISIONS or len(days) < MIN_SESSIONS:
        return None
    diffs = [sum(by_in[d]) / len(by_in[d]) - sum(by_out[d]) / len(by_out[d]) for d in days]
    m = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1)) if len(diffs) > 1 else 0.0
    t = m / (sd / math.sqrt(len(diffs))) if sd > 0 else 0.0
    return {"decisions": n, "sessions": len(days), "mean_diff_r": round(m, 4), "t": round(t, 3),
            "p": _t_two_sided_p(t, len(diffs) - 1)}


def discover(rows_raw: Sequence[Mapping[str, Any]], *, attributes: Sequence[str] = ATTRIBUTES) -> dict[str, Any]:
    rows = settled_decisions(rows_raw)
    if not rows:
        return {"evaluated": 0, "leads": [], "text": "No settled counterfactual decisions."}
    values = {a: sorted({str(r.get(a) or "") for r in rows if str(r.get(a) or "")}) for a in attributes}
    singles = [((a, v),) for a in attributes for v in values[a]]
    evaluated: list[dict] = []

    def score(conds):
        mask = [all(str(r.get(a) or "") == v for a, v in conds) for r in rows]
        e = _effect(rows, mask)
        if e is not None:
            evaluated.append({"subgroup": " AND ".join(f"{a}={v}" for a, v in conds), **e})
        return e

    beam = []
    for c in singles:
        e = score(c)
        if e is not None:
            beam.append((abs(e["t"]), c))
    beam = [c for _, c in sorted(beam, reverse=True)[:BEAM]]
    if MAX_DEPTH >= 2:
        for c1, c2 in combinations(beam, 2):
            if c1[0][0] != c2[0][0]:
                score(c1 + c2)
    # Benjamini-Hochberg over every subgroup evaluated
    m = len(evaluated)
    ranked = sorted(evaluated, key=lambda e: e["p"])
    cut = 0
    for i, e in enumerate(ranked, 1):
        if e["p"] <= FDR_Q * i / m:
            cut = i
    leads = [{**e, "direction": "OUTPERFORMED" if e["mean_diff_r"] > 0 else "UNDERPERFORMED",
              "status": "LEAD_FOR_PROSPECTIVE_SHADOW"} for e in ranked[:cut]]
    return {"evaluated": m, "fdr_q": FDR_Q, "min_decisions": MIN_DECISIONS, "min_sessions": MIN_SESSIONS,
            "leads": leads, "top_unconfirmed": ranked[:5],
            "text": (f"{m} subgroups met the support floor; {len(leads)} survived Benjamini-Hochberg at q={FDR_Q}."
                     if m else "No subgroup met the support floor yet (needs "
                     f"{MIN_DECISIONS} decisions over {MIN_SESSIONS} sessions).")}
