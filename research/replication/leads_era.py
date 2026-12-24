"""Driver for PR-2026-12-25-LEADS-ERA (research/preregistered/pr_2026_12_25_leads_era_replication.md).

    PYTHONPATH=. python -m research.replication.leads_era --panel <legacy panel dir> --out <result.json>

One look. Uses the frozen native-discovery primitives and factor_eval unchanged. Refuses to run twice into the
same output (the result file is the registration's single look)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_eval import evaluate_factor, forward_returns
from research.native_discovery import primitives as PR
from research.native_discovery.economics import COST, top_five

END = "2019-09-30"
HORIZON = 10
ALPHA = 0.05
LEADS = (("R1", "max5_of_21", -1), ("R2", "overnight_mean_21", -1), ("R3", "delivery_z_60", 1), ("R4", "reversal_5", 1))
PREREG = Path(__file__).resolve().parents[1] / "preregistered" / "pr_2026_12_25_leads_era_replication.md"


def one_sided_p(rep: dict, direction: int) -> float | None:
    t, df = rep.get("t"), rep.get("df")
    if t is None or df is None or not math.isfinite(float(t)):
        return None
    from scipy import stats
    return float(stats.t.sf(direction * float(t), float(df)))


def holm(pvals: dict[str, float | None]) -> dict[str, float | None]:
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    m, out, running = len(items), {k: None for k in pvals}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def composite(wide: dict) -> pd.DataFrame:
    ranks = []
    for _, name, d in LEADS:
        v = d * PR.compute(name, wide)
        ranks.append(v.rank(axis=1, pct=True))
    stack = np.stack([r.to_numpy() for r in ranks])
    n = np.isfinite(stack).sum(axis=0)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(stack, axis=0)
    m[n < 3] = np.nan
    return pd.DataFrame(m, index=ranks[0].index, columns=ranks[0].columns)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the registration allows one look")
    returns, wide = PR.load_panel(a.panel, END)
    elig = PR.eligible(wide)
    fw = forward_returns(returns, HORIZON)
    sessions = np.array(sorted(pd.to_datetime(returns["date"]).astype("datetime64[ns]").unique()))
    res = {"registration": PREREG.name, "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
           "panel": a.panel, "panel_integrity": json.loads((Path(a.panel) / "integrity.json").read_text()).get("bridge_sha256"),
           "end": END, "horizon": HORIZON, "cost_round_trip": COST, "run_utc": datetime.now(timezone.utc).isoformat(),
           "hypotheses": {}}
    specs = [(h, name, d, PR.compute(name, wide)) for h, name, d in LEADS] + [("R5", "composite", 1, composite(wide))]
    pvals = {}
    for h, name, d, v in specs:
        lf = PR.to_long(v)
        rep = evaluate_factor(lf, returns, HORIZON, eligible=elig, round_trip_cost=COST, forward=fw, n_boot=500)
        # economics in the registered direction: evaluate_factor ranks high values on top, so flip for d = -1
        econ_src = lf.assign(value=d * lf["value"]) if d < 0 else lf
        econ = evaluate_factor(econ_src, returns, HORIZON, eligible=elig, round_trip_cost=COST, forward=fw, n_boot=200) if d < 0 else rep
        t5 = top_five(lf, elig, fw, sessions, HORIZON, d)
        ric = rep.get("rank_ic_overlap_robust") or {}
        p = one_sided_p(ric, d) if ric.get("status") == "OK" else None
        pvals[h] = p
        res["hypotheses"][h] = {
            "primitive": name, "direction": d, "overlap_robust": ric, "p_one_sided": p,
            "rank_ic": rep.get("rank_ic"), "mean_names_per_date": rep.get("mean_names_per_date"),
            "first_date": rep.get("first_date"), "last_date": rep.get("last_date"),
            "quantile_mean_forward": rep.get("quantile_mean_forward"),
            "economics_registered_direction": {
                "top_minus_basket_net_non_overlapping": econ.get("top_minus_basket_net_non_overlapping"),
                "annualised": econ.get("annualised"), "top_turnover_per_rebalance": econ.get("top_turnover_per_rebalance")},
            "top_five": t5}
    adj = holm(pvals)
    for h, p in adj.items():
        r = res["hypotheses"][h]
        r["p_holm"] = p
        st = r["overlap_robust"].get("status")
        r["verdict"] = ("INCONCLUSIVE" if st != "OK" else "REPLICATED" if p is not None and p < ALPHA else "NOT_REPLICATED")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({h: {"verdict": r["verdict"], "mean_ic": (r["overlap_robust"] or {}).get("mean"),
                          "p_holm": r["p_holm"]} for h, r in res["hypotheses"].items()}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
