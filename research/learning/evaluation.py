"""Walk-forward evaluation over formations, with a purge, block-bootstrap uncertainty and PBO across models.

**Each test formation is predicted by models fitted ONLY on formations whose
outcome window ended before the test freeze session** (a purge by dates, not
by count). The last ``calibration`` such formations are held out of fitting for
the conformal interval.

**Per model it reports:**
- the formation rank-IC series and its mean;
- the block-bootstrap CI of that mean (``research.harness``; formations are
  serially dependent);
- the top-quintile excess;
- conformal coverage.

**Across models:** the probability of backtest overfitting (PBO) of choosing
the best by in-sample IC.

``data_kind`` labels every result. ``SYNTHETIC`` and ``DEVELOPMENT``
(survivorship-biased or reused history) results are engineering checks and
never evidence. Only ``PROSPECTIVE`` data can carry a claim, and only through
the shadow ledger's pre-registered rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import harness
from research.learning.models import Formation, ModelSpec, conformal_halfwidth, fit

DATA_KINDS = ("SYNTHETIC", "DEVELOPMENT", "PROSPECTIVE")


def walk_forward(formations: list[Formation], specs: list[ModelSpec], *, data_kind: str, min_train: int = 12,
                 calibration: int = 4, coverage: float = 0.8, n_boot: int = 1000, seed: int = 0) -> dict:
    if data_kind not in DATA_KINDS:
        raise ValueError(f"data_kind must be one of {DATA_KINDS}")
    if data_kind != "SYNTHETIC":                           # real inputs: registered, permitted features only (F05)
        from research.learning.features import require
        for spec in specs:
            require(spec.features)
    formations = sorted(formations, key=lambda f: f.session)
    per: dict[str, list[dict]] = {s.model_id: [] for s in specs}
    for k, test in enumerate(formations):
        usable = [f for f in formations[:k] if f.window_end < test.session]      # purge by dates
        if len(usable) < min_train + calibration:
            continue
        train, cal = usable[:-calibration], usable[-calibration:]
        ok = test.y.notna()
        if ok.sum() < 10:
            continue
        for spec in specs:
            m = fit(spec, train)
            # Scores, ranks, expected excess and portfolio membership come from the FULL as-of cross-section;
            # outcomes are joined only to measure (F04): whether a name later settles cannot move another's rank.
            s_full = m.score(test.X)
            q_full = pd.qcut(s_full.rank(method="first"), 5, labels=False)
            e_full = m.expected_excess(test.X)
            s, q, e = s_full[ok], q_full[ok], e_full[ok]
            ic = float(pd.Series(s).corr(test.y[ok], method="spearman"))
            hw = conformal_halfwidth(m, cal, coverage=coverage)
            covered = float(((test.y[ok] - e).abs() <= hw).mean()) if hw is not None else None
            per[spec.model_id].append({"session": test.session, "ic": ic, "n": int(ok.sum()),
                                       "top_quintile_excess": float(test.y[ok][q == 4].mean()),
                                       "conformal_halfwidth": hw, "conformal_coverage": covered,
                                       "trained_on": len(train), "model_sha256": spec.sha256()})
    # Never evidence: a caller's label cannot certify its inputs (F05). Prospective evidence is decided only by the
    # shadow ledger, which verifies freezes, chains, publication receipts and outcome windows itself.
    out = {"data_kind": data_kind, "evidence": False, "models": {}, "coverage_target": coverage}
    for spec in specs:
        rows = per[spec.model_id]
        ics = np.array([r["ic"] for r in rows], dtype=float)
        if len(ics) >= 4:
            ci = harness.block_bootstrap_mean_ci(ics, n_boot=n_boot, seed=seed)
        else:
            ci = {"ci_lower": None, "ci_upper": None, "excludes_zero": False}
        cov = [r["conformal_coverage"] for r in rows if r["conformal_coverage"] is not None]
        out["models"][spec.model_id] = {
            "formations": len(rows), "mean_ic": float(np.nanmean(ics)) if len(ics) else None,
            "ic_ci_lower": ci.get("ci_lower"), "ic_ci_upper": ci.get("ci_upper"),
            "signal_detected": bool(ci.get("excludes_zero") and (ci.get("ci_lower") or 0) > 0),
            "mean_top_quintile_excess": float(np.nanmean([r["top_quintile_excess"] for r in rows])) if rows else None,
            "mean_conformal_coverage": float(np.mean(cov)) if cov else None, "per_formation": rows}
        out["models"][spec.model_id]["label"] = ("ENGINEERING_ONLY: not evidence of market effectiveness; evidence "
                                                 "comes only from the shadow ledger's pre-registered rule")
    n = min((len(per[s.model_id]) for s in specs), default=0)
    if len(specs) >= 2 and n >= 16:
        mat = np.array([[per[s.model_id][i]["ic"] for s in specs] for i in range(n)], dtype=float)
        out["pbo"] = harness.probability_of_backtest_overfitting(mat, n_blocks=8)["pbo"]
    return out
