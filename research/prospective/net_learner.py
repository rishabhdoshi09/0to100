"""An economically intelligent learner: combine information families to maximise expected NET payoff.

Per signal (an information family) it uses: the history of its factor-neutral ICs (genuine information, not
market or sector exposure), a stated prior, the signal's turnover and the round-trip cost (so its break-even IC),
a deterioration monitor, and the cross-sectional correlation matrix of the signals' SCORES (measured without
outcomes; it is what makes duplicates share rather than double their weight).

1. Posterior IC (conjugate normal update with the prior; uncertainty kept as a posterior sd).
2. Conservative net edge = posterior mean − ``kappa`` × posterior sd − break-even IC, where break-even IC =
   round trip × turnover / (cross-sectional dispersion × expected top-k z). A signal whose information does not
   pay its own costs gets no weight, however accurate it is.
3. Deterioration: a two-state CUSUM against the prior (``attribution.cusum_deterioration``: slack 0.5 sd,
   threshold 5 sd, on the signal's pre-registered per-block sd when stated) removes the signal while it is in
   the DETERIORATED state; a sustained return to the prior restores it.
4. Weights w ∝ M⁻¹ · max(edge, 0) (the IC-maximising linear combination, as in alphagen's pool and Grinold),
   negatives clipped, normalised; the combined IC = w'μ / sqrt(w'Mw) and pysystemtrade's diversification
   multiplier 1/sqrt(w'Mw) are reported.
5. If nothing clears its costs, the learner recommends holding nothing new: "no information worth its cost".

Promotion over a frozen baseline goes only through ``attribution.promotion_gate`` (paired, calibrated,
minimum effective formations, Holm). The learner itself never promotes and never creates a BUY.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from research.prospective import attribution as A
from research.prospective import evidence_methods as M


@dataclass
class Signal:
    name: str
    ic_history: list                 # factor-neutral ICs on independent blocks (oldest first)
    prior_mean: float
    prior_sd: float
    turnover: float                  # fraction of the book replaced per rebalance
    horizon: int
    notes: list = field(default_factory=list)
    ic_sd: float | None = None       # pre-registered per-block IC sd (the CUSUM scale); realised sd if None


def learn(signals: list[Signal], score_corr: np.ndarray, *, round_trip: float = 0.00456, dispersion: float = 0.18,
          z_top: float = 2.75, kappa: float = 1.0, min_blocks: int = 3) -> dict:
    k = len(signals)
    mu = np.zeros(k)
    edge = np.zeros(k)
    report = {}
    for j, s in enumerate(signals):
        x = np.asarray([v for v in s.ic_history if v is not None and np.isfinite(v)], dtype=float)
        breakeven = round_trip * s.turnover / (dispersion * z_top)
        if len(x) >= min_blocks:
            se = float(x.std(ddof=1) / math.sqrt(len(x))) or 1e-6
            post = M.posterior_positive(float(x.mean()), se, s.prior_mean, s.prior_sd, threshold=breakeven)
        else:
            post = {"posterior_mean": s.prior_mean, "posterior_sd": s.prior_sd,
                    "p_above": float(1 - __import__("scipy").stats.norm.cdf((breakeven - s.prior_mean) / s.prior_sd))}
        mu[j] = post["posterior_mean"]
        e = post["posterior_mean"] - kappa * post["posterior_sd"] - breakeven
        status = "INCLUDED"
        # standard two-state CUSUM (slack 0.5 sd, threshold 5 sd; independent review H3)
        cus = A.cusum_deterioration(list(x), prior=s.prior_mean, sd=s.ic_sd)
        if cus["alarm"]:
            e, status = min(e, 0.0), "EXCLUDED_DETERIORATION"
        elif e <= 0:
            status = ("EXCLUDED_COST" if post["posterior_mean"] - kappa * post["posterior_sd"] > 0
                      else "EXCLUDED_UNCERTAIN_OR_NO_INFORMATION")
        edge[j] = max(e, 0.0)
        report[s.name] = {"posterior_ic": post["posterior_mean"], "posterior_sd": post["posterior_sd"],
                          "breakeven_ic": breakeven, "p_above_breakeven": post["p_above"],
                          "conservative_net_edge": e, "blocks": int(len(x)), "status": status}
    Mx = np.asarray(score_corr, dtype=float) + 1e-6 * np.eye(k)
    if not edge.any():
        return {"weights": {s.name: 0.0 for s in signals}, "signals": report,
                "decision": "NO_INFORMATION_WORTH_ITS_COST", "authority": "none"}
    w = np.linalg.solve(Mx, edge)
    w = np.clip(w, 0, None)
    w = w / w.sum() if w.sum() > 0 else w
    combined_ic = float(w @ mu / math.sqrt(w @ Mx @ w)) if w.any() else 0.0
    return {"weights": {s.name: float(wj) for s, wj in zip(signals, w)}, "signals": report,
            "combined_ic": combined_ic, "diversification_multiplier": float(1 / math.sqrt(w @ Mx @ w)),
            "expected_gross_per_formation": combined_ic * dispersion * z_top,
            "decision": "COMBINE (research only; promotion needs attribution.promotion_gate)", "authority": "none"}
