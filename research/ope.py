"""Off-policy evaluation of exploration choices from logged propensities (22 Dec 2026).

Native estimators reviewed against st-tech/zr-obp @ 8cbd5fa4558b (Apache-2.0, obp/ope/estimators.py): inverse
propensity scoring (IPS), self-normalised IPS (SNIPS) and clipped IPS, with the effective sample size of the weights.
The exploration lane (product.paper_autopilot._logged_draws) records for every probe the conditional probability of
the draw (``exploration_selection.propensity``); a settled outcome then estimates what ANOTHER selection policy would
have earned on the same days, e.g. "always take the top-ranked name" or "take the adaptive champion's first pick".

Honesty rules: an estimate needs at least ``min_n`` logged rounds and is reported with its effective sample size and a
session-clustered standard error; a target policy that puts mass where the logging policy never went (propensity 0)
is unidentifiable and refused; nothing here is a forecast. Rewards are settled R of OBSERVED paper trades only.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

MIN_N = 30


def _weights(rounds: Sequence[Mapping[str, Any]], target: Callable[[Mapping[str, Any]], float], clip: float | None):
    out = []
    for r in rounds:
        p = float(r["propensity"])
        if not (0.0 < p <= 1.0):
            raise ValueError("UNIDENTIFIABLE: a logged propensity is not in (0, 1]")
        w = float(target(r)) / p
        out.append(min(w, clip) if clip is not None else w)
    return out


def estimate(rounds: Sequence[Mapping[str, Any]], target: Callable[[Mapping[str, Any]], float], *,
             clip: float | None = None, min_n: int = MIN_N) -> dict[str, Any]:
    """rounds: {'reward', 'propensity', 'session', ...}; target(round) = probability the target policy picks that action."""
    rounds = [r for r in rounds if r.get("reward") is not None and math.isfinite(float(r["reward"]))]
    n = len(rounds)
    if n < min_n:
        return {"n": n, "estimate": None, "verdict": "INSUFFICIENT_EVIDENCE", "min_n": min_n}
    w = _weights(rounds, target, clip)
    rw = [wi * float(r["reward"]) for wi, r in zip(w, rounds)]
    ips = sum(rw) / n
    sw = sum(w)
    snips = sum(rw) / sw if sw > 0 else None
    ess = (sw ** 2) / sum(wi * wi for wi in w) if any(w) else 0.0
    by_day: dict[str, list[float]] = defaultdict(list)
    for x, r in zip(rw, rounds):
        by_day[str(r.get("session") or "")].append(x)
    days = [sum(v) / len(v) for v in by_day.values()]
    se = (math.sqrt(sum((d - sum(days) / len(days)) ** 2 for d in days) / (len(days) - 1)) / math.sqrt(len(days))
          if len(days) > 1 else None)
    logged = sum(float(r["reward"]) for r in rounds) / n
    return {"n": n, "sessions": len(days), "ips": round(ips, 4), "snips": None if snips is None else round(snips, 4),
            "clip": clip, "effective_sample_size": round(ess, 1), "se_session_clustered": None if se is None else round(se, 4),
            "logged_policy_mean_reward": round(logged, 4), "estimate": round(snips if snips is not None else ips, 4),
            "verdict": "ESTIMATED" if ess >= min_n / 2 else "LOW_EFFECTIVE_SAMPLE"}


def top_rank_policy(r: Mapping[str, Any]) -> float:
    """Deterministic 'take the best-ranked available name': probability 1 on rank 0 of each draw, 0 otherwise."""
    return 1.0 if int(r.get("rank", -1)) == 0 else 0.0


def rounds_from_trades(trades: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Exploration trades carrying a logged draw -> OPE rounds (only closed trades with a realised R)."""
    out = []
    for t in trades:
        sel = (t.get("card") or t).get("exploration_selection") if isinstance(t, Mapping) else None
        r = t.get("realized_R") if isinstance(t, Mapping) else None
        if isinstance(sel, Mapping) and sel.get("propensity") and r is not None:
            out.append({"reward": float(r), "propensity": float(sel["propensity"]), "rank": sel.get("rank"),
                        "session": str(t.get("entry_date") or t.get("opened_at") or "")[:10], "policy": sel.get("policy")})
    return out
