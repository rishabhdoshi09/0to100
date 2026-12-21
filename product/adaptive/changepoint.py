"""Bayesian online changepoint detection for the adaptive ranker's skill stream (22 Dec 2026).

Native, dependency-free re-implementation of Adams & MacKay (2007) "Bayesian Online Changepoint Detection"
(arXiv:0710.3742), reviewed against gwgundersen/bocd @ c48ac42c8a07 (BSD-3-Clause): Gaussian observations with an
unknown mean and a known (here: running, floored) variance, a constant hazard 1/expected_run, and a run-length
posterior truncated at ``max_run`` so each update costs O(max_run).

Why: the ranker's Page-Hinkley detector reacts to abrupt drops in the champion's ranking skill but detected a GRADUAL
change in only 7 of 30 synthetic seeds (median 124 sessions; release synthetic scorecard). BOCD watches the whole
run-length posterior, which moves for slow drifts as well as jumps. It is an additional, optional detector
(Config.bocd); it is enabled only if it passes the thresholds registered before the unseen synthetic evaluation.

``fired`` when the posterior mass on short runs (run length < ``short``) exceeds ``threshold`` on ``persist``
consecutive observations, after ``warmup`` observations and at least ``short`` after the last break.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class OnlineBOCD:
    expected_run: float = 120.0
    max_run: int = 400
    short: int = 20
    threshold: float = 0.5
    persist: int = 3
    warmup: int = 30
    var_floor: float = 1e-4
    log_r: list[float] = field(default_factory=lambda: [0.0])
    means: list[float] = field(default_factory=lambda: [0.0])
    precs: list[float] = field(default_factory=list)
    n: int = 0
    mu: float = 0.0
    m2: float = 0.0
    since: int = 0
    hot: int = 0
    frozen_var: float | None = None

    def _varx(self) -> float:
        # Learned during warm-up, then held: a running variance swells during a slow drift and hides it (training
        # seeds 0-39: gradual drifts detected 9/40 with a running variance, 39/40 held, same jump detection).
        if self.n > self.warmup and self.frozen_var is not None:
            return self.frozen_var
        v = max(self.m2 / (self.n - 1), self.var_floor) if self.n > 1 else 0.05
        if self.n >= self.warmup:
            self.frozen_var = v
        return v

    def update(self, x: float) -> dict:
        """Feed one observation; returns {'fired', 'p_short', 'map_run'}."""
        x = float(x)
        if not math.isfinite(x):
            return {"fired": False, "p_short": None, "map_run": None}
        self.n += 1
        d = x - self.mu
        self.mu += d / self.n
        self.m2 += d * (x - self.mu)
        varx = self._varx()
        if not self.precs:
            self.precs = [1.0 / varx]
        h = 1.0 / max(self.expected_run, 1.0)
        log_h, log_1mh = math.log(h), math.log(1.0 - h)
        logpi = []
        for m, p in zip(self.means, self.precs):
            var = 1.0 / p + varx
            logpi.append(-0.5 * (math.log(2 * math.pi * var) + (x - m) ** 2 / var))
        growth = [lp + lr + log_1mh for lp, lr in zip(logpi, self.log_r)]
        cp = _lse([lp + lr + log_h for lp, lr in zip(logpi, self.log_r)])
        joint = [cp] + growth
        z = _lse(joint)
        self.log_r = [v - z for v in joint][: self.max_run + 1]
        prior_prec = 1.0 / varx
        new_precs = [p + 1.0 / varx for p in self.precs]
        new_means = [(m * p + x / varx) / q for m, p, q in zip(self.means, self.precs, new_precs)]
        self.precs = ([prior_prec] + new_precs)[: self.max_run + 1]
        self.means = ([0.0] + new_means)[: self.max_run + 1]
        self.since += 1
        p_short = sum(math.exp(v) for v in self.log_r[: self.short])
        map_run = max(range(len(self.log_r)), key=lambda i: self.log_r[i])
        # A sustained new regime, not one noisy reading: P(run < short) above the threshold on `persist` consecutive
        # observations, after a warm-up (the variance estimate) and at least `short` observations since the last break.
        self.hot = self.hot + 1 if p_short > self.threshold else 0
        fired = self.n >= self.warmup and self.since >= self.short and self.hot >= self.persist
        return {"fired": bool(fired), "p_short": round(p_short, 4), "map_run": int(map_run)}

    def reset(self) -> None:
        """After a detected break: the run-length posterior restarts (the variance estimate is kept)."""
        self.log_r, self.means, self.precs, self.since, self.hot = [0.0], [0.0], [], 0, 0

    def to_state(self) -> dict:
        return {k: getattr(self, k) for k in ("expected_run", "max_run", "short", "threshold", "persist", "warmup",
                                               "var_floor", "log_r", "means", "precs", "n", "mu", "m2", "since", "hot", "frozen_var")}

    @classmethod
    def from_state(cls, raw: dict) -> "OnlineBOCD":
        return cls(**raw)


def _lse(vals: list[float]) -> float:
    m = max(vals)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))
