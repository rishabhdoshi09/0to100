"""Synthetic candidate cohorts with a planted relationship that changes over time.

Each session yields n candidates with `dim` rank-like features and an outcome in R:
    y = ic_scale * (X @ beta_t) + market_shock + noise          (heavy-tailed noise)
beta_t follows the scenario: constant, absent, reversed suddenly, drifting, recurring, vanishing, emerging.
The non-adaptive benchmark is a fixed rule w_b on the same features, so its skill depends on how well the
market of the day still matches it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Segment:
    length: int
    beta: int            # index into the scenario's betas; -1 = no relationship
    ic: float            # planted correlation between X @ beta and the outcome
    label: str = ""      # regime label an observer could see ("" = not observable)
    ramp: int = 0        # sessions over which beta moves from the previous segment's (gradual change)


@dataclass
class Scenario:
    name: str
    segments: list[Segment]
    n: int = 60
    dim: int = 8
    bench_beta: int = 0          # the fixed rule equals this beta (plus error)
    bench_error: float = 0.5     # how far the fixed rule is from that beta (0 = identical)
    horizon: int = 10
    tail_df: float = 4.0
    kind: str = "changing"
    betas: int = 2
    notes: str = field(default="")

    @property
    def sessions(self) -> int:
        return sum(s.length for s in self.segments)

    def breaks(self) -> list[int]:
        out, t = [], 0
        for s in self.segments[:-1]:
            t += s.length
            out.append(t)
        return out


def _unit(v):
    return v / np.linalg.norm(v)


def generate(sc: Scenario, seed: int):
    """Yields (t, X, y, regime_label, expected) where expected = the true conditional mean of y (for regret)."""
    rng = np.random.default_rng(seed)
    betas = [_unit(rng.standard_normal(sc.dim)) for _ in range(sc.betas)]
    if sc.betas >= 2 and sc.kind == "reversal":
        betas[1] = -betas[0]
    wb = _unit(betas[sc.bench_beta] + sc.bench_error * _unit(rng.standard_normal(sc.dim)))
    t = 0
    prev = np.zeros(sc.dim)
    for seg in sc.segments:
        target = betas[seg.beta] * seg.ic if seg.beta >= 0 else np.zeros(sc.dim)
        for i in range(seg.length):
            w = min(1.0, (i + 1) / seg.ramp) if seg.ramp else 1.0
            b = (1 - w) * prev + w * target
            X = rng.uniform(-0.5, 0.5, size=(sc.n, sc.dim)) * np.sqrt(12)        # unit-variance features
            signal = X @ b
            resid = np.sqrt(max(1e-9, 1 - float(b @ b)))
            noise = rng.standard_t(sc.tail_df, sc.n) / np.sqrt(sc.tail_df / (sc.tail_df - 2))
            y = signal + resid * noise + rng.normal(0, 0.5)
            yield t, X, y, seg.label, signal, X @ wb
            t += 1
        prev = target


def library() -> dict[str, Scenario]:
    S = Segment
    return {
        # the earlier experiment's design: strongly predictable, then random, then reversed
        "reported_design": Scenario("reported_design", [S(150, 0, 0.636, "A"), S(150, -1, 0.0, "B"), S(150, 1, 0.698, "C")], kind="reversal",
                                    notes="planted correlation +0.636, then none, then -0.698 (the reported experiment's phases)"),
        "unchanged": Scenario("unchanged", [S(600, 0, 0.08, "A")]),
        "random_market": Scenario("random_market", [S(600, -1, 0.0, "A")]),
        "sudden_reversal": Scenario("sudden_reversal", [S(300, 0, 0.10, "A"), S(300, 1, 0.10, "B")], kind="reversal"),
        "gradual_change": Scenario("gradual_change", [S(300, 0, 0.10, "A"), S(300, 1, 0.10, "B", ramp=120)]),
        "recurring": Scenario("recurring", [S(150, 0, 0.10, "A"), S(150, 1, 0.10, "B"), S(150, 0, 0.10, "A"), S(150, 1, 0.10, "B")]),
        "disappearing_signal": Scenario("disappearing_signal", [S(300, 0, 0.10, "A"), S(300, -1, 0.0, "B")]),
        "emerging_signal": Scenario("emerging_signal", [S(300, -1, 0.0, "A"), S(300, 1, 0.10, "B")], bench_beta=0),
        "benchmark_is_right": Scenario("benchmark_is_right", [S(600, 0, 0.08, "A")], bench_error=0.0,
                                       notes="the fixed rule is exactly right: adaptation can only add noise"),
    }


def unseen() -> dict[str, Scenario]:
    """Evaluation scenarios never used to set a threshold: other sizes, strengths, break times and tails."""
    S = Segment
    return {
        "u_reversal_weak": Scenario("u_reversal_weak", [S(220, 0, 0.06, "A"), S(380, 1, 0.06, "B")], kind="reversal", n=90, dim=12),
        "u_reversal_late": Scenario("u_reversal_late", [S(450, 0, 0.12, "A"), S(150, 1, 0.12, "B")], kind="reversal", n=40, dim=6, tail_df=3.0),
        "u_gradual_slow": Scenario("u_gradual_slow", [S(200, 0, 0.08, "A"), S(400, 1, 0.08, "B", ramp=250)], n=80, dim=10),
        "u_recurring_fast": Scenario("u_recurring_fast", [S(100, 0, 0.12, "A"), S(100, 1, 0.12, "B")] * 3, n=60, dim=8),
        "u_three_regimes": Scenario("u_three_regimes", [S(200, 0, 0.10, "A"), S(200, 1, 0.10, "B"), S(200, 2, 0.10, "C")], betas=3, n=70, dim=9),
        "u_unchanged_fat_tails": Scenario("u_unchanged_fat_tails", [S(600, 0, 0.06, "A")], n=50, dim=14, tail_df=2.5),
        "u_random_large": Scenario("u_random_large", [S(600, -1, 0.0, "A")], n=120, dim=16),
        "u_vanish_then_return": Scenario("u_vanish_then_return", [S(200, 0, 0.10, "A"), S(200, -1, 0.0, "B"), S(200, 0, 0.10, "A")], n=60, dim=8),
    }
