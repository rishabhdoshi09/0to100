"""Online false-discovery-rate control for a never-ending stream of discovery tests (LORD++).

Ramdas, Yang, Wainwright, Jordan (2017), "Online control of the false discovery rate with
decaying memory", LORD++ (their Algorithm 1 form): test t gets level

    alpha_t = gamma_t * W0  +  (alpha - W0) * gamma_{t - tau_1}  +  alpha * sum_{j >= 2} gamma_{t - tau_j}

where tau_j is the time of the j-th rejection and gamma is a non-increasing sequence summing to 1.
It controls the (modified) FDR at `alpha` over the whole stream, however many tests are run, provided
each p-value is valid. Every test - pass or fail - consumes its place in the sequence: a test cannot
be "not counted". State is a small JSON so the stream survives restarts.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


def gamma(t: int, schedule: str = "log") -> float:
    """gamma_t for t >= 1. "log" (the discovery stream): c * log(max(t, 2)) / (t * exp(sqrt(log t))), normalised
    (c ~ 0.0722), for a long stream. "short" (the confirmation stream, chosen 15 Dec 2026 before its first test):
    1 / (t (t + 1)), front-loaded for a stream of tens of tests. LORD++ controls the FDR for ANY non-increasing
    gamma summing to 1; the schedule only moves power between early and late tests."""
    if t < 1:
        return 0.0
    if schedule == "short":
        return 1.0 / (t * (t + 1))
    return 0.07720838 * math.log(max(t, 2)) / (t * math.exp(math.sqrt(math.log(t))))


@dataclass
class LordState:
    alpha: float = 0.05
    w0: float = 0.025
    tests: int = 0
    rejections: list = field(default_factory=list)       # test indices (1-based) that were rejected
    history: list = field(default_factory=list)          # (index, test id, p, level, rejected)
    schedule: str = "log"                                # fixed before the stream's first test, never changed

    def level(self, t: int | None = None) -> float:
        t = self.tests + 1 if t is None else t
        g = lambda k: gamma(k, self.schedule)                # noqa: E731
        lvl = g(t) * self.w0
        if self.rejections:
            lvl += (self.alpha - self.w0) * g(t - self.rejections[0])
            lvl += self.alpha * sum(g(t - r) for r in self.rejections[1:])
        return lvl

    def test(self, test_id: str, p: float) -> tuple[bool, float]:
        """Consume the next place in the stream; returns (rejected, level used)."""
        if not (0.0 <= p <= 1.0) or p != p:
            raise ValueError("p must be a valid probability")
        t = self.tests + 1
        lvl = self.level(t)
        rej = p <= lvl
        self.tests = t
        if rej:
            self.rejections.append(t)
        self.history.append([t, test_id, round(p, 8), round(lvl, 10), rej])
        return rej, lvl


def load(path) -> LordState:
    p = Path(path)
    if not p.exists():
        return LordState()
    return LordState(**json.loads(p.read_text()))


def save(state: LordState, path) -> None:
    from core.atomic_io import atomic_write_text
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps(asdict(state), indent=1))
