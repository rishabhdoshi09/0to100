"""Online learners: ridge regressions kept as sufficient statistics, so memory and time stay bounded.

Each learner predicts a candidate's outcome relative to its own session's cohort (ranking, not market
direction). They differ only in what they remember:

  fast       exponential forgetting, half-life 10 cohorts      reacts first, noisy
  medium     half-life 40 cohorts
  slow       half-life 250 cohorts                             stable, slow to unlearn
  expanding  never forgets
  rolling    the last 60 cohorts, equal weight
  regime     one slow model per market regime label
  post_break trained only on cohorts after the last detected break (relearning)
"""
from __future__ import annotations

from collections import deque

import numpy as np

MIN_SAMPLES = 150            # a learner gives no opinion before this many settled candidates (cold start)
RIDGE = 0.05


class Stats:
    def __init__(self, dim: int, half_life: float | None = None):
        self.dim, self.half_life = dim, half_life
        self.A = np.zeros((dim, dim))
        self.b = np.zeros(dim)
        self.n = 0.0
        self.seen = 0

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.half_life:
            lam = 0.5 ** (1.0 / self.half_life)
            self.A *= lam
            self.b *= lam
            self.n *= lam
        self.A += X.T @ X
        self.b += X.T @ y
        self.n += len(y)
        self.seen += len(y)

    def theta(self) -> np.ndarray | None:
        if self.seen < MIN_SAMPLES or self.n < 1:
            return None
        scale = np.trace(self.A) / self.dim
        return np.linalg.solve(self.A + RIDGE * scale * np.eye(self.dim), self.b)

    def reset(self) -> None:
        self.A[:] = 0
        self.b[:] = 0
        self.n = 0.0
        self.seen = 0

    def dump(self) -> dict:
        return {"A": self.A.tolist(), "b": self.b.tolist(), "n": self.n, "seen": self.seen, "half_life": self.half_life}

    @classmethod
    def load(cls, raw: dict) -> "Stats":
        s = cls(len(raw["b"]), raw.get("half_life"))
        s.A, s.b, s.n, s.seen = np.asarray(raw["A"], float), np.asarray(raw["b"], float), float(raw["n"]), int(raw["seen"])
        return s


class Rolling:
    def __init__(self, dim: int, window: int = 60):
        self.dim, self.window = dim, window
        self.parts: deque = deque(maxlen=window)

    def add(self, X, y) -> None:
        self.parts.append((X.T @ X, X.T @ y, len(y)))

    def theta(self):
        n = sum(p[2] for p in self.parts)
        if n < MIN_SAMPLES:
            return None
        A = sum(p[0] for p in self.parts)
        b = sum(p[1] for p in self.parts)
        return np.linalg.solve(A + RIDGE * np.trace(A) / self.dim * np.eye(self.dim), b)

    def reset(self) -> None:
        self.parts.clear()

    def dump(self) -> dict:
        return {"window": self.window, "parts": [[a.tolist(), b.tolist(), n] for a, b, n in self.parts]}

    @classmethod
    def load(cls, raw: dict, dim: int) -> "Rolling":
        r = cls(dim, int(raw.get("window", 60)))
        for a, b, n in raw.get("parts", []):
            r.parts.append((np.asarray(a, float), np.asarray(b, float), int(n)))
        return r


class Regime:
    def __init__(self, dim: int, half_life: float = 250):
        self.dim, self.half_life = dim, half_life
        self.by: dict[str, Stats] = {}

    def add(self, X, y, regime: str) -> None:
        self.by.setdefault(regime or "UNKNOWN", Stats(self.dim, self.half_life)).add(X, y)

    def theta(self, regime: str):
        s = self.by.get(regime or "UNKNOWN")
        return s.theta() if s else None

    def reset(self) -> None:
        self.by.clear()

    def dump(self) -> dict:
        return {"half_life": self.half_life, "by": {k: v.dump() for k, v in self.by.items()}}

    @classmethod
    def load(cls, raw: dict, dim: int) -> "Regime":
        r = cls(dim, float(raw.get("half_life", 250)))
        r.by = {k: Stats.load(v) for k, v in raw.get("by", {}).items()}
        return r


NAMES = ("fast", "medium", "slow", "expanding", "rolling", "regime", "post_break")
DESCRIPTION = {"fast": "forgets with a 10-session half-life", "medium": "40-session half-life", "slow": "250-session half-life",
               "expanding": "all history, never forgets", "rolling": "the last 60 sessions",
               "regime": "one model per market regime", "post_break": "only sessions after the last detected break"}


class Bank:
    """All learners over one feature set."""

    def __init__(self, dim: int):
        self.dim = dim
        self.fast, self.medium, self.slow = Stats(dim, 10), Stats(dim, 40), Stats(dim, 250)
        self.expanding, self.post_break = Stats(dim, None), Stats(dim, None)
        self.rolling, self.regime = Rolling(dim), Regime(dim)

    def add(self, X: np.ndarray, y: np.ndarray, regime: str) -> None:
        for s in (self.fast, self.medium, self.slow, self.expanding, self.post_break, self.rolling):
            s.add(X, y)
        self.regime.add(X, y, regime)

    def thetas(self, regime: str) -> dict[str, np.ndarray | None]:
        return {"fast": self.fast.theta(), "medium": self.medium.theta(), "slow": self.slow.theta(),
                "expanding": self.expanding.theta(), "rolling": self.rolling.theta(), "regime": self.regime.theta(regime),
                "post_break": self.post_break.theta()}

    def forget_recent_models(self) -> None:
        """After a detected break: the short-memory learners and the relearner restart from nothing."""
        for s in (self.fast, self.rolling, self.post_break):
            s.reset()

    def dump(self) -> dict:
        return {"dim": self.dim, **{k: getattr(self, k).dump() for k in NAMES}}

    @classmethod
    def load(cls, raw: dict) -> "Bank":
        b = cls(int(raw["dim"]))
        for k in ("fast", "medium", "slow", "expanding", "post_break"):
            setattr(b, k, Stats.load(raw[k]))
        b.rolling, b.regime = Rolling.load(raw["rolling"], b.dim), Regime.load(raw["regime"], b.dim)
        return b
