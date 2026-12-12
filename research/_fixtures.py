"""Deterministic synthetic fixtures for research pipeline checks. NOT MARKET DATA.

Every frame carries ``attrs["provenance"] = FIXTURE_PROVENANCE`` so a host CLI can refuse it unless the
caller passed ``--fixture``, and every report built from it is labelled FIXTURE. Values are a seeded
geometric random walk; they say nothing about any real security.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIXTURE_PROVENANCE = "FIXTURE: synthetic seeded random walk, not market data"


def _walk(rng: np.random.Generator, n: int, start: float, drift: float, vol: float) -> np.ndarray:
    return start * np.exp(np.cumsum(rng.normal(drift, vol, n)))


def synthetic_frames(n_symbols: int = 40, n_days: int = 400, seed: int = 20261212) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    market = np.cumsum(rng.normal(0.0003, 0.009, n_days))
    out: dict[str, pd.DataFrame] = {}
    for j in range(n_symbols):
        beta = 0.6 + 0.8 * rng.random()
        idio = np.cumsum(rng.normal(0.0, 0.015, n_days))
        close = (50 + 450 * rng.random()) * np.exp(beta * market + idio)
        gap = rng.normal(0.0, 0.006, n_days)
        open_ = close * np.exp(-gap)                    # open differs from close by a seeded gap
        spread = np.abs(rng.normal(0.0, 0.01, n_days)) + 0.002
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        vol = rng.integers(10_000, 500_000, n_days).astype(float)
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
        df.attrs["provenance"] = FIXTURE_PROVENANCE
        out[f"FIXT{j:03d}"] = df
    return out


def synthetic_index(n_days: int = 400, seed: int = 20261212) -> pd.Series:
    """An equal-weight index of ``synthetic_frames`` (same seed), labelled FIXTURE."""
    frames = synthetic_frames(n_days=n_days, seed=seed)
    rets = pd.concat([df["close"].pct_change() for df in frames.values()], axis=1).mean(axis=1).fillna(0.0)
    s = (1 + rets).cumprod() * 1000.0
    s.attrs["provenance"] = FIXTURE_PROVENANCE
    return s


def synthetic_detections(frames: dict[str, pd.DataFrame], every: int = 7):
    """Breakout-shaped detections: trigger 1% above the decision bar's high, stop 4% below it, target +8%."""
    from research.entry_timing import Detection
    out = []
    for sym, df in frames.items():
        for t in range(30, len(df) - 12, every):
            hi, c = float(df["high"].iloc[t]), float(df["close"].iloc[t])
            entry = hi * 1.01
            out.append(Detection(sym, df.index[t].strftime("%Y-%m-%d"), entry, c * 0.96, entry * 1.08))
    return out
