"""Synthetic formations with a KNOWN planted signal (or none), for acceptance tests of the learning machinery.

Each formation has ``n_names`` names and ``n_features`` features with
cross-sectional correlation, so features are realistically collinear. The
excess return is ``signal * feature_0 + noise``, with:
- an optional factor shock common to the whole formation;
- a share of missing outcomes;
- outcome windows of ``horizon`` days on a weekly freeze grid, so that a
  purge matters.

Nothing here touches market data.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from research.learning.models import Formation


def make_formations(*, n_formations: int = 40, n_names: int = 200, n_features: int = 5, signal: float = 0.0,
                    noise: float = 0.02, missing: float = 0.05, horizon_days: int = 7, step_days: int = 7,
                    seed: int = 0) -> list[Formation]:
    rng = np.random.default_rng(seed)
    names = [f"SYN{i:04d}" for i in range(n_names)]
    cols = [f"f{j}" for j in range(n_features)]
    mix = np.eye(n_features) + 0.3 * rng.normal(size=(n_features, n_features))
    out = []
    start = date(2025, 1, 6)
    for k in range(n_formations):
        Z = rng.normal(size=(n_names, n_features)) @ mix
        X = pd.DataFrame(Z, index=names, columns=cols)
        Xr = X.rank(pct=True) - 0.5
        y = signal * Xr["f0"].to_numpy() + noise * rng.normal(size=n_names) + rng.normal(scale=noise)
        y = pd.Series(y, index=names)
        y[rng.random(n_names) < missing] = np.nan
        s = start + timedelta(days=step_days * k)
        out.append(Formation(session=str(s), window_end=str(s + timedelta(days=horizon_days)), X=Xr, y=y))
    return out
