"""Registered models, an expected-excess map, and uncertainty (bootstrap ensembles, split-conformal intervals).

A model is a ``ModelSpec``: id, kind, features and parameters, identified by
the hash of all four. A changed parameter is a different model, never a silent
refit of the old one.

**Data shape.** A formation is one freeze's cross-section:
- ``X``: names × registered features, already cross-sectionally ranked;
- ``y``: each name's realised excess over the basket at the horizon (NaN when
  there is no usable outcome);
- ``session``: the freeze date;
- ``window_end``: the last outcome session.

**Kinds:**
- ``ridge``: ridge regression of the centred excess rank on feature ranks;
  closed form.
- ``hgb``: a small, heavily regularised histogram gradient-boosting regressor
  on the same target.
- ``rank_average``: a fixed signed average of feature ranks. No fit; the
  frozen-rule reference.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Formation:
    session: str
    window_end: str
    X: pd.DataFrame
    y: pd.Series


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    kind: str
    features: tuple[str, ...]
    params: tuple[tuple[str, object], ...] = field(default=())

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps({"id": self.model_id, "kind": self.kind, "features": list(self.features),
                                          "params": [list(p) for p in self.params]}, sort_keys=True,
                                         default=str).encode()).hexdigest()

    def param(self, name, default=None):
        return dict(self.params).get(name, default)


def _target(y: pd.Series) -> pd.Series:
    return y.rank(pct=True) - 0.5


def _stack(spec: ModelSpec, train: list[Formation]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for f in train:
        ok = f.y.notna()
        if ok.sum() < 10:
            continue
        xs.append(f.X.loc[ok, list(spec.features)].to_numpy(dtype=float))
        ys.append(_target(f.y[ok]).to_numpy(dtype=float))
    if not xs:
        return np.zeros((0, len(spec.features))), np.zeros(0)
    return np.vstack(xs), np.concatenate(ys)


@dataclass
class Fitted:
    spec: ModelSpec
    coef: np.ndarray | None = None
    estimator: object | None = None
    trained_on: tuple[str, ...] = ()
    slope: float = 0.0                       # expected excess per unit of centred score rank (training)

    def score(self, X: pd.DataFrame) -> pd.Series:
        A = X.reindex(columns=list(self.spec.features), fill_value=0.0).to_numpy(dtype=float)
        if self.spec.kind == "rank_average":
            signs = np.array(self.spec.param("signs", tuple(1.0 for _ in self.spec.features)), dtype=float)
            s = A @ signs / max(1, len(signs))
        elif self.spec.kind == "ridge":
            s = A @ self.coef
        else:
            s = self.estimator.predict(A)
        return pd.Series(s, index=X.index)

    def expected_excess(self, X: pd.DataFrame) -> pd.Series:
        r = self.score(X).rank(pct=True) - 0.5
        return self.slope * r


def fit(spec: ModelSpec, train: list[Formation]) -> Fitted:
    A, b = _stack(spec, train)
    fitted = Fitted(spec, trained_on=tuple(f.session for f in train))
    if spec.kind == "ridge":
        alpha = float(spec.param("alpha", 10.0))
        k = A.shape[1]
        fitted.coef = np.linalg.solve(A.T @ A + alpha * np.eye(k), A.T @ b) if len(b) else np.zeros(k)
    elif spec.kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        est = HistGradientBoostingRegressor(max_depth=int(spec.param("max_depth", 3)),
                                            max_iter=int(spec.param("max_iter", 60)),
                                            learning_rate=float(spec.param("learning_rate", 0.05)),
                                            l2_regularization=float(spec.param("l2", 1.0)),
                                            min_samples_leaf=int(spec.param("min_leaf", 50)), random_state=0)
        fitted.estimator = est.fit(A, b) if len(b) else None
        if fitted.estimator is None:
            fitted.spec = ModelSpec(spec.model_id, "rank_average", spec.features)
    elif spec.kind != "rank_average":
        raise ValueError(f"unknown model kind {spec.kind}")
    # Expected-excess map: least-squares slope of realised excess on the centred score rank, training only.
    num = den = 0.0
    for f in train:
        ok = f.y.notna()
        if ok.sum() < 10:
            continue
        r = (fitted.score(f.X).rank(pct=True) - 0.5)[ok].to_numpy()
        num += float(r @ f.y[ok].to_numpy(dtype=float))
        den += float(r @ r)
    fitted.slope = num / den if den else 0.0
    return fitted


# -------------------------------------------------------------- uncertainty --
def bootstrap_ensemble(spec: ModelSpec, train: list[Formation], X: pd.DataFrame, *, n: int = 20,
                       seed: int = 0) -> pd.DataFrame:
    """Refit on formations resampled with replacement (formations, not rows: rows within a formation are
    dependent). Returns each name's mean score rank and its spread across the ensemble."""
    rng = np.random.default_rng(seed)
    ranks = []
    for _ in range(n):
        idx = rng.integers(0, len(train), size=len(train))
        f = fit(spec, [train[i] for i in idx])
        ranks.append(f.score(X).rank(pct=True) - 0.5)
    R = pd.concat(ranks, axis=1)
    return pd.DataFrame({"mean_rank": R.mean(axis=1), "rank_sd": R.std(axis=1, ddof=1)})


def conformal_halfwidth(fitted: Fitted, calibration: list[Formation], *, coverage: float = 0.8) -> float | None:
    """Split-conformal half-width for expected excess, from formations NOT used in fitting."""
    res = []
    for f in calibration:
        ok = f.y.notna()
        if ok.sum():                       # expected excess from the full cross-section, then joined (F04)
            e = fitted.expected_excess(f.X)[ok].to_numpy()
            res.append(np.abs(f.y[ok].to_numpy(dtype=float) - e))
    if not res:
        return None
    r = np.concatenate(res)
    k = int(np.ceil((len(r) + 1) * coverage)) - 1
    return float(np.sort(r)[min(k, len(r) - 1)])
