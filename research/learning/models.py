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

**Information states (P1).** A feature that is not OBSERVED arrives as NaN, never as a neutral
number (``features.matrix``). Each kind treats it explicitly, with no fixed penalty:
- ``ridge``: missing-indicator method. A NaN value is admissible only when the spec also uses
  ``<feature>__known``. The value then contributes nothing and the indicator's fitted coefficient
  carries whatever the absence means. A NaN without its indicator refuses (ValueError).
- ``hgb``: NaN passes through; the trees learn the missing branch.
- ``rank_average``: the signed average over the features that ARE observed for that name.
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


KNOWN_SUFFIX = "__known"


def _design(spec: ModelSpec, X: pd.DataFrame) -> np.ndarray:
    """The model's input array under the information-state rules (see the module docstring)."""
    cols = list(spec.features)
    A = X.reindex(columns=cols).astype(float)              # an absent column is unknown, not 0.0
    for c in cols:
        if c.endswith(KNOWN_SUFFIX) and c not in X.columns:
            base = c[:-len(KNOWN_SUFFIX)]
            A[c] = X[base].notna().astype(float) if base in X.columns else 0.0
    if spec.kind == "ridge":
        for c in cols:
            if c.endswith(KNOWN_SUFFIX) or not A[c].isna().any():
                continue
            if c + KNOWN_SUFFIX not in cols:
                raise ValueError(f"feature {c} has unknown values but the model has no {c}{KNOWN_SUFFIX} "
                                 "indicator: declare it required, or model its absence")
            A[c] = A[c].fillna(0.0)                     # the indicator coefficient carries the absence
    return A.to_numpy(dtype=float)


def _stack(spec: ModelSpec, train: list[Formation]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for f in train:
        ok = f.y.notna()
        if ok.sum() < 10:
            continue
        xs.append(_design(spec, f.X.loc[ok]))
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
        A = _design(self.spec, X)
        if self.spec.kind == "rank_average":
            signs = np.array(self.spec.param("signs", tuple(1.0 for _ in self.spec.features)), dtype=float)
            known = ~np.isnan(A)
            n = known.sum(axis=1)
            total = np.where(known, A, 0.0) @ signs
            s = np.where(n > 0, total / np.maximum(n, 1), np.nan)   # observed features only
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
        yv = f.y[ok].to_numpy(dtype=float)
        m = np.isfinite(r)                         # a name with no observed feature has no score
        num += float(r[m] @ yv[m])
        den += float(r[m] @ r[m])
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
