"""Residual (idiosyncratic) momentum score (shadow research, cloud cycle 2). Pure functions over OHLCV frames.

Blitz, Huij and Martens (2011) rank stocks on momentum in their residual returns, after removing market
exposure, rather than on total return. Residual momentum is less exposed to momentum crashes because it
does not load on the market's own rebound. E3 measured a residual-momentum IC of about 0.024 on survivor
data (master_takeover §6), so this is the leading candidate. It is NOT a validated edge.

Definition (fixed here, before any data are read):

* Daily log returns ``r_i`` (stock) and ``r_m`` (benchmark index) on sessions where both are finite.
* Estimation window: the ``est_window`` sessions ending ``skip`` sessions before ``as_of`` (default 504
  sessions; at least ``min_est_obs`` = 252 joint observations). OLS ``r_i = a + b r_m + u`` gives ``b``.
* Score window: the sessions from ``formation`` (252) to ``skip`` (21) sessions before ``as_of``: the 12-1
  month span.
* The residual subtracts market exposure only: ``e = r_i - b r_m``. The intercept ``a`` is not subtracted.
  Over a 504-session window the intercept absorbs about half of a 231-session idiosyncratic trend, which
  is the very drift the score measures (found by the synthetic test before any data were read).
* ``score = sum(e over the score window) / std(e over the score window)``. This is the BHM volatility
  scaling. At least ``min_form_frac`` (90%) of the score-window sessions must have a residual.
* Point in time: only bars dated on or before ``as_of`` are read. Data after ``as_of`` cannot change
  the score (tested).

Research only: nothing here reaches the scanner's BUY gate, a paper book or a broker.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

FORMATION = 252
SKIP = 21
EST_WINDOW = 504
MIN_EST_OBS = 252
MIN_FORM_FRAC = 0.90

OK = "OK"
INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
DEGENERATE = "DEGENERATE"


def _log_returns(close: pd.Series) -> pd.Series:
    c = pd.to_numeric(close, errors="coerce").astype(float)
    c = c.where(c > 0)
    return np.log(c).diff()


def residual_momentum(stock_close: pd.Series, index_close: pd.Series, as_of: str | pd.Timestamp, *,
                      formation: int = FORMATION, skip: int = SKIP, est_window: int = EST_WINDOW,
                      min_est_obs: int = MIN_EST_OBS, min_form_frac: float = MIN_FORM_FRAC) -> dict[str, Any]:
    """Score one stock as of ``as_of``. Returns {"status", "score", "beta", "n_est", "n_form"}."""
    if not (0 < skip < formation <= est_window):
        raise ValueError("need 0 < skip < formation <= est_window")
    cut = pd.Timestamp(as_of)
    s = stock_close[pd.DatetimeIndex(stock_close.index) <= cut]
    m = index_close[pd.DatetimeIndex(index_close.index) <= cut]
    joint = pd.concat([_log_returns(s).rename("ri"), _log_returns(m).rename("rm")], axis=1, join="inner")
    sessions = joint.index
    out = {"status": INSUFFICIENT_HISTORY, "score": None, "beta": None, "n_est": 0, "n_form": 0}
    if len(sessions) < est_window + skip:
        return out
    end = len(sessions) - skip                      # exclusive: the last `skip` sessions are never used
    est = joint.iloc[end - est_window:end].dropna()
    form_all = joint.iloc[len(sessions) - formation:end]
    out["n_est"] = int(len(est))
    if len(est) < min_est_obs:
        return out
    x, y = est["rm"].to_numpy(), est["ri"].to_numpy()
    vx = float(np.var(x, ddof=1))
    if not math.isfinite(vx) or vx <= 0:
        return {**out, "status": DEGENERATE}
    beta = float(np.cov(x, y, ddof=1)[0, 1] / vx)
    form = form_all.dropna()
    out["n_form"] = int(len(form))
    if len(form) < min_form_frac * len(form_all):
        return {**out, "beta": beta}
    e = form["ri"].to_numpy() - beta * form["rm"].to_numpy()
    sd = float(np.std(e, ddof=1))
    if not math.isfinite(sd) or sd <= 0:
        return {**out, "status": DEGENERATE, "beta": beta}
    return {"status": OK, "score": float(e.sum() / sd), "beta": beta, "n_est": int(len(est)),
            "n_form": int(len(form))}


def rank_universe(frames: Mapping[str, pd.DataFrame], index_close: pd.Series, as_of: str, **kw) -> pd.DataFrame:
    """Cross-sectional residual-momentum scores as of ``as_of`` (rows with status OK, ranked descending)."""
    rows = []
    for sym, df in frames.items():
        if df is None or "close" not in df:
            continue
        r = residual_momentum(df["close"], index_close, as_of, **kw)
        rows.append({"symbol": sym, **r})
    t = pd.DataFrame(rows, columns=["symbol", "status", "score", "beta", "n_est", "n_form"])
    ok = t[t["status"] == OK].copy()
    ok["pct_rank"] = ok["score"].rank(pct=True)
    return ok.sort_values("score", ascending=False).reset_index(drop=True)


def _is_fixture(obj) -> bool:
    return str(getattr(obj, "attrs", {}).get("provenance", "")).startswith("FIXTURE")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="SSD copy of the production store (never the live runtime)")
    src.add_argument("--fixture", action="store_true", help="synthetic labelled fixture (pipeline check only)")
    ap.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: last session in the data)")
    ap.add_argument("--accept-unbound-coverage", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.fixture:
        from research._fixtures import synthetic_frames, synthetic_index
        frames, index = synthetic_frames(n_days=700), synthetic_index(n_days=700)
        label = "FIXTURE (synthetic, not market data)"
    else:
        from research import edge_diagnosis as ED
        copy = ED.load_copy(a.root, accept_unbound_coverage=a.accept_unbound_coverage)
        frames = copy["frames"]
        if any(_is_fixture(df) for df in frames.values()):
            raise SystemExit("refusing FIXTURE frames without --fixture")
        index = ED.equal_weight_index(frames)
        label = f"production store copy ({a.root}); benchmark = equal-weight index of the store"
    as_of = a.as_of or pd.DatetimeIndex(index.index).max().strftime("%Y-%m-%d")
    t = rank_universe(frames, index, as_of)
    rep = {"data_label": label, "as_of": as_of, "definition": __doc__.split("Definition")[1].split("Research only")[0].strip(),
           "scored": int(len(t)), "universe": len(frames),
           "scores": t[["symbol", "score", "beta", "pct_rank"]].round(6).to_dict(orient="records")}
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(a.out)
    print(json.dumps({"data_label": label, "as_of": as_of, "scored": rep["scored"], "universe": rep["universe"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
