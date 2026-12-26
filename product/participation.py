"""Participation governor: how much of the paper system's normal exposure the current evidence supports.

Why (26 Dec 2026, owner's primary research problem): the registered simulated month made money only when an
exploitable signal existed (+0.39R/trade) and lost in sideways (-0.23R), random (-0.20R), adverse (-0.29R) and
reversing (-0.47R, 0% wins) markets, while the adaptive learner could sit in TRUST -- a verdict RELATIVE to its own
benchmark rule -- throughout. Relative skill is not permission to trade. This module answers a different question,
at decision time only: given the market as it can be observed now and the system's own recent realised outcomes
under the executable contract (PAPER_PRODUCTION_EOD, net of costs), should the system participate fully, partly, or
not at all?

What it reads (nothing else; it never receives simulator truth -- no regime label, no planted strength, no latent
score -- and it never imports ``research.*``):

* the session's date, the baseline's plans for the next session (entry/stop/target of what the system would order),
* price/volume history of a universe of names up to and including that session.

What it computes:

1. Market feature families (each a vote, each removable for ablation):
   ``breadth`` (% of names above their 50-day mean), ``dispersion`` (cross-sectional spread of 20-day returns versus
   its own history), ``trend`` (equal-weight index 20-day return in units of its reference volatility),
   ``volatility`` (10-day index volatility versus its reference), ``correlation`` (average pairwise correlation proxy
   = variance share of the common factor), ``follow_through`` (5-session follow-through of price breakouts in the
   universe, measured from realised prices, plus the mark-to-market of the baseline's own recent shadow plans).
2. ``outcomes``: the ABSOLUTE NET-EXPECTANCY GATE over the baseline's matured shadow plans settled under the
   executable contract: decay-weighted, session-clustered mean net R per filled trade with an effective-sample-size
   confidence interval, expected shortfall and a deterioration test. Too little evidence is INSUFFICIENT, never
   positive.
3. ``change_detection``: one-sided CUSUM on the per-session means of matured shadow trade results, and on standardised
   equal-weight index returns a Page-Hinkley/CUSUM mean-down detector and a variance-up CUSUM, each with a declared
   false-alarm calibration (``calibrate`` reproduces it by Monte Carlo).
4. A four-state machine NORMAL / REDUCED / DEFENSIVE / ABSTAIN (exposure 1 / 0.5 / 0.25 / 0) with immediate
   downgrades, one-step upgrades after a minimum dwell and a confirmation streak, a vote hysteresis for upgrades, and
   a RECOVERY rule out of DEFENSIVE/ABSTAIN that requires shadow evidence (what the baseline would have done,
   settled under the same contract) -- time alone never restores exposure.

Hard rule (tested invariant): a relative verdict such as the adaptive service's TRUST never authorises a trade by
itself. ``authorise`` ignores it except to refuse; a trade needs a governor state with positive exposure AND an
absolute gate that is not FAIL.

The governor is OFF in production unless ``QT_PARTICIPATION_GOVERNOR=1``. Nothing here places or sizes an order on
its own; the paper autopilot reads ``risk_multiplier`` (1.0 when off) and the synthetic laboratory has an adapter.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCHEMA = "participation-governor/1"
FLAG = "QT_PARTICIPATION_GOVERNOR"

NORMAL, REDUCED, DEFENSIVE, ABSTAIN = "NORMAL", "REDUCED", "DEFENSIVE", "ABSTAIN"
STATES = (ABSTAIN, DEFENSIVE, REDUCED, NORMAL)                 # ordered: index = level
LEVEL = {s: i for i, s in enumerate(STATES)}
EXPOSURE = {NORMAL: 1.0, REDUCED: 0.5, DEFENSIVE: 0.25, ABSTAIN: 0.0}

# Absolute gate verdicts. Only PASS is positive; INSUFFICIENT and INCONCLUSIVE are unknown (never read as positive).
PASS, INCONCLUSIVE, INSUFFICIENT, WEAK, FAIL = "PASS", "INCONCLUSIVE", "INSUFFICIENT", "WEAK", "FAIL"
GATE_CAP = {PASS: NORMAL, INCONCLUSIVE: REDUCED, INSUFFICIENT: REDUCED, WEAK: DEFENSIVE, FAIL: ABSTAIN}

FAMILIES = ("breadth", "dispersion", "trend", "volatility", "correlation", "follow_through", "outcomes",
            "change_detection")
MARKET_FAMILIES = ("breadth", "dispersion", "trend", "volatility", "correlation", "follow_through")

# Shadow plan statuses inside the governor.
OPEN, DETERMINED, MATURED, UNKNOWN = "OPEN", "DETERMINED", "MATURED", "UNKNOWN"


@dataclass(frozen=True)
class GovernorConfig:
    """Every parameter that decides a governor decision. Frozen; ``config_hash`` identifies a parameter set.

    Values were fixed a priori from first principles (26 Dec 2026, before any validation run); see
    docs/research/preregistration_participation_governor_2026-12-26.md for the rationale of each."""

    contract: str = "PAPER_PRODUCTION_EOD"
    # -- absolute gate --------------------------------------------------------------------------------------------
    gate_lookback_sessions: int = 60          # prediction sessions whose matured shadow outcomes are read
    gate_half_life_sessions: float = 20.0     # decay weight 0.5 ** (age / half_life), age in sessions
    gate_z: float = 1.645                     # one-sided 95% normal quantile for LCB/UCB
    gate_min_filled: int = 12                 # filled matured trades below this -> INSUFFICIENT
    gate_min_eff_sessions: float = 5.0        # effective number of session clusters below this -> INSUFFICIENT
    gate_es_alpha: float = 0.2                # expected shortfall over the worst 20% of trades
    gate_es_floor_r: float = -1.25            # ES below this (losses beyond the stop: gaps) -> FAIL
    gate_deterioration_t: float = -2.0        # weighted trend t-stat of session means below this -> not PASS
    # -- market votes -----------------------------------------------------------------------------------------------
    breadth_good: float = 0.55                # share above the 50-day mean
    breadth_bad: float = 0.40
    trend_z_good: float = 1.0                 # 20-day index return / (reference vol * sqrt(20))
    trend_z_bad: float = -1.0
    vol_ratio_bad: float = 1.6                # 10-day index vol / reference vol
    vol_ratio_severe: float = 2.5
    corr_bad: float = 0.45                    # common-factor variance share over 20 sessions
    corr_rel_bad: float = 1.5                 # ... and at least this multiple of its own reference
    dispersion_rel_bad: float = 0.7           # cross-sectional spread / its reference below this -> -1
    breakout_lookback: int = 25               # sessions searched for price breakouts
    breakout_min_events: int = 8
    breakout_good_atr: float = 0.15           # mean 5-session follow-through, in ATR units
    breakout_bad_atr: float = -0.15
    shadow_mtm_min: int = 5                   # open filled shadow plans needed for the MTM vote
    shadow_mtm_good_r: float = 0.3
    shadow_mtm_bad_r: float = -0.3
    # -- state machine ----------------------------------------------------------------------------------------------
    market_normal_at: int = 1                 # market score >= 1 -> NORMAL allowed
    market_reduced_at: int = -1               # >= -1 -> REDUCED
    market_defensive_at: int = -3             # >= -3 -> DEFENSIVE; below -> ABSTAIN
    hysteresis_votes: int = 1                 # upgrades need this many more votes than the downgrade threshold
    min_dwell_sessions: int = 3               # sessions in a state before any upgrade
    upgrade_confirm_sessions: int = 2         # consecutive sessions whose upgrade target is higher
    recovery_min_filled: int = 5              # filled shadow plans since the low state began
    recovery_min_sessions: int = 3            # ... over at least this many prediction sessions
    recovery_mean_r: float = 0.0              # their mean current net R must exceed this
    initial_state: str = REDUCED              # before the first observation (no evidence: unknown is not positive)
    unknown_gate_normal_score: int = 2        # gate INSUFFICIENT/INCONCLUSIVE: NORMAL only on market score >= this;
                                              # the permission then comes from observed market evidence, never from
                                              # the unknown gate (which stays not-positive and caps at REDUCED below)
    # -- change detection (h calibrated by ``calibrate``; see DETECTOR_CALIBRATION) ---------------------------------
    outcome_cusum_k: float = 0.25             # reference shift, in sd units (sd fixed at 1R per session cluster)
    outcome_cusum_h: float = 5.0
    outcome_in_control_r: float = 0.0         # breakeven: a drift below zero is what matters
    market_mean_k: float = 0.25               # standardised daily index return
    market_mean_h: float = 6.1
    market_var_ratio: float = 4.0             # variance-up alternative (sd x2)
    market_var_h: float = 3.0
    ref_vol_window: int = 60                  # reference vol: median rolling sd over the history excluding ...
    ref_vol_exclude: int = 20                 # ... the most recent sessions (so a change does not hide itself)
    # -- housekeeping -----------------------------------------------------------------------------------------------
    max_universe: int = 400
    unknown_after_sessions: int = 40          # a shadow plan with no usable bars after this long is UNKNOWN
    disabled: tuple = ()                      # feature families removed (ablation)

    def __post_init__(self):
        bad = set(self.disabled) - set(FAMILIES)
        if bad:
            raise ValueError(f"unknown feature families {sorted(bad)}")
        if self.initial_state not in STATES:
            raise ValueError("unknown initial state")
        if not (self.market_normal_at > self.market_reduced_at > self.market_defensive_at):
            raise ValueError("market thresholds must be strictly ordered")
        if self.min_dwell_sessions < 1 or self.upgrade_confirm_sessions < 1:
            raise ValueError("dwell and confirmation must be at least one session")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["disabled"] = sorted(self.disabled)
        return {"schema": SCHEMA, **d}

    @property
    def config_hash(self) -> str:
        import hashlib
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def on(self, family: str) -> bool:
        return family not in self.disabled

    def ablate(self, family: str) -> "GovernorConfig":
        return replace(self, disabled=tuple(sorted(set(self.disabled) | {family})))


#: Declared false-alarm calibration of the change detectors, measured with ``calibrate(seed=20261226, paths=4000,
#: horizon=2000)`` on Gaussian in-control streams (ARL0 = mean run length to a false alarm). Re-measured in
#: tests/test_participation_governor.py with fewer paths. Trade results are not Gaussian (stop/target mixture); the
#: outcome detector's sd is FIXED at 1R rather than estimated so its false-alarm rate does not drift with the data.
DETECTOR_CALIBRATION = {
    "outcome_cusum": {"stream": "per-session mean net R of matured filled shadow plans, sd fixed 1R, in-control "
                      "mean 0R", "k": 0.25, "h": 5.0, "arl0_mean": 147.3, "arl0_median": 107, "unit": "session clusters"},
    "market_mean_down": {"stream": "standardised daily equal-weight index return, in-control N(0,1)", "k": 0.25,
                         "h": 6.1, "arl0_mean": 265.0, "arl0_median": 187, "unit": "sessions"},
    "market_var_up": {"stream": "standardised daily index return; LLR of sd x2 vs sd x1", "ratio": 4.0, "h": 3.0,
                      "arl0_mean": 257.7, "arl0_median": 179, "unit": "sessions"},
}


# =================================================================================================================
# change detectors (pure; state is a plain float so it persists as JSON)
# =================================================================================================================
def cusum_down(s: float, x: float, *, mu0: float, sd: float, k: float) -> float:
    """One-sided lower CUSUM (Page 1954): grows when ``x`` runs below ``mu0`` by more than ``k`` sd."""
    return max(0.0, s + (mu0 - x) / sd - k)


def cusum_var_up(s: float, z: float, *, ratio: float) -> float:
    """CUSUM of the Gaussian log-likelihood ratio N(0, ratio) vs N(0, 1) for a standardised observation."""
    llr = 0.5 * z * z * (1.0 - 1.0 / ratio) - 0.5 * math.log(ratio)
    return max(0.0, s + llr)


def arl0(step: Callable[[np.ndarray, np.ndarray], np.ndarray], h: float, *, paths: int, horizon: int,
         seed: int) -> dict:
    """Monte Carlo run length to the first false alarm under an in-control N(0,1) stream (vectorised)."""
    rng = np.random.default_rng(seed)
    s = np.zeros(paths)
    alarm = np.full(paths, horizon, dtype=float)
    alive = np.ones(paths, dtype=bool)
    for t in range(horizon):
        x = rng.standard_normal(paths)
        s = step(s, x)
        hit = alive & (s > h)
        alarm[hit] = t + 1
        alive &= ~hit
        s[~alive] = 0.0
    return {"arl0_mean": float(alarm.mean()), "arl0_median": float(np.median(alarm)),
            "censored_share": float((~(alarm < horizon)).mean()), "paths": paths, "horizon": horizon}


def calibrate(cfg: GovernorConfig | None = None, *, seed: int = 20261226, paths: int = 4000, horizon: int = 1000) -> dict:
    """Reproduce the declared false-alarm calibration of every detector."""
    c = cfg or GovernorConfig()
    lr = 0.5 * (1.0 - 1.0 / c.market_var_ratio)
    lc = 0.5 * math.log(c.market_var_ratio)
    return {
        "outcome_cusum": arl0(lambda s, x: np.maximum(0.0, s - x - c.outcome_cusum_k), c.outcome_cusum_h,
                              paths=paths, horizon=horizon, seed=seed),
        "market_mean_down": arl0(lambda s, x: np.maximum(0.0, s - x - c.market_mean_k), c.market_mean_h,
                                 paths=paths, horizon=horizon, seed=seed + 1),
        "market_var_up": arl0(lambda s, x: np.maximum(0.0, s + lr * x * x - lc), c.market_var_h,
                              paths=paths, horizon=horizon, seed=seed + 2),
    }


# =================================================================================================================
# absolute net-expectancy gate (pure)
# =================================================================================================================
def absolute_gate(rows: Sequence[tuple[int, float]], cfg: GovernorConfig | None = None) -> dict:
    """``rows`` = (age_in_sessions_of_the_prediction_session, net_R) for FILLED, MATURED trades of one contract.

    Session clustering: trades of one prediction session are averaged into one cluster (they share a day's market).
    Each cluster gets the decay weight 0.5 ** (age / half_life). With cluster means m_s and weights w_s:
    mean = sum w m / sum w; effective clusters n_eff = (sum w)^2 / sum w^2; weighted variance of m about the mean
    (with the n_eff/(n_eff-1) correction); se = sd / sqrt(n_eff); LCB/UCB = mean -/+ z se.
    Expected shortfall: mean of the worst ceil(alpha n) trade results. Deterioration: weighted least-squares slope of
    cluster means on (negative) age, as a t-statistic.

    Verdict: INSUFFICIENT (too few trades or clusters) -> FAIL (UCB < 0, or ES below the floor) -> WEAK (mean <= 0)
    -> PASS (LCB > 0 and no significant deterioration) -> otherwise INCONCLUSIVE.
    """
    c = cfg or GovernorConfig()
    out: dict[str, Any] = {"filled": 0, "clusters": 0, "n_eff": 0.0, "mean_r": None, "lcb": None, "ucb": None,
                           "es": None, "trend_t": None}
    rows = [(int(a), float(r)) for a, r in rows if math.isfinite(float(r)) and int(a) >= 0]
    out["filled"] = len(rows)
    by: dict[int, list[float]] = {}
    for a, r in rows:
        by.setdefault(a, []).append(r)
    out["clusters"] = len(by)
    if not rows:
        return {**out, "verdict": INSUFFICIENT, "why": "no matured filled trades"}
    ages = np.array(sorted(by), dtype=float)
    means = np.array([float(np.mean(by[int(a)])) for a in ages])
    w = 0.5 ** (ages / c.gate_half_life_sessions)
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())
    m = float((w * means).sum() / w.sum())
    out.update(n_eff=round(n_eff, 3), mean_r=m)
    srt = sorted(r for _a, r in rows)
    k = max(1, int(math.ceil(c.gate_es_alpha * len(srt))))
    out["es"] = float(np.mean(srt[:k]))
    if len(rows) < c.gate_min_filled or n_eff < c.gate_min_eff_sessions:
        return {**out, "verdict": INSUFFICIENT,
                "why": f"need >= {c.gate_min_filled} filled trades over >= {c.gate_min_eff_sessions:g} effective sessions"}
    var = float((w * (means - m) ** 2).sum() / w.sum()) * n_eff / max(1e-9, n_eff - 1.0)
    se = math.sqrt(max(var, 1e-12) / n_eff)
    lcb, ucb = m - c.gate_z * se, m + c.gate_z * se
    out.update(lcb=lcb, ucb=ucb, se=se)
    if len(ages) >= 4:
        x = -ages
        xm = float((w * x).sum() / w.sum())
        sxx = float((w * (x - xm) ** 2).sum())
        if sxx > 0:
            b = float((w * (x - xm) * (means - m)).sum() / sxx)
            resid = means - (m + b * (x - xm))
            s2 = float((w * resid ** 2).sum() / w.sum()) * n_eff / max(1e-9, n_eff - 2.0)
            out["trend_t"] = b / math.sqrt(max(s2, 1e-12) / sxx * (w.sum() / n_eff)) if s2 > 0 else 0.0
    deteriorating = out["trend_t"] is not None and out["trend_t"] < c.gate_deterioration_t
    if ucb < 0:
        return {**out, "verdict": FAIL, "why": "net R per trade is credibly below zero"}
    if out["es"] < c.gate_es_floor_r:
        return {**out, "verdict": FAIL, "why": f"expected shortfall {out['es']:.2f}R is beyond the floor"}
    if m <= 0:
        return {**out, "verdict": WEAK, "why": "net R per trade is not above zero"}
    if lcb > 0 and not deteriorating:
        return {**out, "verdict": PASS, "why": "lower bound of net R per trade is above zero"}
    return {**out, "verdict": INCONCLUSIVE,
            "why": "deteriorating outcomes" if deteriorating else "net R per trade is not credibly above zero"}


# =================================================================================================================
# market features (pure functions of a price panel)
# =================================================================================================================
def _frame_rows(frame, session: str, n: int):
    """(dates, open, high, low, close, volume) of the last ``n`` rows dated <= session, or None."""
    if frame is None or not len(frame):
        return None
    try:
        if "date" in getattr(frame, "columns", ()):
            dates = [str(d)[:10] for d in frame["date"]]
        else:
            dates = [str(d)[:10] for d in frame.index]
        cols = [np.asarray(frame[k], dtype=float) for k in ("open", "high", "low", "close", "volume")]
    except (KeyError, TypeError, ValueError):
        return None
    j = len(dates)
    while j > 0 and dates[j - 1] > session:
        j -= 1
    if j == 0:
        return None
    i = max(0, j - n)
    return (dates[i:j], *(c[i:j] for c in cols))


def build_panel(universe: Sequence[str], history: Callable[[str], Any], session: str, *, n: int = 160,
                max_names: int = 400) -> dict | None:
    """Aligned (T x N) arrays over the last ``n`` sessions <= ``session`` for up to ``max_names`` names (a
    deterministic even subsample of the sorted universe). Missing cells are NaN; nothing is filled in."""
    names = sorted({str(s) for s in universe})
    if len(names) > max_names:
        step = len(names) / max_names
        names = [names[int(i * step)] for i in range(max_names)]
    got = {}
    for s in names:
        try:
            rows = _frame_rows(history(s), session, n)
        except Exception:
            rows = None
        if rows is not None and rows[0] and rows[0][-1] == session:
            got[s] = rows
    if len(got) < 10:
        return None
    dates = sorted({d for r in got.values() for d in r[0]})[-n:]
    pos = {d: i for i, d in enumerate(dates)}
    T, N = len(dates), len(got)
    arr = {k: np.full((T, N), np.nan) for k in ("open", "high", "low", "close", "volume")}
    for j, (s, r) in enumerate(sorted(got.items())):
        idx = [pos.get(d) for d in r[0]]
        keep = [q for q, i in enumerate(idx) if i is not None]
        rows_ix = [idx[q] for q in keep]
        for k, col in zip(("open", "high", "low", "close", "volume"), r[1:]):
            arr[k][rows_ix, j] = col[keep]
    arr["dates"] = dates
    arr["names"] = sorted(got)
    return arr


def _nanmean(x, axis=None):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x, axis=axis)


def _nanstd(x, axis=None):
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(x, axis=axis, ddof=1)


def market_features(panel: Mapping[str, Any], cfg: GovernorConfig | None = None) -> dict:
    """Decision-time market features from the panel (the last row is the decision session)."""
    c = cfg or GovernorConfig()
    close, high, low, vol = panel["close"], panel["high"], panel["low"], panel["volume"]
    T = close.shape[0]
    with np.errstate(all="ignore"):
        ret = close[1:] / close[:-1] - 1.0
    idx = _nanmean(ret, axis=1)                                   # equal-weight index daily return
    f: dict[str, Any] = {"sessions": T, "names": int(close.shape[1])}
    # reference volatility: median rolling sd over history excluding the most recent sessions
    w, ex = c.ref_vol_window, c.ref_vol_exclude
    hist = idx[:-ex] if len(idx) > ex + w else None
    ref = None
    if hist is not None and len(hist) >= w + 10:
        rolls = [float(np.std(hist[i - w:i], ddof=1)) for i in range(w, len(hist) + 1, 5)]
        ref = float(np.median(rolls)) if rolls else None
    f["ref_vol"] = ref
    f["index_ret"] = float(idx[-1]) if len(idx) and math.isfinite(idx[-1]) else None
    f["index_z"] = (f["index_ret"] / ref) if (ref and f["index_ret"] is not None) else None
    # breadth
    if T >= 50:
        ma50 = _nanmean(close[-50:], axis=0)
        ok = np.isfinite(ma50) & np.isfinite(close[-1])
        f["breadth_above50"] = float((close[-1][ok] > ma50[ok]).mean()) if ok.any() else None
        d5 = ret[-5:]
        adv, dec = float(np.nansum(d5 > 0)), float(np.nansum(d5 < 0))
        f["adv_dec_5d"] = adv / dec if dec > 0 else None
    # trend
    if ref and len(idx) >= 20:
        r20 = float(np.prod(1.0 + idx[-20:]) - 1.0)
        f["index_ret20"] = r20
        f["trend_z"] = r20 / (ref * math.sqrt(20.0))
    # volatility expansion
    if ref and len(idx) >= 10:
        f["vol_ratio"] = float(np.std(idx[-10:], ddof=1)) / ref
    # correlation: share of average name variance explained by the common (index) component over 20 sessions
    if len(ret) >= 40:
        def share(block):
            v_names = _nanmean(_nanstd(block, axis=0))
            v_idx = float(np.std(_nanmean(block, axis=1), ddof=1))
            return (v_idx / v_names) ** 2 if v_names and v_names > 0 else None
        now = share(ret[-20:])
        refs = [share(ret[i - 20:i]) for i in range(20, len(ret) - 20 + 1, 10)]
        refs = [r for r in refs if r is not None]
        f["corr_share"] = now
        f["corr_ref"] = float(np.median(refs)) if refs else None
    # dispersion of 20-day returns across names versus its own history
    if T >= 60:
        def disp(t):
            with np.errstate(all="ignore"):
                r = close[t] / close[t - 20] - 1.0
            r = r[np.isfinite(r)]
            return float(np.std(r, ddof=1)) if len(r) > 5 else None
        now = disp(T - 1)
        refs = [disp(t) for t in range(20, T - 20, 5)]
        refs = [r for r in refs if r]
        f["dispersion"] = now
        f["dispersion_rel"] = (now / float(np.median(refs))) if (now and refs) else None
    # price breakouts and their 5-session follow-through in ATR units (only events with 5 realised sessions after)
    lb = c.breakout_lookback
    if T >= lb + 26:
        fwd = []
        prev_close = np.vstack([close[:1], close[:-1]])
        tr = np.nanmax(np.stack([high - low, np.abs(high - prev_close), np.abs(low - prev_close)]), axis=0)
        for t in range(T - lb, T - 5):
            hh = np.nanmax(high[t - 20:t], axis=0)
            av = _nanmean(vol[t - 20:t], axis=0)
            atr = _nanmean(tr[t - 14:t], axis=0)
            ev = (close[t] > hh) & (vol[t] > 1.5 * av) & np.isfinite(atr) & (atr > 0)
            for j in np.nonzero(ev)[0]:
                x = (close[t + 5, j] - close[t, j]) / atr[j]
                if math.isfinite(x):
                    fwd.append(float(x))
        f["breakout_events"] = len(fwd)
        f["breakout_ft_atr"] = float(np.mean(fwd)) if fwd else None
        f["breakout_ft_rate"] = float(np.mean([x > 0 for x in fwd])) if fwd else None
    return f


def market_votes(f: Mapping[str, Any], shadow_mtm: Mapping[str, Any], cfg: GovernorConfig | None = None) -> dict:
    """Family -> integer vote. Missing inputs vote 0 (unknown is neutral for a vote; the gate keeps unknown from
    ever counting as positive evidence)."""
    c = cfg or GovernorConfig()
    v: dict[str, int] = {}
    b = f.get("breadth_above50")
    v["breadth"] = 0 if b is None else (1 if b >= c.breadth_good else (-1 if b <= c.breadth_bad else 0))
    t = f.get("trend_z")
    v["trend"] = 0 if t is None else (1 if t >= c.trend_z_good else (-1 if t <= c.trend_z_bad else 0))
    vr = f.get("vol_ratio")
    v["volatility"] = 0 if vr is None else (-2 if vr >= c.vol_ratio_severe else (-1 if vr >= c.vol_ratio_bad else 0))
    cs, cr = f.get("corr_share"), f.get("corr_ref")
    v["correlation"] = -1 if (cs is not None and cs >= c.corr_bad and (cr is None or cs >= c.corr_rel_bad * cr)) else 0
    dr = f.get("dispersion_rel")
    v["dispersion"] = -1 if (dr is not None and dr <= c.dispersion_rel_bad) else 0
    ft = 0
    if (f.get("breakout_events") or 0) >= c.breakout_min_events and f.get("breakout_ft_atr") is not None:
        a = f["breakout_ft_atr"]
        ft += 1 if a >= c.breakout_good_atr else (-1 if a <= c.breakout_bad_atr else 0)
    if (shadow_mtm.get("n") or 0) >= c.shadow_mtm_min and shadow_mtm.get("mean_r") is not None:
        m = shadow_mtm["mean_r"]
        ft += 1 if m >= c.shadow_mtm_good_r else (-1 if m <= c.shadow_mtm_bad_r else 0)
    v["follow_through"] = max(-2, min(1, ft))
    return {k: (v[k] if c.on(k) else 0) for k in MARKET_FAMILIES}


def gate_cap(verdict: str, score: int, cfg: GovernorConfig) -> str:
    """The state the absolute gate allows. PASS -> NORMAL; WEAK -> DEFENSIVE; FAIL -> ABSTAIN. An unknown gate
    (INSUFFICIENT/INCONCLUSIVE) is not positive: REDUCED, unless the observed market evidence is strong
    (score >= unknown_gate_normal_score), which alone may then permit NORMAL."""
    if verdict in (INSUFFICIENT, INCONCLUSIVE) and score >= cfg.unknown_gate_normal_score:
        return NORMAL
    return GATE_CAP[verdict]


def market_cap(score: int, cfg: GovernorConfig) -> str:
    if score >= cfg.market_normal_at:
        return NORMAL
    if score >= cfg.market_reduced_at:
        return REDUCED
    if score >= cfg.market_defensive_at:
        return DEFENSIVE
    return ABSTAIN


def _min_state(*states: str) -> str:
    return STATES[min(LEVEL[s] for s in states)]


# =================================================================================================================
# shadow settlement under the executable contract
# =================================================================================================================
def _contract(name: str):
    from product import trade_contract as TC
    return TC.CONTRACTS[name]


def settle_shadow(contract, plan: Sequence[float], bars: Mapping[str, Sequence[float]] | None, available: int):
    """(status, outcome) for one plan with ``available`` complete bars after its prediction session.

    MATURED: the full contract settled. DETERMINED: fewer bars than the contract needs but its result can no longer
    change (a no-fill, a stop or a target already executed: those exits depend only on bars up to the exit).
    OPEN: filled and still held; the outcome's ``r`` is the mark-to-market net of the round-trip cost (a TIME exit at
    the last available close under a contract shortened to the bars in hand). Nothing is invented."""
    from product import trade_contract as TC
    need = contract.required_sessions
    if available >= need:
        o = TC.settle(contract, plan, bars)
        return (MATURED if o.is_label else UNKNOWN), o
    if available < 2:
        return OPEN, None
    from product.trade_contract import HOLD_FROM_FILL
    if contract.hold_origin != HOLD_FROM_FILL:
        return OPEN, None                                         # only fill-origin holds can be read early
    hold = available - (contract.entry_valid_sessions - 1) - (0 if contract.exits_on_fill_session else 1)
    if hold < 1:
        return OPEN, None
    short = contract.derive(max_hold_sessions=hold)
    o = TC.settle(short, plan, {k: list(v)[:available] for k, v in bars.items()})
    o = replace(o, contract_id=contract.contract_id)
    if not o.is_label:
        return OPEN, None
    if o.status in TC.NO_FILL_STATUSES or o.status in (TC.STOP, TC.TARGET):
        return DETERMINED, o
    return OPEN, o


def _bars_after(frame, session: str, n: int) -> tuple[dict | None, int]:
    rows = _frame_rows(frame, "9999-12-31", 10 ** 6)
    if rows is None:
        return None, 0
    dates = rows[0]
    j = 0
    while j < len(dates) and dates[j] <= session:
        j += 1
    k = min(n, len(dates) - j)
    if k <= 0:
        return None, 0
    o, h, low, c = (rows[q][j:j + k] for q in (1, 2, 3, 4))
    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(h)) and np.all(np.isfinite(low)) and np.all(np.isfinite(c))):
        good = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
        k = int(np.argmin(good)) if not good.all() else k
        if k <= 0:
            return None, 0
        o, h, low, c = o[:k], h[:k], low[:k], c[:k]
    return {"open": o.tolist(), "high": h.tolist(), "low": low.tolist(), "close": c.tolist()}, int(k)


# =================================================================================================================
# the governor
# =================================================================================================================
def _empty_state(cfg: GovernorConfig) -> dict:
    return {"schema": SCHEMA, "config_hash": cfg.config_hash, "state": cfg.initial_state, "dwell": 0,
            "upgrade_streak": 0, "low_since": None, "sessions_seen": [], "plans": [], "determined_seen": 0,
            "detectors": {"outcome_cusum": 0.0, "market_mean_down": 0.0, "market_var_up": 0.0},
            "alarms": [], "timeline": []}


class Governor:
    """Decision-time participation governor. ``observe`` is called once per session after the close, with only
    the session date, the baseline's next-session plans, a universe and a price-history accessor."""

    def __init__(self, cfg: GovernorConfig | None = None, state: Mapping[str, Any] | None = None):
        self.cfg = cfg or GovernorConfig()
        self.contract = _contract(self.cfg.contract)
        st = json.loads(json.dumps(state)) if state else _empty_state(self.cfg)
        if st.get("schema") != SCHEMA:
            raise ValueError("governor state of another schema")
        if st.get("config_hash") != self.cfg.config_hash:
            raise ValueError("governor state was produced by another parameter set")
        self.st = st

    # -- public -----------------------------------------------------------------------------------------------------
    @property
    def state(self) -> str:
        return self.st["state"]

    @property
    def multiplier(self) -> float:
        return EXPOSURE[self.st["state"]]

    def snapshot(self) -> dict:
        return json.loads(json.dumps(self.st))

    def observe(self, session: str, plans: Sequence[Mapping[str, Any]], universe: Sequence[str],
                history: Callable[[str], Any]) -> dict:
        """Update with the close of ``session``; returns the decision for orders of the NEXT session.

        ``plans`` = the baseline's orders for the next session ({symbol, entry, stop, target}); recorded as shadow
        observations whether or not they are taken. Re-observing a session already seen is a no-op."""
        session = str(session)[:10]
        if session in self.st["sessions_seen"]:
            last = self.st["timeline"][-1] if self.st["timeline"] else {}
            return {**last, "reason": "ALREADY_OBSERVED"}
        if self.st["sessions_seen"] and session < self.st["sessions_seen"][-1]:
            raise ValueError("sessions must be observed in order")
        c = self.cfg
        # 1. advance every shadow plan on realised prices
        newly = self._advance(history)
        # 2. record today's plans (shadow observations of the baseline)
        for p in plans or []:
            try:
                e, s, t = float(p["entry"]), float(p["stop"]), float(p["target"])
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(v) for v in (e, s, t)) and 0 < s < e < t:
                self.st["plans"].append({"session": session, "symbol": str(p["symbol"]), "plan": [e, s, t],
                                         "status": OPEN, "r": None, "filled": None, "age": 0})
        seen = self.st["sessions_seen"]
        seen.append(session)
        del seen[:-400]
        # 3. features
        panel = build_panel(universe, history, session, max_names=c.max_universe)
        feats = market_features(panel, c) if panel is not None else {}
        mtm = self._shadow_mtm()
        votes = market_votes(feats, mtm, c)
        score = int(sum(votes.values()))
        gate = absolute_gate(self._gate_rows(), c) if c.on("outcomes") else {"verdict": INSUFFICIENT,
                                                                             "why": "outcomes family disabled"}
        det, det_cap = self._detect(newly, feats)
        # 4. targets
        g_cap = gate_cap(gate["verdict"], score, c)
        down_target = _min_state(g_cap, market_cap(score, c), det_cap)
        up_target = _min_state(gate_cap(gate["verdict"], score - c.hysteresis_votes, c),
                               market_cap(score - c.hysteresis_votes, c), det_cap)
        before = self.st["state"]
        if len(seen) == 1:
            # R0 initialisation: the first observation sets the state from the evidence in hand (no dwell to serve).
            self.st["state"], self.st["dwell"] = down_target, 0
            if LEVEL[down_target] <= LEVEL[DEFENSIVE]:
                self.st["low_since"] = session
            after, why = down_target, f"R0 initialise {down_target}"
        else:
            after, why = self._transition(before, down_target, up_target, gate, session)
        decision = {
            "session": session, "state": after, "previous": before, "multiplier": EXPOSURE[after],
            "admit": EXPOSURE[after] > 0 and gate["verdict"] != FAIL, "why": why,
            "targets": {"gate": g_cap, "market": market_cap(score, c), "detectors": det_cap,
                        "down": down_target, "up": up_target},
            "gate": {k: gate.get(k) for k in ("verdict", "why", "filled", "clusters", "n_eff", "mean_r", "lcb", "ucb",
                                               "es", "trend_t")},
            "market_score": score, "votes": votes, "detectors": det, "shadow_mtm": mtm,
            "features": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in feats.items()},
            "config_hash": c.config_hash,
        }
        self.st["timeline"].append(decision)
        del self.st["timeline"][:-260]
        return decision

    # -- internals --------------------------------------------------------------------------------------------------
    def _advance(self, history) -> list[float]:
        """Move shadow plans forward; returns, per prediction session (in date order), the mean net R of the filled
        plans that MATURED now (full contract settled). One value per session cluster: trades of one day share its
        market and are not independent observations for the detector."""
        c, need = self.cfg, self.contract.required_sessions
        matured_now: dict[str, list[float]] = {}
        cache: dict[str, Any] = {}
        keep = []
        for p in self.st["plans"]:
            if p["status"] in (MATURED, UNKNOWN):
                keep.append(p)
                continue
            sym = p["symbol"]
            if sym not in cache:
                try:
                    cache[sym] = history(sym)
                except Exception:
                    cache[sym] = None
            bars, k = _bars_after(cache[sym], p["session"], need)
            p["age"] = int(p.get("age", 0)) + 1
            if bars is None:
                if p["age"] > c.unknown_after_sessions:
                    p["status"] = UNKNOWN
                keep.append(p)
                continue
            status, o = settle_shadow(self.contract, p["plan"], bars, k)
            if status == UNKNOWN or (o is None and p["age"] > c.unknown_after_sessions):
                p["status"] = UNKNOWN
            elif o is not None:
                was = p["status"]
                p["filled"], p["r"] = bool(o.filled), (float(o.r) if math.isfinite(o.r) else None)
                p["status"] = status
                # Only MATURED results feed the outcome detector: early-determined results arrive in a biased order
                # (stops resolve faster than targets or time exits), which would read as a downward shift.
                if status == MATURED and was in (OPEN, DETERMINED) and o.filled and p["r"] is not None:
                    matured_now.setdefault(p["session"], []).append(p["r"])
            keep.append(p)
        # forget plans older than the gate lookback (by prediction session order)
        sessions = sorted({p["session"] for p in keep})
        cutoff = sessions[-(c.gate_lookback_sessions + need + 5)] if len(sessions) > c.gate_lookback_sessions + need + 5 else ""
        self.st["plans"] = [p for p in keep if p["session"] >= cutoff]
        return [float(np.mean(matured_now[k])) for k in sorted(matured_now)]

    def _session_age(self, session: str) -> int:
        seen = self.st["sessions_seen"]
        return (len(seen) - 1 - seen.index(session)) if session in seen else len(seen)

    def _gate_rows(self) -> list[tuple[int, float]]:
        c = self.cfg
        rows = []
        for p in self.st["plans"]:
            if p["status"] == MATURED and p["filled"] and p["r"] is not None:
                age = self._session_age(p["session"])
                if age <= c.gate_lookback_sessions + self.contract.required_sessions:
                    rows.append((age, p["r"]))
        return rows

    def _shadow_mtm(self) -> dict:
        """Mean current net R of filled shadow plans still OPEN (mark-to-market on realised closes)."""
        xs = [p["r"] for p in self.st["plans"] if p["status"] == OPEN and p["filled"] and p["r"] is not None]
        return {"n": len(xs), "mean_r": (float(np.mean(xs)) if xs else None)}

    def _recovery_evidence(self, since: str | None) -> dict:
        """Shadow plans predicted on/after ``since``: their current net R (final when determined/matured, marked
        when open). Unfilled plans are not evidence of anything and are not counted."""
        if since is None:
            return {"n": 0, "sessions": 0, "mean_r": None}
        xs = [(p["session"], p["r"]) for p in self.st["plans"]
              if p["session"] >= since and p["filled"] and p["r"] is not None and p["status"] != UNKNOWN]
        return {"n": len(xs), "sessions": len({s for s, _ in xs}),
                "mean_r": (float(np.mean([r for _, r in xs])) if xs else None)}

    def _detect(self, newly: Sequence[float], feats: Mapping[str, Any]) -> tuple[dict, str]:
        c, d = self.cfg, self.st["detectors"]
        alarms: list[str] = []
        cap = NORMAL
        if c.on("change_detection"):
            for r in newly:
                d["outcome_cusum"] = cusum_down(d["outcome_cusum"], r, mu0=c.outcome_in_control_r, sd=1.0,
                                                k=c.outcome_cusum_k)
                if d["outcome_cusum"] > c.outcome_cusum_h:
                    alarms.append("outcome_cusum")
                    d["outcome_cusum"] = 0.0
            z = feats.get("index_z")
            if z is not None and math.isfinite(z):
                d["market_mean_down"] = cusum_down(d["market_mean_down"], z, mu0=0.0, sd=1.0, k=c.market_mean_k)
                d["market_var_up"] = cusum_var_up(d["market_var_up"], z, ratio=c.market_var_ratio)
                if d["market_mean_down"] > c.market_mean_h:
                    alarms.append("market_mean_down")
                    d["market_mean_down"] = 0.0
                if d["market_var_up"] > c.market_var_h:
                    alarms.append("market_var_up")
                    d["market_var_up"] = 0.0
            for a in alarms:
                cap = _min_state(cap, REDUCED if a == "market_mean_down" else DEFENSIVE)
        if alarms:
            self.st["alarms"].append({"session_index": len(self.st["sessions_seen"]) - 1,
                                      "session": self.st["sessions_seen"][-1], "alarms": alarms})
            del self.st["alarms"][:-200]
        return {**{k: round(v, 4) for k, v in d.items()}, "alarms": alarms,
                "determined_now": len(newly)}, cap

    def _transition(self, cur: str, down: str, up: str, gate: Mapping[str, Any], session: str) -> tuple[str, str]:
        """The documented transition rules.

        R1 downgrade: target below the current state -> move to the target at once (survival first).
        R2 upgrade: one step only; needs dwell >= min_dwell, ``upgrade_confirm`` consecutive sessions whose
           hysteresis-shifted target is above the current state, and a gate that is not FAIL.
        R3 recovery: leaving DEFENSIVE or ABSTAIN additionally needs shadow evidence since the low state began:
           >= recovery_min_filled filled shadow plans over >= recovery_min_sessions sessions with mean net R above
           recovery_mean_r. Time alone never restores exposure.
        R4 otherwise stay (dwell + 1)."""
        c, st = self.cfg, self.st
        if LEVEL[down] < LEVEL[cur]:
            st["dwell"], st["upgrade_streak"] = 0, 0
            if LEVEL[down] <= LEVEL[DEFENSIVE] and LEVEL[cur] > LEVEL[DEFENSIVE]:
                st["low_since"] = session
            st["state"] = down
            return down, f"R1 downgrade {cur}->{down}"
        st["dwell"] += 1
        if LEVEL[up] > LEVEL[cur]:
            st["upgrade_streak"] += 1
        else:
            st["upgrade_streak"] = 0
            return cur, "R4 hold"
        if st["dwell"] < c.min_dwell_sessions:
            return cur, f"R2 dwell {st['dwell']}/{c.min_dwell_sessions}"
        if st["upgrade_streak"] < c.upgrade_confirm_sessions:
            return cur, f"R2 confirm {st['upgrade_streak']}/{c.upgrade_confirm_sessions}"
        if gate.get("verdict") == FAIL:
            return cur, "R2 gate FAIL"
        if LEVEL[cur] <= LEVEL[DEFENSIVE]:
            ev = self._recovery_evidence(st.get("low_since"))
            if not (ev["n"] >= c.recovery_min_filled and ev["sessions"] >= c.recovery_min_sessions
                    and ev["mean_r"] is not None and ev["mean_r"] > c.recovery_mean_r):
                return cur, f"R3 recovery needs shadow evidence (n={ev['n']}, sessions={ev['sessions']}, mean={ev['mean_r']})"
        new = STATES[LEVEL[cur] + 1]
        st["state"], st["dwell"], st["upgrade_streak"] = new, 0, 0
        if LEVEL[new] > LEVEL[DEFENSIVE]:
            st["low_since"] = None
        return new, f"R2 upgrade {cur}->{new}"


# =================================================================================================================
# the hard rule
# =================================================================================================================
def authorise(decision: Mapping[str, Any] | None, relative_verdict: str | None = None) -> bool:
    """May a new entry be taken? Only the governor's decision can say yes.

    ``relative_verdict`` (e.g. the adaptive service's TRUST) is accepted so callers can pass it, and it is
    deliberately ignored: a verdict relative to a benchmark is not evidence of absolute profitability and can never
    authorise a trade. No decision (governor unavailable) is not permission."""
    del relative_verdict
    if not decision:
        return False
    gate = (decision.get("gate") or {}).get("verdict")
    state = decision.get("state")
    return state in EXPOSURE and EXPOSURE[state] > 0 and gate in GATE_CAP and gate != FAIL


# =================================================================================================================
# production integration (opt-in: QT_PARTICIPATION_GOVERNOR=1; otherwise every function is a no-op)
# =================================================================================================================
def enabled() -> bool:
    return (os.environ.get(FLAG, "") or "").strip() in ("1", "true", "True", "on")


def _root() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "participation"


def load(base: Path | None = None, cfg: GovernorConfig | None = None) -> Governor:
    base = base or _root()
    path = base / "state.json"
    try:
        raw = json.loads(path.read_text()) if path.exists() else None
        return Governor(cfg, raw)
    except (ValueError, OSError):
        return Governor(cfg)                                     # unreadable/other parameters: start fresh (REDUCED)


def save(gov: Governor, base: Path | None = None) -> None:
    from core.atomic_io import atomic_write_json
    base = base or _root()
    base.mkdir(parents=True, exist_ok=True)
    atomic_write_json(base / "state.json", gov.snapshot())


def on_scan(scan: Mapping[str, Any] | None, *, base: Path | None = None) -> dict:
    """After a completed scan (flag on only): observe the session and persist the decision. Never raises."""
    if not enabled():
        return {"enabled": False}
    try:
        from data import bhavcopy_store as store
        scan = scan or {}
        session = str((scan.get("provenance") or {}).get("market_session_date") or "")[:10]
        if not session:
            return {"enabled": True, "observed": False, "reason": "NO_SESSION"}
        records = [r for r in scan.get("records") or [] if isinstance(r, Mapping)]
        plans = []
        try:
            from product.adaptive import service as adaptive_service
            lane = adaptive_service.lane_for(session)
            picks = set(lane.get("lane") or []) if lane.get("available") else set()
        except Exception:
            picks = set()
        chosen = [r for r in records if r.get("symbol") in picks] or sorted(
            records, key=lambda r: -float(r.get("score") or 0.0))[:5]
        for r in chosen:
            plans.append({k: r.get(k) for k in ("symbol", "entry", "stop", "target")})
        universe = list(store.store_symbols())
        gov = load(base)
        out = gov.observe(session, plans, universe, lambda s: store.get_ohlcv(s, tradable_only=False))
        save(gov, base)
        return {"enabled": True, "observed": True, "state": out.get("state"), "multiplier": out.get("multiplier")}
    except Exception as exc:
        return {"enabled": True, "observed": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def latest_decision(base: Path | None = None) -> dict | None:
    try:
        path = (base or _root()) / "state.json"
        st = json.loads(path.read_text())
        tl = st.get("timeline") or []
        return dict(tl[-1]) if tl else None
    except (OSError, ValueError):
        return None


def risk_multiplier(day: str = "", *, base: Path | None = None) -> float:
    """Exposure multiplier for the paper autopilot's new entries. 1.0 when the flag is off (production unchanged).

    With the flag on: a decision that does not authorise gives 0; a missing or unreadable decision gives REDUCED
    (the fresh-governor exposure, never full); a stale decision (session more than 5 calendar days before ``day``)
    gives at most REDUCED and never more than it last allowed."""
    if not enabled():
        return 1.0
    d = latest_decision(base)
    if not d:
        return EXPOSURE[REDUCED]
    if day:
        try:
            from datetime import date
            age = (date.fromisoformat(str(day)[:10]) - date.fromisoformat(str(d.get("session"))[:10])).days
        except (TypeError, ValueError):
            age = 999
        if age > 5:
            return min(EXPOSURE[REDUCED], float(d.get("multiplier") or 0.0)) if authorise(d) else 0.0
    return float(d.get("multiplier") or 0.0) if authorise(d) else 0.0
