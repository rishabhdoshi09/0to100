"""Mechanism library: point-in-time cross-sectional signals from daily bars and index context.

Every value at session t uses bars dated <= t only. A signal is traded from the NEXT session's open.
Each feature names its economic mechanism family; the search prefers distinct families over variants.
Parameters are explicit, so parameter optimisation is a counted search over named neighbours.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

SECTOR_INDICES = ("Nifty Auto", "Nifty Bank", "Nifty Energy", "Nifty FMCG", "Nifty IT", "Nifty Media", "Nifty Metal",
                  "Nifty Pharma", "Nifty PSU Bank", "Nifty Realty", "Nifty Infra", "Nifty Fin Service")


@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    fn: Callable[[dict, dict], pd.DataFrame]
    params: tuple = ()
    needs: tuple = ()             # context series this feature needs (empty = equity bars only)

    def compute(self, d: dict, ctx: dict) -> pd.DataFrame:
        return self.fn(d, ctx, *self.params)


def _roll(x, w, frac=0.8):
    return x.rolling(w, min_periods=min(w, max(2, int(w * frac))))


def _level(d):
    return d["close"].ffill(limit=5)


def _logret(d):
    return np.log1p(d["ret"])


def mom(d, ctx, look, skip):
    c = _level(d)
    return c.shift(skip) / c.shift(look) - 1


def rev(d, ctx, look):
    return -_roll(_logret(d), look, 1.0).sum()


def high_near(d, ctx, look):
    return _level(d) / _roll(d["high"], look).max()


def low_far(d, ctx, look):
    return _level(d) / _roll(d["low"], look).min() - 1


def breakout_fresh(d, ctx, look):
    """1 when today's close is the highest close of `look` sessions and yesterday's was not (an early breakout)."""
    c = _level(d)
    top = _roll(c, look).max()
    is_top = (c >= top)
    return (is_top & ~is_top.shift(1, fill_value=False)).astype(float).where(c.notna())


def days_since_high(d, ctx, look):
    c = _level(d).to_numpy()
    out = np.full(c.shape, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(np.where(np.isnan(c), -np.inf, c), look, axis=0)
    out[look - 1:] = -(look - 1 - win.argmax(axis=2))
    return pd.DataFrame(out, index=d["close"].index, columns=d["close"].columns).where(_level(d).notna())


def accumulation(d, ctx, look):
    """Share of volume traded on up days minus down days (signed volume balance)."""
    v = d["volume"]
    sign = np.sign(d["ret"])
    return _roll(v * sign, look).sum() / _roll(v, look).sum()


def clv_flow(d, ctx, look):
    """Chaikin-style money flow: where the close sat in the day's range, weighted by volume."""
    rng = (d["high"] - d["low"])
    clv = ((d["close"] - d["low"]) - (d["high"] - d["close"])) / rng.where(rng > 0)
    return _roll(clv * d["volume"], look).sum() / _roll(d["volume"], look).sum()


def quiet_accumulation(d, ctx, look):
    """Price flat while volume builds: volume trend divided by absolute price drift (early accumulation)."""
    v = np.log(d["volume"].where(d["volume"] > 0))
    vtrend = _roll(v, look // 3).mean() - _roll(v, look).mean()
    drift = (_level(d) / _level(d).shift(look) - 1).abs()
    return vtrend / (0.02 + drift)


def pv_divergence(d, ctx, look):
    """Correlation of daily return with the change in volume: negative = price rises on falling volume."""
    dv = np.log(d["volume"].where(d["volume"] > 0)).diff()
    r = d["ret"]
    mr, mv = _roll(r, look).mean(), _roll(dv, look).mean()
    cov = _roll(r * dv, look).mean() - mr * mv
    return cov / (_roll(r, look).std() * _roll(dv, look).std()).where(lambda s: s > 0)


def vol_contraction(d, ctx, short, long_):
    return -(_roll(d["tr"], short).mean() / _roll(d["tr"], long_).mean())


def vol_expansion_up(d, ctx, short, long_):
    """Range expansion with the close in the upper half of the day's range (expansion in the direction of strength)."""
    exp = d["tr"] / _roll(d["tr"], long_).mean().shift(1)
    rng = (d["high"] - d["low"])
    pos = (d["close"] - d["low"]) / rng.where(rng > 0) - 0.5
    return _roll(exp * pos, short, 1.0).mean()


def low_vol(d, ctx, look):
    return -_roll(d["ret"], look).std()


def idio_vol(d, ctx, look):
    return -_resid(d, look)[1]


def overnight(d, ctx, look):
    return _roll(d["gap"], look).mean()


def intraday(d, ctx, look):
    return _roll(d["intra"], look).mean()


def tug_of_war(d, ctx, look):
    """Overnight minus intraday mean return: persistent overnight buying against intraday selling."""
    return _roll(d["gap"], look).mean() - _roll(d["intra"], look).mean()


def gap_event(d, ctx, look, z):
    """Event-reaction proxy: the largest volume-confirmed gap (in its own volatility units) of the last `look` sessions."""
    sd = _roll(d["ret"], 63).std().shift(1)
    vz = d["volume"] / _roll(d["volume"], 50).median().shift(1)
    ev = (d["gap"] / sd.where(sd > 0)).where((vz >= 2.0) & ((d["gap"] / sd).abs() >= z))
    return ev.ffill(limit=look - 1)


def event_drift(d, ctx, look, z):
    """Sign of the last volume-confirmed large one-day move (gap plus intraday), held for `look` sessions."""
    sd = _roll(d["ret"], 63).std().shift(1)
    vz = d["volume"] / _roll(d["volume"], 50).median().shift(1)
    ev = (d["ret"] / sd.where(sd > 0)).where((vz >= 2.0) & ((d["ret"] / sd).abs() >= z))
    return ev.ffill(limit=look - 1)


def volume_shock(d, ctx, look):
    v = np.log(d["volume"].where(d["volume"] > 0))
    prior = v.shift(1)
    return (v - _roll(prior, look).mean()) / _roll(prior, look).std().where(lambda s: s > 0)


def turnover_trend(d, ctx, short, long_):
    t = np.log(d["turnover"].where(d["turnover"] > 0))
    return _roll(t, short).mean() - _roll(t, long_).mean()


def amihud(d, ctx, look):
    return _roll(d["ret"].abs() / (d["turnover"].where(d["turnover"] > 0) / 1e7), look).mean()


def amihud_change(d, ctx, short, long_):
    a = d["ret"].abs() / (d["turnover"].where(d["turnover"] > 0) / 1e7)
    return -(np.log(_roll(a, short).mean()) - np.log(_roll(a, long_).mean()))


def max_effect(d, ctx, look, k):
    arr = d["ret"].to_numpy(dtype=float)
    T, N = arr.shape
    out = np.full((T, N), np.nan)
    for c0 in range(0, N, 300):
        win = np.lib.stride_tricks.sliding_window_view(arr[:, c0:c0 + 300], look, axis=0)
        filled = np.where(np.isnan(win), -np.inf, win)
        top = np.sort(filled, axis=2)[:, :, -k:]
        ok = np.isfinite(top).all(axis=2) & (np.isfinite(win).sum(axis=2) >= look - 3)
        out[look - 1:, c0:c0 + 300] = np.where(ok, np.where(np.isfinite(top), top, 0).mean(axis=2), np.nan)
    return -pd.DataFrame(out, index=d["ret"].index, columns=d["ret"].columns)


def skew(d, ctx, look):
    return -_roll(d["ret"], look).skew()


def _market(d):
    return d["ret"].where(d["eligible"]).mean(axis=1)


def _resid(d, look):
    """(residual return series, residual volatility) against the equal-weight eligible market, rolling beta."""
    r, m = d["ret"], _market(d)
    mean_r, mean_m = _roll(r, look).mean(), m.rolling(look, min_periods=int(look * 0.8)).mean()
    cov = _roll(r.mul(m, axis=0), look).mean() - mean_r.mul(mean_m, axis=0)
    beta = cov.div(m.rolling(look, min_periods=int(look * 0.8)).var(ddof=0), axis=0)
    resid = r - beta.shift(1).mul(m, axis=0)
    return resid, _roll(resid, look).std(), beta


def beta(d, ctx, look):
    return -_resid(d, look)[2]


def residual_mom(d, ctx, look, skip):
    resid, sd, _ = _resid(d, 252)
    return (_roll(resid, look - skip).sum().shift(skip)) / (sd * np.sqrt(look - skip)).where(lambda s: s > 0)


def rel_strength_market(d, ctx, look):
    lvl = (1 + _market(d).fillna(0)).cumprod()
    return (_level(d) / _level(d).shift(look) - 1).sub(lvl / lvl.shift(look) - 1, axis=0)


def frog_in_pan(d, ctx, look):
    """Information discreteness: steady small gains score high, a few jumps score low (signed by the trend)."""
    r = d["ret"]
    pos, neg = _roll((r > 0).astype(float).where(r.notna()), look).mean(), _roll((r < 0).astype(float).where(r.notna()), look).mean()
    trend = np.sign(_level(d) / _level(d).shift(look) - 1)
    return trend * (pos - neg)


def trend_quality(d, ctx, look):
    """Slope of log price times its R-squared over `look` sessions (smooth trends rank highest)."""
    y = np.log(_level(d))
    x = np.arange(look, dtype=float)
    x = (x - x.mean()) / x.std()
    arr = y.to_numpy()
    out = np.full(arr.shape, np.nan)
    for c0 in range(0, arr.shape[1], 300):
        win = np.lib.stride_tricks.sliding_window_view(arr[:, c0:c0 + 300], look, axis=0)
        ok = np.isfinite(win).all(axis=2)
        w = np.where(np.isfinite(win), win, 0.0)
        mu = w.mean(axis=2, keepdims=True)
        sd = w.std(axis=2)
        slope = ((w - mu) * x).mean(axis=2)
        corr = np.divide(slope, sd, out=np.zeros_like(slope), where=sd > 0)
        out[look - 1:, c0:c0 + 300] = np.where(ok, slope * corr * np.abs(corr), np.nan)
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def close_location(d, ctx, look):
    rng = (d["high"] - d["low"])
    return _roll((d["close"] - d["low"]) / rng.where(rng > 0), look, 1.0).mean()


def narrow_range(d, ctx, look):
    """Today's range as a fraction of the widest of the last `look` sessions, negated (NR-style contraction)."""
    rng = (d["high"] - d["low"]) / d["close"]
    return -(rng / _roll(rng, look).max())


def stat_sector(d, ctx) -> pd.DataFrame | None:
    """Each stock's statistical sector: the sector index its returns followed most closely over the prior 252 sessions."""
    idx = ctx.get("close")
    if idx is None:
        return None
    have = [s for s in SECTOR_INDICES if s in idx.columns]
    if len(have) < 6:
        return None
    sret = idx[have].reindex(d["ret"].index).pct_change(fill_method=None)
    r = d["ret"]
    best, arg = None, None
    for j, s in enumerate(have):
        x = sret[s]
        cov = _roll(r.mul(x, axis=0), 252).mean() - _roll(r, 252).mean().mul(x.rolling(252, min_periods=200).mean(), axis=0)
        corr = cov / _roll(r, 252).std()
        corr = corr.div(x.rolling(252, min_periods=200).std(), axis=0)
        if best is None:
            best, arg = corr, pd.DataFrame(j, index=r.index, columns=r.columns).where(corr.notna())
        else:
            better = corr > best
            best = best.where(~better, corr)
            arg = arg.where(~better, j)
    return arg.shift(1), have, sret


def sector_strength(d, ctx, look):
    """Return of the stock's statistical sector index over `look` sessions (sector rotation at the stock level)."""
    got = stat_sector(d, ctx)
    if got is None:
        raise KeyError("sector index history not held")
    arg, have, sret = got
    lvl = (1 + sret.fillna(0)).cumprod()
    perf = (lvl / lvl.shift(look) - 1).to_numpy()
    a = arg.to_numpy()
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a)
    rows = np.broadcast_to(np.arange(a.shape[0])[:, None], a.shape)
    out[ok] = perf[rows[ok], a[ok].astype(int)]
    return pd.DataFrame(out, index=arg.index, columns=arg.columns)


def rel_strength_sector(d, ctx, look):
    return (_level(d) / _level(d).shift(look) - 1) - sector_strength(d, ctx, look)


def vix_beta(d, ctx, look):
    """Sensitivity of the stock's return to changes in India VIX (negated: names that fall least when fear rises)."""
    idx = ctx.get("close")
    if idx is None or "India VIX" not in idx.columns:
        raise KeyError("India VIX history not held")
    x = np.log(idx["India VIX"].reindex(d["ret"].index)).diff()
    r = d["ret"]
    cov = _roll(r.mul(x, axis=0), look).mean() - _roll(r, look).mean().mul(x.rolling(look, min_periods=int(look * 0.8)).mean(), axis=0)
    return -cov.div(x.rolling(look, min_periods=int(look * 0.8)).var(ddof=0), axis=0)


F = Feature
LIBRARY: tuple[Feature, ...] = (
    F("mom_12_1", "momentum", mom, (252, 21)), F("mom_6_1", "momentum", mom, (126, 21)), F("mom_3_0", "momentum", mom, (63, 0)),
    F("mom_1_0", "momentum", mom, (21, 0)),
    F("rev_1", "reversal", rev, (1,)), F("rev_5", "reversal", rev, (5,)), F("rev_21", "reversal", rev, (21,)),
    F("high_252", "breakout", high_near, (252,)), F("high_63", "breakout", high_near, (63,)),
    F("fresh_breakout_55", "early_breakout", breakout_fresh, (55,)), F("fresh_breakout_252", "early_breakout", breakout_fresh, (252,)),
    F("days_since_high_126", "breakout", days_since_high, (126,)), F("low_far_252", "breakout", low_far, (252,)),
    F("accum_21", "accumulation", accumulation, (21,)), F("accum_63", "accumulation", accumulation, (63,)),
    F("clv_flow_21", "accumulation", clv_flow, (21,)), F("quiet_accum_63", "accumulation", quiet_accumulation, (63,)),
    F("pv_div_21", "price_volume_divergence", pv_divergence, (21,)), F("pv_div_63", "price_volume_divergence", pv_divergence, (63,)),
    F("contraction_5_63", "volatility_contraction", vol_contraction, (5, 63)), F("contraction_10_126", "volatility_contraction", vol_contraction, (10, 126)),
    F("narrow_range_7", "volatility_contraction", narrow_range, (7,)),
    F("expansion_up_3_63", "volatility_expansion", vol_expansion_up, (3, 63)),
    F("low_vol_60", "low_risk", low_vol, (60,)), F("idio_vol_60", "low_risk", idio_vol, (60,)), F("low_beta_252", "low_risk", beta, (252,)),
    F("overnight_21", "overnight_intraday", overnight, (21,)), F("overnight_63", "overnight_intraday", overnight, (63,)),
    F("intraday_21", "overnight_intraday", intraday, (21,)), F("tug_of_war_21", "overnight_intraday", tug_of_war, (21,)),
    F("gap_event_10", "event_reaction", gap_event, (10, 2.0)), F("event_drift_10", "event_reaction", event_drift, (10, 2.5)),
    F("event_drift_21", "event_reaction", event_drift, (21, 2.5)),
    F("volume_shock_50", "liquidity_shock", volume_shock, (50,)), F("turnover_trend_5_63", "liquidity_shock", turnover_trend, (5, 63)),
    F("amihud_change_5_63", "liquidity_shock", amihud_change, (5, 63)), F("illiquidity_63", "liquidity_level", amihud, (63,)),
    F("max_effect_21", "lottery", max_effect, (21, 5)), F("skew_63", "lottery", skew, (63,)),
    F("residual_mom_12_1", "residual_momentum", residual_mom, (252, 21)), F("residual_mom_6_1", "residual_momentum", residual_mom, (126, 21)),
    F("rel_strength_mkt_63", "relative_strength", rel_strength_market, (63,)), F("rel_strength_mkt_21", "relative_strength", rel_strength_market, (21,)),
    F("frog_in_pan_126", "trend_quality", frog_in_pan, (126,)), F("trend_quality_63", "trend_quality", trend_quality, (63,)),
    F("close_location_5", "intraday_strength", close_location, (5,)),
    F("sector_strength_63", "sector_rotation", sector_strength, (63,), ("sector",)),
    F("sector_strength_21", "sector_rotation", sector_strength, (21,), ("sector",)),
    F("rel_strength_sector_63", "relative_strength", rel_strength_sector, (63,), ("sector",)),
    F("vix_beta_126", "volatility_exposure", vix_beta, (126,), ("vix",)),
)
BY_NAME = {f.name: f for f in LIBRARY}

# Named parameter neighbours for the counted parameter optimisation (same mechanism, different window).
NEIGHBOURS: dict[str, tuple[Feature, ...]] = {
    "momentum": tuple(F(f"mom_{a}_{b}", "momentum", mom, (a, b)) for a, b in ((189, 21), (252, 42), (126, 5), (63, 5), (42, 0))),
    "reversal": tuple(F(f"rev_{a}", "reversal", rev, (a,)) for a in (2, 3, 10, 15)),
    "breakout": tuple(F(f"high_{a}", "breakout", high_near, (a,)) for a in (21, 126, 189)),
    "early_breakout": tuple(F(f"fresh_breakout_{a}", "early_breakout", breakout_fresh, (a,)) for a in (21, 126)),
    "accumulation": tuple(F(f"accum_{a}", "accumulation", accumulation, (a,)) for a in (10, 42, 126)) + (
        F("clv_flow_63", "accumulation", clv_flow, (63,)),),
    "price_volume_divergence": tuple(F(f"pv_div_{a}", "price_volume_divergence", pv_divergence, (a,)) for a in (10, 42)),
    "volatility_contraction": tuple(F(f"contraction_{a}_{b}", "volatility_contraction", vol_contraction, (a, b)) for a, b in ((3, 21), (10, 63), (21, 252))),
    "volatility_expansion": tuple(F(f"expansion_up_{a}_{b}", "volatility_expansion", vol_expansion_up, (a, b)) for a, b in ((1, 21), (5, 126))),
    "low_risk": tuple(F(f"low_vol_{a}", "low_risk", low_vol, (a,)) for a in (21, 126, 252)),
    "overnight_intraday": (F("overnight_126", "overnight_intraday", overnight, (126,)), F("intraday_63", "overnight_intraday", intraday, (63,)),
                           F("tug_of_war_63", "overnight_intraday", tug_of_war, (63,)), F("overnight_5", "overnight_intraday", overnight, (5,))),
    "event_reaction": tuple(F(f"event_drift_{a}_{int(z * 10)}", "event_reaction", event_drift, (a, z)) for a, z in ((5, 2.5), (10, 3.5), (42, 2.5))),
    "liquidity_shock": tuple(F(f"volume_shock_{a}", "liquidity_shock", volume_shock, (a,)) for a in (20, 126)),
    "lottery": (F("max_effect_63", "lottery", max_effect, (63, 5)), F("skew_126", "lottery", skew, (126,))),
    "residual_momentum": (F("residual_mom_9_1", "residual_momentum", residual_mom, (189, 21)), F("residual_mom_3_1", "residual_momentum", residual_mom, (63, 5))),
    "relative_strength": (F("rel_strength_mkt_126", "relative_strength", rel_strength_market, (126,)), F("rel_strength_mkt_10", "relative_strength", rel_strength_market, (10,))),
    "trend_quality": (F("frog_in_pan_252", "trend_quality", frog_in_pan, (252,)), F("trend_quality_126", "trend_quality", trend_quality, (126,))),
    "intraday_strength": (F("close_location_1", "intraday_strength", close_location, (1,)), F("close_location_21", "intraday_strength", close_location, (21,))),
}

# Mechanisms the plan names that cannot be searched on the data held in this workspace, and why.
BLOCKED = (
    {"mechanism": "delivery and institutional participation", "needs": "daily delivery share", "status": "BLOCKED IN CLOUD",
     "note": "Held on the Mac in the official archive; runs there. No permitted cloud source."},
    {"mechanism": "derivatives positioning", "needs": "futures and options open interest history", "status": "BLOCKED",
     "note": "No permitted history; collected forward only."},
    {"mechanism": "opening-range and VWAP behaviour", "needs": "intraday bars", "status": "PARTIAL",
     "note": "30-minute bars from January 2022 for the Nifty, Bank Nifty and the most liquid F&O names; its own short programme."},
    {"mechanism": "announcement event reactions", "needs": "timestamped announcements and results dates", "status": "BLOCKED",
     "note": "Proxied by volume-confirmed gap events; true event dates need a validated source."},
    {"mechanism": "institutional flows, bulk and block deals", "needs": "FII/DII flows, deal disclosures", "status": "BLOCKED",
     "note": "No permitted automated source in the cloud."},
)


def market_state(d: dict, ctx: dict) -> dict[str, pd.Series]:
    """Market-level conditioning states (boolean series by session), all known at the close of the session."""
    m = _market(d)
    lvl = (1 + m.fillna(0)).cumprod()
    above = d["close"] > _roll(d["close"], 50).mean()
    breadth = above.where(d["eligible"]).mean(axis=1)
    vol = m.rolling(21, min_periods=15).std()
    states = {"market_uptrend": lvl > lvl.rolling(200, min_periods=150).mean(),
              "breadth_strong": breadth > 0.6, "breadth_weak": breadth < 0.4,
              "market_calm": vol < vol.rolling(252, min_periods=150).median(),
              "market_1m_up": lvl / lvl.shift(21) - 1 > 0}
    idx = ctx.get("close")
    if idx is not None and "India VIX" in idx.columns:
        vix = idx["India VIX"].reindex(d["ret"].index).ffill(limit=3)
        states["vix_high"] = vix > vix.rolling(252, min_periods=150).median()
    out = {}
    for k, s in states.items():
        out[k] = s.fillna(False).astype(bool)
        out["not_" + k] = (~s.fillna(True).astype(bool))
    return out
