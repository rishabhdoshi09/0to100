"""Synthetic market: daily bars for an artificial universe, with a planted signal and named stress scenarios.

SYNTHETIC LABORATORY material only. Nothing here is market evidence and nothing here is read by the product's
real stores: the pipeline laboratory runs it inside its own temporary runtime.

A name's return each session is  beta x market + planted drift + noise.  The planted drift rewards names with a
high latent score (visible to the pipeline only through the prices it produced during the warm-up), with a
strength and sign that follow the scenario's schedule. Stress events are layered on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from zlib import crc32

import numpy as np
import pandas as pd

WARM = 290
START = "2031-01-01"                                   # dates no real session uses


@dataclass(frozen=True)
class Scenario:
    name: str
    market_drift: float = 0.0004                       # per session
    market_vol: float = 0.009
    signal: tuple = ((0, 1.0),)                        # (evaluation session, strength): +1 planted, 0 none, -1 reversed
    events: tuple = ()                                 # (kind, evaluation session, parameter)
    unseen: bool = False                               # not looked at while the pipeline's settings were chosen
    note: str = ""


SCENARIOS = {s.name: s for s in (
    Scenario("bull", market_drift=0.0010, note="rising market, planted signal on"),
    Scenario("bear", market_drift=-0.0010, note="falling market, planted signal on"),
    Scenario("sideways", market_drift=0.0, market_vol=0.006, note="flat market, planted signal on"),
    Scenario("random_walk", signal=((0, 0.0),), note="no planted signal: anything found is luck"),
    Scenario("crash", events=(("crash", 40, -0.09),), note="one-session 9% market fall, then high volatility"),
    Scenario("gaps", events=(("gaps", 0, 0.03),), note="large overnight gaps through stops and triggers"),
    Scenario("manipulation", events=(("pump", 20, 0.45), ("pump", 60, 0.45)), note="pump-and-dump in a few names"),
    Scenario("fake_breakouts", signal=((0, 0.0),), events=(("fakeout", 0, 0.06),), note="breakouts on volume that reverse"),
    Scenario("disappearing_signal", signal=((0, 1.0), (50, 0.0)), note="planted signal stops working"),
    Scenario("sudden_reversal", signal=((0, 1.0), (50, -1.0)), note="planted signal flips sign"),
    Scenario("volatility_shock", events=(("vol", 40, 3.0),), note="volatility triples for twenty sessions"),
    Scenario("liquidity_failure", events=(("illiquid", 30, 0.02),), note="volume collapses in half the names"),
    Scenario("correlated_losses", market_drift=0.0006, events=(("slide", 45, -0.02),), note="five straight 2% market falls"),
    Scenario("u_weak_signal", signal=((0, 0.35),), unseen=True, note="planted signal at a third of the strength"),
    Scenario("u_short_signal", signal=((0, 0.0), (30, 1.0), (60, 0.0)), unseen=True, note="signal lasts thirty sessions"),
    Scenario("u_crash_then_reversal", signal=((0, 1.0), (45, -1.0)), events=(("crash", 44, -0.07),), unseen=True,
             note="crash followed by a flipped signal"),
    Scenario("u_gaps_and_illiquid", events=(("gaps", 0, 0.025), ("illiquid", 20, 0.02)), unseen=True, note="gaps with a liquidity failure"),
)}


# Freeze the reference run (PYTHONHASHSEED=0) across processes and Python versions.
STREAMS = {
    "bull": 488310,
    "bear": 2063935010,
    "sideways": 1128037303,
    "random_walk": 373247933,
    "crash": 1132883221,
    "gaps": 2113674745,
    "manipulation": 1836113034,
    "fake_breakouts": 1442887491,
    "disappearing_signal": 1910510820,
    "sudden_reversal": 2073055888,
    "volatility_shock": 1784062830,
    "liquidity_failure": 52566777,
    "correlated_losses": 111133325,
    "u_weak_signal": 541577900,
    "u_short_signal": 1859979003,
    "u_crash_then_reversal": 313851483,
    "u_gaps_and_illiquid": 983274812,
}


@dataclass
class Market:
    scenario: Scenario
    seed: int
    frames: dict                                        # symbol -> DataFrame(date, open, high, low, close, volume, deliv_per)
    days: list                                          # every session, warm-up included
    first_eval: int                                     # index of the first evaluation session
    truth: dict = field(default_factory=dict)

    def strength(self, session_index: int) -> float:
        e = session_index - self.first_eval
        s = 0.0
        for start, value in self.scenario.signal:
            if e >= start:
                s = value
        return s


def make(scenario: str | Scenario, seed: int, *, names: int = 60, sessions: int = 110, signal_bp: float = 14.0) -> Market:
    """``signal_bp``: daily drift, in basis points, of the best name over the worst at strength 1."""
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    rng = np.random.default_rng([seed, STREAMS.get(sc.name, crc32(sc.name.encode()))])
    T = WARM + sessions
    days = pd.bdate_range(START, periods=T)
    score = rng.standard_normal(names)
    score = (score - score.mean()) / score.std()
    beta = np.clip(1.0 + 0.3 * rng.standard_normal(names), 0.4, 1.8)
    idio = np.clip(0.016 + 0.004 * rng.standard_normal(names), 0.009, 0.03)
    mkt = sc.market_drift + sc.market_vol * rng.standard_normal(T)
    vol_mult = np.ones(T)
    gap = np.zeros((T, names))
    turnover_mult = np.ones((T, names))
    extra = np.zeros((T, names))
    pumped: list[int] = []
    for kind, at, par in sc.events:
        t0 = WARM + at
        if t0 >= T:
            continue
        if kind == "crash":
            mkt[t0] = par
            vol_mult[t0 + 1: t0 + 15] = 2.2
        elif kind == "slide":
            mkt[t0: t0 + 5] = par
        elif kind == "vol":
            vol_mult[t0: t0 + 20] = par
        elif kind == "gaps":
            hit = rng.random((T, names)) < 0.08
            gap[hit] = par * rng.standard_normal(int(hit.sum()))
            gap[: WARM] = 0.0
        elif kind == "illiquid":
            dead = rng.choice(names, names // 2, replace=False)
            turnover_mult[t0:, dead] = par
        elif kind == "pump":
            who = rng.choice(names, 3, replace=False)
            pumped.extend(int(w) for w in who)
            extra[t0: t0 + 5, who] += np.log1p(par) / 5
            extra[t0 + 5: t0 + 8, who] -= np.log1p(par) / 3
            turnover_mult[t0: t0 + 8, who] *= 6.0
        elif kind == "fakeout":
            for t in range(WARM, T - 4, 6):
                who = rng.choice(names, 4, replace=False)
                extra[t, who] += par
                extra[t + 1: t + 4, who] -= par / 3 * 1.2
                turnover_mult[t, who] *= 4.0
    strength = np.zeros(T)
    strength[: WARM] = 1.0                              # the warm-up carries the signal so that it is visible in prices
    for start, value in sc.signal:
        strength[WARM + start:] = value
    r = (beta[None, :] * mkt[:, None] + (signal_bp / 1e4 / 2.0) * strength[:, None] * score[None, :]
         + idio[None, :] * vol_mult[:, None] * rng.standard_normal((T, names)) + extra)
    close = 200.0 * np.exp(rng.uniform(-0.8, 1.2, names))[None, :] * np.exp(np.cumsum(r, axis=0))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(gap + 0.25 * idio[None, :] * rng.standard_normal((T, names)))
    spread = np.abs(idio[None, :] * vol_mult[:, None] * rng.standard_normal((T, names))) * 0.6
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    base_turnover = 4e7 * np.exp(rng.uniform(0.0, 2.5, names))
    volume = base_turnover[None, :] / close * np.exp(0.35 * rng.standard_normal((T, names))) * (1.0 + 18.0 * np.abs(r)) * turnover_mult
    frames = {}
    for j in range(names):
        frames[f"SYN{j:03d}"] = pd.DataFrame({"date": days, "open": open_[:, j], "high": high[:, j], "low": low[:, j], "close": close[:, j],
                                             "volume": np.maximum(1.0, np.round(volume[:, j])), "deliv_per": np.nan})
    return Market(sc, seed, frames, [d for d in days], WARM,
                  {"score": {f"SYN{j:03d}": float(score[j]) for j in range(names)}, "pumped": [f"SYN{j:03d}" for j in sorted(set(pumped))]})
