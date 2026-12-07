"""H-TS-01: trend-following exposure to the broad Indian market (docs/research/h_ts_01_preregistration.md).

Pure evaluation (``evaluate``) is separated from acquisition (``fetch_index``) so the protocol is
unit-tested on synthetic paths and the real run reads only permitted Upstox data before the reserve
boundary. Nothing here is fitted: the three lookbacks were fixed before any data was read.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research import harness
from research.panel.fullpanel import RESERVE_BOUNDARY

PREREG = Path(__file__).resolve().parents[1] / "docs" / "research" / "h_ts_01_preregistration.md"
LOOKBACKS = (100, 150, 200)
DEV_END = pd.Timestamp("2018-12-31")
HOLDOUT_START = pd.Timestamp("2019-01-01")
LAST_DAY = pd.Timestamp(RESERVE_BOUNDARY) - pd.Timedelta(days=1)
SWITCH_COST = 0.0020
BLOCK_WEEKS = 13.0
N_BOOT = 5000
SEED = 20261207
ISSUES: dict[str, list[str]] = {}
WEEKS_PER_YEAR = 52.0


def prereg_sha() -> str:
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def daily_positions(close: pd.Series, lookback: int) -> pd.Series:
    """Position held over each session's close-to-close return (0/1), with the one-session lag."""
    sma = close.rolling(lookback, min_periods=lookback).mean()
    week = close.index.to_period("W-SUN")
    is_decision = pd.Series(week, index=close.index) != pd.Series(week, index=close.index).shift(-1)
    signal = pd.Series(np.where(close > sma, 1.0, 0.0), index=close.index).where(sma.notna())
    decided = signal.where(is_decision).ffill()            # last weekly decision in force
    # decided at close t -> executed at close t+1 -> earns returns from t+2 onwards
    return decided.shift(2)


def strategy_daily(close: pd.Series, lookback: int, *, cash_rate: float = 0.0, div_yield: float = 0.0,
                   cost: float = SWITCH_COST) -> pd.DataFrame:
    ret = close.pct_change()
    pos = daily_positions(close, lookback)
    valid = pos.notna() & ret.notna()
    pos, ret = pos[valid], ret[valid]
    cash_d = (1 + cash_rate) ** (1 / 250.0) - 1
    div_d = div_yield / 250.0
    switches = pos.diff().abs().fillna(0.0)
    timed = pos * (ret + div_d) + (1 - pos) * cash_d - switches * cost
    hold = ret + div_d
    return pd.DataFrame({"pos": pos, "timed": timed, "hold": hold, "switch": switches})


def weekly(daily: pd.DataFrame) -> pd.DataFrame:
    g = (1 + daily[["timed", "hold"]]).groupby(daily.index.to_period("W-SUN")).prod() - 1
    g.index = g.index.to_timestamp(how="end").normalize()
    return g


def _sharpe(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(WEEKS_PER_YEAR)) if sd > 0 else float("nan")


def _max_dd(r: np.ndarray) -> float:
    eq = np.cumprod(1 + r)
    return float(np.max(1 - eq / np.maximum.accumulate(eq))) if len(eq) else float("nan")


def describe(w: pd.DataFrame, d: pd.DataFrame) -> dict:
    out = {}
    years = len(w) / WEEKS_PER_YEAR
    for col in ("timed", "hold"):
        x = w[col].to_numpy()
        down = x[x < 0]
        out[col] = {"cagr": float(np.prod(1 + x) ** (1 / years) - 1) if years > 0 else None,
                    "vol": float(np.std(x, ddof=1) * math.sqrt(WEEKS_PER_YEAR)),
                    "sharpe": _sharpe(x),
                    "sortino": float(np.mean(x) / np.std(down, ddof=1) * math.sqrt(WEEKS_PER_YEAR)) if len(down) > 2 else None,
                    "max_drawdown": _max_dd(x)}
    out["time_in_market"] = float(d["pos"].mean())
    out["switches_per_year"] = float(d["switch"].sum() / max(years, 1e-9))
    out["weeks"] = int(len(w))
    out["first_week"], out["last_week"] = str(w.index[0].date()), str(w.index[-1].date())
    return out


def bootstrap_delta(w: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    a, b = w["timed"].to_numpy(), w["hold"].to_numpy()
    obs = _sharpe(a) - _sharpe(b)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = harness._stationary_bootstrap_indices(len(a), BLOCK_WEEKS, rng)
        draws[i] = _sharpe(a[idx]) - _sharpe(b[idx])
    # centred test of H0: delta <= 0
    p = float(np.mean(draws - obs >= obs)) if np.isfinite(obs) else 1.0
    return {"delta_sharpe": obs, "p_one_sided": p, "ci90": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))]}


def evaluate(close: pd.Series, *, n_boot: int = N_BOOT, open_holdout: bool = True) -> dict:
    close = close.sort_index()
    if (close.index > LAST_DAY).any():
        raise ValueError("series reaches the reserve boundary; truncate before evaluating")
    variants, dev_p = {}, []
    for L in LOOKBACKS:
        d = strategy_daily(close, L)
        w = weekly(d)
        wd, dd = w[w.index <= DEV_END], d[d.index <= DEV_END]
        if len(wd) < 300:
            variants[L] = {"status": "BLOCKED", "dev_weeks": int(len(wd))}
            dev_p.append(1.0)
            continue
        variants[L] = {"dev": {**describe(wd, dd), **bootstrap_delta(wd, n_boot=n_boot)}}
        dev_p.append(variants[L]["dev"]["p_one_sided"])
    holm = harness.holm_bonferroni(dev_p)
    for i, L in enumerate(LOOKBACKS):
        v = variants[L]
        if v.get("status") == "BLOCKED":
            continue
        v["dev"]["holm_p"] = holm["adjusted"][i]
        dev_pass = holm["adjusted"][i] < 0.05 and v["dev"]["timed"]["max_drawdown"] < v["dev"]["hold"]["max_drawdown"]
        v["dev_pass"] = bool(dev_pass)
        if dev_pass and open_holdout:
            d = strategy_daily(close, L)
            w = weekly(d)
            wh, dh = w[w.index >= HOLDOUT_START], d[d.index >= HOLDOUT_START]
            v["holdout"] = {**describe(wh, dh), **bootstrap_delta(wh, n_boot=n_boot)}
            h = v["holdout"]
            v["status"] = "PASS" if (h["delta_sharpe"] > 0 and h["p_one_sided"] < 0.10
                                     and h["timed"]["max_drawdown"] < h["hold"]["max_drawdown"]) else "FAIL"
        else:
            v["status"] = "FAIL"
        sens = {}
        for name, kw in {"cash6.5_div1.3": {"cash_rate": 0.065, "div_yield": 0.013},
                         "cost0.10": {"cost": 0.0010}, "cost0.40": {"cost": 0.0040}}.items():
            ws = weekly(strategy_daily(close, L, **kw))
            ws = ws[ws.index <= DEV_END]
            sens[name] = {"dev_delta_sharpe": _sharpe(ws["timed"].to_numpy()) - _sharpe(ws["hold"].to_numpy())}
        v["sensitivity_dev"] = sens
    return {"hypothesis": "H-TS-01", "prereg_sha256": prereg_sha(), "lookbacks": list(LOOKBACKS),
            "holm_dev": holm, "variants": {str(k): v for k, v in variants.items()}}


# ── acquisition (real run only) ──────────────────────────────────────────────
def fetch_index(client, key: str, raw_dir: Path, start: date = date(2000, 1, 1), end: date | None = None) -> pd.Series:
    """Daily closes for one index key, decade chunks, raw responses kept immutably with SHA-256."""
    from data.upstox_client import candles_to_rows

    end = end or LAST_DAY.date()
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, s = [], start
    while s <= end:
        e = min(date(s.year + 9, 12, 31), end)
        resp = client.historical_candles(key, "days", 1, e.isoformat(), s.isoformat())
        payload = json.dumps(resp.data, sort_keys=True).encode()
        sha = hashlib.sha256(payload).hexdigest()
        name = f"{key.replace('|', '_').replace(' ', '')}_{s}_{e}_{sha[:12]}.json"
        target = raw_dir / name
        if not target.exists():
            target.write_bytes(payload)
        (raw_dir / (name + ".prov.json")).write_text(json.dumps({
            "key": key, "from": str(s), "to": str(e), "sha256": sha,
            "fetched_utc": datetime.now(timezone.utc).isoformat(), "source": "upstox_api"}))
        got, issues = candles_to_rows((resp.data or {}).get("candles") or [])
        # Only closes are used. An inconsistent high/low does not touch the close, so it is recorded,
        # never repaired; anything that could corrupt a close (unparseable, duplicate, <= 0) aborts.
        fatal = [i for i in issues if not i.startswith("inconsistent OHLC")]
        if fatal:
            raise ValueError(f"{key} {s}..{e}: integrity issues {fatal[:3]}")
        ISSUES.setdefault(key, []).extend(issues)
        rows.extend(got)
        s = date(e.year + 1, 1, 1)
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    ser = pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["date"]), name=key)
    return ser[ser.index <= LAST_DAY]
