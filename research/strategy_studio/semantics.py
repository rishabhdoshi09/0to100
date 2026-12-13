"""Canonical strategy semantics (P0): the ONE meaning of a StrategySpec's rules.

Every consumer — historical backtest, independent verifier, forward shadow and paper runtime — calls
this module, so a strategy means the same thing everywhere. A spec is identified by
``(spec.config_hash(), SEMANTICS_VERSION)``; both travel with every signal.

Contract
- Point-in-time: a rule evaluated at bar ``i`` reads ``history[:i + 1]`` only.
- Fail closed: a rule this module cannot execute exactly raises :class:`RuleRefused` with a reason
  code. It never falls back to a family adapter, the scanner, or a default.
- Missing history is not a refusal: a rule that needs more bars than exist is simply not satisfied.
- Unavailable data is a refusal: a rule that needs a field the caller did not supply (volume,
  delivery, a benchmark, point-in-time fundamentals, market context) refuses instead of guessing.

Where a former family adapter in ``research/intelligence/strategy_runtime.py`` already defined a
calculation (20-bar pivot breakout, pullback to the 20-EMA, 2·ATR stop and 3·ATR target), this module
keeps that exact calculation, now selected by the spec's own rules rather than by its family name.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

# v2 (14 Dec 2026): single-name signals are returned in a NEUTRAL deterministic order (hash of spec
# hash, session and symbol) instead of alphabetical, so the paper runtime's first signal and the
# evaluator's one entry per session are not chosen by the alphabet. Result-determining => new version.
SEMANTICS_VERSION = 2


def neutral_order_key(spec_hash: str, as_of: str, symbol: str) -> str:
    """Capacity tie-break for single-name rules: carries no market information, reproducible."""
    return hashlib.sha256(f"{spec_hash}|{as_of}|{symbol}".encode()).hexdigest()

# reason codes carried by RuleRefused
UNSUPPORTED_RULE = "UNSUPPORTED_RULE"
UNAVAILABLE_DATA = "UNAVAILABLE_DATA"
UNSUPPORTED_ORDER = "UNSUPPORTED_ORDER"
STALE_HISTORY = "STALE_HISTORY"
HASH_MISMATCH = "HASH_MISMATCH"
NO_ENTRY_RULES = "NO_ENTRY_RULES"


class RuleRefused(Exception):
    """A spec (or one of its rules) cannot be executed exactly. ``code`` is a reason code above."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ── point-in-time primitives over history[:i+1] ───────────────────────────────────────────────

def _close(h, j):
    return float(h[j].close)


def sma(h, i, n):
    if i + 1 < n:
        return None
    return sum(_close(h, j) for j in range(i - n + 1, i + 1)) / n


def ema(h, i, n):
    if i + 1 < n:
        return None
    k = 2.0 / (n + 1)
    e = _close(h, i - n + 1)
    for j in range(i - n + 2, i + 1):
        e = _close(h, j) * k + e * (1 - k)
    return e


def atr(h, i, n=14):
    if i < n:
        return None
    trs = []
    for j in range(i - n + 1, i + 1):
        pc = _close(h, j - 1)
        hi, lo = float(h[j].high), float(h[j].low)
        trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    return sum(trs) / n


def ret(h, i, n, skip=0):
    """Return from bar i-n to bar i-skip (skip=21 gives the classic 12-1 shape)."""
    end, start = i - skip, i - n
    if start < 0 or end < 0 or _close(h, start) <= 0:
        return None
    return _close(h, end) / _close(h, start) - 1.0


def rsi(h, i, n=14):
    if i < n:
        return None
    gains = losses = 0.0
    for j in range(i - n + 1, i + 1):
        d = _close(h, j) - _close(h, j - 1)
        gains += max(d, 0.0)
        losses += max(-d, 0.0)
    if losses == 0:
        return 100.0
    rs = (gains / n) / (losses / n)
    return 100.0 - 100.0 / (1.0 + rs)


def _volume(h, j):
    v = getattr(h[j], "volume", None)
    if v is None:
        raise RuleRefused(UNAVAILABLE_DATA, "rule needs daily volume; history has none")
    return float(v)


def avg_volume(h, i, n, *, include_today=False):
    lo, hi = (i - n + 1, i + 1) if include_today else (i - n, i)
    if lo < 0:
        return None
    return sum(_volume(h, j) for j in range(lo, hi)) / n


# ── rule blocks: block(h, i, spec, ctx) -> bool (False when history is too short) ───────────────

def _thr(spec, key, default):
    try:
        return float((spec.thresholds or {}).get(key, default))
    except (TypeError, ValueError):
        raise RuleRefused(UNSUPPORTED_RULE, f"threshold {key!r} is not numeric")


def _b_ret(n, skip, key):
    def block(h, i, spec, ctx):
        r = ret(h, i, n, skip)
        return r is not None and r > _thr(spec, key, 0.0)
    return block


def _b_trend_above_200dma(h, i, spec, ctx):
    s_now, s_then = sma(h, i, 200), sma(h, i - 20, 200) if i >= 20 else None
    return s_now is not None and s_then is not None and _close(h, i) > s_now and s_now > s_then


def _b_breakout_pivot(h, i, spec, ctx):
    lookback = int(_thr(spec, "pivot_lookback", 20))
    if i < lookback:
        return False
    prior = h[i - lookback:i]
    pivot = max(float(b.high) for b in prior)
    base_low = min(float(b.low) for b in prior)
    c = _close(h, i)
    return c > pivot > 0 and base_low < c


def _b_pullback_to_ema(h, i, spec, ctx):
    s50, e20 = sma(h, i, 50), ema(h, i, 20)
    if s50 is None or e20 is None:
        return False
    b = h[i]
    return _close(h, i) > s50 and float(b.low) <= e20 * 1.02 and float(b.close) > float(b.open)


def _b_mean_reversion_low(h, i, spec, ctx):
    r = rsi(h, i, 14)
    return r is not None and i >= 1 and r < _thr(spec, "rsi_max", 30.0) and _close(h, i) > _close(h, i - 1)


def _atr_ratio(h, i):
    a10, a50 = atr(h, i, 10), atr(h, i, 50)
    if a10 is None or a50 is None or a50 <= 0:
        return None
    return a10 / a50


def _b_vol_contraction(h, i, spec, ctx):
    r = _atr_ratio(h, i)
    return r is not None and r <= _thr(spec, "contraction_max", 0.75)


def _b_vol_expansion(h, i, spec, ctx):
    r = _atr_ratio(h, i)
    return r is not None and r >= _thr(spec, "expansion_min", 1.25)


def _b_gap_up(h, i, spec, ctx):
    return i >= 1 and float(h[i].open) > float(h[i - 1].high)


def _b_dist_from_50dma(h, i, spec, ctx):
    s = sma(h, i, 50)
    if s is None or s <= 0:
        return False
    d = _close(h, i) / s - 1.0
    return 0.0 <= d <= _thr(spec, "dist_50dma_max", 0.10)


def _b_dist_from_52w_high(h, i, spec, ctx):
    if i < 251:
        return False
    hi = max(float(b.high) for b in h[i - 251:i + 1])
    return hi > 0 and _close(h, i) >= (1.0 - _thr(spec, "dist_52w_max", 0.25)) * hi


def _b_rel_volume(h, i, spec, ctx):
    a = avg_volume(h, i, 20)
    return a is not None and a > 0 and _volume(h, i) / a >= _thr(spec, "rel_volume_min", 1.5)


def _b_volume_expansion(h, i, spec, ctx):
    a = avg_volume(h, i, 20)
    return a is not None and a > 0 and _volume(h, i) >= _thr(spec, "volume_expansion_min", 2.0) * a


def _b_volume_dryup(h, i, spec, ctx):
    a5, a50 = avg_volume(h, i, 5, include_today=True), avg_volume(h, i, 50, include_today=True)
    return a5 is not None and a50 is not None and a50 > 0 and a5 <= _thr(spec, "dryup_max", 0.6) * a50


def _b_turnover(h, i, spec, ctx):
    return _close(h, i) * _volume(h, i) >= _thr(spec, "turnover_min_inr", 5e7)


def _b_liquidity(h, i, spec, ctx):
    if i < 19:
        return False
    vals = sorted(_close(h, j) * _volume(h, j) for j in range(i - 19, i + 1))
    median = (vals[9] + vals[10]) / 2.0
    return median >= _thr(spec, "liquidity_min_inr", 5e7)


def _b_accumulation(h, i, spec, ctx):
    if i < 20:
        return False
    up = down = 0.0
    for j in range(i - 19, i + 1):
        v = _volume(h, j)
        if _close(h, j) > _close(h, j - 1):
            up += v
        elif _close(h, j) < _close(h, j - 1):
            down += v
    return down > 0 and up / down >= _thr(spec, "accumulation_min", 1.2)


def _b_rel_strength(h, i, spec, ctx):
    """Stock 63-bar return above the benchmark's. A benchmark missing on the decision date is a
    transient data gap: no signal that day (not a refusal of the rule)."""
    bench, bi = (ctx or {}).get("benchmark_history"), (ctx or {}).get("benchmark_index")
    if not bench or bi is None:
        return False
    rs, rb = ret(h, i, 63), ret(bench, bi, 63)
    return rs is not None and rb is not None and rs > rb


def _b_trend_above_50dma(h, i, spec, ctx):
    s = sma(h, i, 50)
    return s is not None and _close(h, i) > s


def _b_universe_member(h, i, spec, ctx):
    """Always true for a symbol trading on the decision date (cross-sectional specs that rank the
    whole eligible universe without a filter)."""
    return True


def _unavailable(field):
    def block(h, i, spec, ctx):
        raise RuleRefused(UNAVAILABLE_DATA, f"rule needs {field}, which is not supplied point-in-time")
    return block


def _unsupported(why):
    def block(h, i, spec, ctx):
        raise RuleRefused(UNSUPPORTED_RULE, why)
    return block


BLOCKS = {
    # price behaviour
    "ret_3m": _b_ret(63, 0, "ret_3m_min"),
    "ret_6m": _b_ret(126, 0, "ret_6m_min"),
    "ret_12m1m": _b_ret(252, 21, "ret_12m1m_min"),
    "trend_above_200dma": _b_trend_above_200dma,
    "trend_above_50dma": _b_trend_above_50dma,
    "universe_member": _b_universe_member,
    "rel_strength": _b_rel_strength,
    "breakout_pivot": _b_breakout_pivot,
    "pullback_to_ema": _b_pullback_to_ema,
    "mean_reversion_low": _b_mean_reversion_low,
    "vol_contraction": _b_vol_contraction,
    "vol_expansion": _b_vol_expansion,
    "gap_up": _b_gap_up,
    "dist_from_50dma": _b_dist_from_50dma,
    "dist_from_52w_high": _b_dist_from_52w_high,
    "support_resistance": _unsupported("support_resistance has no single exact definition"),
    "drawdown_recovery": _unsupported("drawdown_recovery has no single exact definition"),
    # participation
    "volume": _unsupported("bare 'volume' is not a condition"),
    "rel_volume": _b_rel_volume,
    "delivery_pct": _unavailable("delivery quantity"),
    "turnover": _b_turnover,
    "accumulation": _b_accumulation,
    "volume_dryup": _b_volume_dryup,
    "volume_expansion": _b_volume_expansion,
    "liquidity": _b_liquidity,
    # market context (needs a context feed P0 does not wire)
    "nifty_trend": _unavailable("market context (Nifty trend)"),
    "breadth": _unavailable("market context (breadth)"),
    "sector_strength": _unavailable("sector context"),
    "sector_breadth": _unavailable("sector context"),
    "vol_regime": _unavailable("market context (volatility regime)"),
    "market_state": _unavailable("market context (market state)"),
    # fundamentals (no point-in-time source is admitted)
    "sales_growth": _unavailable("point-in-time fundamentals"),
    "earnings_growth": _unavailable("point-in-time fundamentals"),
    "profitability": _unavailable("point-in-time fundamentals"),
    "valuation": _unavailable("point-in-time fundamentals"),
    "balance_sheet_quality": _unavailable("point-in-time fundamentals"),
    "result_event": _unavailable("point-in-time results events"),
}

# cross-sectional ranking keys (value functions); rank_by names one of these
def _rel_ret(n):
    def f(h, i, ctx):
        bench, bi = (ctx or {}).get("benchmark_history"), (ctx or {}).get("benchmark_index")
        if not bench or bi is None:
            return None
        rs, rb = ret(h, i, n), ret(bench, bi, n)
        return None if rs is None or rb is None else rs - rb
    return f


RANKERS = {
    "ret_63": lambda h, i, ctx: ret(h, i, 63),
    "ret_126": lambda h, i, ctx: ret(h, i, 126),
    "ret_252_21": lambda h, i, ctx: ret(h, i, 252, 21),
    "rel_ret_126": _rel_ret(126),
}
_BLOCK_TO_RANKER = {"ret_3m": "ret_63", "ret_6m": "ret_126", "ret_12m1m": "ret_252_21"}
_LEGACY_LOOKBACK_RANKERS = {"cross_sectional_momentum"}
_LEGACY_RELATIVE_RANKERS = {"relative_strength", "sector_rotation"}
CROSS_SECTIONAL_FAMILIES = frozenset({"cross_sectional_momentum", "relative_strength", "sector_rotation"})

STOP_RULES = {"structural_stop", "atr_stop", "pullback_low"}
EXIT_RULES = {"trend_exit", "time_exit", "target_2r", "atr_target"}
ENTRY_TIMINGS = {"close", "next_bar_open"}


# ── spec parsing ──────────────────────────────────────────────────────────────────────────────

def _entry_blocks(spec) -> list[str]:
    rules = tuple(getattr(spec, "entry_rules", ()) or ())
    if not rules:
        raise RuleRefused(NO_ENTRY_RULES, "spec has no entry rules")
    out = []
    for r in rules:
        r = str(r)
        if not r.startswith("require:"):
            raise RuleRefused(UNSUPPORTED_RULE, f"entry rule {r!r} is not of the form 'require:<block>'")
        b = r.split(":", 1)[1]
        if b not in BLOCKS:
            raise RuleRefused(UNSUPPORTED_RULE, f"unknown rule block {b!r}")
        out.append(b)
    return out


def _entry_timing(spec) -> str:
    t = str((getattr(spec, "thresholds", None) or {}).get("entry_timing", "next_bar_open"))
    if t not in ENTRY_TIMINGS:
        raise RuleRefused(UNSUPPORTED_ORDER, f"entry timing {t!r} is not supported")
    return t


def _stop_rule(spec) -> str:
    rules = [str(r) for r in (getattr(spec, "stop_rules", ()) or ())] or ["structural_stop"]
    for r in rules:
        if r not in STOP_RULES:
            raise RuleRefused(UNSUPPORTED_RULE, f"stop rule {r!r} is not supported")
    if len(rules) > 1:
        raise RuleRefused(UNSUPPORTED_RULE, "more than one stop rule")
    return rules[0]


def _exit_rule(spec) -> str:
    rules = [str(r) for r in (getattr(spec, "exit_rules", ()) or ())] or ["time_exit"]
    for r in rules:
        if r not in EXIT_RULES:
            raise RuleRefused(UNSUPPORTED_RULE, f"exit rule {r!r} is not supported")
    if len(rules) > 1:
        raise RuleRefused(UNSUPPORTED_RULE, "more than one exit rule")
    return rules[0]


def is_cross_sectional(spec_or_family) -> bool:
    fam = spec_or_family if isinstance(spec_or_family, str) else getattr(spec_or_family, "family", "")
    if not isinstance(spec_or_family, str) and "rank_by" in (getattr(spec_or_family, "thresholds", None) or {}):
        return True
    return fam in CROSS_SECTIONAL_FAMILIES


def _ranker(spec, blocks):
    """(rank key, value function) for a cross-sectional spec. Explicit `rank_by` wins; a legacy
    `lookback` threshold on cross_sectional_momentum means ret over that many bars; otherwise the
    first return block in the entry rules names the key."""
    th = getattr(spec, "thresholds", None) or {}
    fam = getattr(spec, "family", "")
    block_key = next((_BLOCK_TO_RANKER[b] for b in blocks if b in _BLOCK_TO_RANKER), "")
    legacy = fam in _LEGACY_LOOKBACK_RANKERS | _LEGACY_RELATIVE_RANKERS
    if "rank_by" in th:
        key = str(th["rank_by"])
    elif legacy and ("lookback" in th or not block_key):
        # the retired adapters ranked by the `lookback` threshold, default 120 bars
        n = int(th.get("lookback", 120))
        if n < 1:
            raise RuleRefused(UNSUPPORTED_RULE, "lookback must be at least 1")
        if fam in _LEGACY_RELATIVE_RANKERS:
            return f"rel_ret_{n}", _rel_ret(n)
        return f"ret_{n}", (lambda h, i, ctx: ret(h, i, n))
    else:
        key = block_key
    if key not in RANKERS:
        raise RuleRefused(UNSUPPORTED_RULE, f"cross-sectional spec has no supported rank key ({key or 'none'})")
    return key, RANKERS[key]


def check_spec(spec) -> tuple[bool, str]:
    """(executable, reason) without data: structural validity of every rule. Data availability is
    checked at evaluation time (a volume rule refuses only when volume is absent)."""
    try:
        blocks = _entry_blocks(spec)
        _entry_timing(spec)
        _stop_rule(spec)
        _exit_rule(spec)
        if is_cross_sectional(spec):
            _ranker(spec, blocks)
        for b in blocks:
            fn = BLOCKS[b]
            if fn.__name__ == "block" and fn.__qualname__.startswith(("_unsupported", "_unavailable")):
                # statically refused blocks
                fn(None, 0, spec, {})
        return True, ""
    except RuleRefused as exc:
        return False, str(exc)


def required_history(spec) -> int:
    """Bars needed before the spec's rules can be satisfied (warm-up for backtests and readiness)."""
    need = 21
    table = {"ret_3m": 64, "ret_6m": 127, "ret_12m1m": 253, "trend_above_200dma": 220,
             "dist_from_52w_high": 252, "pullback_to_ema": 51, "dist_from_50dma": 51,
             "vol_contraction": 51, "vol_expansion": 51, "volume_dryup": 51, "rel_strength": 64}
    for r in getattr(spec, "entry_rules", ()) or ():
        need = max(need, table.get(str(r).split(":", 1)[-1], 21))
    if is_cross_sectional(spec):
        need = max(need, 121)
    return need


# ── evaluation ────────────────────────────────────────────────────────────────────────────────

def _exits(spec, h, i) -> tuple[float, float, str] | None:
    c = _close(h, i)
    stop_rule, exit_rule = _stop_rule(spec), _exit_rule(spec)
    a = atr(h, i, 14)
    if stop_rule == "structural_stop":
        lookback = int(_thr(spec, "pivot_lookback", 20))
        if i < lookback:
            return None
        stop = min(float(b.low) for b in h[i - lookback:i])
    elif stop_rule == "atr_stop":
        if a is None or a <= 0:
            return None
        stop = c - 2.0 * a
    else:  # pullback_low
        e20 = ema(h, i, 20)
        if e20 is None:
            return None
        stop = min(float(h[i].low), e20) * 0.995
    if stop <= 0 or stop >= c:
        return None
    if exit_rule == "atr_target":
        if a is None or a <= 0:
            return None
        target = c + 3.0 * a
    else:  # trend_exit / time_exit / target_2r: R-multiple target, time exit at max_holding_days
        target = c + _thr(spec, "target_r", 2.0) * (c - stop)
    return stop, target, f"{stop_rule}+{exit_rule}"


def _signal(spec, symbol, h, i, date) -> dict | None:
    ex = _exits(spec, h, i)
    if ex is None:
        return None
    stop, target, policy = ex
    return {"symbol": symbol, "entry": _close(h, i), "stop": stop, "target": target,
            "max_hold": int(getattr(spec, "max_holding_days", 10)), "date": date,
            "strategy_id": spec.strategy_id, "strategy_hash": spec.config_hash(),
            "semantics_version": SEMANTICS_VERSION, "entry_timing": _entry_timing(spec),
            "exit_policy": policy}


def evaluate_single(spec, history: Sequence[Any], i: int, *, symbol: str | None = None,
                    ctx: Mapping | None = None) -> dict | None:
    """Signal on bar i if EVERY entry block holds (point-in-time), else None. Raises RuleRefused."""
    blocks = _entry_blocks(spec)
    _entry_timing(spec)
    for b in blocks:
        if not BLOCKS[b](history, i, spec, ctx or {}):
            return None
    return _signal(spec, symbol, history, i, getattr(history[i], "date", None))


def bars_through(history, as_of):
    """history[:k+1] where history[k].date == as_of, else (None, None) (not trading that day)."""
    if history and getattr(history[-1], "date", None) == as_of:   # already truncated: O(1)
        return history, len(history) - 1
    for idx, b in enumerate(history):
        if b.date == as_of:
            return history[:idx + 1], idx
    return None, None


def evaluate_universe(spec, as_of: str, universe: Mapping[str, Sequence[Any]],
                      benchmark: Sequence[Any] | None = None) -> list[dict]:
    """All entries the spec fires on `as_of`. Single-name specs test each symbol; cross-sectional
    specs filter with their blocks, rank by their rank key and take the top N. Raises RuleRefused."""
    blocks = _entry_blocks(spec)
    ctx: dict = {}
    if benchmark:
        bsub, bi = bars_through(benchmark, as_of)
        if bsub is not None:
            ctx = {"benchmark_history": bsub, "benchmark_index": bi}
    if not is_cross_sectional(spec):
        out = []
        for symbol in sorted(universe):
            sub, i = bars_through(universe[symbol], as_of)
            if sub is None:
                continue
            sig = evaluate_single(spec, sub, i, symbol=symbol, ctx=ctx)
            if sig is not None:
                out.append(sig)
        h = spec.config_hash()
        out.sort(key=lambda sg: neutral_order_key(h, as_of, sg["symbol"]))
        return out
    _key, rank_fn = _ranker(spec, blocks)
    top_n = int(_thr(spec, "top_n", getattr(spec, "max_positions", 5)))
    if top_n < 1:
        raise RuleRefused(UNSUPPORTED_RULE, "top_n must be at least 1")
    scored = []
    for symbol in sorted(universe):
        sub, i = bars_through(universe[symbol], as_of)
        if sub is None:
            continue
        if not all(BLOCKS[b](sub, i, spec, ctx) for b in blocks):
            continue
        s = rank_fn(sub, i, ctx)
        if s is None or _exits(spec, sub, i) is None:      # no valid stop ⇒ not rankable
            continue
        scored.append((s, symbol, sub, i))
    scored.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for _s, symbol, sub, i in scored[:top_n]:
        sig = _signal(spec, symbol, sub, i, as_of)
        if sig is not None:
            out.append(sig)
    return out


def require_current(history: Sequence[Any], as_of: str) -> None:
    """Refuse a stale universe: the latest bar must be the decision date."""
    if not history or getattr(history[-1], "date", None) != as_of:
        last = getattr(history[-1], "date", None) if history else None
        raise RuleRefused(STALE_HISTORY, f"latest bar {last!r} is not the decision date {as_of!r}")


def verify_signal(spec, signal: Mapping) -> None:
    """Refuse a signal that was not produced by THIS spec under THIS semantics version."""
    if signal.get("strategy_id") != spec.strategy_id:
        raise RuleRefused(HASH_MISMATCH, "signal belongs to another strategy")
    if signal.get("strategy_hash") != spec.config_hash():
        raise RuleRefused(HASH_MISMATCH, "signal rules hash differs from the registered spec")
    if signal.get("semantics_version") != SEMANTICS_VERSION:
        raise RuleRefused(HASH_MISMATCH, "signal was produced under another semantics version")


def legacy_family_rules(family: str) -> dict:
    """Explicit rules that reproduce a RETIRED family adapter exactly (migration and tests only).

    Before P0 the paper runtime executed a hard-coded adapter chosen by family name and ignored the
    spec's rules. A spec that wants that behaviour must now state it as rules; this returns them.
    Unknown families get {} (the caller's own rules apply, or the spec is refused)."""
    table = {
        "breakout": dict(entry_rules=("require:breakout_pivot",), stop_rules=("structural_stop",),
                         exit_rules=("target_2r",)),
        "volatility_contraction": dict(entry_rules=("require:breakout_pivot",),
                                       stop_rules=("structural_stop",), exit_rules=("target_2r",)),
        "trend_following": dict(entry_rules=("require:trend_above_50dma", "require:breakout_pivot"),
                                stop_rules=("atr_stop",), exit_rules=("atr_target",)),
        "pullback": dict(entry_rules=("require:pullback_to_ema",), stop_rules=("pullback_low",),
                         exit_rules=("target_2r",)),
        "cross_sectional_momentum": dict(entry_rules=("require:universe_member",), stop_rules=("atr_stop",),
                                         exit_rules=("atr_target",)),
        "relative_strength": dict(entry_rules=("require:universe_member",), stop_rules=("atr_stop",),
                                  exit_rules=("atr_target",)),
        "sector_rotation": dict(entry_rules=("require:universe_member",), stop_rules=("atr_stop",),
                                exit_rules=("atr_target",)),
    }
    return dict(table.get(family, {}))
