"""
🧾 Independent evidence verifier (P0): no evaluation becomes evidence until it is REPLAYED.

The verifier does not trust the evaluator's ledger, its session list or its book. From the raw
point-in-time bars it rebuilds the whole run with its OWN implementation and then diffs the result
against the evaluation field by field:

1. provenance: spec hash, semantics version, registered split, split + execution definitions;
2. the eligible session universe: every split session past warm-up whose holding period fits inside
   the split (an omitted session - e.g. a losing day dropped - is a mismatch);
3. signals: the spec's rules re-evaluated on every eligible session from its own truncation of raw bars;
4. execution: an independent book - entry fill with slippage, sizing under the 1% risk and 10% name
   caps on realized equity, refusals (already open, position count, cash, total open risk), exits from
   the next session (gap stop / gap target / stop / target / max hold, breakeven trail), exit slippage,
   and a SPLIT_END close for a position left open by missing bars;
5. transaction costs: its own statutory schedule (STT, exchange, SEBI, IPFT, stamp, GST, DP once per
   scrip per sell day);
6. every decision-critical metric of the report, recomputed from the replay (count, symbols, gross and
   net expectancy, cost drag, date-clustered p-value, drawdown from the replayed equity curve, turnover,
   concentration, worst month, one-period dependence, verdict).

Signals, trades and refusals are compared as MULTISETS, so a duplicated trade is a mismatch too.
Any mismatch => ok=False, and the caller must treat the evaluation as invalid.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

from research.strategy_studio import semantics as SEM
from research.auto_research import canonical_evaluator as CE

_PX = 1e-6          # price tolerance (relative to 1)
_RUPEE = 0.011      # rupee tolerance on costs / pnl (costs are rounded to the paisa)
_R = 1e-5           # tolerance on R values
_MAX_MISMATCHES = 200

# ── the verifier's own statutory cost schedule (NSE equity delivery, zero brokerage) ──────────
# Independent of research/auto_research/costs.py by construction: if the two ever disagree, every
# evaluation fails verification until the difference is reviewed. Source: zerodha.com/charges (29 Nov 2026).
_STT, _EXCH, _SEBI, _IPFT, _STAMP_BUY, _GST, _DP = 0.001, 0.0000307, 0.000001, 0.000000001, 0.00015, 0.18, 15.34


def _round_trip_cost(entry: float, exit_: float, qty: int, *, dp: bool) -> float:
    if qty <= 0 or entry <= 0 or exit_ <= 0:
        return 0.0
    buy, sell = entry * qty, exit_ * qty
    fees = lambda v: (_EXCH + _SEBI + _IPFT) * v * (1 + _GST)
    total = (_STT * buy + _STAMP_BUY * buy + fees(buy)) + (_STT * sell + fees(sell) + (_DP if dp else 0.0))
    return round(total, 2)


@dataclass
class VerificationReport:
    ok: bool
    checked_sessions: int = 0
    checked_signals: int = 0
    checked_trades: int = 0
    replayed_trades: int = 0
    mismatches: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "checked_sessions": self.checked_sessions,
                "checked_signals": self.checked_signals, "checked_trades": self.checked_trades,
                "replayed_trades": self.replayed_trades, "mismatches": list(self.mismatches[:50]),
                "n_mismatches": len(self.mismatches)}


def _through(bars: list, dates: list, d: str):
    k = bisect_right(dates, d)
    if k == 0 or dates[k - 1] != d:
        return None
    return bars[:k]


# ── the verifier's own book ──────────────────────────────────────────────────────────────────

@dataclass
class _Pos:
    symbol: str
    entry: float          # effective (slipped) fill
    stop: float
    target: float
    qty: int
    entry_date: str
    hold: int
    held: int = 0
    trail: float = 0.0

    @property
    def r_unit(self) -> float:
        return max(1e-9, self.entry - self.stop)


class _Replay:
    def __init__(self, ex: dict, be_pct: float):
        self.ex = ex
        self.be = be_pct
        self.slip = float(ex["slippage_bps"]) / 10_000.0
        self.capital = float(ex["capital"])
        self.realized = 0.0
        self.open: dict[str, _Pos] = {}
        self.closed: list[dict] = []
        self.curve = [self.capital]

    def risk_capital(self) -> float:
        v = self.capital + self.realized
        return v if math.isfinite(v) and v > 0 else 0.0

    def try_open(self, sig: dict, d: str, hold: int) -> str | None:
        """None when opened, else the refusal reason (same reasons the paper book records)."""
        sym = sig["symbol"]
        if sym in self.open:
            return "already open for this strategy"
        if len(self.open) >= int(self.ex["max_positions"]):
            return "max open positions reached"
        cap = self.risk_capital()
        if cap <= 0:
            return "non-positive realized paper equity"
        entry, stop = float(sig["entry"]), float(sig["stop"])
        if not (entry > stop > 0):
            return "invalid entry/stop (need entry>stop>0)"
        eff = entry * (1 + self.slip)
        rps = eff - stop
        if rps <= 0:
            return "position sizing refused: INVALID_EFFECTIVE_RISK"
        risk_pct = float(self.ex["risk_per_trade_pct"])
        q_risk = math.floor(cap * risk_pct / rps)
        q_cap = math.floor(cap * float(self.ex["max_position_pct"]) / eff)
        if q_risk <= 0:
            return "risk unit too wide for approved sizing"
        if q_cap <= 0:
            return "price too high for 10% cap"
        qty = min(q_risk, q_cap)
        committed = sum(p.qty * p.entry for p in self.open.values())
        if qty * eff > cap - committed + 1e-6:
            return "insufficient uncommitted paper cash"
        open_risk = sum(p.qty * p.r_unit for p in self.open.values())
        if open_risk + qty * rps > cap * float(self.ex["max_total_risk_pct"]) + 1e-6:
            return "total open risk cap (5%) reached"
        self.open[sym] = _Pos(sym, eff, stop, float(sig["target"]), qty, d, hold)
        return None

    def _close(self, p: _Pos, price: float, reason: str, d: str, dp_used: set):
        fill = price * (1 - self.slip)
        dp = (p.symbol, d) not in dp_used and not any(t["symbol"] == p.symbol and t["exit_date"] == d
                                                      for t in self.closed)
        cost = _round_trip_cost(p.entry, fill, p.qty, dp=dp)
        dp_used.add((p.symbol, d))
        gross = (fill - p.entry) * p.qty
        pnl = gross - cost
        return {"symbol": p.symbol, "signal_date": p.entry_date, "entry_price": p.entry, "stop": p.stop,
                "exit_date": d, "exit_price": fill, "exit_reason": reason, "qty": p.qty, "cost": cost,
                "pnl": pnl, "net_R": pnl / (p.qty * p.r_unit), "gross_R": (fill - p.entry) / p.r_unit}

    def mark(self, bars: dict, d: str):
        """bars: symbol -> (open, high, low, close) for this session."""
        closes, marked, dp_used = [], False, set()
        for sym, p in list(self.open.items()):
            b = bars.get(sym)
            if b is None:
                continue
            op, hi, lo, cl = b
            stop_lvl = max(p.stop, p.trail)
            trailed = stop_lvl > p.stop
            nxt = p.held + 1
            if op <= stop_lvl:
                ex = (op, "GAP_BREAKEVEN" if trailed else "GAP_STOP")
            elif op >= p.target:
                ex = (op, "GAP_TARGET")
            elif lo <= stop_lvl:
                ex = (stop_lvl, "BREAKEVEN_STOP" if trailed else "STOP")
            elif hi >= p.target:
                ex = (p.target, "TARGET")
            elif nxt >= p.hold:
                ex = (cl, "MAX_HOLD")
            else:
                ex = None
            if ex is not None:
                closes.append((sym, self._close(p, ex[0], ex[1], d, dp_used)))
            else:
                marked = True
                p.held = nxt
                if self.be > 0 and p.trail < p.entry and hi >= p.entry * (1 + self.be / 100):
                    p.trail = p.entry
        for sym, t in closes:
            self.realized += t["pnl"]
            self.closed.append(t)
            del self.open[sym]
        if marked or closes:
            eq = self.capital + self.realized
            for sym, p in self.open.items():
                if sym in bars:
                    eq += (bars[sym][3] - p.entry) * p.qty
            self.curve.append(eq)

    def max_drawdown(self) -> float:
        peak, mdd = self.curve[0], 0.0
        for v in self.curve:
            peak = max(peak, v)
            if peak > 0:
                mdd = max(mdd, (peak - v) / peak)
        return mdd


def _metrics(trades: list, sessions: int, max_dd: float, min_trades: int = 30) -> dict:
    """The report's decision-critical numbers, recomputed from the replay (own code)."""
    n = len(trades)
    if n == 0:
        return {"n_trades": 0, "verdict": "INCONCLUSIVE"}
    net = [t["net_R"] for t in trades]
    gross = [t["gross_R"] for t in trades]
    m_net, m_gross = sum(net) / n, sum(gross) / n
    per_sym = Counter(t["symbol"] for t in trades)
    month: dict = {}
    day: dict = {}
    for t in trades:
        month[t["signal_date"][:7]] = month.get(t["signal_date"][:7], 0.0) + t["net_R"]
        day.setdefault(t["signal_date"], []).append(t["net_R"])
    xs = [sum(v) / len(v) for v in day.values()]
    k = len(xs)
    if k < 2:
        p = 1.0
    else:
        mu = sum(xs) / k
        var = sum((x - mu) ** 2 for x in xs) / (k - 1)
        p = (0.0 if mu > 0 else 1.0) if var <= 0 else 0.5 * math.erfc((mu / math.sqrt(var / k)) / math.sqrt(2))
    verdict = "INCONCLUSIVE" if n < min_trades else ("PASS" if m_net > 0 and p < 0.05 else "FAIL")
    return {"n_trades": n, "n_symbols": len(per_sym), "net_expectancy_R": m_net,
            "gross_expectancy_R": m_gross, "cost_drag_R": m_gross - m_net, "p_value": p,
            "max_drawdown": max_dd, "turnover": n / max(1, sessions),
            "max_symbol_share": max(per_sym.values()) / n,
            "worst_period": min(month.items(), key=lambda kv: kv[1])[0],
            "depends_on_one_period": m_net > 0 and (sum(net) - max(month.values())) <= 0,
            "depends_on_few_trades": n < min_trades, "verdict": verdict}


def _eligible_sessions(dates: list, start, end, warm: int, hold: int) -> list:
    """The split's decision sessions by the evaluator's registered contract, derived here."""
    in_split = [d for d in dates if (start is None or d >= start) and d <= end]
    first_ok = dates[warm] if len(dates) > warm else None
    if first_ok is None:
        return []
    out = []
    for k, d in enumerate(in_split):
        if d >= first_ok and len(in_split) - 1 - k >= hold + 1:
            out.append(d)
    return out


def _diff_multiset(kind: str, got: list, want: list, key, fields: dict, bad: list):
    """Compare two lists of dicts as multisets keyed by `key`; `fields` maps name -> tolerance."""
    g, w = Counter(key(x) for x in got), Counter(key(x) for x in want)
    for k in sorted(set(g) | set(w)):
        if g[k] != w[k]:
            bad.append(f"{kind} {k}: ledger has {g[k]}, replay has {w[k]}")
    wmap = {key(x): x for x in want}
    for x in got:
        y = wmap.get(key(x))
        if y is None:
            continue
        for f, tol in fields.items():
            a, b = x.get(f), y.get(f)
            if tol is None:
                if a != b:
                    bad.append(f"{kind} {key(x)} {f}: ledger {a!r} != replay {b!r}")
                continue
            absolute = isinstance(tol, tuple)            # ("abs", rupees) for money fields
            limit = tol[1] if absolute else tol * max(1.0, abs(float(b))) if b is not None else 0
            if a is None or b is None or abs(float(a) - float(b)) > limit:
                bad.append(f"{kind} {key(x)} {f}: ledger {a} != replay {b}")


def verify(spec, evaluation, provider) -> VerificationReport:
    out = VerificationReport(ok=False)
    bad = out.mismatches
    ev = evaluation
    # 1 ── provenance and registered definitions
    if ev.refusal:
        bad.append(f"evaluation was refused: {ev.refusal}")
    if ev.strategy_id != spec.strategy_id or ev.strategy_hash != spec.config_hash():
        bad.append("evaluation belongs to another spec or rule set")
    if ev.semantics_version != SEM.SEMANTICS_VERSION:
        bad.append("evaluation produced under another semantics version")
    if ev.splits_hash != CE.splits_hash():
        bad.append("evaluation used unregistered split definitions")
    if ev.split not in CE.SPLITS:
        bad.append(f"split {ev.split!r} is not an evaluable registered split")
        return out
    if dict(ev.execution or {}) != dict(CE.EXECUTION):
        bad.append("evaluation used an unregistered execution configuration")
    if bad:
        return out
    start, end = CE.split_bounds(ev.split)
    from core.evaluation_spec import BREAKEVEN_TRIGGER_PCT
    hold = int(getattr(spec, "max_holding_days", 10) or 10)

    # 2 ── raw data, own truncation, own session universe
    raw = {}
    dates_all = set()
    for sym in CE.provider_symbols(provider):
        bars = list(provider.bars(sym, end) or [])
        if bars:
            raw[sym] = (bars, [b.date for b in bars])
            dates_all.update(b.date for b in bars)
    try:
        bench = list(provider.benchmark(end) or [])
    except Exception:
        bench = []
    bdates = [b.date for b in bench]
    dates = sorted(d for d in dates_all if d <= end)
    sessions = _eligible_sessions(dates, start, end, SEM.required_history(spec), hold)
    if list(ev.sessions) != sessions:
        missing = sorted(set(sessions) - set(ev.sessions))
        extra = sorted(set(ev.sessions) - set(sessions))
        bad.append(f"session universe differs: {len(missing)} eligible sessions missing from the ledger "
                   f"(first {missing[:3]}), {len(extra)} not eligible (first {extra[:3]})")
    out.checked_sessions = len(sessions)
    for d in ev.sessions:
        if d >= CE.HOLDOUT_START:
            bad.append(f"session {d} inside the protected holdout")

    # 3+4+5 ── replay: signals, book, exits, costs
    book = _Replay(CE.EXECUTION, float(BREAKEVEN_TRIGGER_PCT))
    want_signals = []
    in_split = [d for d in dates if (start is None or d >= start) and d <= end]
    eligible = set(sessions)
    for d in in_split:
        bars_today = {}
        for sym in list(book.open):
            sub = _through(*raw[sym], d) if sym in raw else None
            if sub is not None:
                b = sub[-1]
                bars_today[sym] = (float(b.open), float(b.high), float(b.low), float(b.close))
        if bars_today:
            book.mark(bars_today, d)
        if d not in eligible:
            continue
        uni = {}
        for sym, (bars, ds) in raw.items():
            sub = _through(bars, ds, d)
            if sub is not None:
                uni[sym] = sub
        bsub = _through(bench, bdates, d) if bench else None
        try:
            sigs = SEM.evaluate_universe(spec, d, uni, bsub)
        except SEM.RuleRefused as exc:
            bad.append(f"replay refused on {d}: {exc}")
            break
        for n_sig, sig in enumerate(sigs):
            if n_sig >= int(CE.EXECUTION["max_new_entries_per_session"]):
                want_signals.append({"date": d, "symbol": sig["symbol"], "entry": sig["entry"], "stop": sig["stop"],
                                     "target": sig["target"], "status": "REFUSED", "reason": CE.PER_SESSION_REFUSAL})
                continue
            reason = book.try_open(sig, d, int(sig.get("max_hold", hold)))
            want_signals.append({"date": d, "symbol": sig["symbol"], "entry": sig["entry"], "stop": sig["stop"],
                                 "target": sig["target"], "status": "TAKEN" if reason is None else "REFUSED",
                                 "reason": reason})
    last = in_split[-1] if in_split else end
    for sym, p in list(book.open.items()):
        sub = [b for b in raw[sym][0] if b.date <= last]
        if sub:
            t = book._close(p, float(sub[-1].close), "SPLIT_END", sub[-1].date, set())
            book.realized += t["pnl"]
            book.closed.append(t)
            del book.open[sym]
    want_trades = book.closed
    out.replayed_trades = len(want_trades)

    # compare (multisets: duplicates and omissions both show)
    sig_key = lambda x: (x["date"], x["symbol"])
    _diff_multiset("signal", list(ev.signals), want_signals, sig_key,
                   {"entry": _PX, "stop": _PX, "target": _PX, "status": None, "reason": None}, bad)
    trade_key = lambda x: (x["signal_date"], x["symbol"])
    _diff_multiset("trade", list(ev.trades), want_trades, trade_key,
                   {"exit_date": None, "exit_reason": None, "qty": None, "entry_price": _PX,
                    "exit_price": _PX, "cost": ("abs", _RUPEE), "pnl": ("abs", _RUPEE), "net_R": _R,
                    "gross_R": _R},
                   bad)
    for t in ev.trades:
        if t.get("strategy_hash") != spec.config_hash() or t.get("semantics_version") != SEM.SEMANTICS_VERSION:
            bad.append(f"trade {trade_key(t)} carries another hash/semantics")
        if t.get("exit_date", "") >= CE.HOLDOUT_START:
            bad.append(f"trade {trade_key(t)} exits inside the protected holdout")
    for x in ev.signals:
        if x.get("strategy_hash") != spec.config_hash() or x.get("semantics_version") != SEM.SEMANTICS_VERSION:
            bad.append(f"signal {sig_key(x)} carries another hash/semantics")
    out.checked_signals = len(ev.signals)
    out.checked_trades = len(ev.trades)

    # 6 ── every decision-critical metric, from the replay
    want = _metrics(want_trades, len(sessions), book.max_drawdown())
    rep = ev.report
    for f, v in want.items():
        got = getattr(rep, f, None)
        if isinstance(v, (bool, str)) or v is None:
            if got != v:
                bad.append(f"report {f}: {got!r} != replay {v!r}")
        elif got is None or abs(float(got) - float(v)) > 1e-4 * max(1.0, abs(float(v))):
            bad.append(f"report {f}: {got} != replay {v}")
    del bad[_MAX_MISMATCHES:]
    out.ok = not bad
    return out
