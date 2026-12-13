"""
🧾 Independent evidence verifier (P0 gap 1): no evaluation becomes evidence until it is recomputed.

Takes a ``CanonicalEvaluation`` and the same point-in-time provider and re-derives it from raw bars
WITHOUT the evaluator's state: its own date-based truncation (bisect on dates, not the evaluator's
index map), its own universe membership (a bar ON the date), its own trade arithmetic. It checks:

1. provenance: spec hash, semantics version, registered split + split hash, evaluator version;
2. split discipline: every signal, entry and exit inside the split; nothing on/after the holdout;
3. completeness: the signals recomputed for every evaluated session equal the logged signals
   (a dropped, invented or altered signal is a mismatch), and every TAKEN signal has a trade;
4. trades: entry filled at the logged signal (slippage within tolerance), stop as signalled, exit
   price inside the exit bar's traded range (or its open for a gap exit), exit after entry, net R
   not above gross R (costs cannot be negative), gross R recomputed from prices;
5. the report: trade count, symbol count and mean net/gross R recomputed from the ledger.

Any mismatch ⇒ ``ok=False`` and the caller must treat the evaluation as invalid.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from research.strategy_studio import semantics as SEM
from research.auto_research import canonical_evaluator as CE

_TOL = 1e-6


@dataclass
class VerificationReport:
    ok: bool
    checked_sessions: int = 0
    checked_signals: int = 0
    checked_trades: int = 0
    mismatches: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "checked_sessions": self.checked_sessions,
                "checked_signals": self.checked_signals, "checked_trades": self.checked_trades,
                "mismatches": list(self.mismatches[:50]), "n_mismatches": len(self.mismatches)}


def _through(bars: list, dates: list, d: str):
    k = bisect_right(dates, d)
    if k == 0 or dates[k - 1] != d:
        return None                                 # not trading on d
    return bars[:k]


def verify(spec, evaluation, provider, *, slippage_bps: float = 3.0) -> VerificationReport:
    out = VerificationReport(ok=False)
    bad = out.mismatches
    ev = evaluation
    # 1 ── provenance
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
    start, end = CE.split_bounds(ev.split)
    if bad:
        return out
    # 2/3 ── recompute every evaluated session's signals from raw bars
    raw = {}
    for sym in CE.provider_symbols(provider):
        bars = list(provider.bars(sym, end) or [])
        if bars:
            raw[sym] = (bars, [b.date for b in bars])
    try:
        bench = list(provider.benchmark(end) or [])
    except Exception:
        bench = []
    bdates = [b.date for b in bench]
    logged = {}
    for s in ev.signals:
        logged[(s["date"], s["symbol"])] = s
        if not ((start is None or s["date"] >= start) and s["date"] <= end):
            bad.append(f"signal {s['symbol']}@{s['date']} outside split {ev.split}")
        if s["date"] >= CE.HOLDOUT_START:
            bad.append(f"signal {s['symbol']}@{s['date']} inside the protected holdout")
        if s.get("strategy_hash") != spec.config_hash() or s.get("semantics_version") != SEM.SEMANTICS_VERSION:
            bad.append(f"signal {s['symbol']}@{s['date']} carries another hash/semantics")
    recomputed = set()
    for d in ev.sessions:
        if not ((start is None or d >= start) and d <= end) or d >= CE.HOLDOUT_START:
            bad.append(f"session {d} outside split {ev.split}")
            continue
        uni = {}
        for sym, (bars, dates) in raw.items():
            sub = _through(bars, dates, d)
            if sub is not None:
                uni[sym] = sub
        bsub = _through(bench, bdates, d) if bench else None
        try:
            sigs = SEM.evaluate_universe(spec, d, uni, bsub)
        except SEM.RuleRefused as exc:
            bad.append(f"recomputation refused on {d}: {exc}")
            continue
        for sig in sigs:
            key = (d, sig["symbol"])
            recomputed.add(key)
            row = logged.get(key)
            if row is None:
                bad.append(f"signal {sig['symbol']}@{d} fired but is missing from the ledger")
                continue
            for f in ("entry", "stop", "target"):
                if abs(float(row[f]) - float(sig[f])) > _TOL * max(1.0, abs(float(sig[f]))):
                    bad.append(f"signal {sig['symbol']}@{d} {f} {row[f]} != recomputed {sig[f]}")
        out.checked_sessions += 1
    for key in logged:
        if key not in recomputed:
            bad.append(f"ledger signal {key[1]}@{key[0]} is not produced by the spec's rules")
    out.checked_signals = len(logged)
    # 4 ── trades
    taken = {k: v for k, v in logged.items() if v.get("status") == "TAKEN"}
    seen_trades = set()
    slip = 1.0 + slippage_bps / 10_000.0
    for t in ev.trades:
        key = (t["signal_date"], t["symbol"])
        seen_trades.add(key)
        sig = taken.get(key)
        where = f"trade {t['symbol']}@{t['signal_date']}"
        if sig is None:
            bad.append(f"{where} has no TAKEN signal")
            continue
        if t.get("strategy_hash") != spec.config_hash() or t.get("semantics_version") != SEM.SEMANTICS_VERSION:
            bad.append(f"{where} carries another hash/semantics")
        if not (t["signal_date"] < t["exit_date"] <= end) or t["exit_date"] >= CE.HOLDOUT_START:
            bad.append(f"{where} exit {t['exit_date']} outside the split or before entry")
        e0 = float(sig["entry"])
        if not (e0 - _TOL <= float(t["entry_price"]) <= e0 * slip + _TOL):
            bad.append(f"{where} entry {t['entry_price']} not the signal fill {e0}")
        if abs(float(t["stop"]) - float(sig["stop"])) > _TOL:
            bad.append(f"{where} stop {t['stop']} != signalled {sig['stop']}")
        bars, dates = raw.get(t["symbol"], ([], []))
        sub = _through(bars, dates, t["exit_date"])
        if sub is None:
            bad.append(f"{where} exits on {t['exit_date']} with no bar that day")
        else:
            b = sub[-1]
            lo, hi = float(b.low) / slip - _TOL, float(b.high) * slip + _TOL
            px = float(t["exit_price"])
            if t["exit_reason"] != "SPLIT_END" and not (lo <= px <= hi):
                bad.append(f"{where} exit {px} outside the bar's range [{b.low}, {b.high}]")
        r_unit = float(t["entry_price"]) - float(t["stop"])
        if r_unit <= 0:
            bad.append(f"{where} has a non-positive risk unit")
        else:
            gross = (float(t["exit_price"]) - float(t["entry_price"])) / r_unit
            if abs(gross - float(t["gross_R"])) > 1e-4:
                bad.append(f"{where} gross R {t['gross_R']} != recomputed {gross:.6f}")
        if float(t["net_R"]) > float(t["gross_R"]) + 1e-6:
            bad.append(f"{where} net R above gross R (negative costs)")
    for key in taken:
        if key not in seen_trades:
            bad.append(f"TAKEN signal {key[1]}@{key[0]} has no closed trade")
    out.checked_trades = len(ev.trades)
    # 5 ── report aggregates
    rep, n = ev.report, len(ev.trades)
    if rep.n_trades != n:
        bad.append(f"report n_trades {rep.n_trades} != ledger {n}")
    if n:
        net = sum(float(t["net_R"]) for t in ev.trades) / n
        gross = sum(float(t["gross_R"]) for t in ev.trades) / n
        if abs(rep.net_expectancy_R - net) > 1e-4 or abs(rep.gross_expectancy_R - gross) > 1e-4:
            bad.append("report expectancy differs from the ledger")
        if rep.n_symbols != len({t["symbol"] for t in ev.trades}):
            bad.append("report symbol count differs from the ledger")
    out.ok = not bad
    return out
