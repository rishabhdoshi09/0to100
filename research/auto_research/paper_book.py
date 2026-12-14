"""Paper-only simulated ledger with durable risk/execution semantics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from math import fsum, isclose, isfinite
from typing import Callable
from research.intelligence.runtime.position_sizing import size_long_cash


@dataclass
class PaperPosition:
    strategy_id: str
    symbol: str
    entry_price: float
    stop_price: float
    target_price: float
    qty: int
    entry_date: str
    max_holding_days: int
    risk_amount: float
    requested_risk_pct: float = 0.0
    approved_risk_pct: float = 0.0
    bars_held: int = 0
    last_marked_session: str = ""
    decision_id: str = ""
    paper_intent_id: str = ""
    context_key: str = ""
    sector: str = ""
    # Breakeven trail (core.evaluation_spec): once a session's high reaches
    # entry * (1 + be_trigger_pct/100) the effective stop becomes the entry.
    # Kept apart from stop_price so the R unit (entry - initial stop) never
    # collapses. Positions restored from older books default to 0 = no trail:
    # they keep the rules they were opened under.
    be_trigger_pct: float = 0.0
    trail_stop: float = 0.0
    # Strategy-semantics provenance (P0 epoch). 0 = opened before P0 or by an engine that does not
    # execute strategy rules (e.g. the scanner ensemble); intelligence evidence ignores those.
    semantics_version: int = 0
    strategy_hash: str = ""

    @property
    def r_unit(self) -> float:
        return max(1e-9, self.entry_price - self.stop_price)

    @property
    def effective_stop(self) -> float:
        return max(float(self.stop_price), float(self.trail_stop or 0.0))

    def as_dict(self):
        return asdict(self)


@dataclass
class ClosedTrade:
    strategy_id: str
    symbol: str
    entry_price: float
    exit_price: float
    stop_price: float
    qty: int
    entry_date: str
    exit_date: str
    exit_reason: str
    realized_R: float
    pnl: float
    decision_id: str = ""
    paper_intent_id: str = ""
    context_key: str = ""
    semantics_version: int = 0
    strategy_hash: str = ""

    def as_dict(self):
        return asdict(self)


def _cost_model_name(model) -> str:
    if model is None:
        return ""
    module = str(getattr(model, "__module__", "") or "")
    name = str(getattr(model, "__name__", "") or "")
    if module == "research.auto_research.costs" and name == "india_cash_costs":
        return "india_cash_costs"
    return ""


def _accepts_dp(model) -> bool:
    """True when the cost model takes the fixed depository charge as ``dp_per_sell``."""
    import inspect
    try:
        return "dp_per_sell" in inspect.signature(model).parameters
    except (TypeError, ValueError):
        return False


def _resolve_cost_model(name: str):
    if not name:
        return None
    if name == "india_cash_costs":
        from research.auto_research.costs import india_cash_costs
        return india_cash_costs
    raise ValueError("unsupported paper cost model")


def _validated_risk_config(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("risk_config must be an object")
    risk = float(raw["risk_per_trade_pct"])
    pos = float(raw["max_position_pct"])
    total = float(raw["max_total_risk_pct"])
    maximum = int(raw["max_positions"])
    slip = float(raw["slippage_bps"])
    if not all(isfinite(v) for v in (risk, pos, total, slip)):
        raise ValueError("non-finite risk contract")
    if not (0 < risk <= 1 and 0 < pos <= 1 and 0 < total <= 1):
        raise ValueError("invalid risk fractions")
    if maximum <= 0 or slip < 0:
        raise ValueError("invalid execution contract")
    model_name = str(raw.get("cost_model") or "")
    model = _resolve_cost_model(model_name)
    return {
        "risk_per_trade_pct": risk,
        "max_position_pct": pos,
        "max_total_risk_pct": total,
        "max_positions": maximum,
        "slippage_bps": slip,
        "cost_model": model,
        "cost_model_name": model_name,
    }


class PaperBook:
    """Simulated long-only cash-equity book. No live-order dependency exists here."""

    def __init__(self, capital: float = 100_000.0, *, risk_per_trade_pct: float = 0.01,
                 max_position_pct: float = 0.10, max_total_risk_pct: float = 0.05,
                 max_positions: int = 5, slippage_bps: float = 0.0, cost_model=None):
        self.capital = float(capital)
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_pct = max_position_pct
        self.max_total_risk_pct = max_total_risk_pct
        self.max_positions = max_positions
        self.slippage_bps = float(slippage_bps)
        self.cost_model = cost_model
        self.open: dict[tuple, PaperPosition] = {}
        self.closed: list[ClosedTrade] = []
        self.pending_eod_audit: list[tuple[str, int]] = []
        self.realized_pnl = 0.0
        self.equity_curve: list[float] = [self.capital]
        self.refusals: list[tuple] = []

    def open_position(self, strategy_id: str, symbol: str, entry: float, stop: float,
                      target: float, date: str, max_holding_days: int, *,
                      risk_pct_of_capital: float | None = None,
                      quantity: int | None = None, decision_id: str = "",
                      paper_intent_id: str = "", context_key: str = "",
                      be_trigger_pct: float | None = None, semantics_version: int = 0,
                      strategy_hash: str = "") -> PaperPosition | None:
        key = (strategy_id, symbol)
        if key in self.open:
            self.refusals.append((symbol, "already open for this strategy")); return None
        if len(self.open) >= self.max_positions:
            self.refusals.append((symbol, "max open positions reached")); return None
        risk_capital = self.risk_capital()
        if risk_capital <= 0:
            self.refusals.append((symbol, "non-positive realized paper equity")); return None
        requested = self.risk_per_trade_pct * 100.0 if risk_pct_of_capital is None else risk_pct_of_capital
        sizing = size_long_cash(
            capital=risk_capital, entry=entry, stop=stop, requested_risk_pct=requested,
            max_risk_fraction=self.risk_per_trade_pct, max_position_fraction=self.max_position_pct,
            slippage_bps=self.slippage_bps, requested_quantity=quantity,
        )
        if not sizing.ok:
            self.refusals.append((symbol, _sizing_refusal(sizing.reason_code))); return None
        # Existing simulated purchases already commit cash. Repricing to
        # original capital after a drawdown can otherwise over-allocate it.
        committed_cash = sum(p.qty * p.entry_price for p in self.open.values())
        if not isfinite(committed_cash) or sizing.capital_amount > risk_capital - committed_cash + 1e-6:
            self.refusals.append((symbol, "insufficient uncommitted paper cash")); return None
        if self.open_risk() + sizing.risk_amount > risk_capital * self.max_total_risk_pct + 1e-6:
            self.refusals.append((symbol, "total open risk cap (5%) reached")); return None
        pos = PaperPosition(
            strategy_id=strategy_id, symbol=symbol, entry_price=sizing.effective_entry,
            stop_price=float(stop), target_price=float(target), qty=sizing.quantity,
            entry_date=date, max_holding_days=max_holding_days, risk_amount=sizing.risk_amount,
            requested_risk_pct=sizing.requested_risk_pct, approved_risk_pct=sizing.actual_risk_pct,
            decision_id=str(decision_id or ""), paper_intent_id=str(paper_intent_id or ""),
            context_key=str(context_key or ""),
            be_trigger_pct=float(_default_be_pct() if be_trigger_pct is None else be_trigger_pct),
            semantics_version=int(semantics_version or 0), strategy_hash=str(strategy_hash or ""),
        )
        self.open[key] = pos
        return pos

    def open_intent(self, intent, *, date: str) -> PaperPosition | None:
        q = int(getattr(intent, "required_quantity", 0) or 0)
        return self.open_position(
            intent.strategy_id, intent.symbol, float(intent.intended_entry), float(intent.stop_price),
            float(intent.target_price), date, int(intent.holding_horizon_days),
            risk_pct_of_capital=float(intent.intended_risk_pct), quantity=q if q > 0 else None,
            decision_id=str(getattr(intent, "decision_id", "") or ""),
            paper_intent_id=str(getattr(intent, "record_id", "") or ""),
            context_key=str(getattr(intent, "context_key", "") or ""),
        )

    def risk_capital(self) -> float:
        """The one rupee base for every paper risk fraction: realized equity.

        Do not give a profitable/losing book the same quantity as one that
        still has its opening balance, and do not assume unpriced open
        positions are cash. Unrealized marks are excluded until settled, so
        missing prices cannot increase the buying/risk budget. Anything that
        pre-sizes a quantity for this book must use this base, or the book
        refuses the quantity in a drawdown. Non-finite or non-positive → 0.
        """
        value = self.capital + self.realized_pnl
        if not isfinite(value) or value <= 0:
            return 0.0
        return float(value)

    def open_risk(self) -> float:
        return sum(p.qty * p.r_unit for p in self.open.values())

    def mark(self, bars: dict, date: str, *, allow_entry_session: bool = True,
             before_settle: Callable[[ClosedTrade], None] | None = None) -> list[ClosedTrade]:
        """Plan every mark/exit before mutating the paper book.

        A bad bar or transaction-cost feed cannot partly close one position,
        mark another session as completed, or poison realized equity.
        """
        session = str(date or "")[:10]
        if not session:
            return []
        self._dp_planned = set()             # DP is charged once per scrip per sell day (QT-09)

        # Pre-validate every bar that can affect the existing book, including
        # those of positions already marked for this session (equity uses them).
        checked_bars: dict[str, tuple] = {}
        for pos in self.open.values():
            bar = bars.get(pos.symbol)
            if bar is None or pos.symbol in checked_bars:
                continue
            try:
                if len(bar) >= 4:
                    op, high, low, close = map(float, bar[:4])
                else:
                    high, low, close = map(float, bar[:3])
                    op = None
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"invalid paper bar for {pos.symbol}") from exc
            values = (high, low, close) if op is None else (op, high, low, close)
            if not all(isfinite(x) and x > 0 for x in values):
                raise ValueError(f"nonfinite or nonpositive paper bar for {pos.symbol}")
            checked_bars[pos.symbol] = (op, high, low, close)

        planned_marks: list[tuple[PaperPosition, int, float]] = []
        planned_closes: list[tuple[tuple, ClosedTrade]] = []
        for key, pos in list(self.open.items()):
            if not allow_entry_session and str(pos.entry_date or "")[:10] >= session:
                continue
            last = str(pos.last_marked_session or "")[:10]
            if last and session <= last:
                # Already marked for this session or a later one: a session is
                # never applied twice, nor out of order after a newer one.
                continue
            bar = checked_bars.get(pos.symbol)
            if bar is None:
                continue
            op, high, low, close = bar
            next_bars_held = pos.bars_held + 1
            exit_price = exit_reason = None
            stop_level = pos.effective_stop
            trailed = stop_level > pos.stop_price
            if op is not None and op <= stop_level:
                exit_price, exit_reason = op, "GAP_BREAKEVEN" if trailed else "GAP_STOP"
            elif op is not None and op >= pos.target_price:
                exit_price, exit_reason = op, "GAP_TARGET"
            elif low <= stop_level:
                exit_price, exit_reason = stop_level, "BREAKEVEN_STOP" if trailed else "STOP"
            elif high >= pos.target_price:
                exit_price, exit_reason = pos.target_price, "TARGET"
            elif next_bars_held >= pos.max_holding_days:
                exit_price, exit_reason = close, "MAX_HOLD"

            if exit_price is not None:
                # Cost calculation can raise. Do not change ANY paper state
                # until every closing trade has been successfully priced.
                trade = self._build_closed_trade(
                    pos, exit_price, exit_reason, session,
                )
                planned_closes.append((key, trade))
            else:
                # Same order as core.evaluation_spec.simulate_trade: exits are
                # judged on the stop in force, then the trail arms for the
                # next session.
                new_trail = float(pos.trail_stop or 0.0)
                be = float(pos.be_trigger_pct or 0.0)
                if be > 0 and new_trail < pos.entry_price and high >= pos.entry_price * (1 + be / 100):
                    new_trail = float(pos.entry_price)
                planned_marks.append((pos, next_bars_held, new_trail))

        if before_settle is not None:
            for _, trade in planned_closes:
                before_settle(trade)

        for pos, held, trail in planned_marks:
            pos.last_marked_session = session
            pos.bars_held = held
            pos.trail_stop = trail
        for key, trade in planned_closes:
            self._settle_trade(key, trade)

        if planned_marks or planned_closes:
            self.equity_curve.append(self.equity(bars))
        return [trade for _, trade in planned_closes]

    def _build_closed_trade(
        self, pos: PaperPosition, exit_price: float, reason: str, date: str,
    ) -> ClosedTrade:
        exit_fill = float(exit_price) * (1.0 - self.slippage_bps / 1e4)
        gross = (exit_fill - pos.entry_price) * pos.qty
        cost = 0.0
        if self.cost_model is not None:
            # The depository charge is per scrip per SELL DAY for the account, not per position:
            # a second close of the same scrip on the same day (another strategy's slot, or a later
            # call that day) pays it once.  Derived from settled trades, so restore stays idempotent.
            day = str(date or "")[:10]
            charged = {(t.symbol, str(t.exit_date)[:10]) for t in self.closed} | getattr(self, "_dp_planned", set())
            dp_free = (pos.symbol, day) in charged and _accepts_dp(self.cost_model)
            try:
                cost = float(self.cost_model(pos.entry_price, exit_fill, pos.qty, dp_per_sell=0.0) if dp_free
                             else self.cost_model(pos.entry_price, exit_fill, pos.qty))
            except Exception as exc:
                raise RuntimeError("paper transaction cost model failed") from exc
            if not dp_free and _accepts_dp(self.cost_model):
                self._dp_planned = getattr(self, "_dp_planned", set()) | {(pos.symbol, day)}
        if not isfinite(cost) or cost < 0:
            raise ValueError("invalid paper transaction cost")
        pnl = gross - cost
        realized_R = pnl / (pos.qty * pos.r_unit)
        if not all(isfinite(x) for x in (exit_fill, gross, pnl, realized_R)):
            raise ValueError("nonfinite paper closeout economics")
        return ClosedTrade(
            strategy_id=pos.strategy_id, symbol=pos.symbol, entry_price=pos.entry_price,
            exit_price=exit_fill, stop_price=pos.stop_price, qty=pos.qty, entry_date=pos.entry_date,
            exit_date=date, exit_reason=reason, realized_R=realized_R, pnl=pnl,
            decision_id=pos.decision_id or "", paper_intent_id=pos.paper_intent_id or "",
            context_key=pos.context_key or "",
            semantics_version=int(getattr(pos, "semantics_version", 0) or 0),
            strategy_hash=str(getattr(pos, "strategy_hash", "") or ""),
        )

    def _settle_trade(self, key, trade: ClosedTrade) -> None:
        self.realized_pnl += trade.pnl
        self.closed.append(trade)
        del self.open[key]

    def _close(self, key, pos: PaperPosition, exit_price: float, reason: str, date: str) -> ClosedTrade:
        """Legacy direct close helper: never commit an unpriced fill."""
        trade = self._build_closed_trade(pos, exit_price, reason, date)
        self._settle_trade(key, trade)
        return trade

    def equity(self, bars: dict | None = None) -> float:
        eq = self.capital + self.realized_pnl
        if bars:
            for pos in self.open.values():
                bar = bars.get(pos.symbol)
                if bar is not None:
                    close = float(bar[3]) if len(bar) >= 4 else float(bar[2])
                    eq += (close - pos.entry_price) * pos.qty
        return eq

    def strategy_trades(self, strategy_id: str | None = None, spec=None) -> list:
        """Closed trades of `strategy_id`. With `spec`, only trades opened under the CURRENT
        strategy semantics and exactly these rules (spec.config_hash()): evidence earned by the
        retired family adapters, or by an earlier rule set, is not this strategy's evidence."""
        trades = [t for t in self.closed if strategy_id is None or t.strategy_id == strategy_id]
        if spec is None:
            return trades
        from research.strategy_studio.semantics import SEMANTICS_VERSION
        h = spec.config_hash()
        return [t for t in trades if int(getattr(t, "semantics_version", 0) or 0) == SEMANTICS_VERSION
                and str(getattr(t, "strategy_hash", "") or "") == h]

    def stats(self, strategy_id: str | None = None, spec=None) -> dict:
        trades = self.strategy_trades(strategy_id, spec)
        n = len(trades)
        wins = [t for t in trades if t.realized_R > 0]
        losses = [t for t in trades if t.realized_R <= 0]
        gross_win = sum(t.pnl for t in wins)
        gross_loss = -sum(t.pnl for t in losses)
        mean_r = sum(t.realized_R for t in trades) / n if n else 0.0
        pf = gross_win / gross_loss if gross_loss > 1e-9 else (float("inf") if gross_win else 0.0)
        return {"n_trades": n, "win_rate": round(len(wins) / n, 4) if n else 0.0,
                "expectancy_R": round(mean_r, 4), "profit_factor": round(pf, 3) if pf != float("inf") else None,
                "net_pnl": round(sum(t.pnl for t in trades), 2), "max_drawdown_pct": round(self._max_dd(), 4),
                "equity": round(self.equity(), 2),
                "open_positions": len([p for p in self.open.values() if strategy_id is None or p.strategy_id == strategy_id])}

    def r_stats(self, strategy_id: str | None = None, spec=None) -> dict:
        rs = [t.realized_R for t in self.strategy_trades(strategy_id, spec)]
        n = len(rs)
        if not n:
            return {"n": 0, "mean_R": 0.0, "stderr_R": 0.0, "lower_R": 0.0}
        mean = sum(rs) / n
        se = 0.0
        if n > 1:
            var = sum((r - mean) ** 2 for r in rs) / (n - 1)
            se = (var ** 0.5) / (n ** 0.5)
        return {"n": n, "mean_R": round(mean, 4), "stderr_R": round(se, 4), "lower_R": round(mean - se, 4)}

    def _max_dd(self) -> float:
        peak = self.equity_curve[0] if self.equity_curve else self.capital
        mdd = 0.0
        for value in self.equity_curve:
            peak = max(peak, value)
            if peak > 0:
                mdd = max(mdd, (peak - value) / peak)
        return mdd

    def _risk_config(self) -> dict:
        return {"risk_per_trade_pct": float(self.risk_per_trade_pct),
                "max_position_pct": float(self.max_position_pct),
                "max_total_risk_pct": float(self.max_total_risk_pct),
                "max_positions": int(self.max_positions), "slippage_bps": float(self.slippage_bps),
                "cost_model": _cost_model_name(self.cost_model)}

    def as_dict(self) -> dict:
        return {"capital": self.capital, "realized_pnl": round(self.realized_pnl, 2),
                "equity": round(self.equity(), 2), "n_closed": len(self.closed), "n_open": len(self.open),
                "stats": self.stats(), "equity_curve": [round(v, 2) for v in self.equity_curve[-120:]],
                "risk_config": self._risk_config()}

    def snapshot(self) -> dict:
        payload = {"capital": self.capital, "realized_pnl": self.realized_pnl,
                "equity_curve": self.equity_curve, "closed": [t.as_dict() for t in self.closed],
                "open": [p.as_dict() for p in self.open.values()], "risk_config": self._risk_config()}
        if self.pending_eod_audit:
            payload["pending_eod_audit"] = [list(item) for item in self.pending_eod_audit]
        return payload

    def restore(self, snap: dict, *, strict: bool = False) -> bool:
        """Restore atomically; strict production recovery must report invalid books.

        Legacy callers retain the non-throwing behavior, but can inspect the
        boolean result. Production restarts use strict=True so corrupt data
        never silently becomes an empty, tradeable paper book.
        """
        try:
            if not isinstance(snap, dict):
                raise ValueError("paper book snapshot must be an object")
            if strict and not {"capital", "realized_pnl", "equity_curve", "closed", "open"}.issubset(snap):
                raise ValueError("persisted paper book is incomplete")
            capital = float(snap.get("capital", self.capital))
            realized = float(snap.get("realized_pnl", 0.0))
            curve = list(snap.get("equity_curve", [capital])) or [capital]
            if not all(isfinite(x) for x in (capital, realized)) or capital <= 0:
                raise ValueError("invalid persisted paper capital")
            if not all(isfinite(float(value)) for value in curve):
                raise ValueError("non-finite paper equity curve")
            closed = [ClosedTrade(**t) for t in snap.get("closed", [])]
            audit = []
            seen_indices = set()
            for session, index in snap.get("pending_eod_audit", []):
                if (type(index) is not int or index < 0 or index >= len(closed) or index in seen_indices
                        or date.fromisoformat(session).isoformat() != session
                        or session < closed[index].exit_date[:10]):
                    raise ValueError("invalid paper audit projection cursor")
                audit.append((session, index))
                seen_indices.add(index)
            if strict:
                for trade in closed:
                    prices = (trade.entry_price, trade.stop_price, trade.exit_price)
                    values = (*prices, trade.pnl, trade.realized_R)
                    if (
                        type(trade.qty) is not int or trade.qty <= 0
                        or any(type(value) not in (int, float) or not isfinite(value) for value in values)
                        or not 0 < trade.stop_price < trade.entry_price
                        or trade.exit_price <= 0
                    ):
                        raise ValueError("invalid restored paper closeout")
                # The book carries a complete close history. A half-paise
                # tolerance admits float roundoff without inventing cash.
                if not isclose(realized, fsum(t.pnl for t in closed), rel_tol=0, abs_tol=0.005):
                    raise ValueError("persisted realized P&L disagrees with closed trades")
            opened = {}
            for raw in snap.get("open", []):
                pos = PaperPosition(**raw)
                if strict:
                    quantities = (pos.qty, pos.max_holding_days)
                    prices = (pos.entry_price, pos.stop_price, pos.target_price, pos.risk_amount)
                    if (
                        not isinstance(pos.strategy_id, str) or not pos.strategy_id
                        or not isinstance(pos.symbol, str) or not pos.symbol
                        or any(type(v) is not int or v <= 0 for v in quantities)
                        or any(type(v) not in (int, float) or not isfinite(v) for v in prices)
                        or not 0 < pos.stop_price < pos.entry_price < pos.target_price
                        or pos.risk_amount < 0
                        or type(pos.trail_stop) not in (int, float) or not isfinite(pos.trail_stop)
                        or not 0 <= pos.trail_stop <= pos.entry_price
                        or type(pos.be_trigger_pct) not in (int, float) or not isfinite(pos.be_trigger_pct)
                        or pos.be_trigger_pct < 0
                    ):
                        raise ValueError("invalid restored paper position risk or quantity")
                key = (pos.strategy_id, pos.symbol)
                if key in opened:
                    raise ValueError("duplicate open paper position identity")
                opened[key] = pos
            risk = _validated_risk_config(snap["risk_config"]) if "risk_config" in snap else None
        except Exception as exc:
            if strict:
                raise ValueError("invalid persisted paper book") from exc
            return False
        self.capital = capital
        self.realized_pnl = realized
        self.equity_curve = curve
        self.closed = closed
        self.pending_eod_audit = audit
        self.open = opened
        if risk is not None:
            self.risk_per_trade_pct = risk["risk_per_trade_pct"]
            self.max_position_pct = risk["max_position_pct"]
            self.max_total_risk_pct = risk["max_total_risk_pct"]
            self.max_positions = risk["max_positions"]
            self.slippage_bps = risk["slippage_bps"]
            self.cost_model = risk["cost_model"]
        return True


def _default_be_pct() -> float:
    from core.evaluation_spec import BREAKEVEN_TRIGGER_PCT
    return float(BREAKEVEN_TRIGGER_PCT)


def _sizing_refusal(reason_code: str) -> str:
    return {"INVALID_ENTRY_STOP": "invalid entry/stop (need entry>stop>0)",
            "NON_POSITIVE_RISK": "approved risk percentage must be positive",
            "RISK_BUDGET_TOO_SMALL": "risk unit too wide for approved sizing",
            "POSITION_CAP_TOO_SMALL": "price too high for 10% cap",
            "INVALID_REQUESTED_QUANTITY": "invalid target portfolio quantity",
            "NON_POSITIVE_QUANTITY": "target portfolio quantity must be positive",
            "QUANTITY_EXCEEDS_APPROVED_LIMIT": "target portfolio quantity exceeds house limits",
            "INVALID_NUMERIC_INPUT": "invalid approved risk percentage",
            "NON_FINITE_INPUT": "invalid approved risk percentage"}.get(reason_code, f"position sizing refused: {reason_code}")
