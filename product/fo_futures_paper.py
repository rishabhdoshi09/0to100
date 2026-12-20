"""Index-futures paper book (Nifty and Bank Nifty only). Paper accounting; it cannot reach a broker order API.

Owner decision, 18 Dec 2026 (initial paper testing):
- required margin per underlying at most 10% of capital; notional per underlying at most 25%; gross F&O notional
  (index futures plus the underlying notional of open paper options) at most 50%;
- planned risk at most 1% a trade and the shared 5% open-risk ceiling, unchanged. Planned risk includes a gap
  allowance (QT_FUT_GAP_PCT of the entry price) on top of the stop distance;
- margin comes from the broker's margin calculator for the actual contract and quantity. If it cannot be read,
  the trade is recorded as a SHADOW SIMULATION only (no capital, no exploration slot) on a declared 13% of
  notional, labelled as an assumption;
- new margin must fit in available cash (capital less capital deployed elsewhere, futures margin in use and
  open mark-to-market losses). Open positions are marked every cycle; a margin increase past the 10% cap squares
  the position off.
Admission also needs an executable quote: a live bid and ask, a tight spread and traded volume.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

INDEX_UNDERLYINGS = ("NIFTY", "BANKNIFTY")
LONG, SHORT = "LONG", "SHORT"
MAX_SPREAD_PCT = 0.05
MIN_VOLUME_LOTS = 500
RISK_PCT = 1.0
OPEN_RISK_PCT = 5.0
NAME_MARGIN_PCT = 10.0
NAME_NOTIONAL_PCT = 25.0
GROSS_FNO_NOTIONAL_PCT = 50.0
DEFAULT_GAP_PCT = 0.5
SIMULATION_MARGIN_RATE = 0.13
MARGIN_BROKER = "BROKER_MARGIN_CALCULATOR"
MARGIN_ASSUMED = "SIMULATION_ASSUMPTION_13PCT_OF_NOTIONAL"
PAPER, SHADOW_SIM = "EXPLORATION", "SHADOW"
COST_SCHEDULE = "ZERODHA_NSE_FUTURES_2024_10"
BROKERAGE_RATE, BROKERAGE_CAP = 0.0003, 20.0
STT_SELL, TXN, SEBI, STAMP_BUY, GST = 0.0002, 0.0000173, 0.000001, 0.00002, 0.18


def book_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "product" / "fo_futures_paper.json"


def gap_pct() -> float:
    try:
        value = float(os.environ.get("QT_FUT_GAP_PCT", ""))
        return value if 0.0 <= value <= 10.0 else DEFAULT_GAP_PCT
    except ValueError:
        return DEFAULT_GAP_PCT


def broker_margin(client: Any, symbol: str, side: str, quantity: int) -> float | None:
    """Required margin in rupees from the broker's calculator, or None when it cannot be verified."""
    try:
        rows = client.order_margins([{
            "exchange": "NFO", "tradingsymbol": symbol, "transaction_type": "BUY" if side == LONG else "SELL",
            "variety": "regular", "product": "NRML", "order_type": "MARKET", "quantity": int(quantity)}])
        total = float(rows[0]["total"])
        return total if math.isfinite(total) and total > 0 else None
    except Exception:
        return None


def futures_costs(buy_value: float, sell_value: float) -> float:
    """Round-trip charges in rupees for one buy and one sell."""
    brokerage = min(BROKERAGE_CAP, buy_value * BROKERAGE_RATE) + min(BROKERAGE_CAP, sell_value * BROKERAGE_RATE)
    txn = (buy_value + sell_value) * TXN
    sebi = (buy_value + sell_value) * SEBI
    return round(brokerage + sell_value * STT_SELL + txn + sebi + buy_value * STAMP_BUY + (brokerage + txn + sebi) * GST, 2)


def _f(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def executable_quote(quote: Mapping[str, Any] | None, lot_size: int) -> tuple[dict[str, float] | None, str]:
    """(bid, ask) from the top of the book, or the reason there is none."""
    depth = (quote or {}).get("depth") if isinstance(quote, Mapping) else None
    try:
        bid = _f(depth["buy"][0]["price"])
        ask = _f(depth["sell"][0]["price"])
    except (TypeError, KeyError, IndexError):
        return None, "NO_EXECUTABLE_QUOTE"
    if bid <= 0 or ask <= 0 or ask < bid:
        return None, "NO_EXECUTABLE_QUOTE"
    spread = (ask - bid) / ((ask + bid) / 2.0) * 100.0
    if spread > MAX_SPREAD_PCT:
        return None, "SPREAD_TOO_WIDE"
    if _f(quote.get("volume")) < MIN_VOLUME_LOTS * max(1, lot_size):
        return None, "ILLIQUID_CONTRACT"
    return {"bid": bid, "ask": ask, "spread_pct": round(spread, 4)}, ""


def load_book(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else book_path()
    if not target.exists():
        return {"schema": "fo-futures-paper/2", "open": [], "closed": [], "shadow_open": [], "shadow_closed": []}
    book = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(book, dict) or not isinstance(book.get("open"), list) or not isinstance(book.get("closed"), list):
        raise ValueError("fo_futures_paper.json is not a futures paper book")
    book.setdefault("shadow_open", [])
    book.setdefault("shadow_closed", [])
    return book


def checked_open_risk(pos: Mapping[str, Any]) -> float:
    """Validate the capital-backed record only on admission, never on the exit path."""
    from product.book_risk import future_notional, _positive
    notional = future_notional(pos)
    quantity = _positive(pos.get("quantity"))
    price = _positive(pos.get("entry_price"))
    if not quantity.is_integer() or not math.isclose(quantity * price, notional, abs_tol=.011):
        raise ValueError("FNO_NOTIONAL_UNKNOWN")
    if pos.get("margin_status") == "UNVERIFIED":
        raise ValueError("FNO_MARGIN_UNKNOWN")
    _positive(pos.get("margin_current", pos.get("margin")))
    risk = _positive(pos.get("risk_rupees"))
    stop = _positive(pos.get("stop_price"))
    if risk + .011 < abs(price - stop) * quantity:
        raise ValueError("FNO_RISK_UNKNOWN")
    return risk


def exposure(path: Path | None = None) -> dict[str, float]:
    """Capital-backed futures exposure: notional, margin in use and open mark-to-market loss. Shadow excluded."""
    opens = load_book(path)["open"]
    from product.book_risk import future_notional
    return {"notional": sum(future_notional(p) for p in opens),
            "margin": sum(_f(p.get("margin_current") or p["margin"]) for p in opens),
            "mtm_loss": sum(max(0.0, -_f(p.get("mtm_pnl"))) for p in opens)}


def _save(book: Mapping[str, Any], path: Path | None) -> None:
    from core.atomic_io import atomic_write_text
    target = Path(path) if path else book_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, json.dumps(book, indent=1, sort_keys=True))


def open_risk_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Open futures exposure in the account-risk row shape. A corrupt book raises (unknown is not zero)."""
    opens = load_book(path)["open"]
    for p in opens:
        checked_open_risk(p)
    return [{"symbol": p["underlying"], "qty": int(p["quantity"]), "entry": _f(p["entry_price"]),
             "stop": _f(p["stop_price"]), "book": "FNO_FUTURES", "risk_rupees": _f(p["risk_rupees"])}
            for p in opens]


def open_position(*, underlying: str, contract: Mapping[str, Any], quote: Mapping[str, Any] | None, side: str,
                  spot_entry: float, spot_stop: float, spot_target: float, capital: float, other_open_risk: float,
                  now: datetime, margin_per_lot: float | None = None, other_fno_notional: float = 0.0,
                  available_cash: float | None = None, path: Path | None = None) -> tuple[dict[str, Any] | None, str]:
    """Admit and open one index future, or return (None, reason). Caller holds the account lock.

    ``margin_per_lot`` is the broker-verified margin for one lot. None means it could not be verified: the trade
    is then a SHADOW SIMULATION on the declared 13% assumption and commits no capital.
    """
    underlying = str(underlying or "").upper()
    if underlying not in INDEX_UNDERLYINGS:
        return None, "UNDERLYING_NOT_INDEX"
    lot = int(contract.get("lot_size") or 0)
    symbol = str(contract.get("tradingsymbol") or contract.get("symbol") or "")
    expiry = str(contract.get("expiry") or "")[:10]
    if lot <= 0 or not symbol or len(expiry) != 10:
        return None, "CONTRACT_UNKNOWN"
    if date.fromisoformat(expiry) <= now.date():
        return None, "EXPIRY_DAY_NO_NEW_ENTRY"
    side = str(side or "").upper()
    if side not in (LONG, SHORT) or spot_entry <= 0 or spot_stop <= 0 or spot_target <= 0:
        return None, "INVALID_TRADE_PLAN"
    if (side == LONG and not spot_stop < spot_entry < spot_target) or (
            side == SHORT and not spot_target < spot_entry < spot_stop):
        return None, "INVALID_TRADE_PLAN"
    q, reason = executable_quote(quote, lot)
    if q is None:
        return None, reason
    shadow = margin_per_lot is None or not math.isfinite(margin_per_lot) or margin_per_lot <= 0
    book = load_book(path)
    opens = book["shadow_open"] if shadow else book["open"]
    if not shadow:
        try:
            if (isinstance(other_fno_notional, bool) or not math.isfinite(other_fno_notional)
                    or other_fno_notional < 0 or not math.isfinite(capital) or capital <= 0):
                raise ValueError("FNO_NOTIONAL_UNKNOWN")
            if isinstance(other_open_risk, bool) or not math.isfinite(other_open_risk) or other_open_risk < 0:
                return None, "FNO_RISK_UNKNOWN"
            for p in opens:
                checked_open_risk(p)
        except (ValueError, TypeError, ArithmeticError):
            return None, "FNO_NOTIONAL_UNKNOWN"
    if any(p["underlying"] == underlying for p in opens):
        return None, "UNDERLYING_ALREADY_OPEN"
    entry = q["ask"] if side == LONG else q["bid"]
    stop = round(entry * spot_stop / spot_entry, 2)
    target = round(entry * spot_target / spot_entry, 2)
    gap_allowance = entry * gap_pct() / 100.0
    risk_per_lot = (abs(entry - stop) + gap_allowance) * lot
    notional_per_lot = entry * lot
    if shadow:
        margin_per_lot, basis = notional_per_lot * SIMULATION_MARGIN_RATE, MARGIN_ASSUMED
    else:
        basis = MARGIN_BROKER
    if abs(entry - stop) <= 0:
        return None, "INVALID_TRADE_PLAN"
    held = exposure(path) if not shadow else {"notional": 0.0, "margin": 0.0, "mtm_loss": 0.0}
    futures_risk = 0.0 if shadow else sum(_f(p["risk_rupees"]) for p in book["open"])
    limits = {
        "RISK_PER_TRADE_1PCT": capital * RISK_PCT / 100.0 // risk_per_lot,
        "OPEN_RISK_5PCT": (capital * OPEN_RISK_PCT / 100.0 - other_open_risk - futures_risk) // risk_per_lot,
        "MARGIN_10PCT_PER_UNDERLYING": capital * NAME_MARGIN_PCT / 100.0 // margin_per_lot,
        "NOTIONAL_25PCT_PER_UNDERLYING": capital * NAME_NOTIONAL_PCT / 100.0 // notional_per_lot,
        "GROSS_FNO_NOTIONAL_50PCT": (capital * GROSS_FNO_NOTIONAL_PCT / 100.0 - other_fno_notional - held["notional"])
                                    // notional_per_lot,
    }
    if available_cash is not None and not shadow:
        limits["AVAILABLE_CASH"] = (available_cash - held["margin"] - held["mtm_loss"]) // margin_per_lot
    binding = min(limits, key=lambda k: limits[k])
    lots = int(limits[binding])
    if lots < 1:
        return None, f"LIMIT_{binding}"
    opened_at = now.isoformat()
    trade_id = hashlib.sha256(f"{symbol}|{side}|{opened_at[:16]}|{'S' if shadow else 'P'}".encode()).hexdigest()[:16]
    if any(t.get("trade_id") == trade_id for t in opens + book["shadow_closed" if shadow else "closed"]):
        return None, "DUPLICATE_ENTRY"
    pos = {"trade_id": trade_id, "underlying": underlying, "symbol": symbol, "expiry": expiry, "side": side,
           "lot_size": lot, "lots": lots, "quantity": lots * lot, "entry_price": entry, "stop_price": stop,
           "target_price": target, "risk_rupees": round(risk_per_lot * lots, 2),
           "stop_risk_rupees": round(abs(entry - stop) * lot * lots, 2),
           "gap_allowance_rupees": round(gap_allowance * lot * lots, 2),
           "margin": round(margin_per_lot * lots, 2), "margin_basis": basis, "margin_current": round(margin_per_lot * lots, 2),
           "notional": round(notional_per_lot * lots, 2), "binding_limit": binding, "mtm_pnl": 0.0,
           "entry_spread_pct": q["spread_pct"], "opened_at": opened_at,
           "lane": SHADOW_SIM if shadow else PAPER,
           "evidence_lane": "SHADOW_SIMULATION_MARGIN_UNVERIFIED" if shadow else "FORWARD_PAPER",
           "instrument_token": int(contract.get("instrument_token") or 0)}
    opens.append(pos)
    _save(book, path)
    return pos, ""


def manage(quotes: Mapping[str, Mapping[str, Any]], *, now: datetime, eod_exit: bool = False, path: Path | None = None,
           margin_fn: Any = None, capital: float | None = None) -> list[dict[str, Any]]:
    """Mark to market, then exit on stop, target, a margin breach or expiry. Fills at the executable side, so a
    gap through the stop is booked at the gap price. Paper and shadow-simulation positions follow the same rules
    and are kept apart."""
    book = load_book(path)
    all_closed, dirty = [], False
    for open_key, closed_key in (("open", "closed"), ("shadow_open", "shadow_closed")):
        closed, still = [], []
        for pos in book[open_key]:
            q, _ = executable_quote(quotes.get(pos["symbol"]), 0)
            long = pos["side"] == LONG
            expiring = date.fromisoformat(pos["expiry"]) <= now.date()
            if q is None:
                still.append(pos)                       # no quote: hold, never invent an exit or a mark
                continue
            px = q["bid"] if long else q["ask"]
            qty = pos["quantity"]
            mtm = round((px - pos["entry_price"]) * qty * (1 if long else -1), 2)
            if mtm != pos.get("mtm_pnl"):
                pos["mtm_pnl"], pos["marked_at"], dirty = mtm, now.isoformat(), True
            breach = False
            if open_key == "open" and margin_fn is not None and capital:
                current = margin_fn(pos)
                if current is None:
                    if pos.get("margin_status") != "UNVERIFIED":
                        pos["margin_status"], dirty = "UNVERIFIED", True
                else:
                    current = round(float(current), 2)
                    if current != pos.get("margin_current") or pos.get("margin_status") != "VERIFIED":
                        pos["margin_current"], pos["margin_status"], dirty = current, "VERIFIED", True
                    breach = current > capital * NAME_MARGIN_PCT / 100.0
            hit_stop = px <= pos["stop_price"] if long else px >= pos["stop_price"]
            hit_target = px >= pos["target_price"] if long else px <= pos["target_price"]
            reason = ("STOP" if hit_stop else "TARGET" if hit_target else "MARGIN_INCREASE_SQUARE_OFF" if breach
                      else "EXPIRY_SQUARE_OFF" if expiring and eod_exit else "")
            if not reason:
                still.append(pos)
                continue
            buy, sell = (pos["entry_price"] * qty, px * qty) if long else (px * qty, pos["entry_price"] * qty)
            costs = futures_costs(buy, sell)
            gross = sell - buy
            basis = _f(pos.get("stop_risk_rupees")) or _f(pos.get("risk_rupees"))
            closed.append({**pos, "exit_price": px, "exit_reason": reason, "settled_at": now.isoformat(),
                           "gross_pnl": round(gross, 2), "costs": costs, "net_pnl": round(gross - costs, 2),
                           "realized_R": round((gross - costs) / basis, 3) if basis > 0 else None,
                           "gapped_through_stop": bool(hit_stop and (px < pos["stop_price"] if long else px > pos["stop_price"])),
                           "cost_schedule": COST_SCHEDULE, "settled": True})
        if closed:
            book[open_key], book[closed_key], dirty = still, book[closed_key] + closed, True
        all_closed += closed
    if dirty:
        _save(book, path)
    return all_closed


def options_gross_notional() -> float:
    """Underlying notional of open paper options (strike x quantity). An unreadable position raises."""
    from core.runtime_paths import logs_path
    from product.fo_paper_store import FoPaperStore
    if not logs_path("product", "fo_paper.sqlite3").exists():
        return 0.0
    with FoPaperStore(read_only=True) as store:
        positions = store.load_positions()
    from product.book_risk import option_notional
    return sum(option_notional(pos) for pos in positions)


def run_cycle(directional: Mapping[str, Any], *, client: Any, now: datetime, allow_new_entries: bool,
              capital: float, path: Path | None = None) -> dict[str, Any]:
    """Manage open futures, then open index futures for index setups the options lane could not execute."""
    from data.nfo_market import nearest_future, read_nfo_instruments, read_nfo_quotes
    from product.fo_paper_runtime import _reserve_exploration_slot
    from risk.portfolio_risk import AccountRiskUnreadable, _combined_open_rows, _row_risk, account_mutation_lock

    out: dict[str, Any] = {"opened": [], "shadow_opened": [], "closed": [], "skipped": [], "paper_only": True,
                           "live_execution_allowed": False}
    book = load_book(path)
    symbols = [p["symbol"] for p in book["open"] + book["shadow_open"]]
    wanted = []
    if allow_new_entries:
        # Missing/stale/unknown/provisional prices block NEW futures entries; manage() still runs exits.
        from product.paper_autopilot import previous_close_gate
        if not previous_close_gate(directional)["entries_allowed"]:
            allow_new_entries = False
    if allow_new_entries:
        instruments = read_nfo_instruments(client)
        for c in directional.get("candidates") or []:
            und = str((c or {}).get("symbol") or "").upper()
            setup = dict((c or {}).get("setup") or {})
            contract = dict((c or {}).get("selected_contract") or {})
            if und not in INDEX_UNDERLYINGS or not setup.get("tradable", True):
                continue
            if c.get("decision") == "PAPER_OPTION_CANDIDATE" and contract.get("eligible"):
                continue                               # the options lane takes this one
            fut = nearest_future(instruments, und, as_of=now.date())
            if fut is None:
                out["skipped"].append({"symbol": und, "reason": "CONTRACT_UNKNOWN"})
                continue
            wanted.append((und, setup, fut))
            symbols.append(str(fut.get("tradingsymbol") or ""))
    quotes = read_nfo_quotes(sorted(set(symbols)), client) if symbols else {}
    minute = now.hour * 60 + now.minute
    out["closed"] = manage(quotes, now=now, eod_exit=minute >= 15 * 60 + 15, path=path, capital=capital,
                           margin_fn=lambda p: broker_margin(client, p["symbol"], p["side"], p["quantity"]))
    for und, setup, fut in wanted:
        plan = dict(setup.get("underlying_trade_plan") or {})
        side = str(setup.get("direction") or "").upper()
        symbol = str(fut.get("tradingsymbol") or "")
        per_lot = broker_margin(client, symbol, side, int(fut.get("lot_size") or 0)) if side in (LONG, SHORT) else None
        common = dict(underlying=und, contract=fut, quote=quotes.get(symbol), side=side, spot_entry=_f(plan.get("entry")),
                      spot_stop=_f(plan.get("stop")), spot_target=_f(plan.get("target")), capital=capital, now=now, path=path)
        if per_lot is None:                             # margin unverified: shadow simulation, no capital, no slot
            pos, reason = open_position(**common, other_open_risk=0.0, margin_per_lot=None)
            if pos is None:
                out["skipped"].append({"symbol": und, "reason": f"SHADOW:{reason}"})
            else:
                out["shadow_opened"].append(pos)
            continue
        with account_mutation_lock():
            try:
                rows = _combined_open_rows()
            except AccountRiskUnreadable:
                out["skipped"].append({"symbol": und, "reason": "ACCOUNT_RISK_UNREADABLE"})
                continue
            others = [r for r in rows if r.get("book") != "FNO_FUTURES"]
            if any(str(r.get("symbol") or "").upper() == und for r in rows):
                out["skipped"].append({"symbol": und, "reason": "UNDERLYING_ALREADY_OPEN"})
                continue
            try:
                options_notional = options_gross_notional()
            except Exception:
                out["skipped"].append({"symbol": und, "reason": "FNO_NOTIONAL_UNKNOWN"})
                continue
            cash = capital - sum(_f(r.get("qty")) * _f(r.get("entry")) for r in others)
            # dry run first so a refused trade never spends an exploration slot
            probe_book = load_book(path)
            if any(p["underlying"] == und for p in probe_book["open"]):
                out["skipped"].append({"symbol": und, "reason": "UNDERLYING_ALREADY_OPEN"})
                continue
            args = dict(**common, other_open_risk=sum(_row_risk(r) for r in others), margin_per_lot=per_lot,
                        other_fno_notional=options_notional, available_cash=cash)
            ok, reason = admissible(**args)
            if not ok:
                out["skipped"].append({"symbol": und, "reason": reason})
                continue
            if not _reserve_exploration_slot(now.date().isoformat(), f"FUT:{und}"):
                out["skipped"].append({"symbol": und, "reason": "EXPLORATION_DAILY_CAP_REACHED"})
                continue
            pos, reason = open_position(**args)
        if pos is None:
            out["skipped"].append({"symbol": und, "reason": reason})
        else:
            out["opened"].append(pos)
    return out


def admissible(**kwargs) -> tuple[bool, str]:
    """Would ``open_position`` admit this trade? Runs it against a scratch copy of the book; writes nothing."""
    import tempfile
    path = kwargs.pop("path", None)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "book.json"
        scratch.write_text(json.dumps(load_book(path)), encoding="utf-8")
        pos, reason = open_position(**kwargs, path=scratch)
    return pos is not None, reason
