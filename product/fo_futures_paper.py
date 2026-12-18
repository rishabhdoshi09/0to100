"""Index-futures paper book (Nifty and Bank Nifty only). Paper accounting; it cannot reach a broker order API.

Admission needs an executable quote: a live bid and ask, a tight spread and traded volume. Without one the
contract is refused with that reason. Sizing obeys the account rules: at most 1% of capital at risk per trade, the
aggregate open-risk ceiling shared with every other paper book, and at most 10% of capital committed as margin
per underlying. Margin is a declared rate of notional (QT_FUT_MARGIN_RATE), labelled as an estimate: it is not
the exchange SPAN figure. Charges follow the Zerodha NSE futures schedule (rates below, dated).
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
DEFAULT_MARGIN_RATE = 0.13
COST_SCHEDULE = "ZERODHA_NSE_FUTURES_2024_10"
BROKERAGE_RATE, BROKERAGE_CAP = 0.0003, 20.0
STT_SELL, TXN, SEBI, STAMP_BUY, GST = 0.0002, 0.0000173, 0.000001, 0.00002, 0.18


def book_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "product" / "fo_futures_paper.json"


def margin_rate() -> float:
    try:
        value = float(os.environ.get("QT_FUT_MARGIN_RATE", ""))
        return value if 0.05 <= value <= 1.0 else DEFAULT_MARGIN_RATE
    except ValueError:
        return DEFAULT_MARGIN_RATE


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
        return {"schema": "fo-futures-paper/1", "open": [], "closed": []}
    book = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(book, dict) or not isinstance(book.get("open"), list) or not isinstance(book.get("closed"), list):
        raise ValueError("fo_futures_paper.json is not a futures paper book")
    return book


def _save(book: Mapping[str, Any], path: Path | None) -> None:
    from core.atomic_io import atomic_write_text
    target = Path(path) if path else book_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, json.dumps(book, indent=1, sort_keys=True))


def open_risk_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Open futures exposure in the account-risk row shape. A corrupt book raises (unknown is not zero)."""
    return [{"symbol": p["underlying"], "qty": int(p["quantity"]), "entry": _f(p["entry_price"]),
             "stop": _f(p["stop_price"]), "book": "FNO_FUTURES", "risk_rupees": _f(p["risk_rupees"])}
            for p in load_book(path)["open"]]


def open_position(*, underlying: str, contract: Mapping[str, Any], quote: Mapping[str, Any] | None, side: str,
                  spot_entry: float, spot_stop: float, spot_target: float, capital: float, other_open_risk: float,
                  now: datetime, path: Path | None = None) -> tuple[dict[str, Any] | None, str]:
    """Admit and open one index future, or return (None, reason). Caller holds the account lock."""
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
    book = load_book(path)
    if any(p["underlying"] == underlying for p in book["open"]):
        return None, "UNDERLYING_ALREADY_OPEN"
    entry = q["ask"] if side == LONG else q["bid"]
    stop = round(entry * spot_stop / spot_entry, 2)
    target = round(entry * spot_target / spot_entry, 2)
    risk_per_lot = abs(entry - stop) * lot
    margin_per_lot = entry * lot * margin_rate()
    if risk_per_lot <= 0:
        return None, "INVALID_TRADE_PLAN"
    futures_risk = sum(_f(p["risk_rupees"]) for p in book["open"])
    room = min(capital * RISK_PCT / 100.0, capital * OPEN_RISK_PCT / 100.0 - other_open_risk - futures_risk)
    lots = int(min(room // risk_per_lot, (capital * NAME_MARGIN_PCT / 100.0) // margin_per_lot))
    if lots < 1:
        return None, "RISK_OR_MARGIN_LIMIT" if room >= risk_per_lot else "RISK_LIMIT_ONE_LOT_TOO_LARGE"
    opened_at = now.isoformat()
    trade_id = hashlib.sha256(f"{symbol}|{side}|{opened_at[:16]}".encode()).hexdigest()[:16]
    if any(t.get("trade_id") == trade_id for t in book["open"] + book["closed"]):
        return None, "DUPLICATE_ENTRY"
    pos = {"trade_id": trade_id, "underlying": underlying, "symbol": symbol, "expiry": expiry, "side": side,
           "lot_size": lot, "lots": lots, "quantity": lots * lot, "entry_price": entry, "stop_price": stop,
           "target_price": target, "risk_rupees": round(risk_per_lot * lots, 2),
           "margin": round(margin_per_lot * lots, 2), "margin_basis": f"DECLARED_RATE_{margin_rate():.2f}_ESTIMATE",
           "notional": round(entry * lot * lots, 2), "entry_spread_pct": q["spread_pct"], "opened_at": opened_at,
           "lane": "EXPLORATION", "evidence_lane": "FORWARD_PAPER", "instrument_token": int(contract.get("instrument_token") or 0)}
    book["open"].append(pos)
    _save(book, path)
    return pos, ""


def manage(quotes: Mapping[str, Mapping[str, Any]], *, now: datetime, eod_exit: bool = False,
           path: Path | None = None) -> list[dict[str, Any]]:
    """Exit on stop, target, the session end before expiry, or expiry day. Fills at the executable side."""
    book = load_book(path)
    closed, still = [], []
    for pos in book["open"]:
        q, _ = executable_quote(quotes.get(pos["symbol"]), 0)
        long = pos["side"] == LONG
        expiring = date.fromisoformat(pos["expiry"]) <= now.date()
        if q is None:
            still.append(pos)                       # no quote: hold, never invent an exit price
            continue
        px = q["bid"] if long else q["ask"]
        hit_stop = px <= pos["stop_price"] if long else px >= pos["stop_price"]
        hit_target = px >= pos["target_price"] if long else px <= pos["target_price"]
        reason = "STOP" if hit_stop else "TARGET" if hit_target else "EXPIRY_SQUARE_OFF" if expiring and eod_exit else ""
        if not reason:
            still.append(pos)
            continue
        qty = pos["quantity"]
        buy, sell = (pos["entry_price"] * qty, px * qty) if long else (px * qty, pos["entry_price"] * qty)
        costs = futures_costs(buy, sell)
        gross = sell - buy
        closed.append({**pos, "exit_price": px, "exit_reason": reason, "settled_at": now.isoformat(),
                       "gross_pnl": round(gross, 2), "costs": costs, "net_pnl": round(gross - costs, 2),
                       "realized_R": round((gross - costs) / pos["risk_rupees"], 3) if pos["risk_rupees"] else None,
                       "cost_schedule": COST_SCHEDULE, "settled": True})
    if closed:
        book["open"], book["closed"] = still, book["closed"] + closed
        _save(book, path)
    return closed


def run_cycle(directional: Mapping[str, Any], *, client: Any, now: datetime, allow_new_entries: bool,
              capital: float, path: Path | None = None) -> dict[str, Any]:
    """Manage open futures, then open index futures for index setups the options lane could not execute."""
    from data.nfo_market import nearest_future, read_nfo_instruments, read_nfo_quotes
    from product.fo_paper_runtime import _reserve_exploration_slot
    from risk.portfolio_risk import _combined_open_rows, _row_risk, account_mutation_lock

    out: dict[str, Any] = {"opened": [], "closed": [], "skipped": [], "paper_only": True, "live_execution_allowed": False}
    book = load_book(path)
    symbols = [p["symbol"] for p in book["open"]]
    wanted = []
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
    out["closed"] = manage(quotes, now=now, eod_exit=minute >= 15 * 60 + 15, path=path)
    for und, setup, fut in wanted:
        plan = dict(setup.get("underlying_trade_plan") or {})
        with account_mutation_lock():
            other = sum(_row_risk(r) for r in _combined_open_rows() if r.get("book") != "FNO_FUTURES")
            if any(str(r.get("symbol") or "").upper() == und for r in _combined_open_rows()):
                out["skipped"].append({"symbol": und, "reason": "UNDERLYING_ALREADY_OPEN"})
                continue
            if not _reserve_exploration_slot(now.date().isoformat(), f"FUT:{und}"):
                out["skipped"].append({"symbol": und, "reason": "EXPLORATION_DAILY_CAP_REACHED"})
                continue
            pos, reason = open_position(
                underlying=und, contract=fut, quote=quotes.get(str(fut.get("tradingsymbol") or "")),
                side=str(setup.get("direction") or ""), spot_entry=_f(plan.get("entry")), spot_stop=_f(plan.get("stop")),
                spot_target=_f(plan.get("target")), capital=capital, other_open_risk=other, now=now, path=path)
        if pos is None:
            out["skipped"].append({"symbol": und, "reason": reason})
        else:
            out["opened"].append(pos)
    return out
