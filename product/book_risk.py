"""Book-level risk for the Alpha Discovery release.

  * Equity concentration: at most 25% of capital and 2% open risk in one sector; a new position that is highly
    correlated with an open one is refused when their combined risk would exceed 1.5%.
  * F&O notional on option entries, counted at full underlying value: 25% of capital per index, 50% in total
    (options and futures together). The futures lane already applies the same caps.
  * Option Greeks for each open option and for the book. Display and warnings only: they trigger no action.

Every existing stricter limit stays in force; nothing here raises a size or a limit.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from typing import Any, Iterable, Mapping, Sequence

SECTOR_CAPITAL_PCT = 25.0
SECTOR_RISK_PCT = 2.0
HIGH_CORRELATION = 0.60
PAIR_RISK_PCT = 1.5
FNO_UNDERLYING_NOTIONAL_PCT = 25.0
FNO_GROSS_NOTIONAL_PCT = 50.0
RATE = 0.065
UNCLASSIFIED = "UNCLASSIFIED"
SECTOR_CAP, CORRELATION_CAP = "SECTOR_CAP", "CORRELATION_CAP"


def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def _get(pos: Any, *names: str) -> Any:
    for n in names:
        v = pos.get(n) if isinstance(pos, Mapping) else getattr(pos, n, None)
        if v not in (None, ""):
            return v
    return None


def _equity_rows(positions: Iterable[Any], capital: float) -> list[dict]:
    rows = []
    for p in positions:
        qty, entry = _f(_get(p, "qty", "quantity")), _f(_get(p, "entry_price", "entry"))
        risk = _f(_get(p, "approved_risk_pct"))
        if risk <= 0 and capital > 0:
            risk = _f(_get(p, "risk_amount")) / capital * 100.0
        rows.append({"symbol": str(_get(p, "symbol") or "").upper(), "sector": str(_get(p, "sector") or "") or UNCLASSIFIED,
                     "capital": qty * entry, "risk_pct": risk})
    return rows


def concentration_gate(card: Mapping[str, Any], positions: Iterable[Any], *, capital: float,
                       correlations: Mapping[str, float] | None = None) -> dict:
    """May this sized equity entry be added to the open book? ``card`` carries approved_quantity, entry, approved_risk_pct."""
    if capital <= 0:
        return {"ok": False, "reason_code": SECTOR_CAP, "detail": "capital unknown: concentration cannot be checked"}
    rows = _equity_rows(positions, capital)
    sector = str(card.get("sector") or "") or UNCLASSIFIED
    add_capital = _f(card.get("approved_quantity")) * _f(card.get("entry"))
    add_risk = _f(card.get("approved_risk_pct"))
    held_capital = sum(r["capital"] for r in rows if r["sector"] == sector)
    held_risk = sum(r["risk_pct"] for r in rows if r["sector"] == sector)
    cap_pct = (held_capital + add_capital) / capital * 100.0
    if cap_pct > SECTOR_CAPITAL_PCT + 1e-9:
        return {"ok": False, "reason_code": SECTOR_CAP,
                "detail": f"{sector} would hold {cap_pct:.1f}% of capital (limit {SECTOR_CAPITAL_PCT:.0f}%)"}
    if held_risk + add_risk > SECTOR_RISK_PCT + 1e-9:
        return {"ok": False, "reason_code": SECTOR_CAP,
                "detail": f"{sector} would carry {held_risk + add_risk:.2f}% open risk (limit {SECTOR_RISK_PCT:.1f}%)"}
    symbol = str(card.get("symbol") or "").upper()
    corr = dict(correlations or {})
    for r in rows:
        c = corr.get("|".join(sorted((symbol, r["symbol"]))))
        if c is not None and _f(c) >= HIGH_CORRELATION and r["risk_pct"] + add_risk > PAIR_RISK_PCT + 1e-9:
            return {"ok": False, "reason_code": CORRELATION_CAP,
                    "detail": f"correlation {_f(c):.2f} with open {r['symbol']}; combined risk {r['risk_pct'] + add_risk:.2f}% "
                              f"(limit {PAIR_RISK_PCT:.1f}%)"}
    return {"ok": True, "reason_code": "", "detail": ""}


def equity_concentration(positions: Iterable[Any], *, capital: float) -> dict:
    """Sector table for the desk."""
    rows = _equity_rows(positions, capital) if capital > 0 else []
    sectors: dict[str, dict] = {}
    for r in rows:
        s = sectors.setdefault(r["sector"], {"sector": r["sector"], "names": 0, "capital_pct": 0.0, "risk_pct": 0.0})
        s["names"] += 1
        s["capital_pct"] += r["capital"] / capital * 100.0
        s["risk_pct"] += r["risk_pct"]
    table = sorted(sectors.values(), key=lambda s: -s["capital_pct"])
    for s in table:
        s["capital_pct"], s["risk_pct"] = round(s["capital_pct"], 2), round(s["risk_pct"], 3)
        s["headroom"] = "AT LIMIT" if s["capital_pct"] >= SECTOR_CAPITAL_PCT or s["risk_pct"] >= SECTOR_RISK_PCT else "WITHIN LIMITS"
    return {"available": capital > 0, "positions": len(rows), "sectors": table,
            "limits": {"sector_capital_pct": SECTOR_CAPITAL_PCT, "sector_risk_pct": SECTOR_RISK_PCT,
                       "high_correlation": HIGH_CORRELATION, "correlated_pair_risk_pct": PAIR_RISK_PCT},
            "text": (f"At most {SECTOR_CAPITAL_PCT:.0f}% of capital and {SECTOR_RISK_PCT:.0f}% open risk in one sector. A new position "
                     f"correlated {HIGH_CORRELATION:.2f} or more with an open one is refused when their combined risk would exceed "
                     f"{PAIR_RISK_PCT:.1f}%. Names without a sector count together as {UNCLASSIFIED}.")}


# ------------------------------------------------------------------- F&O notional --
def _positive(value: Any) -> float:
    n = _f(value)
    if isinstance(value, bool) or n <= 0:
        raise ValueError("FNO_NOTIONAL_UNKNOWN")
    return n


def _underlying(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("FNO_NOTIONAL_UNKNOWN")
    return value.strip().upper()


def option_level(pos: Any) -> float:
    strike = _get(pos, "strike")
    if strike is None or (not isinstance(strike, bool) and strike in (0, "0", "0.0")):
        return _positive(_get(pos, "entry_underlying_spot"))
    return _positive(strike)


def option_notional(pos: Any) -> float:
    """Admission only. A legacy position must remain readable for exits."""
    _underlying(_get(pos, "underlying"))
    qty = _positive(_get(pos, "quantity"))
    if not qty.is_integer():
        raise ValueError("FNO_NOTIONAL_UNKNOWN")
    return _positive(option_level(pos) * qty)


def future_notional(pos: Any) -> float:
    _underlying(_get(pos, "underlying"))
    return _positive(_get(pos, "notional"))


def option_lots_allowed(underlying: str, *, level: float, lot_size: int, capital: float, option_positions: Sequence[Any] = (),
                        futures_positions: Sequence[Mapping[str, Any]] = ()) -> tuple[int, str]:
    """Lots one new option entry may hold, each counted at full underlying value (``level`` x lot size)."""
    try:
        und = _underlying(underlying)
        capital = _positive(capital)
        units = _positive(lot_size)
        if not units.is_integer():
            raise ValueError("FNO_NOTIONAL_UNKNOWN")
        per_lot = _positive(_positive(level) * units)
        name = gross = 0.0
        for positions, measure in ((option_positions, option_notional), (futures_positions, future_notional)):
            if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)):
                raise ValueError("FNO_NOTIONAL_UNKNOWN")
            for p in positions:
                n = measure(p)
                gross = _positive(gross + n)
                if _underlying(_get(p, "underlying")) == und:
                    name += n
        if not math.isfinite(capital / per_lot):
            raise ValueError("FNO_NOTIONAL_UNKNOWN")
    except (TypeError, ValueError, ArithmeticError):
        return 0, "FNO_NOTIONAL_UNKNOWN"
    by_name = int((capital * FNO_UNDERLYING_NOTIONAL_PCT / 100.0 - name) // per_lot)
    by_gross = int((capital * FNO_GROSS_NOTIONAL_PCT / 100.0 - gross) // per_lot)
    if by_name < 1:
        return 0, "LIMIT_NOTIONAL_25PCT_PER_UNDERLYING"
    if by_gross < 1:
        return 0, "LIMIT_GROSS_FNO_NOTIONAL_50PCT"
    return min(by_name, by_gross), ""


# ------------------------------------------------------------------------ Greeks --
def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(option_type: str, *, spot: float, strike: float, days: float, iv_pct: float, rate: float = RATE) -> dict | None:
    """Black-Scholes Greeks per unit. Theta is per calendar day; vega per one volatility point. None when an input is missing."""
    kind = str(option_type or "").upper()
    s, k, sig = _f(spot), _f(strike), _f(iv_pct) / 100.0
    if kind not in ("CE", "PE") or s <= 0 or k <= 0 or sig <= 0:
        return None
    t = max(_f(days), 0.25) / 365.0
    root = sig * math.sqrt(t)
    d1 = (math.log(s / k) + (rate + 0.5 * sig * sig) * t) / root
    d2 = d1 - root
    disc = math.exp(-rate * t)
    decay = -s * _pdf(d1) * sig / (2.0 * math.sqrt(t))
    if kind == "CE":
        delta, theta = _cdf(d1), (decay - rate * k * disc * _cdf(d2)) / 365.0
    else:
        delta, theta = _cdf(d1) - 1.0, (decay + rate * k * disc * _cdf(-d2)) / 365.0
    return {"delta": delta, "gamma": _pdf(d1) / (s * root), "theta": theta, "vega": s * _pdf(d1) * math.sqrt(t) / 100.0}


def marks_path():
    from core.runtime_paths import logs_path
    return logs_path("product", "fo_greeks_marks.json")


def record_marks(marks: Mapping[str, Mapping[str, Any]]) -> None:
    """Latest underlying spot and implied volatility seen for each open option. Never raises."""
    try:
        from core.atomic_io import atomic_write_text
        p = marks_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, json.dumps(dict(marks), default=str))
    except Exception:
        pass


def read_marks() -> dict:
    try:
        return json.loads(marks_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fno_greeks(positions: Sequence[Any], *, capital: float, as_of: date | None = None,
               marks: Mapping[str, Mapping[str, Any]] | None = None) -> dict:
    """Greeks per open option and for the book, in rupees. ``marks`` gives the latest spot and IV read by the paper cycle."""
    today = as_of or datetime.now().date()
    marks = dict(marks or {})
    rows, warnings = [], []
    book = {"delta_rupees_per_1pct": 0.0, "gamma_rupees_per_1pct": 0.0, "theta_rupees_per_day": 0.0, "vega_rupees_per_vol_point": 0.0,
            "delta_notional": 0.0, "underlying_notional": 0.0}
    for p in positions:
        qty, strike = _f(_get(p, "quantity")), _f(_get(p, "strike"))
        mark = marks.get(str(_get(p, "trade_id") or "")) or {}
        live = bool(_f(mark.get("spot")) > 0 and _f(mark.get("iv_pct")) > 0)
        spot = _f(mark.get("spot")) if live else _f(_get(p, "entry_underlying_spot"))
        iv = _f(mark.get("iv_pct")) if live else _f(_get(p, "entry_iv_pct"))
        try:
            days = (date.fromisoformat(str(_get(p, "expiry") or "")[:10]) - today).days
        except ValueError:
            days = None
        g = bs_greeks(str(_get(p, "option_type") or ""), spot=spot, strike=strike, days=days if days is not None else 0, iv_pct=iv) \
            if days is not None else None
        row = {"symbol": _get(p, "option_symbol"), "underlying": _get(p, "underlying"), "option_type": _get(p, "option_type"),
               "quantity": int(qty), "strike": strike, "expiry": _get(p, "expiry"), "days_to_expiry": days,
               "inputs": "LATEST QUOTE" if live else "ENTRY VALUES", "as_of": mark.get("at") if live else _get(p, "opened_at"),
               "underlying_notional": None}
        try:
            notional = option_notional(p)
            row["underlying_notional"] = round(notional, 2)
            if book["underlying_notional"] is not None:
                book["underlying_notional"] += notional
        except ValueError:
            book["underlying_notional"] = None
            warnings.append(f"{row['symbol']}: unknown exposure. Reconcile before new entries.")
        if g is None:
            row.update(available=False, text="Greeks unavailable: spot, strike, expiry or implied volatility is missing.")
            warnings.append(f"{row['symbol']}: Greeks unavailable.")
        else:
            row.update(available=True, delta=round(g["delta"], 4), gamma=round(g["gamma"], 6),
                       theta_rupees_per_day=round(g["theta"] * qty, 2), vega_rupees_per_vol_point=round(g["vega"] * qty, 2),
                       delta_rupees_per_1pct=round(g["delta"] * qty * spot * 0.01, 2),
                       gamma_rupees_per_1pct=round(0.5 * g["gamma"] * (0.01 * spot) ** 2 * qty, 2), spot=spot, iv_pct=iv)
            for k in ("delta_rupees_per_1pct", "gamma_rupees_per_1pct", "theta_rupees_per_day", "vega_rupees_per_vol_point"):
                book[k] += row[k]
            book["delta_notional"] += g["delta"] * qty * spot
            if days is not None and days <= 2:
                warnings.append(f"{row['symbol']} expires in {max(days, 0)} day(s): gamma and time decay are at their highest.")
            if not live:
                warnings.append(f"{row['symbol']}: Greeks use entry-time spot and volatility; no later quote has been read.")
        rows.append(row)
    book = {k: round(v, 2) for k, v in book.items() if v is not None}
    if capital > 0 and rows:
        if abs(book["theta_rupees_per_day"]) > 0.0025 * capital:
            warnings.append(f"Time decay costs Rs {abs(book['theta_rupees_per_day']):,.0f} a day, more than 0.25% of capital.")
        if abs(book["delta_notional"]) > 0.25 * capital:
            warnings.append(f"Net delta exposure is {abs(book['delta_notional']) / capital:.0%} of capital.")
        if "underlying_notional" in book:
            book["underlying_notional_pct"] = round(book["underlying_notional"] / capital * 100.0, 2)
    return {"available": bool(rows), "positions": rows, "book": book, "warnings": warnings,
            "limits": {"notional_per_underlying_pct": FNO_UNDERLYING_NOTIONAL_PCT, "gross_fno_notional_pct": FNO_GROSS_NOTIONAL_PCT},
            "text": ("Greeks are shown with warnings only; they trigger no action beyond the existing exits and caps. "
                     "Black-Scholes, 6.5% rate, no dividends.") if rows else "No option position is open."}
