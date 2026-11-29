"""
💸 India cash-equity friction model — so paper cannot flatter itself.

A paper edge measured on gross, exact-price fills will look better than anything that ever
trades live, and that gap is exactly where overfit strategies get promoted. This is a
transparent, documented estimate of the real round-trip drag on an NSE delivery trade:
brokerage, STT, exchange transaction, SEBI, stamp duty, and GST on the taxable components.

It is intentionally an *estimate* (rates change; broker plans differ) and is labelled as
such — never presented as an exact ledger. Slippage is modelled separately (at the fill),
because it is a market-impact effect, not a statutory charge.
"""
from __future__ import annotations

# statutory / exchange rates, NSE equity delivery.  Source: zerodha.com/charges,
# read 29 Nov 2026 (the page shows no effective date): review annually.
_STT = 0.001           # 0.10% on BOTH buy and sell (delivery)
_EXCH_TXN = 0.0000307  # NSE 0.00307% on turnover
_SEBI = 0.000001       # ₹10 per crore
_IPFT = 0.000000001    # NSE investor protection fund: ₹0.01 per crore (+GST)
_STAMP_BUY = 0.00015   # 0.015% on the buy leg only
_GST = 0.18            # 18% on (brokerage + exchange txn + SEBI + IPFT)
# Depository charge per scrip per SELL day, regardless of quantity (CDSL ₹3.5 +
# broker ₹9.5 + GST).  It is fixed, so it dominates small positions: on a ₹10,000
# position it is 15.3 bp, more than the rest of the statutory round trip excluding
# STT.  Earlier versions omitted it and understated a ₹10k round trip by ~40%.
DP_CHARGE_PER_SELL = 15.34


def buy_side_cost(value: float, brokerage: float = 0.0) -> float:
    """₹ charges on a delivery BUY of ``value`` rupees (no slippage)."""
    if value <= 0:
        return 0.0
    taxable = brokerage + (_EXCH_TXN + _SEBI + _IPFT) * value
    return _STT * value + _STAMP_BUY * value + taxable * (1 + _GST)


def sell_side_cost(value: float, brokerage: float = 0.0, dp_per_sell: float = DP_CHARGE_PER_SELL) -> float:
    """₹ charges on a delivery SELL of ``value`` rupees, including the fixed DP charge."""
    if value <= 0:
        return 0.0
    taxable = brokerage + (_EXCH_TXN + _SEBI + _IPFT) * value
    return _STT * value + taxable * (1 + _GST) + dp_per_sell


def india_cash_costs(entry_price: float, exit_price: float, qty: int,
                     brokerage_per_side: float = 0.0, dp_per_sell: float = DP_CHARGE_PER_SELL) -> float:
    """Estimated round-trip cost in ₹ for buying `qty` at `entry_price` and selling at
    `exit_price`. Defaults to a zero-brokerage delivery plan (e.g. Zerodha equity delivery);
    pass `brokerage_per_side` for a different broker. Includes the fixed DP charge on
    the sell. Never negative."""
    if qty <= 0 or entry_price <= 0 or exit_price <= 0:
        return 0.0
    return round(buy_side_cost(entry_price * qty, brokerage_per_side)
                 + sell_side_cost(exit_price * qty, brokerage_per_side, dp_per_sell), 2)


def cost_in_R(entry_price: float, exit_price: float, qty: int, r_unit: float,
              brokerage_per_side: float = 0.0) -> float:
    """The same round-trip cost expressed in R (fraction of the trade's 1R risk), so it can
    be compared apples-to-apples with expectancy. r_unit is |entry − stop| per share."""
    if r_unit <= 0 or qty <= 0:
        return 0.0
    return india_cash_costs(entry_price, exit_price, qty, brokerage_per_side) / (qty * r_unit)
