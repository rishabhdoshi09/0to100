"""
Zerodha Kite Connect client wrapper.

Provides a single authenticated KiteClient used everywhere in the system.
Authentication is a two-step process:
  1. Generate login URL -> user logs in and gets a request_token
  2. Exchange request_token for access_token (valid for one trading day)

All broker mutations are protected at this boundary by the canonical
live-execution interlock. Read-only market/account calls remain available.
"""
from __future__ import annotations

from functools import wraps
from typing import Any, Dict, List, Optional
import os
import time
from pathlib import Path

import pandas as pd
from kiteconnect import KiteConnect, KiteTicker

from config import settings
from logger import get_logger
from product.live_execution_interlock import assert_live_execution_allowed

log = get_logger(__name__)


# The raw escape hatch is deny-by-default.
#
# An earlier version enumerated the *mutations* to guard.  That is unsafe: the
# broker SDK ships more capital-moving calls than any such list remembers
# (mutual-fund orders, SIP mandates, autoslice orders, exit_order), and a new
# SDK release can add more at any time.  A forgotten name reached the broker
# while the canonical interlock reported LOCKED.
#
# So the allowlist below names the calls that are known to be read-only, and
# EVERYTHING else callable on KiteConnect — including the private HTTP
# transports (_post/_put/_delete/_request) and any method a future SDK adds —
# goes through the same canonical interlock used by KiteClient.place_order().
#
# Membership rule: a method belongs here only if it cannot change broker,
# exchange, order, position, mandate or session state.  Margin/contract-note
# calculators qualify even though they are HTTP POSTs, because they compute
# rather than commit.  Session mutators (set_access_token, generate_session,
# renew/invalidate token) are deliberately NOT here: KiteClient owns
# authentication through its own attribute, and nothing should be able to
# invalidate a live session through the escape hatch.
_BROKER_READS = frozenset({
    # Quotes and history
    "quote",
    "ltp",
    "ohlc",
    "historical_data",
    "instruments",
    "trigger_range",
    "get_auction_instruments",
    # Account and order state (read-only)
    "profile",
    "margins",
    "orders",
    "order_history",
    "order_trades",
    "trades",
    "positions",
    "holdings",
    # GTT reads
    "get_gtt",
    "get_gtts",
    # Mutual-fund reads
    "mf_orders",
    "mf_sips",
    "mf_holdings",
    "mf_instruments",
    # Calculators: compute a number, commit nothing
    "order_margins",
    "basket_order_margins",
    "get_virtual_contract_note",
    # Login URL construction is local string building
    "login_url",
})


def _is_guarded_attribute(name: str, attr: Any) -> bool:
    """True when this attribute must pass the canonical broker interlock."""
    if not callable(attr):
        # Exchange/variety/product constants and plain data carry no capability.
        return False
    if name.startswith("__") and name.endswith("__"):
        # Dunders are object protocol, not broker calls.  Guarding them breaks
        # copy/pickle/introspection and protects nothing.
        return False
    return name not in _BROKER_READS


class _GuardedKiteProxy:
    """Read-through KiteConnect proxy. Deny-by-default on everything callable."""

    __slots__ = ("__raw",)

    def __init__(self, raw: KiteConnect) -> None:
        object.__setattr__(self, "_GuardedKiteProxy__raw", raw)

    def __getattribute__(self, name: str):
        # Do not leave the backing SDK reachable through the compatibility
        # proxy.  object.__getattribute__ is used internally only in this file.
        if name in {"_raw", "__raw", "_GuardedKiteProxy__raw"}:
            raise AttributeError("Raw Kite SDK access is not exposed")
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str):
        raw = object.__getattribute__(self, "_GuardedKiteProxy__raw")
        attr = getattr(raw, name)
        if not callable(attr):
            return attr
        if name.startswith("__") and name.endswith("__"):
            return attr
        # Never hand out the SDK's bound method (its __self__ IS the
        # authenticated SDK) nor a functools.wraps wrapper (its __wrapped__ is
        # the unguarded method): broker audit QT-B01. A plain function is
        # returned instead. This is defence in depth only: Python cannot isolate
        # arbitrary code running in the same process as the credentials, so no
        # untrusted or user-typed code may run in a process that holds them.
        if not _is_guarded_attribute(name, attr):
            def read(*args, **kwargs):
                return getattr(object.__getattribute__(self, "_GuardedKiteProxy__raw"), name)(*args, **kwargs)
            read.__name__ = read.__qualname__ = name
            return read

        def guarded(*args, **kwargs):
            assert_live_execution_allowed(f"kite.raw.{name}")
            return getattr(object.__getattribute__(self, "_GuardedKiteProxy__raw"), name)(*args, **kwargs)
        guarded.__name__ = guarded.__qualname__ = name
        return guarded

    # Object-protocol escape hatches that would hand the backing SDK out
    # (Python 3.11 object.__getstate__ returns the slot state; pickling and
    # copying go through the same state): refused (cycle-2 review QT-C2-05).
    # Defence in depth only: in-process isolation is impossible.
    def __getstate__(self):
        raise TypeError("the guarded Kite proxy has no exportable state")

    def __reduce__(self):
        raise TypeError("the guarded Kite proxy cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("the guarded Kite proxy cannot be pickled")

    def __copy__(self):
        raise TypeError("the guarded Kite proxy cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("the guarded Kite proxy cannot be copied")

    def __setattr__(self, name: str, value: Any) -> None:
        # The proxy is a read-only facade. Assignment through it is refused
        # outright rather than per-name: a caller that can install an attribute
        # here can install a second policy path, and no production caller needs
        # to write through the escape hatch. Authentication and any other SDK
        # state changes belong to KiteClient's own attribute.
        raise AttributeError(f"Cannot mutate guarded Kite proxy attribute: {name}")


def parse_request_token(raw: str) -> str:
    """Accept a bare token or the full Kite redirect URL."""
    text = (raw or "").strip().strip('"').strip("'")
    if not text:
        return ""
    if "request_token=" in text:
        from urllib.parse import parse_qs, unquote, urlparse

        query = urlparse(text).query if "://" in text else text.split("?", 1)[-1].lstrip("?")
        token = (parse_qs(query).get("request_token") or [""])[0]
        return unquote(token).strip()
    return text


_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_ENV_CACHE: tuple[tuple, dict] | None = None


def _env_file_values() -> dict:
    """Parsed .env, re-read whenever its stat identity changes (a fresh login rewrites it).

    The scan asks for credentials once per symbol; resolving the path and re-reading the
    file each time cost ~2 ms per call (4 s per 2,000-symbol scan, far more on an external
    disk). Racy-clean: a file modified within the last 2 s is never memoised.
    """
    global _ENV_CACHE
    try:
        st = os.stat(_ENV_PATH)
    except OSError:
        return {}
    ident = (st.st_ino, st.st_size, st.st_mtime_ns)
    cached = _ENV_CACHE
    if cached is not None and cached[0] == ident:
        return cached[1]
    values: dict = {}
    try:
        for raw in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values.setdefault(key.strip(), val.strip().strip('"').strip("'"))
    except Exception:
        return {}
    if time.time() - st.st_mtime > 2.0:
        _ENV_CACHE = (ident, values)
    return values


def _fresh_env(name: str, default: str = "") -> str:
    """Read current credentials without relying on process-lifetime settings."""
    file_value = _env_file_values().get(name, "")
    if name == "KITE_ACCESS_TOKEN" and file_value:
        return file_value
    value = os.getenv(name)
    if value is not None:
        return value.strip()
    return file_value or default


def persist_access_token(access_token: str) -> Path:
    """Atomically write KITE_ACCESS_TOKEN into the checkout's .env (0600); other keys untouched."""
    lines = _ENV_PATH.read_text(encoding="utf-8").splitlines() if _ENV_PATH.exists() else []
    output, replaced = [], False
    for line in lines:
        if line.strip().startswith("KITE_ACCESS_TOKEN="):
            output.append(f"KITE_ACCESS_TOKEN={access_token}")
            replaced = True
        else:
            output.append(line)
    if not replaced:
        output.append(f"KITE_ACCESS_TOKEN={access_token}")
    from core.atomic_io import atomic_write_text

    if not _ENV_PATH.exists():
        os.close(os.open(_ENV_PATH, os.O_WRONLY | os.O_CREAT, 0o600))
    os.chmod(_ENV_PATH, 0o600)                      # atomic writer preserves the target's permissions
    atomic_write_text(_ENV_PATH, "\n".join(output).rstrip() + "\n")
    os.environ.pop("KITE_ACCESS_TOKEN", None)     # the fresh file value must win over a stale process value
    return _ENV_PATH


def kite_credentials_available() -> bool:
    """Fresh credential presence check used by source-routing code."""
    return bool(
        _fresh_env("KITE_API_KEY", settings.kite_api_key)
        and _fresh_env("KITE_ACCESS_TOKEN", settings.kite_access_token)
    )


def kite_session_identity() -> str:
    """Opaque identity for retry state; changes immediately after a fresh login."""
    import hashlib
    import json

    credentials = (
        _fresh_env("KITE_API_KEY", settings.kite_api_key),
        _fresh_env("KITE_ACCESS_TOKEN", settings.kite_access_token),
    )
    return hashlib.sha256(json.dumps(credentials).encode("utf-8")).hexdigest()


class KiteClient:
    """Thin, opinionated wrapper around KiteConnect SDK."""

    def __init__(self, *, api_key: str | None = None, access_token: str | None = None,
                 api_secret: str | None = None) -> None:
        self._api_key = api_key if api_key is not None else _fresh_env("KITE_API_KEY", settings.kite_api_key)
        self._access_token = (access_token if access_token is not None
                              else _fresh_env("KITE_ACCESS_TOKEN", settings.kite_access_token))
        self._api_secret = (api_secret if api_secret is not None
                            else _fresh_env("KITE_API_SECRET", settings.kite_api_secret))

        # Keep the actual SDK object private to this class.  The historical
        # ``_kite`` attribute remains available as a compatibility property,
        # but it now returns only the guarded proxy so legacy callers cannot
        # bypass the canonical live-execution interlock.
        sdk = KiteConnect(api_key=self._api_key)
        if self._access_token:
            sdk.set_access_token(self._access_token)
        else:
            log.warning("kite_access_token not set — run generate_session() first")
        object.__setattr__(self, "_KiteClient__sdk", sdk)
        object.__setattr__(self, "_KiteClient__broker_proxy", _GuardedKiteProxy(sdk))

    def __getattribute__(self, name: str):
        # Ordinary production code must never obtain the backing SDK object.
        # Authentication methods below use object.__getattribute__ explicitly.
        if name in {"__sdk", "_KiteClient__sdk"}:
            raise AttributeError("Raw Kite SDK access is not exposed")
        return object.__getattribute__(self, name)

    @property
    def _kite(self) -> _GuardedKiteProxy:
        """Legacy compatibility handle; always guarded and read-only."""
        return object.__getattribute__(self, "_KiteClient__broker_proxy")

    # -- Authentication -----------------------------------------------------

    def login_url(self) -> str:
        return self._kite.login_url()

    def generate_session(self, request_token: str) -> str:
        sdk = object.__getattribute__(self, "_KiteClient__sdk")
        data = sdk.generate_session(request_token, api_secret=self._api_secret)
        access_token: str = data["access_token"]
        sdk.set_access_token(access_token)
        self._access_token = access_token
        log.info("kite_session_created")
        return access_token

    # -- Market Data --------------------------------------------------------

    @staticmethod
    def _qualified(symbols: List[str], exchange: str | None = None) -> List[str]:
        default_exchange = exchange or settings.exchange
        return [s if ":" in s else f"{default_exchange}:{s}" for s in symbols]

    def get_instruments(self, exchange: str | None = None) -> List[Dict[str, Any]]:
        """Kite instrument master. Exchange-qualified metadata stays broker-sourced."""
        return list(self._kite.instruments(exchange)) if exchange else list(self._kite.instruments())

    def get_quote(self, symbols: List[str], *, exchange: str | None = None) -> Dict[str, Any]:
        """Full Kite quote payload, including volume/OI/depth where the exchange publishes it."""
        return self._kite.quote(self._qualified(symbols, exchange))

    def get_ltp(self, symbols: List[str], *, exchange: str | None = None) -> Dict[str, float]:
        raw = self._kite.ltp(self._qualified(symbols, exchange))
        return {k.split(":", 1)[-1]: v["last_price"] for k, v in raw.items()}

    def get_ohlcv(self, symbols: List[str], *, exchange: str | None = None) -> Dict[str, Any]:
        return self._kite.ohlc(self._qualified(symbols, exchange))

    def get_historical(
        self,
        instrument_token: int,
        from_date: str,
        to_date: str,
        interval: str = "day",
        continuous: bool = False,
        oi: bool = False,
    ) -> pd.DataFrame:
        raw = self._kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_date,
            to_date=to_date,
            interval=interval,
            continuous=continuous,
            oi=oi,
        )
        if not raw:
            return pd.DataFrame()
        df = pd.DataFrame(raw)
        df.rename(columns={"date": "timestamp"}, inplace=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        return df

    # -- Order Operations ---------------------------------------------------

    def place_order(
        self,
        symbol: str,
        transaction_type: str,
        quantity: int,
        order_type: str = "MARKET",
        price: Optional[float] = None,
        product: Optional[str] = None,
        tag: str = "simplequant",
    ) -> str:
        # This assertion deliberately happens before parameter construction or
        # any broker SDK call. Environment flags and upstream arming cannot
        # bypass it.
        assert_live_execution_allowed("kite.place_order")

        product = product or settings.product_type
        params: Dict[str, Any] = {
            "variety": KiteConnect.VARIETY_REGULAR,
            "exchange": settings.exchange,
            "tradingsymbol": symbol,
            "transaction_type": (
                KiteConnect.TRANSACTION_TYPE_BUY
                if transaction_type.upper() == "BUY"
                else KiteConnect.TRANSACTION_TYPE_SELL
            ),
            "quantity": quantity,
            "product": product,
            "order_type": (
                KiteConnect.ORDER_TYPE_MARKET
                if order_type.upper() == "MARKET"
                else KiteConnect.ORDER_TYPE_LIMIT
            ),
            "tag": tag,
        }
        if order_type.upper() == "LIMIT" and price is not None:
            params["price"] = price
        order_id: str = self._kite.place_order(**params)
        log.info("order_placed", symbol=symbol, side=transaction_type, qty=quantity, order_id=order_id)
        return order_id

    def cancel_order(self, order_id: str) -> str:
        # Cancellation is also a mutation; cancelling a protective order can
        # increase risk, so it is not exempted from the lock.
        assert_live_execution_allowed("kite.cancel_order")
        return self._kite.cancel_order(variety=KiteConnect.VARIETY_REGULAR, order_id=order_id)

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        orders = self._kite.orders()
        for order in orders:
            if order["order_id"] == order_id:
                return order
        return {}

    def get_orders(self) -> List[Dict[str, Any]]:
        return self._kite.orders()

    def get_positions(self) -> Dict[str, List[Dict[str, Any]]]:
        return self._kite.positions()

    def get_holdings(self) -> List[Dict[str, Any]]:
        return self._kite.holdings()

    def get_margins(self) -> Dict[str, Any]:
        return self._kite.margins()

    def get_profile(self) -> Dict[str, Any]:
        return self._kite.profile()

    def get_trades(self) -> List[Dict[str, Any]]:
        return self._kite.trades()

    def get_gtts(self) -> List[Dict[str, Any]]:
        return self._kite.get_gtts()

    def get_auction_instruments(self) -> List[Dict[str, Any]]:
        return self._kite.get_auction_instruments()

    def get_order_margins(self, orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self._kite.order_margins(orders)

    def get_basket_order_margins(
        self,
        orders: List[Dict[str, Any]],
        *,
        consider_positions: bool = True,
        mode: str | None = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"consider_positions": consider_positions}
        if mode is not None:
            kwargs["mode"] = mode
        return self._kite.basket_order_margins(orders, **kwargs)

    def get_virtual_contract_note(self, orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self._kite.get_virtual_contract_note(orders)

    # -- WebSocket ----------------------------------------------------------

    def get_ticker(self, on_ticks, on_connect, on_close, on_error=None) -> KiteTicker:
        ticker = KiteTicker(api_key=self._api_key, access_token=self._access_token)
        ticker.on_ticks = on_ticks
        ticker.on_connect = on_connect
        ticker.on_close = on_close
        if on_error:
            ticker.on_error = on_error
        return ticker

    # -- Utility ------------------------------------------------------------

    def is_connected(self) -> bool:
        return bool(self._access_token)

    def batch_quotes(self, symbols: list[str], *, exchange: str | None = None) -> dict[str, dict]:
        """Normalized full Kite quotes without discarding broker-published fields."""
        if not symbols:
            return {}
        try:
            instruments = self._qualified(symbols, exchange)
            raw = self._kite.quote(instruments)
            result: dict[str, dict] = {}
            for key, val in raw.items():
                sym = key.split(":", 1)[-1]
                ohlc = val.get("ohlc", {}) or {}
                price = float(val.get("last_price") or 0.0)
                prev = float(ohlc.get("close") or 0.0)
                result[sym] = {
                    "ltp": val.get("last_price", 0.0),
                    "open": ohlc.get("open", 0.0),
                    "high": ohlc.get("high", 0.0),
                    "low": ohlc.get("low", 0.0),
                    "close": ohlc.get("close", 0.0),
                    "volume": val.get("volume", 0),
                    "average_price": val.get("average_price", 0.0),
                    "last_quantity": val.get("last_quantity", 0),
                    "buy_quantity": val.get("buy_quantity", 0),
                    "sell_quantity": val.get("sell_quantity", 0),
                    "oi": val.get("oi", 0),
                    "oi_day_high": val.get("oi_day_high", 0),
                    "oi_day_low": val.get("oi_day_low", 0),
                    # Consumers use this normalized field as percentage change.
                    # Kite's net_change is an absolute price change, not a percent.
                    "change": (price - prev) / prev * 100 if prev > 0 else 0.0,
                    "depth": val.get("depth") or {},
                    "timestamp": val.get("timestamp"),
                    "last_trade_time": val.get("last_trade_time"),
                    "instrument_token": val.get("instrument_token"),
                    "source": "kite",
                    "raw": dict(val),
                }
            return result
        except Exception as exc:
            log.warning("batch_quotes_failed", symbols_count=len(symbols), error=str(exc))
            return {}

    @property
    def raw(self) -> _GuardedKiteProxy:
        """Guarded escape hatch: reads pass through; broker mutations do not."""
        return self._kite
