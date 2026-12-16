"""Read-only Upstox market-data client (Analytics Token only; no trading, ever).

Why Upstox: its API Usage Policy (preserved with SHA-256 in
/Users/apple/QuantTermResearch/source-terms-20261130b/) states that private use
needs no separate exchange licence. Storing data locally, keeping it without a
retention limit, backtesting, ML research and paper trading are allowed "for your
own private use only". Redistribution, showing the data to others, and giving
third parties access are not allowed. See docs/research/upstox_integration_2026-11-30.md.

Safety properties, each tested in tests/test_upstox_client.py:

* **Read-only by construction.** Only GET requests to an explicit allowlist of
  market-data paths are possible. Order, GTT, portfolio, user, payment and IPO
  paths cannot be called, whatever the caller passes.
* **Analytics Token only.** It is read from ``UPSTOX_ANALYTICS_TOKEN`` (the
  environment or the host .env), sent only as the Bearer header, never logged,
  and redacted from every error string.
* **Source permission** is checked through ``data.source_permissions`` on every URL.
* **No redirects.** Requests never follow a redirect: a 3xx is an error, so
  every GET that is sent is one that passed the allowlist and the limiter
  (review QT-04). The prepared URL is re-checked (https, exact host, decoded
  path equal to the allowlisted path) before it is sent.
* **Rate limits**: 50/s, 500/min and 2,000 per 30 min for the standard group
  (rate-limiting page). The client paces at 80% of each window and honours
  ``Retry-After`` on HTTP 429 without shortening it. After repeated 429s a
  circuit opens until a cooldown deadline (at least the longest window), then
  lets one probe through (QT-10). Pacing and the circuit live on the limiter,
  and clients built without an explicit limiter share one per process.
  **Cross-process sharing is not provided**: one Upstox consumer process at a
  time until the collector substitution (A2-b) adds its own design.
* **Error codes** from Upstox are exported only when they have the documented
  shape (``UDAPI100011``); anything else becomes a local code, so an echoed
  secret can never reach a manifest, a report or the console (QT-05). A
  malformed error envelope is a typed ``UpstoxError`` (QT-11).
* **Provenance** for every response: endpoint, parameters, HTTP status, body
  SHA-256, fetch time, token kind and client version. Raw market data is not to
  be sent to external AI services (redistribution).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from email.utils import parsedate_to_datetime
from math import isfinite
from urllib.parse import quote, unquote, urlencode, urlsplit

from data import source_permissions as SP

BASE = "https://api.upstox.com"
ASSETS = "https://assets.upstox.com/market-quote/instruments/exchange/"
TOKEN_ENV = "UPSTOX_ANALYTICS_TOKEN"
CLIENT_VERSION = "upstox_client.v2"
API_HOST = "api.upstox.com"

# Read-only market-data endpoints the Analytics Token supports (analytics-token page:
# Market Quote, Historical Data, Market Information, Fundamentals, News; GET only).
_ALLOWED_PATHS = tuple(re.compile(p) for p in (
    r"^/v3/historical-candle/[A-Z0-9_]+\|[A-Za-z0-9 _&.\-]+/(minutes|hours|days|weeks|months)/\d{1,3}/\d{4}-\d{2}-\d{2}(/\d{4}-\d{2}-\d{2})?$",
    r"^/v3/historical-candle/intraday/[A-Z0-9_]+\|[A-Za-z0-9 _&.\-]+/(minutes|hours|days)/\d{1,3}$",
    r"^/v3/market-quote/(quotes|ohlc|ltp)$",
    r"^/v2/market/holidays(/\d{4}-\d{2}-\d{2})?$",
    r"^/v2/market/timings/\d{4}-\d{2}-\d{2}$",
    r"^/v2/market/status/[A-Z_]+$",
    r"^/v2/fundamentals/[A-Z0-9]{12}/(balance-sheet|income-statement|cash-flow|corporate-actions|key-ratios"
    r"|share-holdings|company-profile|competitors)$",
    r"^/v2/news$",
    r"^/v2/instruments/search$",
))
_INSTRUMENT_FILES = frozenset({"NSE.json.gz", "BSE.json.gz", "complete.json.gz", "suspended-instrument.json.gz",
                               "global.json.gz"})

# Standard API group (rate-limiting page): 50/s, 500/min, 2,000/30 min. Paced at 80%.
STANDARD_LIMITS = ((1.0, 50), (60.0, 500), (1800.0, 2000))
PACING_SHARE = 0.8
MAX_CONSECUTIVE_429 = 3
RETRY_AFTER_MAX_BLOCK_S = 300.0     # a longer Retry-After opens the circuit instead of blocking the caller

# Per-field shapes, checked BEFORE a path is built (QT-04): a value can never carry another segment.
_KEY_RE = re.compile(r"[A-Z0-9_]+\|[A-Za-z0-9 _&.\-]+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_EXCHANGE_RE = re.compile(r"[A-Z_]{2,16}")
_ISIN_RE = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")
_UNITS = frozenset({"minutes", "hours", "days", "weeks", "months"})
_FUNDAMENTAL_KINDS = frozenset({"balance-sheet", "income-statement", "cash-flow", "corporate-actions", "key-ratios",
                                "share-holdings", "company-profile", "competitors"})
# Upstox's documented error codes look like UDAPI100011. Anything else is not exported verbatim.
_ERROR_CODE_RE = re.compile(r"[A-Z][A-Z0-9_]{2,39}")


class UpstoxRefused(RuntimeError):
    """A request this client will not make (not read-only, not allowlisted, no permission, circuit open)."""


class UpstoxError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, code: str = "", provenance: dict | None = None,
                 detail: str = "", elapsed_s: float | None = None, exception_class: str = ""):
        super().__init__(message)
        self.status, self.code, self.provenance = status, code, provenance or {}
        # Sanitized diagnostics (1 Dec: 13 TRANSPORT failures were unclassifiable). ``detail`` is a fixed
        # category from ``transport_category``; ``exception_class`` a Python class name. Neither carries a
        # message, a host address, a URL or a token.
        self.detail, self.elapsed_s, self.exception_class = detail, elapsed_s, exception_class


TRANSPORT_CATEGORIES = ("DNS", "PROXY", "TLS", "CONNECT_TIMEOUT", "READ_TIMEOUT", "CONNECTION_REFUSED",
                        "CONNECTION_RESET", "NETWORK_UNREACHABLE", "INCOMPLETE_BODY", "CONNECT_FAILED",
                        "OTHER_TRANSPORT")


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """The exception, its causes and contexts, and the exceptions requests/urllib3 keep in ``args``/``reason``."""
    out: list[BaseException] = []
    todo = [exc]
    while todo and len(out) < 32:
        e = todo.pop(0)
        # ``reason`` is not always an exception: ssl.SSLError.reason is a string such as
        # 'UNEXPECTED_EOF_WHILE_READING' (14 Dec 22:50: a TLS EOF crashed the tick here instead of recording TLS).
        if not isinstance(e, BaseException) or any(e is x for x in out):
            continue
        out.append(e)
        todo += [e.__cause__, e.__context__, getattr(e, "reason", None)]
        todo += [a for a in getattr(e, "args", ()) if isinstance(a, BaseException)]
    return [e for e in out if isinstance(e, BaseException)]


def transport_category(exc: BaseException) -> str:
    """One of ``TRANSPORT_CATEGORIES`` for a failed request. The message is read only to classify, never kept:
    it can carry hosts, addresses or (in a URL) a token. Ordered from most to least specific."""
    import socket
    import ssl
    chain = _exception_chain(exc)
    names = {type(e).__name__ for e in chain}
    text = " ".join(str(e).lower() for e in chain)
    errnos = {getattr(e, "errno", None) for e in chain}
    if (any(isinstance(e, socket.gaierror) for e in chain) or "NameResolutionError" in names
            or any(t in text for t in ("nodename nor servname", "name or service not known",
                                       "temporary failure in name resolution", "failed to resolve"))):
        return "DNS"
    if "ProxyError" in names:
        return "PROXY"
    if any(isinstance(e, ssl.SSLError) for e in chain) or "SSLError" in names:
        return "TLS"
    if names & {"ConnectTimeout", "ConnectTimeoutError"}:
        return "CONNECT_TIMEOUT"
    if names & {"ReadTimeout", "ReadTimeoutError"} or any(isinstance(e, (TimeoutError, socket.timeout))
                                                           for e in chain):
        return "READ_TIMEOUT"
    if any(isinstance(e, ConnectionRefusedError) for e in chain) or "connection refused" in text:
        return "CONNECTION_REFUSED"
    if (any(isinstance(e, ConnectionResetError) for e in chain) or "RemoteDisconnected" in names
            or "connection reset" in text or "connection aborted" in text):
        return "CONNECTION_RESET"
    if errnos & {50, 51, 64, 65, 101, 113} or "network is unreachable" in text or "no route to host" in text:
        return "NETWORK_UNREACHABLE"
    if names & {"ChunkedEncodingError", "IncompleteRead", "ProtocolError", "ContentDecodingError"}:
        return "INCOMPLETE_BODY"
    if names & {"NewConnectionError", "ConnectionError", "MaxRetryError"}:
        return "CONNECT_FAILED"
    return "OTHER_TRANSPORT"


def _transport_error(exc: BaseException, token: str | None, started: float) -> "UpstoxError":
    return UpstoxError(_redact(f"{type(exc).__name__}: {exc}", token), code="TRANSPORT",
                       detail=transport_category(exc), elapsed_s=round(time.monotonic() - started, 3),
                       exception_class=type(exc).__name__)


def _header(resp, name: str) -> str | None:
    """One response header as text (the server Date for clock checks), or None."""
    value = (getattr(resp, "headers", None) or {}).get(name)
    return str(value)[:64] if value else None


def _redact(text: str, token: str | None) -> str:
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "Bearer <redacted>", str(text))
    return text.replace(token, "<redacted>") if token else text


def _safe_code(raw: Any, token: str | None) -> str:
    """An upstream error code only when it has the documented shape and carries no secret (QT-05)."""
    if isinstance(raw, str) and _ERROR_CODE_RE.fullmatch(raw) and not (token and token in raw):
        return raw
    return "UNRECOGNISED_ERROR_CODE"


def _field(name: str, value: Any, pattern: re.Pattern | frozenset) -> str:
    text = str(value)
    ok = text in pattern if isinstance(pattern, frozenset) else bool(pattern.fullmatch(text))
    if not ok:
        raise UpstoxRefused(f"invalid {name}")
    return text


def _iso_date(name: str, value: Any) -> str:
    text = _field(name, value, _DATE_RE)
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise UpstoxRefused(f"invalid {name}") from None
    return text


def _interval(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 999:
        raise UpstoxRefused("invalid interval")
    return value


def _retry_after_seconds(value: Any, attempt: int) -> float:
    """Seconds from a Retry-After header (delta-seconds or HTTP-date); else exponential backoff."""
    if value:
        try:
            secs = float(value)
        except (TypeError, ValueError):
            try:
                secs = (parsedate_to_datetime(str(value)) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, IndexError):
                secs = float("nan")
        if isfinite(secs):
            return max(0.0, secs)
    return 2.0 ** attempt


def load_token(env: Mapping[str, str] | None = None, env_file: str | os.PathLike | None = None) -> str | None:
    """The Analytics Token from the environment, else the host .env (that one key only). Never printed."""
    env = os.environ if env is None else env
    tok = (env.get(TOKEN_ENV) or "").strip()
    if tok:
        return tok
    path = Path(env_file or env.get("QT_HOST_ENV_FILE") or (Path(__file__).resolve().parents[1] / ".env"))
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(TOKEN_ENV + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    except OSError:
        return None
    return None


@dataclass
class RateLimiter:
    limits: Sequence[tuple[float, int]] = STANDARD_LIMITS
    share: float = PACING_SHARE
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _stamps: deque = field(default_factory=deque)
    # Rate-limit circuit (QT-10), kept with the pacing state so that clients sharing a limiter share it.
    consecutive_429: int = 0
    cooldown_until: float = 0.0

    def acquire(self) -> float:
        """Block until a request fits every window at the pacing share; returns seconds waited."""
        waited = 0.0
        horizon = max(w for w, _ in self.limits)
        while True:
            now = self.clock()
            while self._stamps and now - self._stamps[0] >= horizon:
                self._stamps.popleft()
            delay = 0.0
            for window, cap in self.limits:
                allowed = max(1, int(cap * self.share))
                inside = [t for t in self._stamps if now - t < window]
                if len(inside) >= allowed:
                    delay = max(delay, window - (now - inside[-allowed]))
            if delay <= 0:
                self._stamps.append(now)
                return waited
            self.sleep(delay)
            waited += delay


_SHARED_LIMITER: RateLimiter | None = None


def shared_limiter() -> RateLimiter:
    """One limiter (pacing + circuit) per process for clients built without an explicit limiter."""
    global _SHARED_LIMITER
    if _SHARED_LIMITER is None:
        _SHARED_LIMITER = RateLimiter()
    return _SHARED_LIMITER


@dataclass
class Response:
    data: Any
    provenance: dict


class UpstoxClient:
    """GET-only client. ``session`` is injectable for tests (needs ``.get(url, headers=, timeout=)``)."""

    def __init__(self, token: str | None = None, *, session=None, limiter: RateLimiter | None = None,
                 timeout: float = 30.0, max_retries: int = 3):
        self._token = token if token is not None else load_token()
        if session is None:
            import requests
            session = requests.Session()
        self._s = session
        self._limiter = limiter or shared_limiter()
        self._timeout = timeout
        self._max_retries = max_retries
        # Every wire attempt (retries included) is counted; a caller may cap them (review UPX-07).
        self.wire_sent = 0
        self.wire_cap: int | None = None

    def _spend(self) -> None:
        if self.wire_cap is not None and self.wire_sent >= self.wire_cap:
            raise UpstoxRefused("request budget exhausted")
        self.wire_sent += 1

    # ------------------------------------------------------------ plumbing
    @staticmethod
    def _check_path(path: str) -> None:
        # Parameters travel only through ``params``: a query, fragment or escape in the path is refused
        # so that the allowlisted path is exactly the path requested.
        if any(ch in path for ch in "?#%\\") or ".." in path:
            raise UpstoxRefused(f"path must not carry a query, fragment, escape or traversal: {path}")
        if not any(p.fullmatch(path) for p in _ALLOWED_PATHS):
            raise UpstoxRefused(f"not an allowlisted read-only market-data path: {path}")

    def _open_circuit(self, seconds: float) -> None:
        lim = self._limiter
        lim.consecutive_429 = MAX_CONSECUTIVE_429
        lim.cooldown_until = max(lim.cooldown_until, lim.clock() + seconds)

    def _get(self, path: str, params: Mapping[str, Any] | None = None, *, auth: bool = True) -> Response:
        if path.startswith("http"):
            raise UpstoxRefused("pass a path, not a URL")
        try:
            self._check_path(path)
        except UpstoxRefused as exc:
            raise UpstoxRefused(_redact(str(exc), self._token)) from None
        lim = self._limiter
        if lim.consecutive_429 >= MAX_CONSECUTIVE_429:
            if lim.clock() < lim.cooldown_until:
                raise UpstoxRefused("rate-limit circuit open: wait for the cooldown deadline")
            lim.consecutive_429 = MAX_CONSECUTIVE_429 - 1      # cooldown over: one probe; a 429 reopens at once
        if auth and not self._token:
            raise UpstoxRefused(f"no Analytics Token configured ({TOKEN_ENV})")
        # '|' in instrument keys is sent percent-encoded (%7C), as in Upstox's own examples.
        url = BASE + quote(path, safe="/_.-&") + (("?" + urlencode(params, safe=",")) if params else "")
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != API_HOST or unquote(parts.path) != path or parts.fragment:
            raise UpstoxRefused("prepared URL does not match the allowlisted path")
        SP.require(url)
        headers = {"Accept": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {self._token}"
        safe_params = {str(k): _redact(str(v), self._token) for k, v in (params or {}).items()}
        attempt = 0
        while True:
            self._spend()
            lim.acquire()
            fetched_at = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            try:
                resp = self._s.get(url, headers=headers, timeout=self._timeout, allow_redirects=False)
            except Exception as exc:
                raise _transport_error(exc, self._token, started) from None
            body = resp.content or b""
            prov = {"source_id": "upstox_api", "endpoint": _redact(path, self._token), "params": safe_params,
                    "http_status": resp.status_code, "fetched_at": fetched_at,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "server_date": _header(resp, "Date"),
                    "body_sha256": hashlib.sha256(body).hexdigest(), "token_kind": "analytics" if auth else "none",
                    "client_version": CLIENT_VERSION}
            if 300 <= resp.status_code < 400:
                # Never followed: the destination was not checked against the allowlist or the limiter (QT-04).
                raise UpstoxError(f"redirect refused (HTTP {resp.status_code})", status=resp.status_code,
                                  code="REDIRECT_REFUSED", provenance=prov)
            if resp.status_code == 429:
                lim.consecutive_429 += 1
                headers_in = getattr(resp, "headers", None) or {}
                pause = _retry_after_seconds(headers_in.get("Retry-After"), attempt)
                if (lim.consecutive_429 >= MAX_CONSECUTIVE_429 or attempt >= self._max_retries
                        or pause > RETRY_AFTER_MAX_BLOCK_S):
                    self._open_circuit(max(max(w for w, _ in lim.limits), pause))
                    raise UpstoxError("rate limited (HTTP 429); circuit opened", status=429, code="RATE_LIMITED",
                                      provenance=prov)
                lim.sleep(pause)                                # honoured in full, never shortened (QT-10)
                attempt += 1
                continue
            lim.consecutive_429 = 0
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except ValueError:
                raise UpstoxError("response is not JSON", status=resp.status_code, code="PARSER_CHANGED",
                                  provenance=prov) from None
            if resp.status_code >= 400 or (isinstance(payload, dict) and payload.get("status") == "error"):
                errs = payload.get("errors") if isinstance(payload, dict) else None
                first = errs[0] if isinstance(errs, list) and errs and isinstance(errs[0], dict) else None
                if first is not None and first.get("errorCode") is not None:
                    code = _safe_code(first.get("errorCode"), self._token)
                elif errs is not None and first is None:
                    code = "MALFORMED_ERROR_ENVELOPE"           # QT-11: typed, never a KeyError
                else:
                    code = f"HTTP_{resp.status_code}"
                raise UpstoxError(_redact(f"Upstox error {code} on {path}", self._token), status=resp.status_code,
                                  code=code, provenance=prov)
            return Response(payload.get("data") if isinstance(payload, dict) and "data" in payload else payload, prov)

    # ------------------------------------------------------------ endpoints
    def historical_candles(self, instrument_key: str, unit: str, interval: int, to_date: str,
                           from_date: str | None = None) -> Response:
        key, u, n = _field("instrument key", instrument_key, _KEY_RE), _field("unit", unit, _UNITS), _interval(interval)
        to = _iso_date("to_date", to_date)
        frm = _iso_date("from_date", from_date) if from_date else None
        return self._get(f"/v3/historical-candle/{key}/{u}/{n}/{to}" + (f"/{frm}" if frm else ""))

    def intraday_candles(self, instrument_key: str, unit: str = "minutes", interval: int = 1) -> Response:
        key, u, n = _field("instrument key", instrument_key, _KEY_RE), _field("unit", unit, _UNITS), _interval(interval)
        return self._get(f"/v3/historical-candle/intraday/{key}/{u}/{n}")

    def quotes(self, instrument_keys: Sequence[str], kind: str = "quotes", interval: str | None = None) -> Response:
        if kind not in ("quotes", "ohlc", "ltp"):
            raise UpstoxRefused(f"unknown quote kind {kind}")
        keys = list(instrument_keys)
        if not 1 <= len(keys) <= 500:
            raise UpstoxRefused("between 1 and 500 instrument keys per quote request")
        params = {"instrument_key": ",".join(keys)}
        if kind == "ohlc":
            params["interval"] = interval or "1d"
        return self._get(f"/v3/market-quote/{kind}", params)

    def holidays(self, date: str | None = None) -> Response:
        return self._get("/v2/market/holidays" + (f"/{_iso_date('date', date)}" if date else ""))

    def timings(self, date: str) -> Response:
        return self._get(f"/v2/market/timings/{_iso_date('date', date)}")

    def market_status(self, exchange: str = "NSE") -> Response:
        return self._get(f"/v2/market/status/{_field('exchange', exchange, _EXCHANGE_RE)}")

    def fundamentals(self, isin: str, kind: str, **params) -> Response:
        isin, kind = _field("ISIN", isin, _ISIN_RE), _field("fundamentals kind", kind, _FUNDAMENTAL_KINDS)
        return self._get(f"/v2/fundamentals/{isin}/{kind}", params or None)

    def news(self, instrument_keys: Sequence[str], page_number: int = 1, page_size: int = 20) -> Response:
        keys = list(instrument_keys)
        if not 1 <= len(keys) <= 30:
            raise UpstoxRefused("between 1 and 30 instrument keys per news request")
        return self._get("/v2/news", {"category": "instrument_keys", "instrument_keys": ",".join(keys),
                                      "page_number": page_number, "page_size": page_size})

    def search_instruments(self, query: str, **params) -> Response:
        return self._get("/v2/instruments/search", {"query": query, **params})

    def instrument_file(self, name: str, keep: Callable[[dict], bool] | None = None) -> tuple[list, dict]:
        """Public BOD instrument master (no token).

        ``keep`` filters rows while parsing, element by element, so only the kept
        rows are ever built (the full NSE file is 85,845 rows: about 270 MB peak
        when parsed whole, measured 30 Nov)."""
        if name not in _INSTRUMENT_FILES:
            raise UpstoxRefused(f"unknown instrument file {name}")
        url = ASSETS + name
        SP.require(url)
        self._spend()
        self._limiter.acquire()
        started = time.monotonic()
        try:
            resp = self._s.get(url, headers={"Accept": "application/octet-stream"}, timeout=self._timeout,
                               allow_redirects=False)
        except Exception as exc:
            raise _transport_error(exc, self._token, started) from None
        body = resp.content or b""
        prov = {"source_id": "upstox_api", "endpoint": url, "http_status": resp.status_code,
                "fetched_at": datetime.now(timezone.utc).isoformat(), "server_date": _header(resp, "Date"),
                "body_sha256": hashlib.sha256(body).hexdigest(), "token_kind": "none", "client_version": CLIENT_VERSION}
        if resp.status_code != 200:
            code = "REDIRECT_REFUSED" if 300 <= resp.status_code < 400 else f"HTTP_{resp.status_code}"
            raise UpstoxError(f"instrument file {name}: HTTP {resp.status_code}", status=resp.status_code, code=code,
                              provenance=prov)
        try:
            text = gzip.decompress(body).decode("utf-8")
            if keep is None:
                return json.loads(text), prov
            return [row for row in _iter_json_array(text) if isinstance(row, dict) and keep(row)], prov
        except (OSError, EOFError, ValueError):
            raise UpstoxError(f"instrument file {name} is not gzip JSON", status=200, code="PARSER_CHANGED",
                              provenance=prov) from None

    def health(self) -> dict:
        """One cheap authenticated call; classified with data.egress, never raising."""
        from data.egress import classify_failure
        t0 = time.monotonic()
        try:
            self.market_status("NSE")
            return {"source": "upstox_api", "ok": True, "latency_s": round(time.monotonic() - t0, 3)}
        except UpstoxRefused as exc:
            return {"source": "upstox_api", "ok": False, "class": "NOT_CONFIGURED_OR_REFUSED",
                    "detail": _redact(str(exc), self._token)}
        except UpstoxError as exc:
            return {"source": "upstox_api", "ok": False, "status": exc.status,
                    "code": _safe_code(exc.code, self._token),
                    "class": classify_failure(_redact(str(exc), self._token), status_code=exc.status)}


def _iter_json_array(text: str):
    """The elements of exactly one top-level JSON array, decoded one at a time (review UPX-10).

    The array must be the whole document: elements are separated by single
    commas, and nothing but whitespace may follow the closing bracket."""
    dec = json.JSONDecoder()
    ws = " \t\r\n"
    n = len(text)
    i = 0
    while i < n and text[i] in ws:
        i += 1
    if i >= n or text[i] != "[":
        raise ValueError("not a top-level JSON array")
    i += 1
    first = True
    while True:
        while i < n and text[i] in ws:
            i += 1
        if i >= n:
            raise ValueError("unterminated JSON array")
        if text[i] == "]":
            if text[i + 1:].strip(ws):
                raise ValueError("content after the top-level array")
            return
        if not first:
            if text[i] != ",":
                raise ValueError("missing separator between array elements")
            i += 1
            while i < n and text[i] in ws:
                i += 1
        obj, i = dec.raw_decode(text, i)
        first = False
        yield obj


# ---------------------------------------------------------------- normalisers
def candles_to_rows(candles: Sequence[Sequence[Any]]) -> tuple[list[dict], list[str]]:
    """Upstox candle arrays -> rows (oldest first) and a list of integrity issues (never repaired here)."""
    rows, issues, seen = [], [], set()
    for c in candles or []:
        if not isinstance(c, (list, tuple)) or len(c) < 6:
            issues.append(f"short candle {str(c)[:80]!r}")
            continue
        ts = str(c[0])
        try:
            o, h, l, cl = (float(x) for x in c[1:5])
            v = float(c[5]) if c[5] is not None else None
            oi = float(c[6]) if len(c) > 6 and c[6] is not None else None
        except (TypeError, ValueError):
            issues.append(f"unparseable candle at {ts[:40]!r}")
            continue
        if not all(isfinite(x) for x in (o, h, l, cl)):
            issues.append(f"unparseable candle at {ts[:40]!r}")
            continue
        if ts in seen:
            issues.append(f"duplicate timestamp {ts}")
            continue
        seen.add(ts)
        if min(o, h, l, cl) <= 0:
            issues.append(f"non-positive price at {ts}")
        if h < max(o, cl) - 1e-9 or l > min(o, cl) + 1e-9 or h < l:
            issues.append(f"inconsistent OHLC at {ts}")
        if v is not None and v < 0:
            issues.append(f"negative volume at {ts}")
        rows.append({"timestamp": ts, "date": ts[:10], "open": o, "high": h, "low": l, "close": cl,
                     "volume": v, "oi": oi})
    rows.sort(key=lambda r: r["timestamp"])
    return rows, issues


def fundamentals_provenance(kind: str) -> dict:
    """Upstox fundamentals carry period labels only: no publication date, no revision history."""
    return {"pit_status": "CURRENT_REVISED_UNDATED", "historical_research_use": False,
            "why": "period labels (e.g. 'Mar 2025') without publication timestamps or revision history; values may be "
                   "restated. Usable for current analysis only, never for historical predictive research.",
            "kind": kind}


def _dmy(value: Any) -> str | None:
    try:
        return datetime.strptime(str(value).strip(), "%d %b %Y").date().isoformat()
    except (TypeError, ValueError):
        return None


def corporate_actions_to_events(data: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[str]]:
    """Upstox corporate actions -> normalised events. The ex-date is required; nothing is inferred.

    Dividends keep their cash amount. Bonus and split events keep the ratio as
    published; converting a ratio into a share factor is left to the panel's
    adjudicated CA parser (research.panel.fullpanel.parse_share_count_subject),
    so that there is one rulebook for share factors. Rights are carried as
    UNRESOLVED (they are value transfers, not factors). Each event keeps its
    announcement date, the earliest date it was public (day precision).
    """
    events, issues = [], []
    for item in data or []:
        details = {str(d.get("name", "")).strip().lower(): d.get("value") for d in item.get("event_details") or []}
        kind = str(item.get("name") or "").strip().lower()
        ex = _dmy(item.get("expiry_date")) or _dmy(details.get("ex dividend date")) or _dmy(details.get("ex date"))
        if ex is None:
            issues.append(f"{kind or 'unknown'} without a parsable ex-date: {item.get('expiry_date')!r}")
            continue
        ev = {"kind": kind, "ex_date": ex, "announced": _dmy(details.get("announcement date")),
              "record_date": _dmy(details.get("record date")), "amount": item.get("amount"),
              "ratio": item.get("ratio"), "details": details.get("details"), "source_id": "upstox_api"}
        if kind == "dividend":
            if not isinstance(item.get("amount"), (int, float)) or item["amount"] <= 0:
                issues.append(f"dividend on {ex} without a positive amount")
                continue
        elif kind in ("bonus", "split"):
            if not item.get("ratio"):
                issues.append(f"{kind} on {ex} without a ratio")
                continue
        else:
            ev["status"] = "UNRESOLVED"
        events.append(ev)
    events.sort(key=lambda e: e["ex_date"])
    return events, issues
