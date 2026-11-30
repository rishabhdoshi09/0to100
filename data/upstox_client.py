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
* **Rate limits**: 50/s, 500/min and 2,000 per 30 min for the standard group
  (rate-limiting page). The client paces at 80% of each window, honours
  ``Retry-After`` on HTTP 429, and opens a circuit after repeated 429s so that
  repeated breaches cannot trigger a suspension of API access.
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
from urllib.parse import quote, urlencode

from data import source_permissions as SP

BASE = "https://api.upstox.com"
ASSETS = "https://assets.upstox.com/market-quote/instruments/exchange/"
TOKEN_ENV = "UPSTOX_ANALYTICS_TOKEN"
CLIENT_VERSION = "upstox_client.v1"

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


class UpstoxRefused(RuntimeError):
    """A request this client will not make (not read-only, not allowlisted, no permission, circuit open)."""


class UpstoxError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, code: str = "", provenance: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.provenance = status, code, provenance or {}


def _redact(text: str, token: str | None) -> str:
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "Bearer <redacted>", str(text))
    return text.replace(token, "<redacted>") if token else text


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
        self._limiter = limiter or RateLimiter()
        self._timeout = timeout
        self._max_retries = max_retries
        self._consecutive_429 = 0

    # ------------------------------------------------------------ plumbing
    @staticmethod
    def _check_path(path: str) -> None:
        # Parameters travel only through ``params``: a query, fragment or escape in the path is refused
        # so that the allowlisted path is exactly the path requested.
        if any(ch in path for ch in "?#%\\") or ".." in path:
            raise UpstoxRefused(f"path must not carry a query, fragment, escape or traversal: {path}")
        if not any(p.fullmatch(path) for p in _ALLOWED_PATHS):
            raise UpstoxRefused(f"not an allowlisted read-only market-data path: {path}")

    def _get(self, path: str, params: Mapping[str, Any] | None = None, *, auth: bool = True) -> Response:
        if path.startswith("http"):
            raise UpstoxRefused("pass a path, not a URL")
        self._check_path(path)
        if self._consecutive_429 >= MAX_CONSECUTIVE_429:
            raise UpstoxRefused("rate-limit circuit open: stop and wait for the windows to reset")
        if auth and not self._token:
            raise UpstoxRefused(f"no Analytics Token configured ({TOKEN_ENV})")
        # '|' in instrument keys is sent percent-encoded (%7C), as in Upstox's own examples.
        url = BASE + quote(path, safe="/_.-&") + (("?" + urlencode(params, safe=",")) if params else "")
        SP.require(url)
        headers = {"Accept": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {self._token}"
        attempt = 0
        while True:
            self._limiter.acquire()
            fetched_at = datetime.now(timezone.utc).isoformat()
            try:
                resp = self._s.get(url, headers=headers, timeout=self._timeout)
            except Exception as exc:
                raise UpstoxError(_redact(f"{type(exc).__name__}: {exc}", self._token), code="TRANSPORT") from None
            body = resp.content or b""
            prov = {"source_id": "upstox_api", "endpoint": path, "params": dict(params or {}),
                    "http_status": resp.status_code, "fetched_at": fetched_at,
                    "body_sha256": hashlib.sha256(body).hexdigest(), "token_kind": "analytics" if auth else "none",
                    "client_version": CLIENT_VERSION}
            if resp.status_code == 429:
                self._consecutive_429 += 1
                if self._consecutive_429 >= MAX_CONSECUTIVE_429 or attempt >= self._max_retries:
                    raise UpstoxError("rate limited (HTTP 429); circuit opened", status=429, code="RATE_LIMITED",
                                      provenance=prov)
                retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                try:
                    pause = float(retry_after) if retry_after else 2.0 ** attempt
                except ValueError:
                    pause = 2.0 ** attempt
                self._limiter.sleep(min(pause, 60.0))
                attempt += 1
                continue
            self._consecutive_429 = 0
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except ValueError:
                raise UpstoxError("response is not JSON", status=resp.status_code, code="PARSER_CHANGED",
                                  provenance=prov) from None
            if resp.status_code >= 400 or (isinstance(payload, dict) and payload.get("status") == "error"):
                errs = payload.get("errors") if isinstance(payload, dict) else None
                code = (errs[0].get("errorCode") if errs and isinstance(errs[0], dict) else "") or f"HTTP_{resp.status_code}"
                raise UpstoxError(_redact(f"Upstox error {code} on {path}", self._token), status=resp.status_code,
                                  code=code, provenance=prov)
            return Response(payload.get("data") if isinstance(payload, dict) and "data" in payload else payload, prov)

    # ------------------------------------------------------------ endpoints
    def historical_candles(self, instrument_key: str, unit: str, interval: int, to_date: str,
                           from_date: str | None = None) -> Response:
        path = f"/v3/historical-candle/{instrument_key}/{unit}/{int(interval)}/{to_date}" + (f"/{from_date}" if from_date else "")
        return self._get(path)

    def intraday_candles(self, instrument_key: str, unit: str = "minutes", interval: int = 1) -> Response:
        return self._get(f"/v3/historical-candle/intraday/{instrument_key}/{unit}/{int(interval)}")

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
        return self._get("/v2/market/holidays" + (f"/{date}" if date else ""))

    def timings(self, date: str) -> Response:
        return self._get(f"/v2/market/timings/{date}")

    def market_status(self, exchange: str = "NSE") -> Response:
        return self._get(f"/v2/market/status/{exchange}")

    def fundamentals(self, isin: str, kind: str, **params) -> Response:
        return self._get(f"/v2/fundamentals/{isin}/{kind}", params or None)

    def news(self, instrument_keys: Sequence[str], page_number: int = 1, page_size: int = 20) -> Response:
        keys = list(instrument_keys)
        if not 1 <= len(keys) <= 30:
            raise UpstoxRefused("between 1 and 30 instrument keys per news request")
        return self._get("/v2/news", {"category": "instrument_keys", "instrument_keys": ",".join(keys),
                                      "page_number": page_number, "page_size": page_size})

    def search_instruments(self, query: str, **params) -> Response:
        return self._get("/v2/instruments/search", {"query": query, **params})

    def instrument_file(self, name: str) -> tuple[list, dict]:
        """Public BOD instrument master (no token)."""
        if name not in _INSTRUMENT_FILES:
            raise UpstoxRefused(f"unknown instrument file {name}")
        url = ASSETS + name
        SP.require(url)
        self._limiter.acquire()
        resp = self._s.get(url, headers={"Accept": "application/octet-stream"}, timeout=self._timeout)
        body = resp.content or b""
        prov = {"source_id": "upstox_api", "endpoint": url, "http_status": resp.status_code,
                "fetched_at": datetime.now(timezone.utc).isoformat(), "body_sha256": hashlib.sha256(body).hexdigest(),
                "token_kind": "none", "client_version": CLIENT_VERSION}
        if resp.status_code != 200:
            raise UpstoxError(f"instrument file {name}: HTTP {resp.status_code}", status=resp.status_code, provenance=prov)
        return json.loads(gzip.decompress(body)), prov

    def health(self) -> dict:
        """One cheap authenticated call; classified with data.egress, never raising."""
        from data.egress import classify_failure
        t0 = time.monotonic()
        try:
            self.market_status("NSE")
            return {"source": "upstox_api", "ok": True, "latency_s": round(time.monotonic() - t0, 3)}
        except UpstoxRefused as exc:
            return {"source": "upstox_api", "ok": False, "class": "NOT_CONFIGURED_OR_REFUSED", "detail": str(exc)}
        except UpstoxError as exc:
            return {"source": "upstox_api", "ok": False, "status": exc.status, "code": exc.code,
                    "class": classify_failure(str(exc), status_code=exc.status)}


# ---------------------------------------------------------------- normalisers
def candles_to_rows(candles: Sequence[Sequence[Any]]) -> tuple[list[dict], list[str]]:
    """Upstox candle arrays -> rows (oldest first) and a list of integrity issues (never repaired here)."""
    rows, issues, seen = [], [], set()
    for c in candles or []:
        if len(c) < 6:
            issues.append(f"short candle {c!r}")
            continue
        ts = str(c[0])
        o, h, l, cl = (float(x) for x in c[1:5])
        v = float(c[5]) if c[5] is not None else None
        oi = float(c[6]) if len(c) > 6 and c[6] is not None else None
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
