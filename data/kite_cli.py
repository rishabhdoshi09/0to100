"""Optional, read-only adapter for Zerodha's official Kite CLI (``kite``, MIT, launched 22 Dec 2026).

What it is for
--------------
Kite CLI signs in with the owner's own Kite user ID, password and 2FA (interactively,
in the owner's terminal) and then serves the Kite REST surface as ``--json`` output,
without a paid Kite Connect app. QuantTerm uses it only as an on-demand market-data
reader: LTP/OHLC/full quotes (5-level depth), instrument resolution, historical
candles and option-chain snapshots. Evaluation: docs/research/kite_cli_evaluation_2026-12-24.md.

Safety properties (each tested in tests/test_kite_cli.py)
---------------------------------------------------------
* **Off unless enabled.** ``QT_KITE_CLI=1`` turns it on; otherwise every call raises
  ``KiteCliError("DISABLED")`` and nothing is executed. QuantTerm never depends on it.
* **Read-only by construction.** argv is built only by the functions below, from an
  allowlist of read commands and flags. Order, GTT, alert, watchlist, portfolio-convert,
  ``request``, ``auth``, ``upgrade``, ``config``, ``stream`` and ``tui`` commands cannot
  be produced, ``--confirm`` can never appear, and a final validator re-checks argv
  before every run. No shell: ``subprocess`` gets an argument list (``shell=False``).
* **No credential handling.** The adapter never runs ``kite auth login`` and never reads
  or writes the CLI's config. The child environment is rebuilt from scratch (HOME, a
  minimal PATH, locale, NO_COLOR): QuantTerm's own ``KITE_API_KEY``/``KITE_ACCESS_TOKEN``
  are never passed, because the CLI lets them override its own session.
* **Pinned binary and version.** ``QT_KITE_CLI_BIN`` or the pinned install under
  ``~/QuantTermTools/kite-cli/``; ``kite --version`` must match ``SUPPORTED_VERSION``.
* **Source permission** through ``data.source_permissions`` (source ``kite_cli``) before
  every network command; the egress guard cannot see a non-Python child.
* **Pacing** at Kite's published limits (quotes 1/s, historical 3/s, other 10/s) with a
  cross-process file lock, so the API, market-ops and autonomy processes share one budget.
* **Bounded**: per-command timeouts, an output-size cap, at most two retries for
  rate-limit/network failures only, and a circuit that opens after repeated failures.
  An expired or missing session is remembered for ``SESSION_RECHECK_S`` so callers fall
  through to other providers without hammering the CLI.
* **Schema validation** of every payload; malformed data raises ``SCHEMA`` (never a
  silently repaired row). Errors carry a code and a redacted, truncated message only.
* **Ephemeral.** Returned market data is never written to disk by this module (Kite
  terms 4(b): no permanent databases without Zerodha's express permission). The only
  files it writes are pacing timestamps.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

ENABLE_ENV = "QT_KITE_CLI"
BIN_ENV = "QT_KITE_CLI_BIN"
STATE_ENV = "QT_KITE_CLI_STATE_DIR"
SUPPORTED_VERSION = re.compile(r"^kite 0\.2\.\d+$")
PINNED_VERSION = "v0.2.11"
DEFAULT_BIN = Path.home() / "QuantTermTools" / "kite-cli" / PINNED_VERSION / "kite"
SOURCE_URL = "https://api-mobile.kite.trade/quote"     # the CLI's embedded api_root
ADAPTER_VERSION = "kite_cli_adapter/1"

EXCHANGES = ("NSE", "BSE", "NFO", "BFO", "CDS", "BCD", "MCX", "NCO")
INTERVALS = ("minute", "3minute", "5minute", "10minute", "15minute", "30minute", "60minute", "day")
MAX_QUOTE, MAX_OHLC_LTP = 500, 1000
MAX_STDOUT = 24 * 1024 * 1024
SESSION_RECHECK_S = 300.0
CIRCUIT_FAILURES, CIRCUIT_COOLDOWN_S = 3, 60.0
#: minimum spacing between calls per Kite rate-limit category (published: 1/s, 3/s, 10/s)
PACING_S = {"quote": 1.05, "historical": 0.35, "other": 0.11, "local": 0.0}

_INSTRUMENT = re.compile(r"^(?:%s):[A-Z0-9][A-Z0-9&_.\- ]{0,48}[A-Z0-9&_.\-]$|^(?:%s):[A-Z0-9]$"
                         % ("|".join(EXCHANGES), "|".join(EXCHANGES)))
_SYMBOL = re.compile(r"^(?:(?:%s):)?[A-Z0-9][A-Z0-9&_.\-]{0,39}$" % "|".join(EXCHANGES))
_UNDERLYING = re.compile(r"^[A-Z][A-Z0-9&\-]{0,19}$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SECRETISH = re.compile(r"(?i)(access_token|api_key|enctoken|authorization|token)([\"'=:\s]+)[^\s\"',}]+")
_LONG_TOKEN = re.compile(r"\b[A-Za-z0-9]{24,}\b")

#: the only (command path, flags-with-values, boolean flags) the adapter may run
_ALLOWED: dict[tuple[str, ...], tuple[frozenset[str], frozenset[str]]] = {
    ("doctor",): (frozenset(), frozenset({"--no-live"})),
    ("market", "ltp"): (frozenset(), frozenset()),
    ("market", "ohlc"): (frozenset(), frozenset()),
    ("market", "quote"): (frozenset(), frozenset()),
    ("market", "resolve"): (frozenset({"--exchange", "--limit"}), frozenset()),
    ("market", "cache", "info"): (frozenset(), frozenset()),
    ("historical", "candles"): (frozenset({"--instrument-token", "--interval", "--from", "--to"}),
                                frozenset({"--oi", "--continuous"})),
    ("options", "chain"): (frozenset({"--expiry", "--strikes"}), frozenset()),
}
_CATEGORY = {("market", "ltp"): "quote", ("market", "ohlc"): "quote", ("market", "quote"): "quote",
             ("options", "chain"): "quote", ("historical", "candles"): "historical",
             ("market", "resolve"): "local", ("market", "cache", "info"): "local", ("doctor",): "other"}
_TIMEOUT_S = {"quote": 20.0, "historical": 45.0, "other": 20.0, "local": 120.0}
_NETWORK_FREE = {("market", "cache", "info"), ("doctor",)}   # doctor --no-live; resolve may download the master


class KiteCliError(RuntimeError):
    """A refused or failed CLI call: ``code`` is stable, ``message`` is redacted and short."""

    def __init__(self, code: str, message: str = ""):
        self.code = code
        self.message = redact(message)[:240]
        super().__init__(f"KITE_CLI_{code}" + (f": {self.message}" if self.message else ""))


@dataclass
class CliResult:
    data: Any
    provenance: dict = field(default_factory=dict)


def redact(text: str) -> str:
    text = _SECRETISH.sub(lambda m: m.group(1) + m.group(2) + "<redacted>", str(text or ""))
    return _LONG_TOKEN.sub("<redacted>", text)


def enabled(env: dict | None = None) -> bool:
    return str((env if env is not None else os.environ).get(ENABLE_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


def binary_path(env: dict | None = None) -> Path:
    raw = (env if env is not None else os.environ).get(BIN_ENV, "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_BIN


def _state_dir(env: dict | None = None) -> Path:
    raw = (env if env is not None else os.environ).get(STATE_ENV, "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "Library" / "Application Support" / "QuantTerm" / "kite_cli"


def child_env(env: dict | None = None) -> dict[str, str]:
    """The complete environment the CLI sees: no KITE_* (they would override the CLI's own session)."""
    src = env if env is not None else os.environ
    out = {"HOME": src.get("HOME") or str(Path.home()), "PATH": "/usr/bin:/bin",
           "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8", "NO_COLOR": "1", "COLUMNS": "200"}
    return out


# ── argv construction + validation ───────────────────────────────────────────

def _instruments(items: Sequence[str], cap: int) -> list[str]:
    vals = [str(i).strip().upper() for i in items]
    if not vals:
        raise KiteCliError("INVALID_ARG", "no instruments")
    if len(vals) > cap:
        raise KiteCliError("INVALID_ARG", f"{len(vals)} instruments > limit {cap}")
    for v in vals:
        if not _INSTRUMENT.match(v) or "  " in v:
            raise KiteCliError("INVALID_ARG", f"instrument {v[:30]!r} is not EXCHANGE:SYMBOL")
    return list(dict.fromkeys(vals))


def _ts(value: Any) -> str:
    if isinstance(value, datetime):
        value = value.strftime("%Y-%m-%d %H:%M:%S")
    value = str(value)
    if _DATE.match(value):
        value += " 00:00:00"
    if not _TS.match(value):
        raise KiteCliError("INVALID_ARG", "timestamp must be yyyy-mm-dd hh:mm:ss")
    datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    return value


def validate_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Re-check a full argv (without the binary) against the allowlist; returns the command path."""
    args = list(argv)
    if not args or args[0] != "--json":
        raise KiteCliError("REFUSED", "argv must start with --json")
    if any(a == "--confirm" or a.startswith("--confirm") for a in args):
        raise KiteCliError("REFUSED", "--confirm is never passed")
    if any("\x00" in a or "\n" in a for a in args):
        raise KiteCliError("REFUSED", "control characters in argv")
    rest = args[1:]
    path = next((p for p in sorted(_ALLOWED, key=len, reverse=True) if tuple(rest[:len(p)]) == p), None)
    if path is None:
        raise KiteCliError("REFUSED", f"command {' '.join(rest[:3])[:40]!r} is not allowlisted")
    valued, boolean = _ALLOWED[path]
    i, tail = 0, rest[len(path):]
    while i < len(tail):
        a = tail[i]
        if a.startswith("-"):
            if a in boolean:
                i += 1
                continue
            if a in valued and i + 1 < len(tail) and not tail[i + 1].startswith("-"):
                i += 2
                continue
            raise KiteCliError("REFUSED", f"flag {a[:30]!r} not allowed for {' '.join(path)}")
        if path in {("market", "ltp"), ("market", "ohlc"), ("market", "quote")}:
            if not _INSTRUMENT.match(a):
                raise KiteCliError("REFUSED", "positional instrument failed validation")
        elif path == ("market", "resolve"):
            if not _SYMBOL.match(a):
                raise KiteCliError("REFUSED", "symbol failed validation")
        elif path == ("options", "chain"):
            if not _UNDERLYING.match(a):
                raise KiteCliError("REFUSED", "underlying failed validation")
        else:
            raise KiteCliError("REFUSED", f"no positional arguments for {' '.join(path)}")
        i += 1
    return path


# ── pacing, circuit, session memory ──────────────────────────────────────────

class _Pacer:
    """Cross-process minimum spacing per rate-limit category (fcntl lock + last-call timestamp)."""

    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self.dir, self.clock, self.sleep = state_dir, clock, sleep
        self._local = threading.Lock()

    def wait(self, category: str) -> None:
        gap = PACING_S.get(category, PACING_S["other"])
        if gap <= 0:
            return
        with self._local:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / f"pace_{category}.lock"
            with open(path, "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    fh.seek(0)
                    try:
                        last = float(fh.read().strip() or 0.0)
                    except ValueError:
                        last = 0.0
                    delay = min(gap, last + gap - self.clock())   # capped: a future stamp never stalls > gap
                    if delay > 0:
                        self.sleep(delay)
                    fh.seek(0)
                    fh.truncate()
                    fh.write(f"{self.clock():.6f}")
                    fh.flush()
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)


@dataclass
class _Health:
    failures: int = 0
    open_until: float = 0.0
    session_bad_until: float = 0.0
    session_state: str = "UNKNOWN"          # OK / EXPIRED / MISSING / UNKNOWN
    last_error: str = ""
    calls: int = 0
    ok_calls: int = 0
    latency_s: list = field(default_factory=list)


class KiteCli:
    """One adapter instance per process is enough; ``default()`` returns the shared one."""

    def __init__(self, *, env: dict | None = None, runner: Callable[..., subprocess.CompletedProcess] | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 permission: Callable[[str], tuple] | None = None):
        self.env = dict(env if env is not None else os.environ)
        self._run = runner or subprocess.run
        self.clock, self.sleep = clock, sleep
        self._permission = permission
        self.pacer = _Pacer(_state_dir(self.env), clock=clock, sleep=sleep)
        self.health = _Health()
        self._version: str | None = None
        self._lock = threading.Lock()

    # -- preconditions --------------------------------------------------------
    def _binary(self) -> Path:
        if not enabled(self.env):
            raise KiteCliError("DISABLED", f"set {ENABLE_ENV}=1 to enable the Kite CLI adapter")
        b = binary_path(self.env)
        if not b.is_file() or not os.access(b, os.X_OK) or b.is_symlink():
            raise KiteCliError("BINARY_MISSING", f"no executable kite at {b}")
        return b

    def version(self) -> str:
        if self._version is None:
            b = self._binary()
            try:
                cp = self._run([str(b), "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=10, env=child_env(self.env), shell=False, close_fds=True)
            except (OSError, subprocess.SubprocessError) as exc:
                raise KiteCliError("BINARY_MISSING", type(exc).__name__)
            out = (cp.stdout or b"").decode("utf-8", "replace").strip()
            if cp.returncode != 0 or not SUPPORTED_VERSION.match(out):
                raise KiteCliError("VERSION_UNSUPPORTED", f"{out[:40]!r} does not match {SUPPORTED_VERSION.pattern}")
            self._version = out.split()[1]
        return self._version

    def _check_permission(self) -> None:
        if self._permission is not None:
            allowed, sid, status, reason = self._permission(SOURCE_URL)
        else:
            from data import source_permissions as SP
            allowed, sid, status, reason = SP.decision(SOURCE_URL)
        if not allowed:
            raise KiteCliError("SOURCE_BLOCKED", f"{sid}:{status}")

    # -- execution --------------------------------------------------------------
    def run(self, argv: Sequence[str]) -> CliResult:
        path = validate_argv(argv)
        binary = self._binary()
        self.version()
        category = _CATEGORY[path]
        networked = not (path in _NETWORK_FREE and (path != ("doctor",) or "--no-live" in argv))
        now = self.clock()
        if networked:
            self._check_permission()
            if now < self.health.open_until:
                raise KiteCliError("CIRCUIT_OPEN", f"retry after {self.health.open_until - now:.0f}s")
            if now < self.health.session_bad_until and path != ("doctor",):
                raise KiteCliError("SESSION_" + self.health.session_state,
                                   "run `kite auth login` in your own terminal")
        attempts, last_exc = 0, None
        while attempts < 3:
            attempts += 1
            self.pacer.wait(category)
            t0 = time.perf_counter()
            self.health.calls += 1
            try:
                cp = self._run([str(binary), *argv], stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=_TIMEOUT_S[category], env=child_env(self.env), shell=False, close_fds=True)
            except subprocess.TimeoutExpired:
                last_exc = KiteCliError("TIMEOUT", f"{' '.join(path)} exceeded {_TIMEOUT_S[category]:.0f}s")
                self._fail(last_exc)
                continue
            except OSError as exc:
                raise self._fail(KiteCliError("BINARY_MISSING", type(exc).__name__))
            elapsed = time.perf_counter() - t0
            try:
                data = self._parse(cp, path)
            except KiteCliError as exc:
                self._fail(exc)
                if exc.code in ("RATE_LIMITED", "NETWORK") and attempts < 3:
                    last_exc = exc
                    self.sleep(1.0 * attempts)
                    continue
                raise
            self._ok(elapsed, path)
            raw = cp.stdout or b""
            return CliResult(data, {
                "source": "kite_cli", "cli_version": self._version, "adapter": ADAPTER_VERSION,
                "command": " ".join(path), "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "latency_s": round(elapsed, 3), "body_sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw), "attempts": attempts})
        raise last_exc or KiteCliError("NETWORK", "retries exhausted")

    def _parse(self, cp: subprocess.CompletedProcess, path: tuple[str, ...]) -> Any:
        raw = cp.stdout or b""
        if len(raw) > MAX_STDOUT:
            raise KiteCliError("SCHEMA", f"output {len(raw)} bytes exceeds cap")
        if cp.returncode == 2:
            raise KiteCliError("USAGE", (cp.stderr or b"").decode("utf-8", "replace"))
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise KiteCliError("SCHEMA" if cp.returncode == 0 else "API_ERROR", "stdout is not JSON")
        if isinstance(payload, dict) and payload.get("ok") is False and "error" in payload:
            raise self._classify(payload.get("error") or {})
        if cp.returncode != 0 and path not in (("doctor",), ("market", "resolve")):
            raise KiteCliError("API_ERROR", f"exit {cp.returncode}")
        return payload

    def _classify(self, err: dict) -> KiteCliError:
        msg = str(err.get("message") or "")
        typ = str(err.get("type") or "")
        low = msg.lower()
        if typ == "MissingSession" or "not logged in" in low:
            return self._session("MISSING", msg)
        if "session expired" in low or typ == "TokenException" or "access_token" in low:
            return self._session("EXPIRED", msg)
        if typ == "CloudflareBlocked":
            return KiteCliError("CLOUDFLARE", msg)
        if "429" in msg or "too many" in low or "rate limit" in low:
            return KiteCliError("RATE_LIMITED", msg)
        if typ == "NetworkException" or "timed out" in low or "connection" in low:
            return KiteCliError("NETWORK", msg)
        if typ in ("InputException",):
            return KiteCliError("INPUT", msg)
        if typ == "PermissionException":
            return KiteCliError("PERMISSION", msg)
        return KiteCliError("API_ERROR", f"{typ}: {msg}")

    def _session(self, state: str, msg: str) -> KiteCliError:
        self.health.session_state = state
        self.health.session_bad_until = self.clock() + SESSION_RECHECK_S
        return KiteCliError("SESSION_" + state, msg or "run `kite auth login` in your own terminal")

    def _fail(self, exc: KiteCliError) -> KiteCliError:
        self.health.last_error = exc.code
        if not exc.code.startswith("SESSION_") and exc.code not in ("INPUT", "INVALID_ARG", "USAGE"):
            self.health.failures += 1
            if self.health.failures >= CIRCUIT_FAILURES:
                self.health.open_until = self.clock() + CIRCUIT_COOLDOWN_S
        return exc

    def _ok(self, elapsed: float, path: tuple[str, ...]) -> None:
        self.health.failures = 0
        self.health.ok_calls += 1
        if path not in _NETWORK_FREE and path != ("market", "resolve"):
            self.health.session_state, self.health.session_bad_until = "OK", 0.0
        self.health.latency_s = (self.health.latency_s + [round(elapsed, 3)])[-50:]

    # -- typed read commands ------------------------------------------------------
    def doctor(self, live: bool = False) -> dict:
        r = self.run(["--json", "doctor"] + ([] if live else ["--no-live"]))
        d = r.data
        if not isinstance(d, dict) or not isinstance(d.get("ok"), bool):
            raise KiteCliError("SCHEMA", "doctor payload")
        auth = d.get("auth") or {}
        token_present = bool((auth.get("access_token") or {}).get("present"))
        api = d.get("api") or {}
        out = {"ok": d["ok"], "version": str(d.get("version") or ""), "token_present": token_present,
               "api_checked": bool(api.get("checked")), "api_ok": api.get("ok") if api.get("checked") else None,
               "setup": [redact(s)[:120] for s in (d.get("setup") or [])][:5]}
        if live:
            if d["ok"]:
                self.health.session_state, self.health.session_bad_until = "OK", 0.0
            else:
                self._session("MISSING" if not token_present else "EXPIRED", "doctor reported not ok")
        return out

    def ltp(self, instruments: Sequence[str]) -> CliResult:
        r = self.run(["--json", "market", "ltp", *_instruments(instruments, MAX_OHLC_LTP)])
        r.data = validate_quotes(r.data, "ltp")
        return r

    def ohlc(self, instruments: Sequence[str]) -> CliResult:
        r = self.run(["--json", "market", "ohlc", *_instruments(instruments, MAX_OHLC_LTP)])
        r.data = validate_quotes(r.data, "ohlc")
        return r

    def quote(self, instruments: Sequence[str]) -> CliResult:
        r = self.run(["--json", "market", "quote", *_instruments(instruments, MAX_QUOTE)])
        r.data = validate_quotes(r.data, "quote")
        return r

    def resolve(self, symbol: str, exchange: str | None = None, limit: int = 20) -> CliResult:
        sym = str(symbol).strip().upper()
        if not _SYMBOL.match(sym):
            raise KiteCliError("INVALID_ARG", "symbol")
        argv = ["--json", "market", "resolve", sym, "--limit", str(int(max(0, min(limit, 500))))]
        if exchange:
            if exchange not in EXCHANGES:
                raise KiteCliError("INVALID_ARG", "exchange")
            argv += ["--exchange", exchange]
        r = self.run(argv)                       # exit 1 + empty match list is a valid "no match"
        matches = (r.data or {}).get("matches") if isinstance(r.data, dict) else None
        if not isinstance(matches, list):
            raise KiteCliError("SCHEMA", "resolve payload")
        for m in matches:
            if not isinstance(m, dict) or not isinstance(m.get("instrument_token"), int) \
                    or not m.get("tradingsymbol") or m.get("exchange") not in EXCHANGES:
                raise KiteCliError("SCHEMA", "resolve match")
        r.data = matches
        return r

    def candles(self, instrument_token: int, interval: str, start: Any, end: Any,
                *, oi: bool = False, continuous: bool = False) -> CliResult:
        if not isinstance(instrument_token, int) or isinstance(instrument_token, bool) or instrument_token <= 0:
            raise KiteCliError("INVALID_ARG", "instrument_token")
        if interval not in INTERVALS:
            raise KiteCliError("INVALID_ARG", "interval")
        f, t = _ts(start), _ts(end)
        if f > t:
            raise KiteCliError("INVALID_ARG", "from after to")
        argv = ["--json", "historical", "candles", "--instrument-token", str(instrument_token),
                "--interval", interval, "--from", f, "--to", t]
        argv += (["--oi"] if oi else []) + (["--continuous"] if continuous else [])
        r = self.run(argv)
        r.data = validate_candles(r.data, oi=oi)
        return r

    def option_chain(self, underlying: str, expiry: str = "nearest", strikes: int = 10) -> CliResult:
        u = str(underlying).strip().upper()
        if not _UNDERLYING.match(u):
            raise KiteCliError("INVALID_ARG", "underlying")
        if expiry != "nearest" and not _DATE.match(str(expiry)):
            raise KiteCliError("INVALID_ARG", "expiry")
        n = int(strikes)
        if not 0 <= n <= 25:
            raise KiteCliError("INVALID_ARG", "strikes 0..25")
        r = self.run(["--json", "options", "chain", u, "--expiry", str(expiry), "--strikes", str(n)])
        r.data = validate_chain(r.data)
        return r

    def status(self, probe: bool = False) -> dict:
        """Disclosure for health/UI. ``probe`` runs ``doctor --no-live`` (local, no network)."""
        out: dict[str, Any] = {"enabled": enabled(self.env), "binary": str(binary_path(self.env)),
                               "pinned": PINNED_VERSION, "adapter": ADAPTER_VERSION}
        if not out["enabled"]:
            out.update(state="DISABLED", capabilities={})
            return out
        try:
            out["version"] = self.version()
            if probe:
                doc = self.doctor(live=False)
                out["token_present"] = doc["token_present"]
                if not doc["token_present"]:
                    self.health.session_state = "MISSING"
        except KiteCliError as exc:
            out.update(state=exc.code, capabilities={}, detail=exc.message)
            return out
        h = self.health
        now = self.clock()
        state = ("CIRCUIT_OPEN" if now < h.open_until else
                 "SESSION_" + h.session_state if h.session_state in ("EXPIRED", "MISSING") else
                 "READY" if h.session_state == "OK" else "UNVERIFIED")
        avail = state in ("READY", "UNVERIFIED")
        caps = ("ltp", "ohlc", "quote_depth5", "historical_candles", "option_chain", "instrument_resolve")
        out.update(state=state, session=h.session_state, last_error=h.last_error, calls=h.calls,
                   ok_calls=h.ok_calls,
                   p50_latency_s=sorted(h.latency_s)[len(h.latency_s) // 2] if h.latency_s else None,
                   capabilities={c: ("AVAILABLE" if avail or c == "instrument_resolve" else state) for c in caps},
                   retention="EPHEMERAL (Kite terms 4(b): no permanent database)")
        return out


# ── schema validation ────────────────────────────────────────────────────────

def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_quotes(payload: Any, kind: str) -> dict[str, dict]:
    if not isinstance(payload, dict):
        raise KiteCliError("SCHEMA", f"{kind} payload is not an object")
    for key, q in payload.items():
        if not _INSTRUMENT.match(str(key)) or not isinstance(q, dict):
            raise KiteCliError("SCHEMA", f"{kind} key")
        if not isinstance(q.get("instrument_token"), int) or not _num(q.get("last_price")):
            raise KiteCliError("SCHEMA", f"{kind} fields for {key}")
        if kind in ("ohlc", "quote"):
            o = q.get("ohlc")
            if not isinstance(o, dict) or not all(_num(o.get(k)) for k in ("open", "high", "low", "close")):
                raise KiteCliError("SCHEMA", f"ohlc for {key}")
        if kind == "quote":
            depth = q.get("depth")
            if not isinstance(depth, dict):
                raise KiteCliError("SCHEMA", f"depth for {key}")
            for side in ("buy", "sell"):
                levels = depth.get(side)
                if not isinstance(levels, list) or len(levels) > 5:
                    raise KiteCliError("SCHEMA", f"depth.{side} for {key}")
                for lv in levels:
                    if not isinstance(lv, dict) or not all(_num(lv.get(k)) for k in ("price", "quantity", "orders")):
                        raise KiteCliError("SCHEMA", f"depth level for {key}")
    return payload


def validate_candles(payload: Any, *, oi: bool = False) -> list[list]:
    rows = payload.get("candles") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise KiteCliError("SCHEMA", "candles payload")
    prev = None
    for row in rows:
        if not isinstance(row, list) or len(row) not in (6, 7) or not isinstance(row[0], str):
            raise KiteCliError("SCHEMA", "candle row shape")
        if not all(_num(v) for v in row[1:]):
            raise KiteCliError("SCHEMA", "candle row values")
        o, h, l, c, v = row[1:6]
        if l > min(o, c) + 1e-9 or h < max(o, c) - 1e-9 or l <= 0 or v < 0:
            raise KiteCliError("SCHEMA", f"candle OHLC inconsistent at {row[0][:25]}")
        try:
            ts = datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S%z")
        except ValueError:
            raise KiteCliError("SCHEMA", "candle timestamp")
        if prev is not None and ts <= prev:
            raise KiteCliError("SCHEMA", "candle timestamps not increasing")
        prev = ts
    return rows


def validate_chain(payload: Any) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list) or not _num(payload.get("spot")):
        raise KiteCliError("SCHEMA", "option chain payload")
    for r in payload["rows"]:
        if not isinstance(r, dict) or not _num(r.get("strike")) or not isinstance(r.get("atm"), bool):
            raise KiteCliError("SCHEMA", "option chain row")
        for side in ("call", "put"):
            leg = r.get(side)
            if leg is not None and (not isinstance(leg, dict) or not isinstance(leg.get("instrument"), str)):
                raise KiteCliError("SCHEMA", "option chain leg")
    return payload


# ── derived, read-only analytics ───────────────────────────────────────────────

def liquidity_snapshot(q: dict) -> dict:
    """Best bid/ask, spread (bps of mid) and 5-level depth notional from one validated full quote."""
    depth = q.get("depth") or {}
    bids = [lv for lv in depth.get("buy") or [] if lv.get("price", 0) > 0 and lv.get("quantity", 0) > 0]
    asks = [lv for lv in depth.get("sell") or [] if lv.get("price", 0) > 0 and lv.get("quantity", 0) > 0]
    out: dict[str, Any] = {"bid": bids[0]["price"] if bids else None, "ask": asks[0]["price"] if asks else None,
                           "bid_levels": len(bids), "ask_levels": len(asks),
                           "bid_notional_5": round(sum(lv["price"] * lv["quantity"] for lv in bids), 2),
                           "ask_notional_5": round(sum(lv["price"] * lv["quantity"] for lv in asks), 2),
                           "timestamp": q.get("timestamp"), "two_sided": bool(bids and asks)}
    if bids and asks and asks[0]["price"] >= bids[0]["price"]:
        mid = (asks[0]["price"] + bids[0]["price"]) / 2
        out["spread_bps"] = round((asks[0]["price"] - bids[0]["price"]) / mid * 1e4, 2)
    else:
        out["spread_bps"] = None
    return out


_DEFAULT: KiteCli | None = None
_DEFAULT_LOCK = threading.Lock()


def default() -> KiteCli:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = KiteCli()
        return _DEFAULT
