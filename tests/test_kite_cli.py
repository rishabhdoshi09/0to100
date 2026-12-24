"""Read-only Kite CLI adapter (data/kite_cli.py): allowlist, no --confirm, env scrub, pacing,
session memory, circuit, schema validation. Network-free: a fake runner or a fake `kite` script."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from data import kite_cli as KC
from data import source_permissions as SP

QUOTE = {"NSE:INFY": {"instrument_token": 408065, "last_price": 101.5, "last_quantity": 5,
                      "ohlc": {"open": 100.0, "high": 102.0, "low": 99.0, "close": 100.5},
                      "timestamp": "2026-12-24 15:29:59", "volume": 1000,
                      "depth": {"buy": [{"price": 101.4, "quantity": 10, "orders": 2},
                                        {"price": 101.3, "quantity": 20, "orders": 1}],
                                "sell": [{"price": 101.6, "quantity": 15, "orders": 3}]}}}
CANDLES = {"candles": [["2026-12-23T00:00:00+0530", 100, 105, 99, 104, 5000],
                       ["2026-12-24T00:00:00+0530", 104, 106, 103, 105, 4000]]}


class FakeRunner:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if argv[-1] == "--version":
            return subprocess.CompletedProcess(argv, 0, b"kite 0.2.11\n", b"")
        r = self.responses.pop(0)
        if isinstance(r, BaseException):
            raise r
        rc, payload = r
        out = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        return subprocess.CompletedProcess(argv, rc, out, b"")


@pytest.fixture
def binary(tmp_path):
    b = tmp_path / "kite"
    b.write_text("#!/bin/sh\nexit 0\n")
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    return b


def make(binary, tmp_path, responses, **extra):
    env = {"QT_KITE_CLI": "1", "QT_KITE_CLI_BIN": str(binary), "QT_KITE_CLI_STATE_DIR": str(tmp_path / "st"),
           "HOME": str(tmp_path), "KITE_API_KEY": "connect-key", "KITE_ACCESS_TOKEN": "SECRETTOKENVALUE1234567890ab"}
    env.update(extra)
    t = {"now": 1000.0}
    sleeps = []

    def clock():
        return t["now"]

    def sleep(s):
        sleeps.append(s)
        t["now"] += s

    runner = FakeRunner(responses)
    cli = KC.KiteCli(env=env, runner=runner, clock=clock, sleep=sleep, permission=lambda url: (True, "kite_cli", "PERMITTED", ""))
    return cli, runner, sleeps, t


# ── refusal by construction ──────────────────────────────────────────────────

@pytest.mark.parametrize("argv", [
    ["--json", "orders", "place", "--confirm"],
    ["--json", "orders", "list"],
    ["--json", "gtt", "place"],
    ["--json", "alerts", "create"],
    ["--json", "request", "get", "/user/profile"],
    ["--json", "request", "post", "/orders/regular"],
    ["--json", "auth", "login"],
    ["--json", "upgrade"],
    ["--json", "portfolio", "convert"],
    ["--json", "portfolio", "holdings"],
    ["--json", "watchlist", "add"],
    ["--json", "stream", "ticks", "NSE:INFY"],
    ["--json", "market", "instruments", "--out", "/tmp/x.json"],
    ["--json", "market", "ltp", "NSE:INFY", "--confirm"],
    ["--json", "market", "ltp", "--confirm=1"],
    ["--json", "market", "ltp", "NSE:INFY;rm -rf /"],
    ["--json", "options", "chain", "NIFTY", "--watch"],
    ["--json", "historical", "candles", "--instrument-token", "1", "--out", "x"],
    ["market", "ltp", "NSE:INFY"],                    # human mode
    ["--json", "market", "cache", "clear"],
    ["--json", "doctor", "--fix"],
])
def test_non_allowlisted_argv_is_refused(argv):
    with pytest.raises(KC.KiteCliError) as e:
        KC.validate_argv(argv)
    assert e.value.code == "REFUSED"


def test_allowlisted_argv_passes():
    assert KC.validate_argv(["--json", "market", "quote", "NSE:INFY", "NSE:M&M", "NSE:BAJAJ-AUTO"]) == ("market", "quote")
    assert KC.validate_argv(["--json", "market", "ltp", "NSE:NIFTY 50"]) == ("market", "ltp")
    assert KC.validate_argv(["--json", "historical", "candles", "--instrument-token", "5", "--interval", "day",
                             "--from", "2026-01-01 00:00:00", "--to", "2026-02-01 00:00:00", "--oi"])


def test_disabled_by_default_runs_nothing(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [], QT_KITE_CLI="0")
    with pytest.raises(KC.KiteCliError) as e:
        cli.ltp(["NSE:INFY"])
    assert e.value.code == "DISABLED" and runner.calls == []
    assert cli.status()["state"] == "DISABLED"


def test_invalid_instrument_rejected_before_execution(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [])
    for bad in (["-rf"], ["INFY"], ["NSE:"], ["XYZ:INFY"], ["NSE:IN FY  X"], []):
        with pytest.raises(KC.KiteCliError) as e:
            cli.ltp(bad)
        assert e.value.code == "INVALID_ARG"
    with pytest.raises(KC.KiteCliError):
        cli.quote([f"NSE:S{i}" for i in range(501)])
    assert runner.calls == []


def test_unsupported_version_refused(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [])
    runner.__class__ = type("R", (FakeRunner,), {"__call__": lambda self, argv, **kw: subprocess.CompletedProcess(argv, 0, b"kite 1.0.0\n", b"")})
    with pytest.raises(KC.KiteCliError) as e:
        cli.ltp(["NSE:INFY"])
    assert e.value.code == "VERSION_UNSUPPORTED"


def test_source_permission_checked(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [(0, QUOTE)])
    cli._permission = lambda url: (False, "kite_cli", "UNRESOLVED", "x")
    with pytest.raises(KC.KiteCliError) as e:
        cli.quote(["NSE:INFY"])
    assert e.value.code == "SOURCE_BLOCKED"
    assert SP.decision(KC.SOURCE_URL, allow=frozenset())[:3] == (True, "kite_cli", SP.PERMITTED)


# ── execution properties ───────────────────────────────────────────────────────

def test_child_env_scrubbed_and_no_shell(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [(0, QUOTE)])
    r = cli.quote(["NSE:INFY"])
    argv, kw = runner.calls[-1]
    assert argv[0] == str(binary) and argv[1:] == ["--json", "market", "quote", "NSE:INFY"]
    assert kw["shell"] is False and kw["stdin"] is subprocess.DEVNULL and kw["timeout"] > 0
    assert not any(k.startswith("KITE_") for k in kw["env"])
    assert "--confirm" not in argv
    assert r.provenance["source"] == "kite_cli" and len(r.provenance["body_sha256"]) == 64
    liq = KC.liquidity_snapshot(r.data["NSE:INFY"])
    assert liq["bid"] == 101.4 and liq["ask"] == 101.6 and liq["two_sided"]
    assert liq["spread_bps"] == pytest.approx(0.2 / 101.5 * 1e4, abs=0.01)


def test_real_child_process_sees_no_kite_credentials(tmp_path):
    """A real fake `kite` binary: prints its argv and the KITE_* names it can see."""
    b = tmp_path / "kite"
    b.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, sys
        if sys.argv[1:] == ["--version"]:
            print("kite 0.2.11"); sys.exit(0)
        print(json.dumps({{"NSE:INFY": {{"instrument_token": 1, "last_price": 1.0,
              "seen_argv": sys.argv[1:], "kite_env": sorted(k for k in os.environ if k.startswith("KITE_"))}}}}))
    """))
    b.chmod(0o755)
    env = dict(os.environ, QT_KITE_CLI="1", QT_KITE_CLI_BIN=str(b), QT_KITE_CLI_STATE_DIR=str(tmp_path / "s"),
               KITE_API_KEY="connect-key", KITE_ACCESS_TOKEN="x" * 32)
    cli = KC.KiteCli(env=env, permission=lambda url: (True, "kite_cli", "PERMITTED", ""))
    r = cli.ltp(["NSE:INFY"])
    row = r.data["NSE:INFY"]
    assert row["kite_env"] == [] and row["seen_argv"] == ["--json", "market", "ltp", "NSE:INFY"]


def test_quote_pacing_one_per_second(binary, tmp_path):
    cli, runner, sleeps, _ = make(binary, tmp_path, [(0, QUOTE), (0, QUOTE), (0, QUOTE)])
    for _ in range(3):
        cli.quote(["NSE:INFY"])
    assert len(sleeps) == 2 and all(s >= 1.0 for s in sleeps)


def test_pacing_shared_across_instances(binary, tmp_path):
    a, _, sleeps_a, t = make(binary, tmp_path, [(0, QUOTE)])
    b = KC.KiteCli(env=a.env, runner=FakeRunner([(0, QUOTE)]), clock=a.clock, sleep=a.sleep,
                   permission=lambda url: (True, "kite_cli", "PERMITTED", ""))
    a.quote(["NSE:INFY"])
    b.quote(["NSE:INFY"])
    assert sleeps_a and sleeps_a[-1] >= 1.0            # b waited on a's timestamp (same lock file)


def test_expired_session_is_remembered(binary, tmp_path):
    expired = (1, {"ok": False, "error": {"message": "session expired; run `kite auth login`", "type": "Error"}})
    cli, runner, _, t = make(binary, tmp_path, [expired])
    with pytest.raises(KC.KiteCliError) as e:
        cli.ltp(["NSE:INFY"])
    assert e.value.code == "SESSION_EXPIRED"
    n = len(runner.calls)
    with pytest.raises(KC.KiteCliError) as e2:
        cli.ltp(["NSE:INFY"])
    assert e2.value.code == "SESSION_EXPIRED" and len(runner.calls) == n   # no new subprocess
    assert cli.status()["state"] == "SESSION_EXPIRED"
    t["now"] += KC.SESSION_RECHECK_S + 1
    runner.responses.append((0, QUOTE))
    cli.ltp(["NSE:INFY"])
    assert cli.health.session_state == "OK"


def test_missing_session_classified(binary, tmp_path):
    cli, _, _, _ = make(binary, tmp_path, [(1, {"ok": False, "error": {"message": "not logged in; run `kite auth login`",
                                                                       "type": "MissingSession"}})])
    with pytest.raises(KC.KiteCliError) as e:
        cli.ohlc(["NSE:INFY"])
    assert e.value.code == "SESSION_MISSING"


def test_rate_limit_retried_then_circuit(binary, tmp_path):
    rl = (1, {"ok": False, "error": {"message": "Too many requests (HTTP 429)", "type": "NetworkException"}})
    cli, runner, _, _ = make(binary, tmp_path, [rl, (0, QUOTE)])
    assert cli.quote(["NSE:INFY"]).provenance["attempts"] == 2
    cli2, runner2, _, t = make(binary, tmp_path, [rl, rl, rl])
    with pytest.raises(KC.KiteCliError):
        cli2.quote(["NSE:INFY"])
    with pytest.raises(KC.KiteCliError) as e:
        cli2.quote(["NSE:INFY"])
    assert e.value.code == "CIRCUIT_OPEN"
    t["now"] += KC.CIRCUIT_COOLDOWN_S + 1
    runner2.responses.append((0, QUOTE))
    cli2.quote(["NSE:INFY"])


def test_timeout_is_bounded(binary, tmp_path):
    to = subprocess.TimeoutExpired(cmd="kite", timeout=1)
    cli, runner, _, _ = make(binary, tmp_path, [to, to, to])
    with pytest.raises(KC.KiteCliError) as e:
        cli.ltp(["NSE:INFY"])
    assert e.value.code == "TIMEOUT" and len([c for c in runner.calls if c[0][-1] != "--version"]) == 3


def test_errors_are_redacted(binary, tmp_path):
    leak = (1, {"ok": False, "error": {"message": "bad access_token=abcd1234SECRET api_key: kk enctoken ZZZZZZZZZZZZZZZZZZZZZZZZZZZZ",
                                       "type": "GeneralException"}})
    cli, _, _, _ = make(binary, tmp_path, [leak])
    with pytest.raises(KC.KiteCliError) as e:
        cli.ltp(["NSE:INFY"])
    s = str(e.value)
    assert "abcd1234SECRET" not in s and "ZZZZZZZZZZZZ" not in s and "<redacted>" in s


# ── schema validation ────────────────────────────────────────────────────────

def test_candles_validated(binary, tmp_path):
    cli, runner, _, _ = make(binary, tmp_path, [(0, CANDLES)])
    r = cli.candles(408065, "day", "2026-12-01", "2026-12-24")
    assert len(r.data) == 2
    argv = runner.calls[-1][0]
    assert argv[argv.index("--from") + 1] == "2026-12-01 00:00:00"
    for bad in ({"candles": [["2026-12-23T00:00:00+0530", 100, 99, 101, 100, 1]]},          # high < low
                {"candles": [["2026-12-24T00:00:00+0530", 1, 2, 1, 2, 1], ["2026-12-23T00:00:00+0530", 1, 2, 1, 2, 1]]},
                {"candles": [["2026-12-24", 1, 2, 1, 2, 1]]},
                {"candles": [["2026-12-24T00:00:00+0530", 1, 2, 1, float("nan"), 1]]},
                {"data": []}):
        with pytest.raises(KC.KiteCliError) as e:
            KC.validate_candles(json.loads(json.dumps(bad)) if "nan" not in json.dumps(bad) else bad)
        assert e.value.code == "SCHEMA"
    with pytest.raises(KC.KiteCliError):
        cli.candles(408065, "2minute", "2026-12-01", "2026-12-24")
    with pytest.raises(KC.KiteCliError):
        cli.candles(408065, "day", "2026-12-24", "2026-12-01")


def test_quote_schema_rejects_malformed(binary, tmp_path):
    bad = {"NSE:INFY": {"instrument_token": 1, "last_price": 1.0, "ohlc": {"open": 1, "high": 1, "low": 1, "close": 1},
                        "depth": {"buy": [{"price": 1}], "sell": []}}}
    cli, _, _, _ = make(binary, tmp_path, [(0, bad)])
    with pytest.raises(KC.KiteCliError) as e:
        cli.quote(["NSE:INFY"])
    assert e.value.code == "SCHEMA"
    cli2, _, _, _ = make(binary, tmp_path, [(0, b"not json")])
    with pytest.raises(KC.KiteCliError) as e2:
        cli2.ltp(["NSE:INFY"])
    assert e2.value.code == "SCHEMA"


def test_resolve_and_chain(binary, tmp_path):
    res = {"exchange": None, "symbol": "NSE:INFY", "matches": [
        {"exchange": "NSE", "instrument_token": 408065, "tradingsymbol": "INFY", "instrument_type": "EQ"}]}
    chain = {"underlying": "NIFTY", "expiry": "2026-12-31", "spot": 100.0, "window_pcr": 1.1, "rows": [
        {"strike": 100, "atm": True, "call": {"instrument": "NFO:NIFTY26D31100CE", "oi": 10}, "put": None}]}
    cli, runner, _, _ = make(binary, tmp_path, [(0, res), (1, {"exchange": None, "symbol": "NSE:ZZZ", "matches": []}), (0, chain)])
    assert cli.resolve("NSE:INFY").data[0]["instrument_token"] == 408065
    assert cli.resolve("NSE:ZZZ").data == []
    assert cli.option_chain("NIFTY", strikes=5).data["spot"] == 100.0
    assert runner.calls[-1][0][1:] == ["--json", "options", "chain", "NIFTY", "--expiry", "nearest", "--strikes", "5"]
    with pytest.raises(KC.KiteCliError):
        cli.option_chain("NIFTY", strikes=26)


def test_module_never_writes_market_data(binary, tmp_path):
    cli, _, _, _ = make(binary, tmp_path, [(0, QUOTE)])
    cli.quote(["NSE:INFY"])
    files = [p.name for p in (tmp_path / "st").iterdir()]
    assert files == ["pace_quote.lock"]
    assert "INFY" not in (tmp_path / "st" / "pace_quote.lock").read_text()


# ── live_quotes integration (optional continuity source) ────────────────────

def _lq_setup(monkeypatch, connect: bool, cli_enabled: bool, binary, tmp_path):
    import data.kite_client as KCL
    from data import live_quotes as LQ
    LQ._qcache.clear()
    monkeypatch.setattr(KCL, "kite_credentials_available", lambda: connect)
    monkeypatch.setattr(LQ, "_kite_quotes", lambda s: {x: {"price": 1.0, "source": "kite"} for x in s})
    monkeypatch.setattr(LQ, "_nse_quotes", lambda s: {x: {"price": 2.0, "source": "nse"} for x in s})
    monkeypatch.setattr(LQ, "_google_quotes", lambda s: {})
    cli, runner, _, _ = make(binary, tmp_path, [(0, QUOTE)], QT_KITE_CLI="1" if cli_enabled else "0")
    monkeypatch.setenv("QT_KITE_CLI", "1" if cli_enabled else "0")
    monkeypatch.setattr(KC, "default", lambda: cli)
    return LQ, runner


def test_live_quotes_uses_kite_cli_when_connect_absent(monkeypatch, binary, tmp_path):
    LQ, runner = _lq_setup(monkeypatch, connect=False, cli_enabled=True, binary=binary, tmp_path=tmp_path)
    q = LQ.get_live_quotes(["INFY"], ttl=0)
    assert q["INFY"]["source"] == "kite_cli" and q["INFY"]["price"] == 101.5
    assert q["INFY"]["liquidity"]["two_sided"] is True


def test_live_quotes_kite_cli_disabled_falls_through(monkeypatch, binary, tmp_path):
    LQ, runner = _lq_setup(monkeypatch, connect=False, cli_enabled=False, binary=binary, tmp_path=tmp_path)
    assert LQ.get_live_quotes(["INFY"], ttl=0)["INFY"]["source"] == "nse"
    assert runner.calls == []


def test_live_quotes_connect_authority_never_calls_kite_cli(monkeypatch, binary, tmp_path):
    LQ, runner = _lq_setup(monkeypatch, connect=True, cli_enabled=True, binary=binary, tmp_path=tmp_path)
    assert LQ.get_live_quotes(["INFY"], ttl=0)["INFY"]["source"] == "kite"
    assert runner.calls == []


def test_live_quotes_kite_cli_failure_falls_through(monkeypatch, binary, tmp_path):
    LQ, runner = _lq_setup(monkeypatch, connect=False, cli_enabled=True, binary=binary, tmp_path=tmp_path)
    runner.responses[:] = [(1, {"ok": False, "error": {"message": "session expired", "type": "Error"}})]
    assert LQ.get_live_quotes(["INFY"], ttl=0)["INFY"]["source"] == "nse"
