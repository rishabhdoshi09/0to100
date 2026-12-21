"""Research operations supervisor: on-time ledger runs through a view, never a late prediction, escalation,
integrity, reports and sanitized notification. Network-free and clock-injected (the real ledger runs in-process
on the supervisor's view at the test's clock)."""
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from research.prospective import ops_supervisor as S
from research.prospective import shadow_research as R
from tests.test_prospective_shadow_upstox import _collector, _freeze

IST = timezone(timedelta(hours=5, minutes=30))
HEAD = "67413c823250e5029b44e3ec7239a0c747a67713"


def at(d: str, hh: int, mm: int = 0) -> datetime:
    return datetime.combine(date.fromisoformat(d), datetime.min.time(), IST) + timedelta(hours=hh, minutes=mm)


class FakeRun:
    """Stands in for subprocess.run: git, pmset, launchctl, the collector's verify and the frozen ledger."""

    def __init__(self, *, head=HEAD, dirty="", power="AC", pct=100, loaded=True, verify_ok=True):
        self.head, self.dirty, self.power, self.pct, self.loaded = head, dirty, power, pct, loaded
        self.verify_ok, self.now, self.calls = verify_ok, None, []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))
        cp = lambda out="", rc=0: subprocess.CompletedProcess(cmd, rc, out, "")     # noqa: E731
        if cmd[0] == "git":
            return cp(self.head + "\n") if "rev-parse" in cmd else cp(self.dirty)
        if cmd[0] == "pmset":
            src = "AC Power" if self.power == "AC" else "Battery Power"
            return cp(f"Now drawing from '{src}'\n -InternalBattery-0\t{self.pct}%; discharging; 1:00 remaining\n")
        if cmd[0] == "launchctl":
            return cp("", 0 if self.loaded else 113)
        if "research.prospective.shadow_research" in cmd:
            croot, out = cmd[cmd.index("--collector-root") + 1], cmd[cmd.index("--out-root") + 1]
            return cp(json.dumps(R.run(croot, out, now=self.now)))
        if "research.prospective.upstox_collector" in cmd:
            return cp(json.dumps({"ok": self.verify_ok, "problems": [] if self.verify_ok else ["bars 2026-12-02"],
                                  "chain": 1}))
        raise AssertionError(f"unexpected command {cmd}")

    def ledger_calls(self):
        return [c for c, _ in self.calls if "research.prospective.shadow_research" in c]


class FakeHost(S.Host):
    def __init__(self, fake: FakeRun):
        super().__init__(run=fake)
        self.fake, self.probes = fake, 0

    def probe(self):
        self.probes += 1
        return {"hosts": {"assets.upstox.com": {"dns": "FAIL"}}, "head": {"category": "DNS"}}


def setup(tmp_path, *, start="2026-12-01", fake=None):
    c = _collector(tmp_path)
    for sub in ("missed", "outcomes", "receipts/official", "receipts/ref", "log"):
        (c / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "shadow" / "predictions").mkdir(parents=True)
    state = tmp_path / "supervisor"
    S.init(state, collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
           ledger_root=tmp_path / "ledger", ledger_code=tmp_path, python="python",
           ledger_expected={"git_head": HEAD, "code_sha256": R.code_sha256(), "spec_sha256": R.spec_sha256()},
           env_file=None, notify=("telegram",), start=start)
    fake = fake or FakeRun()
    return c, state, fake, FakeHost(fake)


def tick(state, host, now, notifier=None):
    host.fake.now = now
    notifier = notifier or S.Notifier(("telegram",), None, Path(state) / "alerts.jsonl", sender=lambda u, p: True)
    return S.tick(state, host=host, notifier=notifier, now=now), notifier


def test_the_ledger_runs_on_time_through_a_view_and_never_twice(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-01")
    rep, _ = tick(state, host, at("2026-12-01", 21))
    assert rep["ledger"]["ran"] and rep["ledger"]["ok"] and rep["ledger"]["written"] == ["2026-12-01"]
    assert rep["ledger"]["checks"]["2026-12-01"] == {"bound": True, "on_time": True}
    cmd, kw = [x for x in fake.calls if "research.prospective.shadow_research" in x[0]][0]
    assert not any(k.startswith("QT_") for k in kw["env"]) and kw["cwd"] == str(tmp_path)
    assert not list((Path(state) / "views").iterdir())                    # the view is removed after the run
    rep2, _ = tick(state, host, at("2026-12-01", 21, 15))
    assert rep2["ledger"] == {"due": [], "ran": False} and len(fake.ledger_calls()) == 1
    assert not (c / "predictions").exists()                               # nothing written into the collector


def test_a_freeze_past_its_cutoff_is_missed_never_predicted_late(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-01")
    _freeze(c, "2026-12-02")
    # the host slept through 2 Dec 09:15 (1 Dec's cutoff); 2 Dec's prediction is still on time
    rep, n = tick(state, host, at("2026-12-02", 21))
    preds = sorted(p.stem for p in (tmp_path / "ledger" / "predictions").glob("*.json"))
    assert preds == ["2026-12-02"]                                        # 1 Dec was excluded from the view
    assert "LEDGER_MISSED_PUBLICATION" in rep["alerts"]
    missed = [json.loads(x) for x in (Path(state) / "ledger_missed.jsonl").read_text().splitlines()]
    assert [m["session"] for m in missed] == ["2026-12-01"] and missed[0]["reason"] == "PAST_CUTOFF"
    rep2, _ = tick(state, host, at("2026-12-02", 21, 15))
    assert "LEDGER_MISSED_PUBLICATION" not in rep2["alerts"]              # alerted once
    assert not (tmp_path / "ledger" / "predictions" / "2026-12-01.json").exists()


def test_inside_the_margin_before_the_cutoff_nothing_is_started(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-01")
    rep, _ = tick(state, host, at("2026-12-02", 9, 6))                    # cutoff 09:15, margin 10 min
    assert rep["ledger"]["due"] == [] and fake.ledger_calls() == []


def test_a_moved_or_dirty_ledger_checkout_is_refused_loudly(tmp_path):
    c, state, fake, host = setup(tmp_path, fake=FakeRun(head="0" * 40))
    _freeze(c, "2026-12-01")
    rep, _ = tick(state, host, at("2026-12-01", 21))
    assert rep["ledger"]["refused"] == "LEDGER_CHECKOUT_MOVED" and fake.ledger_calls() == []
    assert "LEDGER_REFUSED" in rep["alerts"]
    c2, state2, fake2, host2 = setup(tmp_path / "b", fake=FakeRun(dirty=" M research/x.py"))
    _freeze(c2, "2026-12-01")
    assert tick(state2, host2, at("2026-12-01", 21))[0]["ledger"]["refused"] == "LEDGER_CHECKOUT_DIRTY"


def _pending_ticks(c, session, reason, times):
    with (c / "log" / f"ticks-{session[:7]}.jsonl").open("a") as fh:
        for t in times:
            fh.write(json.dumps({"tick_at": t.isoformat(), "pending": [f"{session}:{reason}"], "errors": []}) + "\n")


def test_a_pending_acquisition_escalates_with_a_probe_and_alerts_once_per_level(tmp_path):
    c, state, fake, host = setup(tmp_path)
    s = "2026-12-02"
    _pending_ticks(c, s, "MASTER_UNAVAILABLE:TRANSPORT:DNS", [at(s, 16, 45), at(s, 17, 0)])
    rep, _ = tick(state, host, at(s, 18, 45))
    assert rep["pending"]["ticks"] == 2 and rep["pending"]["reasons"] == {"MASTER_UNAVAILABLE:TRANSPORT:DNS": 2}
    assert "ACQUISITION_PENDING" in rep["alerts"] and host.probes == 1
    rep2, _ = tick(state, host, at(s, 19, 0))
    assert "ACQUISITION_PENDING" not in rep2["alerts"] and host.probes == 1          # deduped; probe paced
    rep3, n3 = tick(state, host, at(s, 20, 45))
    assert "ACQUISITION_PENDING" in rep3["alerts"] and n3.sent[-1]["level"] == "ALERT" and host.probes == 2
    rep4, n4 = tick(state, host, at("2026-12-03", 7, 45))
    assert "ACQUISITION_PENDING" in rep4["alerts"] and n4.sent[-1]["level"] == "URGENT"
    assert "dns FAIL" in n4.sent[-1]["text"] and "03 Dec 09:00" in n4.sent[-1]["text"]


def test_a_friday_pending_is_urgent_only_on_monday_morning(tmp_path):
    c, state, fake, host = setup(tmp_path)
    s = "2026-12-04"                                                       # Friday; deadline Mon 7 Dec 09:00
    _pending_ticks(c, s, "QUOTES_UNAVAILABLE:RATE_LIMITED", [at(s, 17)])
    _, n = tick(state, host, at("2026-12-05", 10))
    assert n.sent[-1]["level"] == "ALERT"
    _, n2 = tick(state, host, at("2026-12-07", 7, 40))
    assert n2.sent[-1]["level"] == "URGENT"


def test_power_collector_health_and_verify_alerts(tmp_path):
    c, state, fake, host = setup(tmp_path, fake=FakeRun(power="BATTERY", pct=60, loaded=False, verify_ok=False))
    _freeze(c, "2026-12-01")
    (c / "status.json").write_text(json.dumps({"last_tick": {"tick_at": at("2026-12-01", 16).isoformat(),
                                                             "errors": ["FREEZE 2026-12-01: KeyError: x"]}}))
    rep, n = tick(state, host, at("2026-12-01", 17))
    assert {"POWER", "COLLECTOR_NOT_LOADED", "COLLECTOR_ERROR"} <= set(rep["alerts"])
    assert "COLLECTOR_STALE" not in rep["alerts"]             # no earlier supervisor tick: host may have just woken
    rep2, _ = tick(state, host, at("2026-12-01", 17, 10))
    assert "COLLECTOR_STALE" in rep2["alerts"]                # awake 10 min and the collector is 70 min stale
    assert "VERIFY_FAILED" in rep["alerts"] + rep2["alerts"]
    verify_calls = [x for x, _ in fake.calls if "research.prospective.upstox_collector" in x]
    tick(state, host, at("2026-12-01", 17, 20))
    assert len([x for x, _ in fake.calls if "research.prospective.upstox_collector" in x]) == len(verify_calls)


def test_one_sanitized_report_per_session(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-01")
    tick(state, host, at("2026-12-01", 21))                                 # ledger runs; verify waits a tick
    rep, n = tick(state, host, at("2026-12-01", 21, 15))
    assert "SESSION_REPORT" in rep["alerts"]
    text = n.sent[-1]["text"]
    assert "INE" not in text and "S1" not in text and "R2 PREDICTED" in text
    assert json.loads((Path(state) / "reports" / "2026-12-01.json").read_text())["research_ledger"][
        "R2_residual_momentum"] == "PREDICTED"
    rep2, _ = tick(state, host, at("2026-12-01", 21, 30))
    assert "SESSION_REPORT" not in rep2["alerts"]


def test_the_notifier_never_sends_or_logs_a_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRETBOT")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    got = []
    n = S.Notifier(("telegram",), None, tmp_path / "alerts.jsonl", sender=lambda u, p: got.append((u, p)) or True)
    rec = n.send("ALERT", "X", "plain text")
    assert rec["channels"]["telegram"] and "SECRETBOT" in got[0][0] and got[0][1]["chat_id"] == "42"
    assert "SECRETBOT" not in (tmp_path / "alerts.jsonl").read_text()
    with pytest.raises(S.SupervisorError):
        n.send("ALERT", "X", "leaked 123:SECRETBOT")
    d = S.Notifier(("telegram",), None, tmp_path / "dry.jsonl", dry_run=True, sender=lambda u, p: 1 / 0)
    assert d.send("WARN", "X", "t")["channels"] == {}


def test_config_refuses_overlapping_roots_and_in_place_changes(tmp_path):
    c, state, fake, host = setup(tmp_path)
    with pytest.raises(S.SupervisorError):
        S.init(state, collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
               ledger_root=tmp_path / "ledger", ledger_code=tmp_path, python="python",
               ledger_expected={"git_head": HEAD, "code_sha256": "a" * 64, "spec_sha256": "b" * 64},
               env_file=None, notify=(), start="2026-12-01")
    with pytest.raises(S.SupervisorError):
        S.init(c / "sup", collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
               ledger_root=tmp_path / "ledger2", ledger_code=tmp_path, python="python",
               ledger_expected={"git_head": HEAD, "code_sha256": "a" * 64, "spec_sha256": "b" * 64},
               env_file=None, notify=(), start="2026-12-01")
    assert not (c / "sup").exists()                                   # a refused config writes nothing


def test_dry_run_neither_runs_the_ledger_nor_sends(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-01")
    host.fake.now = at("2026-12-01", 21)
    rep = S.tick(state, host=host, now=at("2026-12-01", 21), dry_run=True)
    assert rep["ledger"]["would_run"] == ["2026-12-01"] and fake.ledger_calls() == []
    assert not (Path(state) / "state.json").exists() and (Path(state) / "state.dry_run.json").exists()
    assert not (tmp_path / "ledger" / "predictions").exists()


def test_a_second_frozen_ledger_runs_beside_v3_with_its_own_identity_and_view(tmp_path, monkeypatch):
    """Spec v4 (R2c) as an extra ledger: own module, root, expected identity, --store-root to the real collector."""
    from research.prospective import shadow_research_v4 as V
    from tests.test_shadow_research_v4 import _window
    monkeypatch.setattr(V, "code_sha256", lambda: "e" * 64)
    monkeypatch.setattr(V, "returns_window", lambda root, s, isins: _window("independent"))
    c = _collector(tmp_path)
    for sub in ("missed", "outcomes", "receipts/official", "receipts/ref", "log"):
        (c / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "shadow" / "predictions").mkdir(parents=True)
    state = tmp_path / "supervisor"
    S.init(state, collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
           ledger_root=tmp_path / "ledger", ledger_code=tmp_path, python="python",
           ledger_expected={"git_head": HEAD, "code_sha256": R.code_sha256(), "spec_sha256": R.spec_sha256()},
           env_file=None, notify=("telegram",), start="2026-12-01",
           extra_ledgers=[{"name": "v4", "module": "research.prospective.shadow_research_v4", "root": tmp_path / "v4",
                           "code": tmp_path, "store_arg": True,
                           "expected": {"git_head": HEAD, "code_sha256": "e" * 64, "spec_sha256": V.spec_sha256()}}])
    fake = FakeRun()
    real = fake.__call__

    def run(cmd, **kw):
        if "research.prospective.shadow_research_v4" in cmd:
            fake.calls.append((list(cmd), kw))
            croot, out = cmd[cmd.index("--collector-root") + 1], cmd[cmd.index("--out-root") + 1]
            assert cmd[cmd.index("--store-root") + 1] == str(c)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(V.run(croot, out, store_root=c, now=fake.now)), "")
        return real(cmd, **kw)
    host = FakeHost(fake)
    host.run = run
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-02", 21))
    assert rep["ledgers"]["v3"]["ok"] and rep["ledgers"]["v4"]["ok"]
    assert (tmp_path / "v4" / "predictions" / "2026-12-02.json").exists()
    assert json.loads((tmp_path / "v4" / "SPEC.json").read_text())["registration_distinctness"]["rank_corr_with_r2"] <= 0.9
    rep2, n2 = tick(state, host, at("2026-12-02", 21, 15))
    assert "SESSION_REPORT" in rep2["alerts"] and "v4 R2c PREDICTED" in n2.sent[-1]["text"]


def test_a_reporting_ledger_gets_its_daily_report_once_per_session_and_names_stay_on_the_host(tmp_path, monkeypatch):
    """Spec v5 as an extra ledger with ``report: true``: predicted on time, then its own ``daily-report`` runs
    once for that session from the same frozen checkout; the alert says where, never which names."""
    from research.prospective import shadow_research_v5 as V
    from tests.test_shadow_research_v5 import _wide
    monkeypatch.setattr(V, "code_sha256", lambda: "5" * 64)
    monkeypatch.setitem(V.SPEC, "first_session", "2026-12-02")
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: _wide())
    monkeypatch.setattr(V, "session_calendar", lambda root: ["2026-12-02"])
    c = _collector(tmp_path)
    for sub in ("missed", "outcomes", "receipts/official", "receipts/ref", "log"):
        (c / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "shadow" / "predictions").mkdir(parents=True)
    state = tmp_path / "supervisor"
    S.init(state, collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
           ledger_root=tmp_path / "ledger", ledger_code=tmp_path, python="python",
           ledger_expected={"git_head": HEAD, "code_sha256": R.code_sha256(), "spec_sha256": R.spec_sha256()},
           env_file=None, notify=("telegram",), start="2026-12-01",
           extra_ledgers=[{"name": "v5", "module": "research.prospective.shadow_research_v5", "root": tmp_path / "v5",
                           "code": tmp_path, "store_arg": True, "report": True,
                           "expected": {"git_head": HEAD, "code_sha256": "5" * 64, "spec_sha256": V.spec_sha256()}}])
    fake = FakeRun()
    real = fake.__call__
    reports = []

    def run(cmd, **kw):
        if "research.prospective.shadow_research_v5" in cmd:
            fake.calls.append((list(cmd), kw))
            assert not any(k.startswith("QT_") for k in kw["env"]) and kw["cwd"] == str(tmp_path)
            croot, out = cmd[cmd.index("--collector-root") + 1], cmd[cmd.index("--out-root") + 1]
            if cmd[cmd.index("research.prospective.shadow_research_v5") + 1] == "daily-report":
                assert croot == str(c) and cmd[cmd.index("--store-root") + 1] == str(c)    # the real root, not a view
                reports.append(V.daily_report(croot, out, store_root=c))
                return subprocess.CompletedProcess(cmd, 0, "{}", "")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(V.run(croot, out, store_root=c, now=fake.now)), "")
        return real(cmd, **kw)
    host = FakeHost(fake)
    host.run = run
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-02", 21))
    assert rep["ledgers"]["v5"]["ok"] and rep["ledger_reports"]["v5"] == {"session": "2026-12-02", "ran": True,
                                                                         "ok": True, "returncode": 0}
    assert len(reports) == 1 and (tmp_path / "v5" / "reports" / "2026-12-02.md").exists()
    picks = reports[0]["lanes"]["N1_max_avoid"]["today"]["picks"]
    sent = " ".join(m["text"] for m in n.sent)
    assert "LEDGER_DAILY_REPORT" in rep["alerts"] and not any(p["symbol"] in sent.split() for p in picks)
    rep2, _ = tick(state, host, at("2026-12-02", 21, 15))
    assert rep2["ledger_reports"] == {} and len(reports) == 1                  # once per session
    # a moved checkout refuses the report too (loudly), as it refuses the ledger
    fake.head = "0" * 40
    _freeze(c, "2026-12-03")
    rep3, _ = tick(state, host, at("2026-12-03", 21))
    assert rep3["ledgers"]["v5"]["refused"] == "LEDGER_CHECKOUT_MOVED" and len(reports) == 1


def test_network_probe_survives_a_tls_eof_with_a_string_reason(monkeypatch):
    """15 Dec 22:01: the probe's HEAD failed with SSLEOFError (ssl sets ``reason`` to a string) and the
    categoriser raised AttributeError, so the whole tick died before its heartbeat. The probe is a diagnostic:
    it must record a category, never kill the tick."""
    import socket
    import requests
    from tests.test_upstox_transport_diagnostics import _tls_eof_chain

    def no_dns(*a, **k):
        raise socket.gaierror(8, "nodename nor servname provided")

    def head(*a, **k):
        raise _tls_eof_chain()

    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    monkeypatch.setattr(requests, "head", head)
    out = S.network_probe(hosts=("example.invalid",), head_url="https://example.invalid/x", timeout=0.1)
    assert out["hosts"]["example.invalid"] == {"dns": "FAIL"}
    assert out["head"] == {"category": "TLS"}


def test_network_probe_never_raises_when_the_categoriser_fails(monkeypatch):
    import socket
    import requests
    from data import upstox_client as U

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: (_ for _ in ()).throw(socket.gaierror(8, "x")))
    monkeypatch.setattr(requests, "head", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(U, "transport_category", lambda exc: (_ for _ in ()).throw(AttributeError("bug")))
    out = S.network_probe(hosts=("example.invalid",), head_url="https://example.invalid/x", timeout=0.1)
    assert out["head"] == {"category": "UNCLASSIFIED", "exception_class": "RuntimeError"}


def test_network_probe_tls_check_uses_the_same_trust_store_as_requests(monkeypatch):
    """15 Dec: python.org Python on the host loads 0 CA certificates into ssl.create_default_context(), so the
    probe recorded tls=FAIL on every run while requests (certifi) succeeded: a false diagnostic. The probe must
    verify against certifi's bundle when it is installed, like the requests it diagnoses."""
    import ssl
    certifi = pytest.importorskip("certifi")
    seen = {}

    def ctx(*a, **k):
        seen.update(k)
        return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    monkeypatch.setattr(ssl, "create_default_context", ctx)
    assert S._tls_context() is not None
    assert seen.get("cafile") == certifi.where()


def _v5_beside_v3(tmp_path, *, first_session=None, report_stdout='{"status": "NOT_REGISTERED"}'):
    """A reporting extra ledger that has NOT registered yet (no SPEC.json), with stubbed run/daily-report."""
    c = _collector(tmp_path)
    for sub in ("missed", "outcomes", "receipts/official", "receipts/ref", "log"):
        (c / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "shadow" / "predictions").mkdir(parents=True)
    state = tmp_path / "supervisor"
    led = {"name": "v5", "module": "research.prospective.shadow_research_v5", "root": tmp_path / "v5",
           "code": tmp_path, "store_arg": True, "report": True,
           "expected": {"git_head": HEAD, "code_sha256": "5" * 64, "spec_sha256": "6" * 64}}
    if first_session:
        led["first_session"] = first_session
    S.init(state, collector_root=c, collector_code=tmp_path, shadow_root=tmp_path / "shadow",
           ledger_root=tmp_path / "ledger", ledger_code=tmp_path, python="python",
           ledger_expected={"git_head": HEAD, "code_sha256": R.code_sha256(), "spec_sha256": R.spec_sha256()},
           env_file=None, notify=("telegram",), start="2026-12-01", extra_ledgers=[led])
    fake = FakeRun()
    real = fake.__call__
    calls = []

    def run(cmd, **kw):
        if "research.prospective.shadow_research_v5" in cmd:
            sub = cmd[cmd.index("research.prospective.shadow_research_v5") + 1]
            calls.append(sub)
            out = report_stdout if sub == "daily-report" else json.dumps({"written": [], "before_spec": []})
            return subprocess.CompletedProcess(cmd, 0, out, "")
        return real(cmd, **kw)
    host = FakeHost(fake)
    host.run = run
    return c, state, host, calls


def test_an_unregistered_ledger_is_not_charged_with_sessions_before_its_configured_first_session(tmp_path):
    """15 Dec 22:36: v5 (first_session 2026-12-15) was activated before its first prediction; with no SPEC.json the
    supervisor fell back to its own start and sent four false LEDGER_MISSED_PUBLICATION alerts for 2-11 Dec."""
    c, state, host, _ = _v5_beside_v3(tmp_path, first_session="2026-12-15")
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-04", 21))                      # 2 Dec is past its cutoff
    v5_missed = [m for m in n.sent if "v5 research prediction" in m["text"]]
    assert v5_missed == [] and rep["ledgers"]["v5"]["due"] == []
    st = json.loads((Path(state) / "state.json").read_text())
    assert st["ledgers"]["v5"]["missed"] == {}
    assert not (Path(state) / "ledger_missed.jsonl").exists() or "v5" not in (Path(state) / "ledger_missed.jsonl").read_text()


def test_without_a_configured_first_session_the_old_fallback_still_records_misses(tmp_path):
    c, state, host, _ = _v5_beside_v3(tmp_path)
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-04", 21))
    assert any("v5 research prediction for 2026-12-02" in m["text"] for m in n.sent)


def test_a_daily_report_that_wrote_nothing_is_not_announced_as_written(tmp_path):
    """The v5 CLI answers NOT_REGISTERED (exit 0, no files) before its first prediction; the supervisor announced
    'daily operational report ... written' anyway and marked the session done."""
    c, state, host, calls = _v5_beside_v3(tmp_path)                          # no first_session: 2 Dec is 'missed'
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-04", 21))
    assert "daily-report" in calls
    assert rep["ledger_reports"]["v5"]["status"] == "NOT_REGISTERED" and not rep["ledger_reports"]["v5"]["ok"]
    assert "LEDGER_DAILY_REPORT" not in rep["alerts"]
    st = json.loads((Path(state) / "state.json").read_text())
    assert "2026-12-02" not in st["ledgers"]["v5"].get("daily_reports", [])


# ------------------------------------------------------------------ research lifecycle: governor + dispatch --
class ResearchHost(FakeHost):
    """Machine facts and the worker are injected: nothing is spawned, signalled or measured for real."""

    def __init__(self, fake, *, swap=4000.0, disk=50.0, busy=(), alive=(), pressure=(4, 10)):
        super().__init__(fake)
        self.swap, self.disk, self.busy_now, self.alive = swap, disk, list(busy), set(alive)
        self.pressure = {"level": pressure[0], "free_pct": pressure[1]}
        self.spawned, self.stopped, self.next_pid = [], [], 4242

    def swap_free_mb(self):
        return self.swap

    def memory_pressure(self):
        return dict(self.pressure)

    def disk_free_gb(self, path):
        return self.disk

    def busy(self, patterns):
        return [p for p in patterns if p in self.busy_now]

    def worker_alive(self, pid):
        return int(pid) in self.alive

    def start_worker(self, cmd, *, cwd, env, log):
        self.spawned.append({"cmd": cmd, "cwd": cwd, "env": env})
        self.alive.add(self.next_pid)
        return self.next_pid

    def stop_worker(self, pid):
        self.stopped.append(int(pid))
        self.alive.discard(int(pid))


def _research_setup(tmp_path, **host_kw):
    c, state, fake, _ = setup(tmp_path)
    cfg_path = Path(state) / "CONFIG.json"
    raw = json.loads(cfg_path.read_text())
    raw["research"] = {"code": str(tmp_path), "expected_git_head": HEAD, "root": str(tmp_path / "research"),
                       "runtime_root": str(tmp_path / "rt"), "panel": str(tmp_path / "panel"), "cooldown_min": 20}
    cfg_path.write_text(json.dumps(raw))                 # a reviewed replacement, as on the host
    return c, state, fake, ResearchHost(fake, **host_kw)


def test_heavy_research_starts_only_when_nothing_time_critical_needs_the_machine(tmp_path):
    c, state, fake, host = _research_setup(tmp_path)
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at("2026-12-02", 23))    # frozen, predicted, after hours, AC, headroom
    assert rep["research"]["governor"]["allowed"], rep["research"]["governor"]
    assert rep["research"]["started"] == {"pid": 4242, "light_only": False}
    sp = host.spawned[0]
    assert sp["env"]["QT_RUNTIME_ROOT"] == str(tmp_path / "rt") and "--light-only" not in sp["cmd"]
    assert not any(k.startswith("QT_") and k != "QT_RUNTIME_ROOT" for k in sp["env"])
    rep2, _ = tick(state, host, at("2026-12-02", 23, 10))
    assert rep2["research"]["running"]["pid"] == 4242 and len(host.spawned) == 1     # never two at once


@pytest.mark.parametrize("when,kw,reason", [
    (("2026-12-03", 11), {}, "MARKET_HOURS"),
    (("2026-12-03", 17), {}, "COLLECTION_PENDING:2026-12-03"),
    (("2026-12-02", 23), {"swap": 300.0}, "LOW_SWAP:300MB"),
    (("2026-12-02", 23), {"disk": 2.0}, "LOW_DISK:2.0GB"),
    (("2026-12-02", 23), {"busy": ["profile_paper_cycl[e]"]}, "HEAVY_JOB:profile_paper_cycl[e]"),
])
def test_time_critical_work_and_scarce_resources_defer_heavy_research(tmp_path, when, kw, reason):
    c, state, fake, host = _research_setup(tmp_path, **kw)
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at(*when))
    gov = rep["research"]["governor"]
    assert not gov["allowed"] and reason in gov["reasons"], gov
    assert rep["research"]["started"]["light_only"] is True and "--light-only" in host.spawned[0]["cmd"]


def test_battery_defers_heavy_research(tmp_path):
    c, state, fake, host = _research_setup(tmp_path)
    fake.power = "BATTERY"
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at("2026-12-02", 23))
    assert "NOT_ON_AC" in rep["research"]["governor"]["reasons"]


def test_a_running_heavy_worker_is_stopped_when_collection_becomes_due(tmp_path):
    c, state, fake, host = _research_setup(tmp_path)
    _freeze(c, "2026-12-02")
    tick(state, host, at("2026-12-02", 23))                                   # heavy worker 4242 starts
    rep, n = tick(state, host, at("2026-12-03", 16))                          # 3 Dec: collection is due
    assert host.stopped == [4242] and "COLLECTION_PENDING" in rep["research"]["stopped"]
    assert any(m["kind"] == "RESEARCH_PREEMPTED" for m in n.sent)
    rep2, _ = tick(state, host, at("2026-12-03", 16, 30))                     # cooldown, then light only
    assert "cooldown" in rep2["research"] or rep2["research"].get("started", {}).get("light_only")


def test_a_moved_research_checkout_is_refused_loudly(tmp_path):
    c, state, fake, host = _research_setup(tmp_path)
    fake.head = "0" * 40
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-02", 23))
    assert rep["research"]["refused"] == "RESEARCH_CHECKOUT_MOVED" and host.spawned == []
    assert any(m["kind"] == "RESEARCH_REFUSED" for m in n.sent)


def test_without_a_research_block_nothing_changes(tmp_path):
    c, state, fake, host = setup(tmp_path)
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at("2026-12-02", 23))
    assert "research" not in rep


@pytest.mark.parametrize("swap,pressure,disk,allowed", [
    (449.0, (1, 49), 50.0, True),      # the host's normal state on 22 Dec: low swap, pressure normal, half the RAM free
    (449.0, (2, 49), 50.0, False),     # pressure warning
    (449.0, (1, 30), 50.0, False),     # too little free memory
    (200.0, (1, 60), 50.0, False),     # under the hard swap floor
    (449.0, (None, None), 50.0, False),  # pressure unknown: no exception
])
def test_low_swap_uses_the_owner_approved_pressure_exception(tmp_path, swap, pressure, disk, allowed):
    c, state, fake, host = _research_setup(tmp_path, swap=swap, pressure=pressure, disk=disk)
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at("2026-12-02", 23))
    gov = rep["research"]["governor"]
    assert gov["allowed"] is allowed, gov
    if allowed:
        assert gov["exceptions"] and gov["exceptions"][0].startswith("LOW_SWAP_PRESSURE_EXCEPTION:449MB")
        assert rep["research"]["started"]["light_only"] is False
    else:
        assert any(r.startswith("LOW_SWAP") for r in gov["reasons"])


def test_a_heavy_worker_is_stopped_when_the_pressure_exception_lapses(tmp_path):
    c, state, fake, host = _research_setup(tmp_path, swap=449.0, pressure=(1, 49))
    _freeze(c, "2026-12-02")
    tick(state, host, at("2026-12-02", 23))                                   # heavy worker starts under the exception
    host.pressure = {"level": 2, "free_pct": 20}
    rep, _ = tick(state, host, at("2026-12-02", 23, 10))
    assert host.stopped == [4242], rep["research"]
