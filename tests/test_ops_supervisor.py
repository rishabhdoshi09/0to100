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


# ── the owner's daily brief (optional ``brief`` block) ──────────────────────────────────────────

def _v5_supervisor(tmp_path, monkeypatch, *, brief=None):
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
                           "expected": {"git_head": HEAD, "code_sha256": "5" * 64, "spec_sha256": V.spec_sha256()}}],
           brief=brief)
    fake = FakeRun()
    real = fake.__call__
    seen = {"reports": [], "briefs": [], "brief_rc": 0}

    def run(cmd, **kw):
        if "research.prospective.shadow_research_v5" in cmd:
            fake.calls.append((list(cmd), kw))
            croot, out = cmd[cmd.index("--collector-root") + 1], cmd[cmd.index("--out-root") + 1]
            if cmd[cmd.index("research.prospective.shadow_research_v5") + 1] == "daily-report":
                seen["reports"].append(V.daily_report(croot, out, store_root=c))
                return subprocess.CompletedProcess(cmd, 0, "{}", "")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(V.run(croot, out, store_root=c, now=fake.now)), "")
        if "research.daily_brief" in cmd:
            fake.calls.append((list(cmd), kw))
            seen["briefs"].append((list(cmd), kw))
            if seen["brief_rc"]:
                return subprocess.CompletedProcess(cmd, seen["brief_rc"], "", "Traceback: boom")
            from research import daily_brief as B
            B.main(cmd[cmd.index("research.daily_brief") + 1:])          # the real brief, on the real roots
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real(cmd, **kw)
    host = FakeHost(fake)
    host.run = run
    return c, state, host, seen


def test_without_a_brief_block_the_supervisor_is_unchanged(tmp_path, monkeypatch):
    c, state, host, seen = _v5_supervisor(tmp_path, monkeypatch)
    assert "brief" not in json.loads((state / "CONFIG.json").read_text()) and S.Config.load(state).brief is None
    _freeze(c, "2026-12-02")
    rep, _ = tick(state, host, at("2026-12-02", 21))
    assert rep["ledger_reports"]["v5"]["ok"] and rep["brief"] == {} and seen["briefs"] == []
    assert "briefs" not in json.loads((state / "state.json").read_text())


def test_a_brief_block_is_validated_before_anything_is_written(tmp_path, monkeypatch):
    cases = (
        (lambda r: {"code": r, "out_root": r / "brief", "ledger": "v3"}, "no reporting ledger named 'v3'"),
        (lambda r: {"code": r, "out_root": r / "v5" / "briefs", "ledger": "v5"}, "outside the collector"),
        (lambda r: {"code": r, "out_root": r / "supervisor" / "b", "ledger": "v5"}, "outside the collector"),
        (lambda r: {"code": r, "out_root": r / "brief", "ledger": "v5", "surprise": 1}, "unknown keys"),
        (lambda r: {"code": r, "ledger": "v5"}, "needs code, out_root and ledger"),
    )
    for k, (make, why) in enumerate(cases):
        root = tmp_path / f"case{k}"
        with pytest.raises(S.SupervisorError, match=why):
            _v5_supervisor(root, monkeypatch, brief=make(root))
        assert not (root / "supervisor" / "CONFIG.json").exists()


def test_the_brief_runs_once_per_session_after_the_report_and_names_stay_on_the_host(tmp_path, monkeypatch):
    disc = tmp_path / "discovery"
    c, state, host, seen = _v5_supervisor(tmp_path, monkeypatch, brief={
        "code": tmp_path, "out_root": tmp_path / "brief", "ledger": "v5", "discovery_root": disc,
        "registry_db": tmp_path / "state-db" / "experiments.db"})
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-02", 21))
    assert rep["ledger_reports"]["v5"]["ok"]
    assert rep["brief"] == {"session": "2026-12-02", "ran": True, "ok": True, "returncode": 0}
    (cmd, kw), = seen["briefs"]
    assert cmd[cmd.index("--as-of") + 1] == "2026-12-02" and cmd[cmd.index("--v5-root") + 1] == str(tmp_path / "v5")
    assert cmd[cmd.index("--collector-root") + 1] == str(c)                     # the real root, not a view
    assert cmd[cmd.index("--discovery-root") + 1] == str(disc) and "--memory-db" not in cmd
    assert kw["cwd"] == str(tmp_path) and not any(k.startswith("QT_") for k in kw["env"])
    brief = json.loads((tmp_path / "brief" / "briefs" / "2026-12-02.json").read_text())
    assert brief["sections"]["selected"]["available"]
    assert not (tmp_path / "state-db").exists()                                 # read-only: never created
    picks = seen["reports"][0]["lanes"]["N1_max_avoid"]["today"]["picks"]
    sent = " ".join(m["text"] for m in n.sent)
    assert "DAILY_BRIEF" in rep["alerts"] and "brief/briefs/" in sent
    assert not any(p["symbol"] in sent.split() for p in picks)
    rep2, _ = tick(state, host, at("2026-12-02", 21, 15))
    assert rep2["brief"] == {} and len(seen["briefs"]) == 1                     # once per session


def test_a_failed_brief_warns_and_is_retried_next_tick(tmp_path, monkeypatch):
    c, state, host, seen = _v5_supervisor(tmp_path, monkeypatch, brief={
        "code": tmp_path, "out_root": tmp_path / "brief", "ledger": "v5"})
    seen["brief_rc"] = 1
    _freeze(c, "2026-12-02")
    rep, n = tick(state, host, at("2026-12-02", 21))
    assert rep["brief"]["ok"] is False and "DAILY_BRIEF_FAILED" in rep["alerts"]
    assert "boom" not in " ".join(m["text"] for m in n.sent)                   # no stderr in the alert channel
    seen["brief_rc"] = 0
    rep2, _ = tick(state, host, at("2026-12-02", 21, 15))
    assert rep2["brief"]["ok"] is True and len(seen["briefs"]) == 2
