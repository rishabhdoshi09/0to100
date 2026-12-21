"""Prospective research operations supervisor: QuantTerm's routine research work without a Claude session.

Run by launchd (``com.quantterm.research.supervisor``) every few minutes, from its own frozen checkout. Each
tick:

1. **Host.** Records the power source and battery, and warns when the Mac runs on battery during a critical
   window (acquisition evening, or the morning before a prediction deadline).
2. **Collector watch.** Checks that the deployed collector is loaded and ticking. Escalates a still-pending
   acquisition (WARN 18:30, ALERT 20:30, URGENT 07:30 before the 09:00 freeze deadline). On a transport-type
   pending reason it probes the network itself (DNS, TCP, TLS, one HEAD on the public instrument file), so a
   failure is classified while it is happening, even under the frozen collector code. Reports MISSED records
   and collector errors.
3. **Research ledger.** Runs the FROZEN research ledger (``shadow_research run`` from its pinned checkout) for
   every freeze that has no prediction yet, but only while the prediction can still be on time (before 09:15
   IST of the next session, less a margin). A freeze past its cutoff is recorded as MISSED_PUBLICATION and is
   never predicted: the frozen ``run`` would otherwise write a late prediction, so the ledger is pointed at a
   *view* of the collector root that contains only the freezes still on time. The view is symlinks to the
   real files, so every byte and hash is unchanged.
4. **Integrity.** Runs the collector's read-only ``verify`` after every chain change and at least daily; checks
   the ledger's registered identity and that every prediction receipt is bound to its bytes and on time.
5. **Maturation.** Counts matured outcomes, official-close and reference receipts. It does NOT run the
   ledger's ``evaluate``: outcome statistics are inspected only on the registered diagnostics schedule
   (``docs/research/intermediate_diagnostics_protocol.md``), never per tick.
6. **Reporting and notification.** One operational report per session (counts and statuses only: the
   repository and the alert channel never carry raw licensed values), and deduplicated alerts to the owner's
   existing Telegram channel plus a local log.

**What it never does:** write into the collector root or the shadow root; restart, load or unload any service;
change a spec, a config, a capital figure or a risk limit; create a prediction after its cutoff; send a token,
a price or a raw value anywhere. Recovery is limited to retrying its own idempotent steps; anything else is an
alert with the runbook step for the owner.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import time as _time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable

SCHEMA = "prospective-ops-supervisor/1"
IST = timezone(timedelta(hours=5, minutes=30))

ACQ_START = time(16, 30)                  # the collector's acquisition window opens
ACQ_WARN, ACQ_ALERT, ACQ_URGENT = time(18, 30), time(20, 30), time(7, 30)
LEDGER_CUTOFF = time(9, 15)               # the registered prediction cutoff: next session's open
LEDGER_MARGIN = timedelta(minutes=10)     # never start a run this close to the cutoff
COLLECTOR_STALE = timedelta(minutes=40)   # StartInterval is 15 min
AWAKE_GAP = timedelta(minutes=20)         # our own previous tick this recent: the host has been awake
VERIFY_EVERY = timedelta(hours=24)
PROBE_EVERY = timedelta(minutes=30)
POWER_WINDOWS = ((time(16, 0), time(22, 30)), (time(7, 0), time(9, 15)))
LOW_BATTERY_PCT = 25
LEDGER_TIMEOUT_S = 1200
VERIFY_TIMEOUT_S = 1800
TRANSPORT_REASONS = ("TRANSPORT", "MASTER_UNAVAILABLE", "QUOTES_UNAVAILABLE")
PROBE_HOSTS = ("assets.upstox.com", "api.upstox.com")
PROBE_HEAD_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
TELEGRAM_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")
LEVELS = ("INFO", "WARN", "ALERT", "URGENT")


class SupervisorError(RuntimeError):
    pass


# ------------------------------------------------------------------ plumbing --
def _now() -> datetime:
    return datetime.now(IST)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _append(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(obj, sort_keys=True, default=str) + "\n")


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


@contextmanager
def _lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    fh = (root / "tick.lock").open("a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        yield False
        return
    try:
        yield True
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def _inside(child: Path, parent: Path) -> bool:
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


# -------------------------------------------------------------------- config --
@dataclass(frozen=True)
class Ledger:
    """One frozen prospective ledger the supervisor runs: its module, frozen checkout, root and expected identity.
    ``store_arg``: the ledger reads the collector store (bars) and takes ``--store-root``."""
    name: str
    module: str
    root: Path
    code: Path
    expected: dict
    store_arg: bool = False
    report: bool = False          # the ledger has a ``daily-report`` command: run it once per frozen session
    # The ledger's registered first session, used until its SPEC.json exists (15 Dec: v5 was activated before its
    # first prediction, and the supervisor charged it with misses for every earlier freeze).
    first_session: str | None = None


def _check_expected(name: str, exp: dict) -> None:
    for k in ("git_head", "code_sha256", "spec_sha256"):
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(exp.get(k, ""))):
            raise SupervisorError(f"{name}: expected.{k} must be a full hex digest")


@dataclass
class Config:
    state_root: Path
    collector_root: Path
    collector_code: Path
    collector_label: str
    shadow_root: Path
    ledger_root: Path
    ledger_code: Path
    ledger_expected: dict
    python: str
    env_file: Path | None
    notify: tuple[str, ...]
    start: str
    intel_root: Path | None = None
    extra_ledgers: tuple = ()
    # The autonomous research lifecycle (research/native_discovery/lifecycle.py), launched as a detached worker
    # only when research_governor() allows heavy work: {code, expected_git_head, root, runtime_root, panel,
    # budget, cooldown_min, max_runtime_min, min_swap_mb, min_disk_gb}. None = not configured.
    research: dict | None = None
    runbook: str = "docs/runbooks/2026-12-02-research-supervisor.md"

    @property
    def ledgers(self) -> list[Ledger]:
        primary = Ledger("v3", "research.prospective.shadow_research", self.ledger_root, self.ledger_code,
                         self.ledger_expected, False)
        return [primary, *self.extra_ledgers]

    @classmethod
    def load(cls, state_root: Path) -> "Config":
        raw = _read_json(Path(state_root) / "CONFIG.json")
        if not raw or raw.get("schema") != SCHEMA:
            raise SupervisorError("no supervisor CONFIG.json of this schema: run `init` first")
        return cls.from_raw(Path(state_root), raw)

    @classmethod
    def from_raw(cls, state_root: Path, raw: dict) -> "Config":
        p = {k: (Path(v) if v else None) for k, v in raw.items()
             if k in ("collector_root", "collector_code", "shadow_root", "ledger_root", "ledger_code", "env_file",
                      "intel_root")}
        extras = tuple(Ledger(e["name"], e["module"], Path(e["root"]), Path(e["code"]), dict(e["expected"]),
                              bool(e.get("store_arg")), bool(e.get("report")), e.get("first_session"))
                       for e in raw.get("extra_ledgers") or [])
        cfg = cls(state_root=Path(state_root), collector_label=raw["collector_label"], python=raw["python"],
                  ledger_expected=raw["ledger_expected"], notify=tuple(raw.get("notify") or ()), start=raw["start"],
                  extra_ledgers=extras, research=raw.get("research"), **p)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        roots = {"collector": self.collector_root, "shadow": self.shadow_root, "ledger": self.ledger_root}
        for name, r in roots.items():
            if _inside(self.state_root, r) or _inside(r, self.state_root):
                raise SupervisorError(f"the supervisor state root must be outside the {name} root")
        if self.research is not None:
            missing = [k for k in ("code", "expected_git_head", "root", "runtime_root", "panel")
                       if not self.research.get(k)]
            if missing:
                raise SupervisorError(f"research lifecycle config lacks {missing}")
            rroot = Path(self.research["root"])
            for name, r in (("collector", self.collector_root), ("state", self.state_root)):
                if _inside(rroot, r) or _inside(r, rroot):
                    raise SupervisorError(f"the research lifecycle root must be outside the {name} root")
        names = [L.name for L in self.ledgers]
        if len(set(names)) != len(names) or len({str(L.root) for L in self.ledgers}) != len(names):
            raise SupervisorError("every ledger needs its own name and its own root")
        for L in self.ledgers:
            for other in (self.collector_root, self.state_root, self.shadow_root):
                if _inside(L.root, other) or _inside(other, L.root):
                    raise SupervisorError(f"ledger {L.name} must live outside the collector, shadow and state roots")
            _check_expected(L.name, L.expected)


def init(state_root, *, collector_root, collector_code, shadow_root, ledger_root, ledger_code, ledger_expected: dict,
         python: str, env_file: str | None, notify: tuple[str, ...], start: str,
         collector_label: str = "com.quantterm.research.prospective-upstox", intel_root: str | None = None,
         extra_ledgers: list[dict] | None = None) -> dict:
    root = Path(state_root)
    if (root / "CONFIG.json").exists():
        raise SupervisorError("CONFIG.json exists: the supervisor's configuration is changed by a reviewed "
                              "replacement, never in place")
    raw = {"schema": SCHEMA, "collector_root": str(collector_root), "collector_code": str(collector_code),
           "collector_label": collector_label, "shadow_root": str(shadow_root), "ledger_root": str(ledger_root),
           "ledger_code": str(ledger_code), "ledger_expected": dict(ledger_expected), "python": str(python),
           "env_file": str(env_file) if env_file else None, "notify": list(notify), "start": str(start),
           "intel_root": str(intel_root) if intel_root else None,
           "extra_ledgers": [{**e, "root": str(e["root"]), "code": str(e["code"])} for e in extra_ledgers or []]}
    Config.from_raw(root, raw)              # validated BEFORE anything is written
    root.mkdir(parents=True, exist_ok=True)
    _atomic_write(root / "CONFIG.json", json.dumps(raw, indent=1, sort_keys=True))
    return raw


# ---------------------------------------------------------------------- host --
@dataclass
class Host:
    """Everything that touches the machine or the network, injectable for tests."""
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run
    clock: Callable[[], datetime] = _now

    spawn: Callable[..., int] | None = None
    kill: Callable[[int, int], None] | None = None

    def swap_free_mb(self) -> float | None:
        try:
            out = self.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=20).stdout
            m = re.search(r"free = ([0-9.]+)M", out or "")
            return float(m.group(1)) if m else None
        except Exception:                                          # noqa: BLE001 - unknown, never fatal
            return None

    def memory_pressure(self) -> dict:
        """macOS pressure level (1 normal, 2 warn, 4 critical) and the system-wide free-memory percentage."""
        out: dict = {"level": None, "free_pct": None}
        try:
            lvl = self.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True,
                           timeout=20).stdout
            out["level"] = int((lvl or "").strip())
        except Exception:                                          # noqa: BLE001 - unknown, never fatal
            pass
        try:
            mp = self.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=30).stdout
            m = re.search(r"percentage: ([0-9]+)%", mp or "")
            out["free_pct"] = int(m.group(1)) if m else None
        except Exception:                                          # noqa: BLE001
            pass
        return out

    def disk_free_gb(self, path: Path) -> float | None:
        try:
            return shutil.disk_usage(str(path)).free / 1024 ** 3
        except OSError:
            return None

    def busy(self, patterns) -> list[str]:
        """Which heavy-job command patterns are running now (pgrep; bracketed so it never matches itself)."""
        hits = []
        for pat in patterns:
            try:
                r = self.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=20)
                if r.returncode == 0 and (r.stdout or "").strip():
                    hits.append(pat)
            except Exception:                                      # noqa: BLE001
                continue
        return hits

    def worker_alive(self, pid: int) -> bool:
        """The pid is alive AND is a lifecycle worker (a recycled pid after a reboot is not ours)."""
        try:
            r = self.run(["ps", "-o", "command=", "-p", str(int(pid))], capture_output=True, text=True, timeout=20)
        except Exception:                                          # noqa: BLE001
            return False
        return r.returncode == 0 and "research.native_discovery.lifecycle" in (r.stdout or "")

    def start_worker(self, cmd: list, *, cwd: str, env: dict, log: Path) -> int:
        if self.spawn is not None:
            return int(self.spawn(cmd, cwd=cwd, env=env, log=log))
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as fh:                              # its own session: survives this tick's exit
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        return proc.pid

    def stop_worker(self, pid: int) -> None:
        import signal
        (self.kill or os.kill)(int(pid), signal.SIGTERM)

    def power(self) -> dict:
        try:
            out = self.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=20).stdout
        except Exception as exc:                                   # noqa: BLE001 - recorded, never fatal
            return {"source": "UNKNOWN", "error": type(exc).__name__}
        src = "AC" if "AC Power" in out else "BATTERY" if "Battery Power" in out else "UNKNOWN"
        m = re.search(r"(\d+)%", out)
        return {"source": src, "battery_pct": int(m.group(1)) if m else None,
                "charging": bool(re.search(r"\bcharging\b", out)) and "discharging" not in out}

    def launchd_loaded(self, label: str) -> bool | None:
        try:
            r = self.run(["launchctl", "list", label], capture_output=True, text=True, timeout=20)
        except Exception:                                          # noqa: BLE001
            return None
        return r.returncode == 0

    def probe(self) -> dict:
        return network_probe()


def _tls_context() -> ssl.SSLContext:
    """Verify against the trust store `requests` uses (certifi) when it is installed. python.org Python on the host
    loads 0 CA certificates into the default context, which made every probe report tls=FAIL (15 Dec)."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def network_probe(hosts=PROBE_HOSTS, head_url: str = PROBE_HEAD_URL, timeout: float = 10.0) -> dict:
    """DNS, TCP and TLS to each host, and one unauthenticated HEAD on the public instrument file. Categories and
    timings only: no address, no message, no token (there is none on this path)."""
    out: dict = {"at": _now().isoformat(), "hosts": {}}
    for h in hosts:
        r: dict = {}
        t0 = _time.monotonic()
        try:
            infos = socket.getaddrinfo(h, 443, type=socket.SOCK_STREAM)
            r["dns"] = "OK"
        except OSError:
            r["dns"] = "FAIL"
            out["hosts"][h] = r
            continue
        r["dns_s"] = round(_time.monotonic() - t0, 3)
        fam, _, _, _, addr = infos[0]
        t1 = _time.monotonic()
        try:
            with socket.create_connection(addr[:2], timeout=timeout) as sock:
                r["tcp"], r["tcp_s"] = "OK", round(_time.monotonic() - t1, 3)
                t2 = _time.monotonic()
                try:
                    with _tls_context().wrap_socket(sock, server_hostname=h):
                        r["tls"], r["tls_s"] = "OK", round(_time.monotonic() - t2, 3)
                except ssl.SSLError:
                    r["tls"] = "FAIL"
                except OSError:
                    r["tls"] = "TIMEOUT_OR_RESET"
        except socket.timeout:
            r["tcp"] = "TIMEOUT"
        except ConnectionRefusedError:
            r["tcp"] = "REFUSED"
        except OSError:
            r["tcp"] = "UNREACHABLE"
        out["hosts"][h] = r
    try:
        import requests
        t3 = _time.monotonic()
        resp = requests.head(head_url, timeout=timeout, allow_redirects=False)
        out["head"] = {"status": resp.status_code, "s": round(_time.monotonic() - t3, 3)}
    except Exception as exc:                                       # noqa: BLE001
        try:
            from data import upstox_client
            out["head"] = {"category": upstox_client.transport_category(exc)}
        except Exception:                                          # noqa: BLE001
            # A diagnostic must never kill the tick (15 Dec 22:01: a categoriser bug did, before the heartbeat).
            out["head"] = {"category": "UNCLASSIFIED", "exception_class": type(exc).__name__}
    return out


# ------------------------------------------------------------------ notifier --
def _env_value(env_file: Path | None, key: str) -> str | None:
    """One key from the host .env, the same way the Upstox client reads its token: never printed or logged."""
    v = (os.environ.get(key) or "").strip()
    if v:
        return v
    if env_file is None:
        return None
    try:
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(key + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    except OSError:
        return None
    return None


_FORBIDDEN = re.compile(r"(?i)bearer\s+\S+|api\.telegram\.org/bot|token=")


@dataclass
class Notifier:
    channels: tuple[str, ...]
    env_file: Path | None
    log: Path
    dry_run: bool = False
    sender: Callable[[str, dict], bool] | None = None          # (url, payload) -> ok; injectable
    local: Callable[[str, str], None] | None = None
    sent: list = field(default_factory=list)

    def send(self, level: str, kind: str, text: str) -> dict:
        if level not in LEVELS:
            raise SupervisorError(f"unknown level {level}")
        text = f"[QuantTerm research] {level} {kind}: {text}"[:1500]
        secrets = [s for s in (_env_value(self.env_file, k) for k in TELEGRAM_KEYS) if s]
        if _FORBIDDEN.search(text) or any(s in text for s in secrets):
            raise SupervisorError("refusing to send a message that carries a secret")
        rec = {"at": _now().isoformat(), "level": level, "kind": kind, "text": text, "dry_run": self.dry_run,
               "channels": {}}
        if not self.dry_run:
            if "telegram" in self.channels:
                rec["channels"]["telegram"] = self._telegram(text)
            if "local" in self.channels and level in ("ALERT", "URGENT"):
                rec["channels"]["local"] = self._local(kind, text)
        _append(self.log, rec)
        self.sent.append(rec)
        return rec

    def _telegram(self, text: str) -> bool:
        token, chat = (_env_value(self.env_file, k) for k in TELEGRAM_KEYS)
        if not token or not chat:
            return False
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {"chat_id": chat, "text": text, "disable_web_page_preview": True}
        try:
            if self.sender is not None:
                return bool(self.sender(url, payload))
            import requests
            return requests.post(url, json=payload, timeout=15).status_code == 200
        except Exception:                                          # noqa: BLE001 - a lost alert is logged
            return False

    def _local(self, kind: str, text: str) -> bool:
        try:
            if self.local is not None:
                self.local(kind, text)
                return True
            safe = text.replace('"', "'").replace("\\", "/")[:240]
            subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "QuantTerm research"'],
                           capture_output=True, timeout=20)
            return True
        except Exception:                                          # noqa: BLE001
            return False


# ----------------------------------------------------------------- collector --
def _calendar():
    from research.prospective import collector as c
    return c, c.calendar_view()


def _tick_log_tail(croot: Path, now: datetime, n: int = 80) -> list[dict]:
    """The collector's last ``n`` tick records (this month's log, and last month's when needed)."""
    lines: list[str] = []
    for m in ((now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m"), now.strftime("%Y-%m")):
        f = croot / "log" / f"ticks-{m}.jsonl"
        if f.exists():
            lines += f.read_text().splitlines()[-n:]
    out = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def collector_status(cfg: Config, host: Host, now: datetime) -> dict:
    croot = cfg.collector_root
    status = _read_json(croot / "status.json", {}) or {}
    last = (status.get("last_tick") or {}).get("tick_at")
    ticks = _tick_log_tail(croot, now)
    chain = [json.loads(x) for x in (croot / "chain.jsonl").read_text().splitlines() if x.strip()] \
        if (croot / "chain.jsonl").exists() else []
    return {"loaded": host.launchd_loaded(cfg.collector_label), "last_tick_at": last,
            "last_tick_age_min": round((now - datetime.fromisoformat(last)).total_seconds() / 60, 1) if last else None,
            "last_errors": (status.get("last_tick") or {}).get("errors") or [],
            "chain": chain, "freezes": sorted(f.stem for f in (croot / "freezes").glob("*.json")),
            "missed": sorted(f.stem for f in (croot / "missed").glob("*.json")),
            "official": sorted(f.stem for f in (croot / "receipts" / "official").glob("*.json")),
            "reference": sorted(f.stem for f in (croot / "receipts" / "ref").glob("*.json")),
            "ticks": ticks}


def pending_streak(ticks: list[dict], session: str) -> dict:
    """Consecutive most-recent ticks with the session pending: count, first time, reason counts."""
    streak, first, reasons = 0, None, {}
    for t in reversed(ticks):
        mine = [p.split(":", 1)[1] for p in t.get("pending") or [] if p.split(":", 1)[0] == session]
        if not mine:
            break
        streak += 1
        first = t.get("tick_at")
        for r in mine:
            reasons[r] = reasons.get(r, 0) + 1
    return {"ticks": streak, "since": first, "reasons": reasons}


def watched_session(cv, c, now: datetime) -> date | None:
    """The session whose freeze deadline is still open at ``now`` (today's after its close, or the previous one
    before the next open)."""
    d = now.date()
    for back in range(0, 8):
        x = d - timedelta(days=back)
        if c.calendar_says(x, cv) != "SESSION":
            continue
        if x == d and now.time() < ACQ_START:
            continue
        return x if now < c.freeze_deadline(x, cv) else None
    return None


# -------------------------------------------------------------------- ledger --
def ledger_identity_ok(L: Ledger, host: Host) -> tuple[bool, str]:
    exp = L.expected
    try:
        head = host.run(["git", "-C", str(L.code), "rev-parse", "HEAD"], capture_output=True, text=True,
                        timeout=30).stdout.strip()
        dirty = host.run(["git", "-C", str(L.code), "status", "--porcelain"], capture_output=True,
                         text=True, timeout=60).stdout.strip()
    except Exception as exc:                                       # noqa: BLE001
        return False, f"GIT_UNAVAILABLE:{type(exc).__name__}"
    if head != exp["git_head"]:
        return False, "LEDGER_CHECKOUT_MOVED"
    if dirty:
        return False, "LEDGER_CHECKOUT_DIRTY"
    spec = _read_json(L.root / "SPEC.json")
    if spec is not None and (spec.get("code_sha256") != exp["code_sha256"] or spec.get("spec_sha256") !=
                             exp["spec_sha256"]):
        return False, "LEDGER_REGISTRATION_MISMATCH"
    return True, "OK"


def ledger_plan(cfg: Config, L: Ledger, cv, c, now: datetime) -> dict:
    """Which freezes the ledger may still predict on time, and which it has missed. Never both."""
    spec = _read_json(L.root / "SPEC.json") or {}
    first = (spec.get("spec") or {}).get("first_session") or L.first_session or cfg.start
    preds = {p.stem for p in (L.root / "predictions").glob("*.json")}
    due, missed, cutoffs = [], [], {}
    for f in sorted((cfg.collector_root / "freezes").glob("*.json")):
        s = f.stem
        if s < first or s < cfg.start or s in preds:
            continue
        nxt = c.next_calendar_session(date.fromisoformat(s), cv)
        if nxt is None:
            missed.append({"session": s, "reason": "CALENDAR_UNVERIFIED"})
            continue
        cutoff = datetime.combine(nxt, LEDGER_CUTOFF, tzinfo=IST)
        cutoffs[s] = cutoff.isoformat()
        if now < cutoff - LEDGER_MARGIN:
            due.append(s)
        else:
            missed.append({"session": s, "reason": "PAST_CUTOFF", "cutoff": cutoff.isoformat()})
    return {"due": due, "missed": missed, "cutoffs": cutoffs}


def _view(cfg: Config, sessions: list[str], stamp: str) -> Path:
    """A collector-root view for the frozen ``run``: CONFIG and outcomes as links, and links to ONLY the freezes
    that are still on time. Same bytes, same hashes; nothing in the collector root is touched."""
    v = cfg.state_root / "views" / stamp
    if v.exists():
        shutil.rmtree(v)
    (v / "freezes").mkdir(parents=True)
    croot = cfg.collector_root.resolve()
    os.symlink(croot / "CONFIG.json", v / "CONFIG.json")
    os.symlink(croot / "outcomes", v / "outcomes", target_is_directory=True)
    os.symlink(croot / "chain.jsonl", v / "chain.jsonl")
    for s in sessions:
        os.symlink(croot / "freezes" / f"{s}.json", v / "freezes" / f"{s}.json")
    return v


def _clean_env(code: Path) -> dict:
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": os.environ.get("HOME", "/tmp"), "LANG": "en_US.UTF-8",
           "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1"}
    return env                       # no QT_* override (QT_SOURCE_ALLOW, QT_RUNTIME_ROOT) can reach frozen code


def run_ledger_report(cfg: Config, L: Ledger, host: Host, session: str, *, dry_run: bool) -> dict:
    """The ledger's own ``daily-report`` (operational, interim), from the same frozen, identity-checked checkout.
    Its output stays in the ledger root on the host: names and prices never go to the alert channel."""
    if dry_run:
        return {"ran": False, "would_run": session}
    ok, why = ledger_identity_ok(L, host)
    if not ok:
        return {"ran": False, "refused": why}
    cmd = [cfg.python, "-m", L.module, "daily-report", "--collector-root", str(cfg.collector_root),
           "--out-root", str(L.root)]
    if L.store_arg:
        cmd += ["--store-root", str(cfg.collector_root)]
    try:
        r = host.run(cmd, cwd=str(L.code), env=_clean_env(L.code), capture_output=True, text=True,
                     timeout=LEDGER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"ran": True, "ok": False, "error": "TIMEOUT"}
    out = {"ran": True, "ok": r.returncode == 0, "returncode": r.returncode}
    if r.returncode != 0:
        out["stderr_tail"] = (r.stderr or "")[-300:]
    else:
        try:
            status = (json.loads(r.stdout or "{}") or {}).get("status")
        except (ValueError, AttributeError):
            status = None
        if status == "NOT_REGISTERED":      # exit 0 but nothing written: never announce it as a report
            out.update(ok=False, status=status)
    return out


def run_ledger(cfg: Config, L: Ledger, host: Host, plan: dict, now: datetime, *, dry_run: bool) -> dict:
    if not plan["due"]:
        return {"ran": False}
    if dry_run:
        return {"ran": False, "would_run": plan["due"]}
    ok, why = ledger_identity_ok(L, host)
    if not ok:
        return {"ran": False, "refused": why}
    stamp = f"{L.name}-{now:%Y%m%dT%H%M%S}"
    view = _view(cfg, plan["due"], stamp)
    cmd = [cfg.python, "-m", L.module, "run", "--collector-root", str(view), "--out-root", str(L.root)]
    if L.store_arg:
        cmd += ["--store-root", str(cfg.collector_root)]
    if cfg.intel_root is not None and L.name == "v3":
        cmd += ["--intel-root", str(cfg.intel_root)]
    try:
        r = host.run(cmd, cwd=str(L.code), env=_clean_env(L.code), capture_output=True, text=True,
                     timeout=LEDGER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"ran": True, "ok": False, "error": "TIMEOUT"}
    finally:
        shutil.rmtree(cfg.state_root / "views" / stamp, ignore_errors=True)
    out = {"ran": True, "returncode": r.returncode}
    try:
        rep = json.loads(r.stdout)
        out["written"], out["statuses"] = rep.get("written", []), rep.get("statuses", {})
    except ValueError:
        out["written"] = []
        out["stderr_tail"] = (r.stderr or "")[-300:]
    checks = {}
    for s in plan["due"]:
        pf, rf = L.root / "predictions" / f"{s}.json", L.root / "receipts" / f"{s}.json"
        rec = _read_json(rf, {}) or {}
        bound = pf.exists() and rec.get("prediction_sha256") == hashlib.sha256(pf.read_bytes()).hexdigest()
        on_time = bool(rec.get("published_at")) and datetime.fromisoformat(rec["published_at"]) < \
            datetime.fromisoformat(plan["cutoffs"][s])
        checks[s] = {"bound": bound, "on_time": on_time}
    out["checks"] = checks
    out["ok"] = r.returncode == 0 and all(v["bound"] and v["on_time"] for v in checks.values())
    return out


# ---------------------------------------------------------------- research --
#: Heavy jobs that must never overlap the lifecycle's heavy work (bracketed: pgrep never matches itself).
HEAVY_PATTERNS = ("profile_paper_cycl[e]", "run_ledger_backtes[t]", "xs_famil[y]", "trade_autops[y]",
                  "bhav_store_rebuil[d]", "run_confir[m]", "upstox_collector tic[k]", "-m pytes[t]")
QUIET_MARKET = (time(8, 45), time(15, 45))
COLLECTION_FROM = time(15, 30)


def research_governor(cfg: Config, host: Host, now: datetime, *, power: dict, cs: dict, ledgers: dict,
                      c, cv) -> dict:
    """May heavy background research run NOW? Time-critical work always wins: collection of the latest
    session, any on-time prediction still due, market hours, battery, low swap or disk, or another heavy job.
    The same answer gates the nightly benchmark runner (`governor` CLI)."""
    rc = cfg.research or {}
    reasons = []
    if power.get("source") != "AC":
        reasons.append("NOT_ON_AC")
    if c.calendar_says(now.date(), cv) == "SESSION" and QUIET_MARKET[0] <= now.time() <= QUIET_MARKET[1]:
        reasons.append("MARKET_HOURS")
    done = set(cs.get("freezes") or []) | set(cs.get("missed") or [])
    d = now.date()
    for _ in range(10):                                  # the latest session whose close has passed
        if c.calendar_says(d, cv) == "SESSION" and (d < now.date() or now.time() >= COLLECTION_FROM):
            break
        d -= timedelta(days=1)
    if (c.calendar_says(d, cv) == "SESSION" and str(d) not in done and str(d) >= cfg.start
            and now < c.freeze_deadline(d, cv)):         # after its deadline the session cannot be saved any more
        reasons.append(f"COLLECTION_PENDING:{d}")
    if any(v.get("due") and not v.get("ok") for v in (ledgers or {}).values()):
        reasons.append("PREDICTION_DUE")
    swap = host.swap_free_mb()
    disk = host.disk_free_gb(cfg.collector_root)
    exceptions = []
    if swap is not None and swap < float(rc.get("min_swap_mb", 1100)):
        # 22 Dec 2026: on the 8 GB host the desk alone keeps free swap at ~400-1,000 MB, so this bar deferred heavy
        # discovery on 110 of 120 ticks (57 consecutive HEAVY_DEFERRED actions). The owner-approved pressure exception
        # the nightly runner already uses (12 Dec) applies: macOS pressure normal, >= 40% memory free, >= 4 GB disk,
        # and a hard floor of 250 MB free swap. Pressure is re-judged every tick; a running heavy worker is stopped
        # as soon as it no longer holds.
        mp = host.memory_pressure() if hasattr(host, "memory_pressure") else {}
        floor = float(rc.get("swap_floor_mb", 250))
        if (swap >= floor and mp.get("level") == 1 and (mp.get("free_pct") or 0) >= int(rc.get("min_free_pct", 40))
                and disk is not None and disk >= float(rc.get("min_disk_gb", 4.0))):
            exceptions.append(f"LOW_SWAP_PRESSURE_EXCEPTION:{int(swap)}MB,free {mp.get('free_pct')}%")
        else:
            reasons.append(f"LOW_SWAP:{int(swap)}MB")
    if disk is not None and disk < float(rc.get("min_disk_gb", 4.0)):
        reasons.append(f"LOW_DISK:{disk:.1f}GB")
    reasons += [f"HEAVY_JOB:{p}" for p in host.busy(tuple(rc.get("heavy_patterns") or HEAVY_PATTERNS))]
    return {"allowed": not reasons, "reasons": reasons, "exceptions": exceptions, "swap_free_mb": swap,
            "disk_free_gb": None if disk is None else round(disk, 2)}


def _research_identity_ok(rc: dict, host: Host) -> tuple[bool, str]:
    code = str(rc["code"])
    try:
        head = host.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True,
                        timeout=30).stdout.strip()
        dirty = host.run(["git", "-C", code, "status", "--porcelain"], capture_output=True, text=True,
                         timeout=60).stdout.strip()
    except Exception as exc:                                       # noqa: BLE001
        return False, f"GIT_UNAVAILABLE:{type(exc).__name__}"
    if head != rc["expected_git_head"]:
        return False, "RESEARCH_CHECKOUT_MOVED"
    if dirty:
        return False, "RESEARCH_CHECKOUT_DIRTY"
    return True, "OK"


def research_dispatch(cfg: Config, host: Host, now: datetime, gov: dict, *, dry_run: bool, alert) -> dict:
    """Start one lifecycle step as a detached worker (heavy only when the governor allows; otherwise the light
    learn/forward/decay part), stop a heavy worker as soon as time-critical work appears, never two at once.
    The worker's own records make a stopped step resumable: nothing here decides research."""
    rc = cfg.research
    wf = cfg.state_root / "research_worker.json"
    w = _read_json(wf, {}) or {}
    out: dict = {"governor": gov}
    pid = w.get("pid")
    if pid and not w.get("ended_at"):
        if host.worker_alive(int(pid)):
            age = (now - datetime.fromisoformat(w["started_at"])).total_seconds() / 60
            out["running"] = {"pid": pid, "age_min": round(age, 1), "light_only": bool(w.get("light_only"))}
            stop = None
            if not w.get("light_only") and not gov["allowed"]:
                stop = ("INFO", "RESEARCH_PREEMPTED", "stopped for time-critical work: " + ", ".join(gov["reasons"]))
            elif age > float(rc.get("max_runtime_min", 240)):
                stop = ("WARN", "RESEARCH_TIMEOUT", f"stopped after {age:.0f} min (limit {rc.get('max_runtime_min', 240)})")
            if stop and not dry_run:
                host.stop_worker(int(pid))
                w.update(stopped_at=now.isoformat(), stop_reason=stop[2])
                _atomic_write(wf, json.dumps(w, indent=1, sort_keys=True))
                alert(stop[0], stop[1], str(pid), f"research worker {pid} {stop[2]}; it resumes from its own "
                                                  f"records when allowed again.")
                out["stopped"] = stop[2]
            return out
        w["ended_at"] = now.isoformat()
        if not dry_run:
            _atomic_write(wf, json.dumps(w, indent=1, sort_keys=True))
        out["ended"] = pid
    if w.get("started_at") and (now - datetime.fromisoformat(w["started_at"])).total_seconds() / 60 < \
            float(rc.get("cooldown_min", 20)):
        out["cooldown"] = True
        return out
    ok, why = _research_identity_ok(rc, host)
    if not ok:
        alert("URGENT", "RESEARCH_REFUSED", f"{now.date()}:{why}", f"the research lifecycle was NOT started: {why}.")
        out["refused"] = why
        return out
    light = not gov["allowed"]
    cmd = [cfg.python, "-m", "research.native_discovery.lifecycle", "step", "--root", str(rc["root"]),
           "--panel", str(rc["panel"]), "--budget", str(int(rc.get("budget", 1)))] + (["--light-only"] if light else [])
    if dry_run:
        out["would_start"] = {"light_only": light, "cmd": cmd[3:]}
        return out
    # QT_RUNTIME_ROOT comes from this reviewed CONFIG (never inherited): the registry and Scientific Memory the
    # lifecycle reads and writes are the research runtime's, not the desk's.
    env = {**_clean_env(Path(rc["code"])), "QT_RUNTIME_ROOT": str(rc["runtime_root"])}
    log = cfg.state_root / "research" / f"{now:%Y%m%d-%H%M%S}.log"
    new = host.start_worker(cmd, cwd=str(rc["code"]), env=env, log=log)
    _atomic_write(wf, json.dumps({"pid": new, "started_at": now.isoformat(), "light_only": light,
                                  "log": str(log), "args": cmd[3:]}, indent=1, sort_keys=True))
    out["started"] = {"pid": new, "light_only": light}
    return out


# ----------------------------------------------------------------- integrity --
def run_verify(cfg: Config, host: Host) -> dict:
    cmd = [cfg.python, "-m", "research.prospective.upstox_collector", "verify", "--root", str(cfg.collector_root)]
    try:
        r = host.run(cmd, cwd=str(cfg.collector_code), env=_clean_env(cfg.collector_code), capture_output=True,
                     text=True, timeout=VERIFY_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"ok": False, "problems": ["VERIFY_TIMEOUT"]}
    try:
        v = json.loads(r.stdout)
        return {"ok": bool(v.get("ok")), "problems": [str(p)[:200] for p in v.get("problems", [])][:20],
                "chain": v.get("chain")}
    except ValueError:
        return {"ok": False, "problems": ["VERIFY_OUTPUT_UNREADABLE"], "returncode": r.returncode}


def ledger_audit(L: Ledger, cv, c) -> dict:
    """Every prediction receipt bound to its bytes and published before its cutoff; registration as expected."""
    bad = []
    for pf in sorted((L.root / "predictions").glob("*.json")):
        rec = _read_json(L.root / "receipts" / pf.name, {}) or {}
        nxt = c.next_calendar_session(date.fromisoformat(pf.stem), cv)
        if rec.get("prediction_sha256") != hashlib.sha256(pf.read_bytes()).hexdigest():
            bad.append(f"{pf.stem}:RECEIPT_UNBOUND")
        elif nxt is None or datetime.fromisoformat(rec["published_at"]) >= datetime.combine(nxt, LEDGER_CUTOFF, IST):
            bad.append(f"{pf.stem}:LATE")
    spec = _read_json(L.root / "SPEC.json")
    if spec is not None and (spec.get("code_sha256") != L.expected["code_sha256"]
                             or spec.get("spec_sha256") != L.expected["spec_sha256"]):
        bad.append("REGISTRATION_MISMATCH")
    return {"ok": not bad, "problems": bad}


# ---------------------------------------------------------------- maturation --
def maturation(cfg: Config) -> dict:
    out = {}
    od = cfg.collector_root / "outcomes"
    for s in sorted(p for p in od.iterdir() if p.is_dir()) if od.exists() else []:
        out[s.name] = sorted(int(f.stem[1:]) for f in s.glob("h*.json"))
    return {"outcomes_by_session": out, "matured_files": sum(len(v) for v in out.values())}


# ------------------------------------------------------------------- reports --
def session_report(cfg: Config, s: str, *, verify: dict | None, ledger_missed: dict) -> dict:
    """Counts and statuses for one session. No price, no symbol, no raw value."""
    croot = cfg.collector_root
    src = _read_json(croot / "receipts" / "source" / f"{s}.json", {}) or {}
    q = src.get("quotes") or {}
    fz = _read_json(croot / "freezes" / f"{s}.json", {}) or {}
    pub = _read_json(croot / "receipts" / "publish" / f"{s}.json", {}) or {}
    pred = _read_json(cfg.ledger_root / "predictions" / f"{s}.json")
    shadow = (cfg.shadow_root / "predictions" / f"{s}.json").exists()
    rep = {"session": s, "acquisition": src.get("status") or "NONE", "requests": src.get("requests"),
           "asked": q.get("asked"), "returned_share": q.get("returned_share"), "dated_share": q.get("dated_share"),
           "freeze_rows": fz.get("denominator"), "eligible": fz.get("eligible"),
           "published_on_time": pub.get("on_time"), "missed": (croot / "missed" / f"{s}.json").exists(),
           "shadow_prediction": shadow,
           "research_ledger": ({k: v.get("status") for k, v in pred["models"].items()} if pred else
                               ("MISSED_PUBLICATION" if s in ledger_missed else "NONE")),
           "verify_ok": (verify or {}).get("ok")}
    for L in cfg.ledgers[1:]:
        p = _read_json(L.root / "predictions" / f"{s}.json")
        # v3/v4 predictions carry "models"; v5 carries "lanes" (statuses only, never names)
        rep[f"ledger_{L.name}"] = ({k: v.get("status") for k, v in (p.get("models") or p.get("lanes") or {}).items()}
                                   if p else
                                   "NOT_YET_REGISTERED" if not (L.root / "SPEC.json").exists() else "NONE")
    return rep


def _report_text(r: dict) -> str:
    led = r["research_ledger"]
    led_s = (", ".join(f"{k.split('_')[0]} {v}" for k, v in sorted(led.items())) if isinstance(led, dict) else led)
    share = (lambda x: f"{100 * x:.2f}%" if isinstance(x, (int, float)) else "n/a")
    extra = "".join(f"; {k[7:]} " + (", ".join(f"{a.split('_')[0]} {b}" for a, b in sorted(v.items()))
                                     if isinstance(v, dict) else str(v)) for k, v in r.items() if k.startswith("ledger_"))
    return (f"{r['session']}: acquisition {r['acquisition']} (returned {share(r['returned_share'])}, dated "
            f"{share(r['dated_share'])}); freeze {r['freeze_rows']} rows / {r['eligible']} eligible, on time "
            f"{r['published_on_time']}; shadow {'yes' if r['shadow_prediction'] else 'NO'}; ledger {led_s}; "
            f"verify {'ok' if r['verify_ok'] else r['verify_ok']}{extra}")


# ---------------------------------------------------------------------- tick --
def _once(state: dict, key: str) -> bool:
    sent = state.setdefault("sent", {})
    if key in sent:
        return False
    sent[key] = _now().isoformat()
    return True


def tick(state_root, *, host: Host | None = None, notifier: Notifier | None = None, now: datetime | None = None,
         dry_run: bool = False) -> dict:
    cfg = Config.load(Path(state_root))
    host = host or Host()
    now = now or host.clock()
    log_name = "dry_run_alerts.jsonl" if dry_run else "alerts.jsonl"
    notifier = notifier or Notifier(cfg.notify, cfg.env_file, cfg.state_root / log_name, dry_run=dry_run)
    with _lock(cfg.state_root) as got:
        if not got:
            return {"skipped": "LOCKED"}
        state_file = cfg.state_root / ("state.dry_run.json" if dry_run else "state.json")
        state = _read_json(state_file, {}) or {}
        prev_tick = state.get("last_tick_at")
        rep: dict = {"schema": SCHEMA, "tick_at": now.isoformat(), "dry_run": dry_run, "alerts": [], "errors": []}

        def alert(level: str, kind: str, key: str, text: str) -> None:
            if _once(state, f"{kind}:{key}:{level}"):
                rep["alerts"].append(notifier.send(level, kind, text)["kind"])

        c, cv = _calendar()
        # 1. host
        pw = host.power()
        rep["power"] = pw
        today_session = c.calendar_says(now.date(), cv) == "SESSION"
        for i, (a, b) in enumerate(POWER_WINDOWS):
            if today_session and a <= now.time() <= b and pw.get("source") == "BATTERY":
                alert("WARN" if (pw.get("battery_pct") or 100) > LOW_BATTERY_PCT else "ALERT", "POWER",
                      f"{now.date()}:{i}", f"the Mac is on battery ({pw.get('battery_pct')}%) during a critical "
                      f"window; plug in AC and keep the lid open (lid-close sleep stops the collector).")
        # 2. collector
        cs = collector_status(cfg, host, now)
        rep["collector"] = {k: v for k, v in cs.items() if k not in ("ticks", "chain")}
        if cs["loaded"] is False:
            alert("ALERT", "COLLECTOR_NOT_LOADED", str(now.date()),
                  f"launchd agent {cfg.collector_label} is not loaded. Nothing was restarted. Owner step: "
                  f"see {cfg.runbook} (re-bootstrap the existing plist).")
        awake = prev_tick is not None and now - datetime.fromisoformat(prev_tick) <= AWAKE_GAP
        if awake and cs["last_tick_age_min"] is not None and cs["last_tick_age_min"] > COLLECTOR_STALE.seconds / 60:
            alert("ALERT", "COLLECTOR_STALE", now.strftime("%Y-%m-%dT%H"),
                  f"the collector's last tick is {cs['last_tick_age_min']:.0f} min old while the host is awake.")
        for e in cs["last_errors"]:
            alert("WARN", "COLLECTOR_ERROR", f"{now.date()}:{hashlib.sha256(e.encode()).hexdigest()[:12]}",
                  f"collector tick error: {e.split(':', 1)[0][:60]}")
        for m in cs["missed"]:
            if m >= cfg.start:
                reason = (_read_json(cfg.collector_root / "missed" / f"{m}.json", {}) or {}).get("reason", "?")
                alert("ALERT", "SESSION_MISSED", m, f"the collector recorded session {m} as MISSED ({reason}).")
        ws = watched_session(cv, c, now)
        if ws is not None and str(ws) not in cs["freezes"] and str(ws) >= cfg.start:
            st = pending_streak(cs["ticks"], str(ws))
            rep["pending"] = {"session": str(ws), **st}
            transport = [r for r in st["reasons"] if any(t in r for t in TRANSPORT_REASONS)]
            last_probe = state.get("probe_at")
            if transport and (last_probe is None or now - datetime.fromisoformat(last_probe) >= PROBE_EVERY):
                pr = host.probe()
                state["probe_at"] = now.isoformat()
                _append(cfg.state_root / "probes.jsonl", {"session": str(ws), "reasons": st["reasons"], **pr})
                rep["probe"] = pr
            deadline = c.freeze_deadline(ws, cv)
            level = None
            if now >= datetime.combine(deadline.date(), ACQ_URGENT, IST):
                level = "URGENT"                             # the morning of the deadline
            elif now >= datetime.combine(ws, ACQ_ALERT, IST):
                level = "ALERT"
            elif now >= datetime.combine(ws, ACQ_WARN, IST) and st["ticks"]:
                level = "WARN"
            if level:
                why = ", ".join(f"{k} x{v}" for k, v in sorted(st["reasons"].items())) or "no acquisition yet"
                probe = rep.get("probe") or {}
                ptxt = "; ".join(f"{h}: dns {v.get('dns')} tcp {v.get('tcp')} tls {v.get('tls')}"
                                 for h, v in (probe.get("hosts") or {}).items())
                alert(level, "ACQUISITION_PENDING", str(ws),
                      f"session {ws} is not frozen yet ({why}; since {st['since']}). Freeze deadline "
                      f"{deadline:%d %b %H:%M} IST." + (f" Probe: {ptxt}." if ptxt else ""))
        # 3. research ledgers (v3 first, then any extra frozen ledger)
        rep["ledgers"], any_ran = {}, False
        for L in cfg.ledgers:
            plan = ledger_plan(cfg, L, cv, c, now)
            st_l = state.setdefault("ledgers", {}).setdefault(L.name, {"missed": {}, "failures": {}})
            for m in plan["missed"]:
                if m["session"] not in st_l["missed"]:
                    st_l["missed"][m["session"]] = {**m, "detected_at": now.isoformat()}
                    _append(cfg.state_root / "ledger_missed.jsonl", {"ledger": L.name, **m,
                                                                     "detected_at": now.isoformat()})
                alert("ALERT", "LEDGER_MISSED_PUBLICATION", f"{L.name}:{m['session']}",
                      f"no {L.name} research prediction for {m['session']} before its cutoff ({m['reason']}); none "
                      f"will be created late. The formation is lost, not faked.")
            lr = run_ledger(cfg, L, host, plan, now, dry_run=dry_run)
            any_ran = any_ran or bool(lr.get("ran"))
            rep["ledgers"][L.name] = {"due": plan["due"], **lr}
            if lr.get("refused"):
                alert("URGENT", "LEDGER_REFUSED", f"{L.name}:{now.date()}:{lr['refused']}",
                      f"the {L.name} research ledger was NOT run: {lr['refused']}. Frozen checkout or registration "
                      f"changed.")
            elif lr.get("ran") and not lr.get("ok"):
                for s_ in plan["due"]:
                    st_l["failures"][s_] = st_l["failures"].get(s_, 0) + 1
                    if st_l["failures"][s_] >= 2:
                        alert("ALERT", "LEDGER_RUN_FAILED", f"{L.name}:{s_}", f"the {L.name} research ledger failed "
                              f"twice for {s_}; it retries every tick until 10 min before the cutoff "
                              f"({plan['cutoffs'].get(s_)}).")
        # 3b. daily operational reports of ledgers that have one: once per frozen session, after its prediction
        # (or its recorded miss) exists, so the report covers today's books and the latest matured fills
        rep["ledger_reports"] = {}
        for L in cfg.ledgers:
            if not L.report or not cs["freezes"]:
                continue
            s_last = max(cs["freezes"])
            st_l = state["ledgers"][L.name]
            done = set(st_l.setdefault("daily_reports", []))
            if s_last in done or s_last < cfg.start:
                continue
            if not ((L.root / "predictions" / f"{s_last}.json").exists() or s_last in st_l["missed"]):
                continue
            rr = run_ledger_report(cfg, L, host, s_last, dry_run=dry_run)
            rep["ledger_reports"][L.name] = {"session": s_last, **rr}
            if rr.get("ran") and rr.get("ok"):
                st_l["daily_reports"] = sorted(done | {s_last})
                alert("INFO", "LEDGER_DAILY_REPORT", f"{L.name}:{s_last}",
                      f"{L.name} daily operational report for {s_last} written on the host "
                      f"({L.root.name}/reports/). Interim, not confirmation.")
            elif rr.get("status") == "NOT_REGISTERED":
                pass                         # before the ledger's first prediction there is nothing to report
            elif rr.get("refused") or (rr.get("ran") and not rr.get("ok")):
                alert("WARN", "LEDGER_DAILY_REPORT_FAILED", f"{L.name}:{s_last}",
                      f"{L.name} daily report for {s_last} not written: "
                      f"{rr.get('refused') or rr.get('error') or rr.get('returncode')}. Retried next tick.")
        rep["ledger"] = rep["ledgers"]["v3"]
        # 3c. autonomous research: heavy work only when nothing time-critical needs the machine
        if cfg.research is not None:
            gov = research_governor(cfg, host, now, power=pw, cs=cs, ledgers=rep["ledgers"], c=c, cv=cv)
            rep["research"] = research_dispatch(cfg, host, now, gov, dry_run=dry_run, alert=alert)
        lr = {"ran": any_ran}
        led_state = state["ledgers"]["v3"]
        # 4. integrity
        chain_len = len(cs["chain"])
        ver = state.get("verify") or {}
        due_verify = (ver.get("chain") != chain_len or ver.get("at") is None
                      or now - datetime.fromisoformat(ver["at"]) >= VERIFY_EVERY)
        if due_verify and not lr.get("ran"):          # one heavy subprocess per tick
            v = run_verify(cfg, host)
            state["verify"] = {"at": now.isoformat(), "chain": chain_len, **v}
            rep["verify"] = v
            if not v["ok"]:
                alert("URGENT", "VERIFY_FAILED", f"{now.date()}:{chain_len}",
                      f"collector verify FAILED ({len(v['problems'])} problems, first: "
                      f"{(v['problems'] or ['?'])[0][:80]}). Nothing was repaired.")
        rep["ledger_audits"] = {}
        for L in cfg.ledgers:
            audit = ledger_audit(L, cv, c)
            rep["ledger_audits"][L.name] = audit
            if not audit["ok"]:
                alert("URGENT", "LEDGER_AUDIT_FAILED", f"{L.name}:" + ",".join(audit["problems"])[:80],
                      f"{L.name} research ledger audit: {', '.join(audit['problems'])[:200]}")
        rep["ledger_audit"] = rep["ledger_audits"]["v3"]
        # 5. maturation
        rep["maturation"] = maturation(cfg)
        # 6. one report per session, once its prediction exists (or was missed) and verify covered its freeze
        reported = set(state.setdefault("reported", []))
        for s in cs["freezes"]:
            if s < cfg.start or s in reported:
                continue
            has_pred = (cfg.ledger_root / "predictions" / f"{s}.json").exists() or s in led_state["missed"]
            verified = (state.get("verify") or {}).get("chain", -1) >= chain_len
            if not (has_pred and verified):
                continue
            r = session_report(cfg, s, verify=state.get("verify"), ledger_missed=led_state["missed"])
            _atomic_write(cfg.state_root / "reports" / f"{s}.json", json.dumps(r, indent=1, sort_keys=True))
            ok = (r["acquisition"] == "SESSION" and r["published_on_time"] and r["shadow_prediction"]
                  and isinstance(r["research_ledger"], dict) and r["verify_ok"])
            alert("INFO" if ok else "WARN", "SESSION_REPORT", s, _report_text(r))
            state["reported"] = sorted(reported | {s})
        state["last_tick_at"] = now.isoformat()
        _atomic_write(state_file, json.dumps(state, indent=1, sort_keys=True, default=str))
        _append(cfg.state_root / ("ticks.dry_run.jsonl" if dry_run else "ticks.jsonl"),
                {k: v for k, v in rep.items() if k not in ("maturation",)})
        _atomic_write(cfg.state_root / "heartbeat.json", json.dumps({"tick_at": now.isoformat(), "dry_run": dry_run}))
        return rep


# ----------------------------------------------------------------------- cli --
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.ops_supervisor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    for k in ("state-root", "collector-root", "collector-code", "shadow-root", "ledger-root", "ledger-code",
              "expected-ledger-head", "expected-code-sha256", "expected-spec-sha256", "python", "start"):
        i.add_argument(f"--{k}", required=True)
    i.add_argument("--env-file", default=None)
    i.add_argument("--notify", default="telegram,local")
    i.add_argument("--intel-root", default=None)
    i.add_argument("--extra-ledgers-json", default=None,
                   help="JSON list of {name, module, root, code, expected{git_head, code_sha256, spec_sha256}, store_arg}")
    t = sub.add_parser("tick")
    t.add_argument("--state-root", required=True)
    t.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--state-root", required=True)
    g = sub.add_parser("governor", help="exit 0 when heavy background work may run now (for shell runners)")
    g.add_argument("--state-root", required=True)
    n = sub.add_parser("notify-test")
    n.add_argument("--state-root", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "init":
        out = init(a.state_root, collector_root=a.collector_root, collector_code=a.collector_code,
                   shadow_root=a.shadow_root, ledger_root=a.ledger_root, ledger_code=a.ledger_code,
                   ledger_expected={"git_head": a.expected_ledger_head, "code_sha256": a.expected_code_sha256,
                                    "spec_sha256": a.expected_spec_sha256},
                   python=a.python, env_file=a.env_file, notify=tuple(x for x in a.notify.split(",") if x),
                   start=a.start, intel_root=a.intel_root,
                   extra_ledgers=json.loads(Path(a.extra_ledgers_json).read_text()) if a.extra_ledgers_json else None)
    elif a.cmd == "tick":
        out = tick(a.state_root, dry_run=a.dry_run)
    elif a.cmd == "governor":
        cfg = Config.load(Path(a.state_root))
        host = Host()
        now = _now()
        c, cv = _calendar()
        plans = {L.name: {**ledger_plan(cfg, L, cv, c, now), "ok": False} for L in cfg.ledgers}
        out = research_governor(cfg, host, now, power=host.power(), cs=collector_status(cfg, host, now),
                                ledgers=plans, c=c, cv=cv)
        print(json.dumps(out, indent=1, default=str))
        return 0 if out["allowed"] else 1
    elif a.cmd == "status":
        root = Path(a.state_root)
        out = {"heartbeat": _read_json(root / "heartbeat.json"), "state": _read_json(root / "state.json")}
    else:
        cfg = Config.load(Path(a.state_root))
        out = Notifier(cfg.notify, cfg.env_file, cfg.state_root / "alerts.jsonl").send(
            "INFO", "NOTIFY_TEST", "the research supervisor can reach this channel.")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
