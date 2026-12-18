"""DalalOS REST client with permanent credit accounting (18 Dec 2026).

Why this exists: the earlier per-study clients read the charge from ``X-DalalOS-Credits-Charged`` with exact
casing, while the server sends ``X-Dalalos-Credits-Charged``. Every call where the response body carried no
``meta.credits_charged`` was booked as 0, so December spend was reported as 273 credits when the headers say 709.

Rules enforced here, for every caller:
- the charge is read case-insensitively from the header, else from ``meta.credits_charged``; when neither is
  present the call is booked at its worst case and flagged ``credits_basis: "worst_case"`` (never 0);
- before a call, three hard caps are checked against its worst case: the purpose ledger's own cap
  (monthly or lifetime), the month's total across EVERY DalalOS ledger, and the plan allowance;
- the API key is read from the host .env inside this process, sent only as a header, never logged or stored;
- GET only, no redirects, no automatic retry; raw bodies are kept privately (gzip, by sha256).

Month = UTC calendar month (the boundary the earlier ledgers used).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://mcp.dalalos.in/v1"
HOST = "mcp.dalalos.in"
PLAN_MONTHLY_CREDITS = 20_000
ALL_LEDGERS_MONTHLY_CAP = 17_000            # plan minus a 3,000 reserve
DEFAULT_LEDGER_ROOT = Path(os.environ.get("QT_DALALOS_LEDGER_ROOT") or "/Users/apple/QuantTermResearch")
ENV_FILE = Path(os.environ.get("QT_HOST_ENV_FILE") or "/Users/apple/0to100/.env")


class CreditCapExceeded(RuntimeError):
    pass


def charged_credits(headers: dict | None, body_json) -> tuple[int | None, str]:
    """(credits, basis). basis is "header", "meta" or "unknown" (credits None)."""
    h = {str(k).lower(): v for k, v in (headers or {}).items()}
    v = h.get("x-dalalos-credits-charged")
    if v is not None and str(v).strip() != "":
        return int(float(v)), "header"
    if isinstance(body_json, dict):
        meta = body_json.get("meta") or {}
        if isinstance(meta, dict) and meta.get("credits_charged") is not None:
            return int(meta["credits_charged"]), "meta"
    return None, "unknown"


def _month(ts: str) -> str:
    return ts[:7]


def ledger_credits(ledger: Path, month: str | None = None) -> int:
    """Credits booked in one ledger, re-derived from each row's stored headers when present (so rows written by
    the old clients, whose ``credits`` field undercounted, are counted correctly)."""
    if not ledger.exists():
        return 0
    total = 0
    for line in ledger.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if month and _month(str(row.get("at", ""))) != month:
            continue
        c, basis = charged_credits(row.get("headers"), None)
        if c is None:
            c = int(row.get("credits") or 0)
        total += c
    return total


def all_ledgers(root: Path = DEFAULT_LEDGER_ROOT) -> list[Path]:
    return sorted(root.glob("dalalos-*/requests.jsonl"))


def month_total(root: Path = DEFAULT_LEDGER_ROOT, month: str | None = None) -> int:
    month = month or datetime.now(timezone.utc).strftime("%Y-%m")
    return sum(ledger_credits(p, month) for p in all_ledgers(root))


def reconcile(root: Path = DEFAULT_LEDGER_ROOT) -> dict:
    """Per ledger and month: credits as booked in the row field vs credits from the headers."""
    out = {}
    for p in all_ledgers(root):
        booked, derived = {}, {}
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            m = _month(str(row.get("at", "")))
            booked[m] = booked.get(m, 0) + int(row.get("credits") or 0)
            c, _ = charged_credits(row.get("headers"), None)
            derived[m] = derived.get(m, 0) + (c if c is not None else int(row.get("credits") or 0))
        out[p.parent.name] = {m: {"booked": booked[m], "from_headers": derived[m]} for m in sorted(booked)}
    return out


def _read_key(env_file: Path = ENV_FILE) -> str:
    for line in env_file.read_text().splitlines():
        if line.startswith("DALALOS_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DALALOS_API_KEY missing from the host .env")


@dataclass
class Client:
    """One purpose ledger. ``cap`` is enforced per UTC month (``cap_period="month"``) or over the ledger's whole
    life (``cap_period="lifetime"``, e.g. a one-time backfill)."""
    ledger_dir: Path
    cap: int
    cap_period: str = "month"
    min_interval_s: float = 0.6               # <= 100 requests a minute (plan: 120)
    root: Path = DEFAULT_LEDGER_ROOT
    _session: object = None
    _key: str | None = None
    _last: float = 0.0

    def __post_init__(self):
        self.ledger_dir = Path(self.ledger_dir)
        if not self.ledger_dir.name.startswith("dalalos-"):
            raise ValueError("a DalalOS ledger directory must be named dalalos-* (so the monthly total sees it)")
        (self.ledger_dir / "raw").mkdir(parents=True, exist_ok=True)
        if self.cap_period not in ("month", "lifetime"):
            raise ValueError("cap_period is month or lifetime")

    @property
    def ledger(self) -> Path:
        return self.ledger_dir / "requests.jsonl"

    def spent(self) -> int:
        month = None if self.cap_period == "lifetime" else datetime.now(timezone.utc).strftime("%Y-%m")
        return ledger_credits(self.ledger, month)

    def check(self, worst_case: int) -> None:
        if self.spent() + worst_case > self.cap:
            raise CreditCapExceeded(f"{self.ledger_dir.name}: {self.cap_period} cap {self.cap} would be exceeded "
                                    f"(spent {self.spent()}, next call up to {worst_case})")
        total = month_total(self.root)
        if total + worst_case > ALL_LEDGERS_MONTHLY_CAP:
            raise CreditCapExceeded(f"all DalalOS ledgers: monthly cap {ALL_LEDGERS_MONTHLY_CAP} would be exceeded "
                                    f"(spent {total}, next call up to {worst_case})")

    def get(self, path: str, params: dict | None = None, *, worst_case: int = 1, _transport=None):
        self.check(worst_case)
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        key = self._key or _read_key()
        self._key = key
        t0 = time.monotonic()
        try:
            if _transport is not None:
                status, body, raw_headers = _transport(BASE + path, params or {})
            else:
                import requests
                if self._session is None:
                    self._session = requests.Session()
                r = self._session.get(BASE + path, params=params or {}, timeout=60, allow_redirects=False,
                                      headers={"Accept": "application/json", "Authorization": f"Bearer {key}"})
                status, body, raw_headers = r.status_code, r.content or b"", dict(r.headers)
        except Exception as exc:
            status, body, raw_headers = -1, f"{type(exc).__name__}: {exc}".replace(key, "<redacted>").encode(), {}
        hdr = {k: v for k, v in raw_headers.items() if k.lower().startswith("x-dalalos") or "ratelimit" in k.lower()}
        sha = hashlib.sha256(body).hexdigest()
        (self.ledger_dir / "raw" / f"{sha}.json.gz").write_bytes(gzip.compress(body, mtime=0))
        try:
            js = json.loads(body)
        except Exception:
            js = {"non_json": body[:200].decode("utf-8", "replace").replace(key, "<redacted>")}
        credits, basis = charged_credits(hdr, js)
        if credits is None:
            credits, basis = (worst_case if status != -1 else 0), ("worst_case" if status != -1 else "no_response")
        row = {"at": datetime.now(timezone.utc).isoformat(), "path": path, "params": params or {}, "status": status,
               "bytes": len(body), "sha256": sha, "credits": int(credits), "credits_basis": basis,
               "elapsed_s": round(time.monotonic() - t0, 2), "headers": hdr}
        with open(self.ledger, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        return status, js, row
