"""Upstox-sourced prospective EOD collector (A2-b). PREPARED, NOT DEPLOYED.

Same discipline as ``research.prospective.collector``: write-once receipts, a
hash-chained freeze committed before the next session's 09:00 IST, immutable
MISSED records, and outcomes matured only over sessions proven adjacent. The
source is permitted for automated private use (``data.source_permissions``:
``upstox_api``); no NSE web host is contacted.

This is a NEW evidence series (schema ``prospective-eod-upstox/1``, its own
root and config hash). It is never pooled with the NSE-sourced freezes.

What changes against the NSE collector, each recorded in CONFIG.json:

* **Exit close** (A3, 1 Dec 2026): the evening quote's close is the LAST TRADE,
  not the exchange's official close (a last-30-minute weighted average). The
  official close is read the next session, after it opens, as each name's
  ``prev_close_price`` (v3 full quote, 7 requests), into a write-once receipt
  that ``verify`` re-derives from its raw responses. Outcomes exit at it.
  Features keep the evening values: they are what was observable at the freeze.
  A name whose next session is an ex-date (the previous close is then the
  adjusted base), or with no official close, stays UNRESOLVED.
* **Prices**: Upstox market-quote OHLC (``interval=1d``) after the close, for
  every ordinary NSE_EQ key in Upstox's daily instrument master (about 3,000
  keys, 500 per request: 7 requests). The bar used is the leg whose session
  timestamp is the date being collected (``live_ohlc`` in the evening,
  ``prev_ohlc`` the next morning); a bar dated otherwise is never used.
  The quote endpoint omits unknown keys without an error (measured 30 Nov),
  so completeness is checked key by key.
* **Identity**: the day's instrument master (ISIN, trading symbol, series).
  Series are keyed by ISIN, so a rename does not break them; an ISIN change
  starts a new series (no prospective stitching without a verified event).
* **Adjacency**: at freeze time, the verified NSE calendar must show no session
  between the prior stored session and this one (NSE's PREV_CLOSE chain is not
  available). Before any outcome matures, Upstox's own reference-index candles
  (Nifty 50) must confirm the pair, and a small sample of bars is compared
  with Upstox's historical candles (quote-vs-candle agreement).
* **Turnover**: an estimate, typical price x volume (no exchange turnover).
* **Delivery features**: unavailable; removed from the feature set.
* **Corporate actions**: Upstox's per-ISIN lists (they cover roughly the
  trailing 12 months, measured 30 Nov) refreshed in a bounded rotation, with
  names showing a large move first. A bonus/split factor is applied only when
  the published ratio is confirmed by the event's details text; otherwise the
  event is UNRESOLVED and the affected return withheld. Events on or before
  the seed date are never applied (seeded candles are already adjusted).
* **History seed**: Upstox daily candles, one request per ISIN (about 3,000),
  labelled BACKFILL_NOT_PROSPECTIVE. It is a bulk acquisition and runs only
  with the owner's approval (``--owner-approved-seed``).

Nothing here touches a broker, an order surface or a production store.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import zlib
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from core.atomic_io import atomic_write_text
from research.panel import fullpanel as fp
from research.prospective import collector as c

IST = c.IST
SCHEMA = "prospective-eod-upstox/1"
SOURCE_ID = "upstox_api"
REFERENCE_KEY = "NSE_INDEX|Nifty 50"
PUBLISH_AFTER = time(16, 30)          # quotes carry the day's bar after the close (measured 20:07 IST)
ORDINARY_TYPES = ("EQ", "BE", "BZ")
QUOTE_BATCH = 500
MIN_RETURNED_SHARE = 0.98             # keys answered / keys asked
MIN_DATED_SHARE = 0.97                # answered keys whose bar is dated the session being collected
MAX_DATES_PER_TICK = 10
CA_PER_TICK = 150
CA_STALE_DAYS = 7
CA_FLAG_MOVE = 0.20
SPOT_CHECKS = 5
REF_LOOKBACK_DAYS = 20
REF_LOOKAHEAD_DAYS = 10
SEED_DAYS = 400
CA_GRACE_SESSIONS = 5                 # after this many sessions past a window, rows without CA coverage settle UNRESOLVED
MAX_SEED_REQUESTS = 4000
# Official close (A3, 1 Dec 2026): the evening quote close is the LAST TRADE; the exchange's official close
# (last-30-minute weighted average) appears only as the next session's ``prev_close_price``.
OFFICIAL_AFTER = time(9, 20)          # the next session has opened: prev_close_price names the stored session
OFFICIAL_SUSPECT_MOVE = 0.20          # official vs last trade beyond this: an unannounced base adjustment, kept out
OFFICIAL_BUDGET = 8                   # full-quote requests per tick (one session of about 3,000 keys is 7)
OFFICIAL_FINAL_AFTER = time(15, 45)   # after the close the day's dated set is final: partial capture accepted
OFFICIAL_MAX_ATTEMPTS = 4             # per stored session, morning included: a failing source is not hammered
# Whether Upstox lists an action by its ex-date is UNMEASURED (A3, 1 Dec). Maturity therefore waits for lists
# fetched this many sessions after the exit's next session; ``ca_listing_lag`` measures the real lag.
CA_LISTING_BUFFER_SESSIONS = 3
EXIT_CLOSE = ("OFFICIAL: the exchange's closing price for the exit session, read as the next session's "
              "prev_close_price (v3 full quote) after it opens; rows whose next session is an ex-date, or "
              "with no official close, stay UNRESOLVED (never the last-trade close)")

FEATURE_SPEC = {k: v for k, v in c.FEATURE_SPEC.items() if not k.startswith("deliv_")}
FEATURE_SPEC.update({
    "turnover_med_20_lacs": "median daily turnover ESTIMATE (typical price x volume, Rs lakh), 20 sessions",
    "turnover_ratio_5_20": "mean turnover estimate last 5 / mean turnover estimate last 20",
    "amihud_20": "mean |ret| / turnover estimate (Rs crore), 20 sessions",
})


class UpstoxStore(c.Store):
    """The collector Store (chain, receipts, sessions) over Upstox bars instead of NSE archives."""

    def history_sessions(self) -> list[date]:
        """Committed history only: receipted SESSION dates and the seed's recorded sessions.

        A bar file whose receipt was never written (a crash between the two) is
        an orphan and never history (review UPX-01)."""
        return sorted(set(self.sessions()) | set(self.seed_bars()))

    def seed_record(self) -> dict | None:
        f = self.p("receipts", "seed", "SEED.json")
        return json.loads(f.read_bytes()) if f.exists() else None

    def seed_bars(self) -> dict[date, str]:
        rec = self.seed_record() or {}
        return {date.fromisoformat(d): sha for d, sha in (rec.get("bars") or {}).items()}

    def bars_path(self, d: date) -> Path:
        rec = self.source_receipt(d)
        if rec is not None and rec.get("status") == "SESSION":
            sha = rec["bars_sha256"]
            new = self.p("raw", "bars", str(d), f"{sha}.json.gz")
            return new if new.exists() else self.p("raw", "bars", f"{d}.json.gz")     # pre-UPX-01 layout
        sha = self.seed_bars().get(d)
        if sha is None:
            raise FileNotFoundError(f"no committed bars for {d}")
        return self.p("raw", "seed_bars", str(d), f"{sha}.json.gz")

    def bars_bytes(self, d: date) -> bytes:
        return gzip.decompress(self.bars_path(d).read_bytes())

    def bars(self, d: date) -> pd.DataFrame:
        rows = json.loads(self.bars_bytes(d))
        cols = ["isin", "symbol", "series", "open", "high", "low", "close", "volume"]
        return pd.DataFrame(rows, columns=cols)

    def store_bars(self, d: date, rows: list[dict], *, seed: bool = False) -> str:
        """Content-addressed; only the receipt (or SEED.json) that names the digest makes it history."""
        raw = c._enc(sorted(rows, key=lambda r: r["isin"]))
        sha = c._sha(raw)
        c.write_once(self.p("raw", "seed_bars" if seed else "bars", str(d), f"{sha}.json.gz"), gzip.compress(raw, mtime=0))
        return sha

    def seed_as_of(self) -> date | None:
        f = self.p("receipts", "seed", "SEED.json")
        return date.fromisoformat(json.loads(f.read_bytes())["as_of"]) if f.exists() else None

    def seed_basis(self) -> date | None:
        """Last date whose corporate actions are already inside the seed candles: the later of the seed's
        end and the day it was fetched (Upstox adjusts history once an ex-date has passed)."""
        f = self.p("receipts", "seed", "SEED.json")
        if not f.exists():
            return None
        rec = json.loads(f.read_bytes())
        return max(date.fromisoformat(rec["as_of"]), date.fromisoformat(rec.get("fetched_on") or rec["as_of"]))

    def seed_adjacent(self) -> set[tuple[str, str]]:
        rec = self.seed_record()
        if not rec:
            return set()
        ref = rec["reference_sessions"]
        return set(zip(ref, ref[1:]))

    def ca_coverage(self) -> dict[str, tuple[date, str]]:
        """ISIN -> (IST date of its latest successful CA list, that list's digest)."""
        out: dict[str, tuple[date, str]] = {}
        for rec in self.ca_index():
            if rec.get("status") != "OK":
                continue
            try:
                day = datetime.fromisoformat(rec["fetched_at"]).astimezone(IST).date()
            except (KeyError, TypeError, ValueError):
                continue
            if rec["isin"] not in out or day >= out[rec["isin"]][0]:
                out[rec["isin"]] = (day, rec["sha256"])
        return out

    def publish_receipt(self, d: date) -> dict | None:
        f = self.p("receipts", "publish", f"{d}.json")
        return json.loads(f.read_bytes()) if f.exists() else None

    def recover_chain(self) -> None:
        """A freeze file not yet chained is chained only with an on-time publication receipt (UPX-05).

        Otherwise it is moved to quarantine/: before its deadline the freeze is
        simply rebuilt; after it, the tick records MISSED."""
        self.repair_chain_framing()
        known = {(e["kind"], e["session"]) for e in self.chain()}
        for f in sorted(self.p("freezes").glob("*.json")):
            if ("FREEZE", f.name[:10]) in known:
                continue
            pub = self.publish_receipt(date.fromisoformat(f.name[:10]))
            ok = (pub is not None and pub.get("freeze_sha256") == c._sha(f.read_bytes())
                  and pub.get("on_time") is True)
            if not ok:
                _quarantine(self, f, "UNCHAINED_WITHOUT_ON_TIME_PUBLICATION")
        super().recover_chain()

    def official_receipt(self, d: date) -> dict | None:
        f = self.p("receipts", "official", f"{d}.json")
        return json.loads(f.read_bytes()) if f.exists() else None

    def ref_receipt(self, d: date) -> dict | None:
        f = self.p("receipts", "ref", f"{d}.json")
        return json.loads(f.read_bytes()) if f.exists() else None

    def ca_index(self) -> list[dict]:
        f = self.p("ca", "index.jsonl")
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []

    def actions(self) -> dict:
        if self._actions is None:
            self._actions = actions_from_lists(self.latest_ca_lists(), self.seed_basis())
        return self._actions

    def latest_ca_lists(self) -> dict[str, list]:
        latest: dict[str, dict] = {}
        for rec in self.ca_index():
            if rec.get("status") == "OK":
                latest[rec["isin"]] = rec
        return {isin: json.loads(gzip.decompress(self.p("ca", "raw", f"{r['sha256']}.json.gz").read_bytes()))
                for isin, r in latest.items()}

    def adjacency_frame(self, sessions: Sequence[date]) -> pd.DataFrame:
        """Adjacency of consecutive stored sessions: prospective receipts, else the seed's reference sessions."""
        seed_pairs = self.seed_adjacent()
        rows = []
        for prior, cur in zip(sessions, sessions[1:]):
            rec = self.source_receipt(cur)
            if rec is not None and rec.get("status") == "SESSION":
                adj = rec.get("adjacency") or {}
                ok = bool(adj.get("adjacent")) and adj.get("prior") == str(prior)
            else:
                ok = (str(prior), str(cur)) in seed_pairs
            rows.append({"date": pd.Timestamp(cur), "prior": pd.Timestamp(prior), "adjacent": ok})
        return pd.DataFrame(rows, columns=["date", "prior", "adjacent"])


# ------------------------------------------------------------------- actions --
def actions_from_lists(lists: dict[str, list], seed_as_of: date | None) -> dict[str, pd.DataFrame]:
    """Upstox CA lists -> the panel's action frames, keyed by ISIN (the series id)."""
    from data import upstox_client as U
    from research.sources.upstox_capability import share_factor
    factors, dividends, unresolved = [], [], []
    for isin, data in lists.items():
        events, _ = U.corporate_actions_to_events(data if isinstance(data, list) else [])
        seen: set = set()
        unique = []
        for e in events:                    # one row per distinct published action (UPX-03)
            k = (e["kind"], e["ex_date"], str(e.get("ratio")), e.get("amount"), str(e.get("details")))
            if k not in seen:
                seen.add(k)
                unique.append(e)
        for e in unique:
            ex = date.fromisoformat(e["ex_date"])
            if seed_as_of is not None and ex <= seed_as_of:
                continue                    # already inside the adjusted seed candles: never applied twice
            if e["kind"] == "dividend":
                dividends.append({"symbol": isin, "ex_date": ex, "amount": float(e["amount"]), "kind": "dividend"})
            elif e["kind"] in ("bonus", "split"):
                factor, how = share_factor(e)
                if factor and factor > 1 and how == "RATIO_AND_DETAILS_AGREE":
                    factors.append({"symbol": isin, "ex_date": ex, "factor": float(factor), "kind": e["kind"]})
                else:
                    unresolved.append({"symbol": isin, "ex_date": ex, "kind": f"{e['kind']}:{how}"})
            else:
                unresolved.append({"symbol": isin, "ex_date": ex, "kind": e["kind"] or "unknown"})
    # Two different share factors on one ex-date for one ISIN are withheld, never multiplied (UPX-03).
    by_key: dict[tuple, list[dict]] = {}
    for f in factors:
        by_key.setdefault((f["symbol"], f["ex_date"]), []).append(f)
    factors = []
    for (sym, ex), group in by_key.items():
        if len(group) == 1:
            factors.append(group[0])
        else:
            unresolved.append({"symbol": sym, "ex_date": ex, "kind": "conflicting_share_factors"})
    # Typed even when empty: untyped empty frames make fp.daily_returns' factor/dividend columns object
    # dtype under pandas 3, and object arithmetic raises on a zero divisor (real rehearsal, 30 Nov).
    return {"factors": pd.DataFrame(factors, columns=["symbol", "ex_date", "factor", "kind"]).astype({"factor": "float64"}),
            "dividends": pd.DataFrame(dividends, columns=["symbol", "ex_date", "amount", "kind"]).astype({"amount": "float64"}),
            "unresolved": pd.DataFrame(unresolved, columns=["symbol", "ex_date", "kind"])}


# --------------------------------------------------------------------- source --
class UpstoxEodSource:
    """The four reads this collector makes, each through the read-only client (Analytics Token)."""

    def __init__(self, client=None):
        if client is None:
            from data.upstox_client import UpstoxClient
            client = UpstoxClient()
        self.c = client

    def instrument_master(self):
        return self.c.instrument_file(
            "NSE.json.gz", keep=lambda r: r.get("segment") == "NSE_EQ" and r.get("instrument_type") in ORDINARY_TYPES)

    def quotes_ohlc(self, keys):
        r = self.c.quotes(keys, kind="ohlc", interval="1d")
        return r.data, r.provenance

    def quotes_full(self, keys):
        r = self.c.quotes(keys, kind="quotes")
        return r.data, r.provenance

    def candles(self, key, from_date, to_date):
        r = self.c.historical_candles(key, "days", 1, to_date, from_date)
        return r.data, r.provenance

    def corporate_actions(self, isin):
        r = self.c.fundamentals(isin, "corporate-actions")
        return r.data, r.provenance


def _ist_date(ts: Any) -> date | None:
    try:
        return datetime.fromtimestamp(int(ts) / 1000, IST).date()
    except (TypeError, ValueError, OverflowError):
        return None


def ordinary_master(rows: Sequence[dict]) -> list[dict]:
    out = []
    for r in rows or []:
        if r.get("segment") == "NSE_EQ" and r.get("instrument_type") in ORDINARY_TYPES and r.get("isin"):
            out.append({"instrument_key": r["instrument_key"], "isin": r["isin"], "symbol": r.get("trading_symbol"),
                        "series": r["instrument_type"], "name": r.get("name")})
    return sorted(out, key=lambda x: x["instrument_key"])


def bar_for(item: dict, d: date) -> dict | None:
    """The OHLC leg dated ``d`` (evening: live_ohlc; next morning: prev_ohlc), validated; else None."""
    for leg in ("live_ohlc", "prev_ohlc"):
        bar = item.get(leg)
        if isinstance(bar, dict) and _ist_date(bar.get("ts")) == d:
            try:
                o, h, l, cl = (float(bar[k]) for k in ("open", "high", "low", "close"))
                v = float(bar.get("volume") or 0)
            except (TypeError, ValueError, KeyError):
                return None
            if not all(np.isfinite([o, h, l, cl])) or min(o, h, l, cl) <= 0 or h < max(o, cl) or l > min(o, cl):
                return None
            return {"open": o, "high": h, "low": l, "close": cl, "volume": v, "leg": leg}
    return None


def _skew(prov: dict) -> float | None:
    from email.utils import parsedate_to_datetime
    try:
        server = parsedate_to_datetime(prov["server_date"])
        local = datetime.fromisoformat(prov.get("completed_at") or prov["fetched_at"])
        return (local - server).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def _quarantine(store: UpstoxStore, f: Path, reason: str) -> None:
    dest = store.p("quarantine", f"{f.stem}.{c._sha(f.read_bytes())[:12]}{f.suffix}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    import os
    os.replace(f, dest)
    with open(store.p("log", "quarantine.jsonl"), "a") as fh:
        fh.write(json.dumps({"file": str(f.relative_to(store.root)), "moved_to": str(dest.relative_to(store.root)),
                             "reason": reason}, sort_keys=True) + "\n")


def _root(root, *, ephemeral_test: bool) -> Path:
    """The collector's root check, plus: never inside a Git checkout (raw payloads; public repo, UPX-09)."""
    from research.sources.upstox_history import inside_checkout
    if inside_checkout(root):
        raise c.CollectorIntegrityError("Root is inside a Git checkout: raw Upstox payloads never go there")
    return c.check_root(Path(root), ephemeral_test=ephemeral_test)


def _store_raw(store: UpstoxStore, sub: Sequence[str], payload: Any) -> str:
    raw = c._enc(payload)
    sha = c._sha(raw)
    c.write_once(store.p(*sub, f"{sha}.json.gz"), gzip.compress(raw, mtime=0))
    return sha


# ------------------------------------------------------------------ calendar --
def calendar_consecutive(prior: date, d: date, cv: dict) -> bool:
    """True only when every day strictly between is a verified non-session."""
    x = prior + timedelta(days=1)
    while x < d:
        if c.calendar_says(x, cv) != "HOLIDAY" and not (x.weekday() >= 5 and x not in cv["specials"]):
            return False
        x += timedelta(days=1)
    return True


def due_dates(store: UpstoxStore, now: datetime) -> list[date]:
    local = now.astimezone(IST)
    last = local.date() if local.time() >= PUBLISH_AFTER else local.date() - timedelta(days=1)
    d, out = date.fromisoformat(store.config["start"]), []
    while d <= last:
        if (d.weekday() < 5 or d in store.cv["specials"]) and store.source_receipt(d) is None:
            out.append(d)
        d += timedelta(days=1)
    return out


# ----------------------------------------------------------------------- init --
def init(root, *, start: date, ephemeral_test=False, cost_bps=c.DEFAULT_COST_BPS, now: datetime | None = None) -> dict:
    root = _root(root, ephemeral_test=ephemeral_test)
    now = now or datetime.now(IST)
    if now >= c.freeze_deadline(start):
        raise c.CollectorIntegrityError("Start session's freeze deadline has passed; it can never be prospective")
    if (root / "CONFIG.json").exists():
        raise c.CollectorIntegrityError("Already initialised; protocol is frozen")
    config = {"schema": SCHEMA, "source": SOURCE_ID, "start": str(start), "horizons": list(c.HORIZONS),
              "cost_bps_round_trip": cost_bps,
              "eligibility": {"isin_prefix": "INE", "series": "EQ", "min_history_sessions": c.MIN_HISTORY,
                              "median_turnover_20_lacs_min": c.MIN_ELIGIBLE_TURNOVER_LACS,
                              "turnover": "estimate: typical price x volume"},
              "prices": "Upstox market-quote OHLC (1d), bar dated the session; ISIN-keyed",
              "adjacency": "verified NSE calendar at freeze; Upstox Nifty 50 candles confirm before maturity",
              "corporate_actions": "Upstox per-ISIN lists; share factors only when ratio and details agree",
              "entry": "next verified session open (bar-simulated; displayed depth is not a fill)",
              "exit_close": EXIT_CLOSE,
              "basket_min_coverage": c.BASKET_MIN_COVERAGE, "max_clock_skew_s": c.MAX_CLOCK_SKEW_S,
              "features": FEATURE_SPEC, "code": c.code_identity(), "created_at": now.isoformat(),
              "ephemeral_test": bool(ephemeral_test), "pooling": "never pooled with prospective-eod/1",
              "evaluation_rule": ("A hypothesis registered at time T may be evaluated only on freezes whose "
                                  "session is strictly after T; outcomes never feed back into the freeze.")}
    config_bytes = json.dumps(config, indent=1, sort_keys=True).encode()
    for sub in ("raw/bars", "raw/seed_bars", "raw/quotes", "raw/master", "raw/ref", "raw/seed", "ca/raw",
                "receipts/source", "receipts/ref", "receipts/seed", "receipts/publish", "receipts/official",
                "raw/official", "freezes", "missed",
                "outcomes", "quarantine", "log"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    c.write_once(root / "CONFIG.json", config_bytes)
    return {"root": str(root), "config_sha256": c._sha(config_bytes), "seeded": False}


# ----------------------------------------------------------------------- seed --
def seed_plan(store: UpstoxStore, master: Sequence[dict]) -> list[str]:
    return [REFERENCE_KEY] + [m["instrument_key"] for m in ordinary_master(master)]


SEED_LABEL = "BACKFILL_NOT_PROSPECTIVE"
SEED_RETAINED_SESSIONS = c.HISTORY_SESSIONS + 1      # the approved ~260-session scope (features use 261)
SEED_RETRY_ALLOWANCE_SHARE = 0.01                    # declared, bounded allowance for retried windows
SEED_MIN_FREE_BYTES = 3 * 1024**3
SEED_MIN_SWAP_FREE_MB = 500


def host_guard() -> str | None:
    """Why the seed must pause now (resumably), or None: disk floor, swap floor, AC power (macOS)."""
    import shutil
    import subprocess
    if shutil.disk_usage("/").free < SEED_MIN_FREE_BYTES:
        return "DISK_FLOOR"
    try:
        out = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True,
                             timeout=5).stdout
        free_mb = float(out.split("free = ")[1].split("M")[0])
        if free_mb < SEED_MIN_SWAP_FREE_MB:
            return "SWAP_FLOOR"
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        pass
    try:
        batt = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        if batt and "AC Power" not in batt:
            return "NOT_ON_AC_POWER"
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def seed_cutoff(start: date) -> datetime:
    """A seed must be complete before the start session's own acquisition can begin."""
    return datetime.combine(start, PUBLISH_AFTER, IST)


def _seed_unlocked(root, *, source=None, as_of: date, owner_approved: bool = False, ephemeral_test=False,
         max_requests: int | None = None, now: datetime | None = None, guard=host_guard,
         clock=None, progress_every: int = 200, max_keys: int | None = None) -> dict:
    """One-time, resumable history seed from Upstox daily candles, every row labelled BACKFILL_NOT_PROSPECTIVE.

    * **Planned once**: PLAN.json (write-once) fixes the window, the master (held
      content-addressed) and the key list; a resume reuses them and never fetches
      the master again.
    * **Resumable and content-addressed**: each response is stored by digest and
      indexed (raw/seed/index.jsonl); a resume reloads fetched keys from disk.
    * **Bounded**: wire requests across all runs never exceed the plan plus a
      declared retry allowance (1% of keys, at least 10); the cap is reported.
    * **Guarded**: before every request, the host guard (disk, swap, AC power)
      may pause the run; nothing is lost, the next run resumes.
    * **Scope**: the last 261 reference sessions up to ``as_of`` are retained.
    * **Timing**: no acquisition may exist yet, and the seed must finish before
      the start session's 16:30 IST acquisition. The return from the last seeded
      session to the first live one is always withheld (SEED_BOUNDARY), so
      seeded (Upstox-adjusted price) and live (dividend-inclusive) returns never
      meet in one return.
    """
    from data import upstox_client as U
    root = _root(root, ephemeral_test=ephemeral_test)
    store = UpstoxStore(root)
    start = date.fromisoformat(store.config["start"])
    clock = clock or (lambda: now if now is not None else datetime.now(IST))
    if as_of >= start:
        raise c.CollectorIntegrityError("The seed must end before the first prospective session")
    if store.p("receipts", "seed", "SEED.json").exists():
        raise c.CollectorIntegrityError("Already seeded")
    if any(store.p("receipts", "source").glob("*.json")):
        raise c.CollectorIntegrityError("The seed must precede the first acquisition (its adjacency would be lost)")
    plan_f = store.p("receipts", "seed", "PLAN.json")
    attempts_f = store.p("receipts", "seed", "master_attempts.jsonl")
    if plan_f.exists():
        plan = json.loads(plan_f.read_bytes())
        if plan["as_of"] != str(as_of):
            raise c.CollectorIntegrityError(f"A seed planned for {plan['as_of']} is in progress; resume it unchanged")
        master = json.loads(gzip.decompress(store.p("raw", "master", f"{plan['master_sha256']}.json.gz").read_bytes()))
    else:
        if owner_approved:
            # The host and the deadline are checked before ANY request, the master included (F09).
            if clock() >= seed_cutoff(start):
                raise c.CollectorIntegrityError("Too late: the seed must finish before the start session's "
                                                "acquisition")
            reason = guard() if guard else None
            if reason:
                return {"complete": False, "paused": reason, "requested_this_run": 0}
        source = source or UpstoxEodSource()
        before = getattr(getattr(source, "c", None), "wire_sent", None)
        try:
            master_rows, _ = source.instrument_master()
        finally:
            if owner_approved:                 # every master attempt is debited, failed ones too (F09)
                used = (source.c.wire_sent - before) if before is not None else 1
                _append_line(attempts_f, {"at": clock().isoformat(), "wire": max(1, used)})
        master = ordinary_master(master_rows)
        if max_keys is not None:                        # rehearsal only: refused on a live (non-test) root
            if not ephemeral_test:
                raise c.CollectorIntegrityError("max_keys is for rehearsals on an --ephemeral-test root")
            master = master[:max_keys]
        plan = None
    keys = [REFERENCE_KEY] + [m["instrument_key"] for m in master]
    allowance = max(10, int(len(keys) * SEED_RETRY_ALLOWANCE_SHARE))
    cap = (len(keys) + 1 + allowance) if max_requests is None else max_requests
    if plan is not None:
        cap = plan["cap"]                               # a resume enforces the stored cap, never a new one (F09)
    summary = {"keys": len(keys), "planned_requests": len(keys) + 1, "retry_allowance": allowance, "cap": cap,
               "window_days": SEED_DAYS, "retained_sessions": SEED_RETAINED_SESSIONS, "as_of": str(as_of)}
    if not owner_approved:
        return {"refused": "BULK_NOT_APPROVED", "plan": summary,
                "hint": "a one-time bulk acquisition; run with --owner-approved-seed only on the owner's words"}
    if len(keys) + 1 > cap:                                          # the master counts (UPX-07)
        raise c.CollectorIntegrityError(f"{len(keys) + 1} seed requests exceed the bound {cap}")
    if clock() >= seed_cutoff(start):
        raise c.CollectorIntegrityError("Too late: the seed must finish before the start session's acquisition")
    if plan is None:
        msha = _store_raw(store, ("raw", "master"), master)
        plan = {"as_of": str(as_of), "from": (as_of - timedelta(days=SEED_DAYS)).isoformat(), "master_sha256": msha,
                "keys_sha256": c._sha(c._enc(keys)), "cap": cap, "label": SEED_LABEL,
                "rehearsal_max_keys": max_keys,
                "planned_at": clock().isoformat()}
        c.write_once(plan_f, c._enc(plan))
    index_f = store.p("raw", "seed", "index.jsonl")
    done: dict[str, dict] = {}
    spent = 0                                           # every WIRE attempt across all runs counts (F09)
    if attempts_f.exists():
        spent += sum(json.loads(x).get("wire", 1) for x in attempts_f.read_text().splitlines() if x.strip())
    if index_f.exists():
        for line in index_f.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                spent += rec.get("wire", 1)
                if rec["status"] in ("OK", "EMPTY", "NOT_SERVED"):
                    done[rec["key"]] = rec
    src = None
    report = {"requested_this_run": 0, "resumed_from_disk": len(done), "errors": {}, "paused": None}
    started = clock()
    for n, key in enumerate(keys):
        if key in done:
            continue
        if spent >= cap:
            report["paused"] = "CAP_REACHED"
            break
        reason = guard() if guard else None
        if reason:
            report["paused"] = reason
            break
        if clock() >= seed_cutoff(start):
            report["paused"] = "START_CUTOFF"
            break
        report["requested_this_run"] += 1
        src = src or source or UpstoxEodSource()
        client = getattr(src, "c", None)
        before = getattr(client, "wire_sent", None)
        if before is not None:
            client.wire_cap = before + (cap - spent)     # retries inside the client cannot pass the cap
        rec = {"key": key, "at": clock().isoformat(), "wire": 1}
        try:
            data, prov = src.candles(key, plan["from"], plan["as_of"])
        except U.UpstoxRefused as exc:
            if before is not None:
                rec["wire"] = client.wire_sent - before
                spent += rec["wire"]
                if rec["wire"]:
                    rec.update(status="ERROR", code="BUDGET_EXHAUSTED")
                    _append_line(index_f, rec)
            report["paused"] = f"REFUSED:{str(exc)[:60]}"
            break
        except U.UpstoxError as exc:
            if before is not None:
                rec["wire"] = max(1, client.wire_sent - before)
            spent += rec["wire"]
            code = exc.code or "ERROR"
            rec.update(status="NOT_SERVED" if code == "UDAPI100011" else "ERROR", code=code)
            report["errors"][code] = report["errors"].get(code, 0) + 1
            _append_line(index_f, rec)
            if code == "RATE_LIMITED":
                report["paused"] = "RATE_LIMITED"
                break
            continue
        if before is not None:
            rec["wire"] = max(1, client.wire_sent - before)
            client.wire_cap = None
        spent += rec["wire"]
        candles = (data or {}).get("candles") if isinstance(data, dict) else None
        sha = _store_raw(store, ("raw", "seed"), {"key": key, "provenance": prov, "data": data})
        rec.update(sha256=sha, status="ERROR" if not isinstance(candles, list) else ("OK" if candles else "EMPTY"),
                   n=len(candles) if isinstance(candles, list) else None)
        _append_line(index_f, rec)
        if rec["status"] != "ERROR":
            done[key] = rec
        if progress_every and report["requested_this_run"] % progress_every == 0:
            _seed_progress(store, report, len(done), len(keys), started, clock)
    _seed_progress(store, report, len(done), len(keys), started, clock)
    missing = [k for k in keys if k not in done]
    if missing:
        return {"complete": False, "missing_keys": len(missing), "spent_requests": spent, **report,
                "hint": "resume with the same --as-of once the pause reason has cleared"}
    return _finish_seed(store, plan, master, keys, done, spent, report, start, clock)


def seed(root, **kw) -> dict:
    """The seed under the collector's tick lock: no acquisition can run while it writes history (F10)."""
    root_path = _root(root, ephemeral_test=kw.get("ephemeral_test", False))
    with c.tick_lock(root_path):
        return _seed_unlocked(root_path, **kw)


def _append_line(path: Path, rec: dict) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _seed_progress(store: UpstoxStore, report: dict, done: int, total: int, started: datetime, clock) -> None:
    import resource
    import shutil
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)      # bytes on macOS
    _append_line(store.p("log", "seed_progress.jsonl"),
                 {"at": clock().isoformat(), "done": done, "total": total, "requested_this_run":
                  report["requested_this_run"], "elapsed_s": round((clock() - started).total_seconds(), 1),
                  "max_rss_mb": round(rss_mb, 1), "disk_free_gb": round(shutil.disk_usage("/").free / 1024**3, 2),
                  "paused": report["paused"]})


def _finish_seed(store, plan, master, keys, done, spent, report, start, clock) -> dict:
    """Assemble the retained sessions from the stored responses, then commit SEED.json (the commit point)."""
    from data import upstox_client as U
    as_of = plan["as_of"]

    def load(key):
        rec = done[key]
        if rec["status"] != "OK":
            return {}, set()
        payload = json.loads(gzip.decompress(store.p("raw", "seed", f"{rec['sha256']}.json.gz").read_bytes()))
        rows, _ = U.candles_to_rows((payload["data"] or {}).get("candles") or [])
        seen: dict[str, tuple] = {}
        bad: set[str] = set()
        for r in rows:
            bar = (r["open"], r["high"], r["low"], r["close"], r["volume"] or 0.0)
            if r["date"] in seen and seen[r["date"]] != bar:
                bad.add(r["date"])
            seen.setdefault(r["date"], bar)
        return {d: b for d, b in seen.items() if d not in bad and d <= as_of}, bad

    ref, ref_bad = load(REFERENCE_KEY)
    ref_dates = sorted(ref)[-SEED_RETAINED_SESSIONS:]
    if not ref_dates:
        raise c.CollectorIntegrityError("Reference index candles unavailable: seed adjacency cannot be proven")
    row_of = {d: i for i, d in enumerate(ref_dates)}
    arr = np.full((len(ref_dates), len(master), 5), np.nan)            # about 32 MB for a full seed
    per_stock = {}
    for j, m in enumerate(master):
        bars, bad = load(m["instrument_key"])
        off = [d for d in bars if d >= ref_dates[0] and d not in row_of]
        for d, bar in bars.items():
            if d in row_of:
                arr[row_of[d], j] = bar
        have = [d for d in ref_dates if d in bars]
        vol = arr[-20:, j, 4]
        typ = (arr[-20:, j, 1] + arr[-20:, j, 2] + arr[-20:, j, 3]) / 3.0
        turn = typ * vol / 1e5
        med = float(np.nanmedian(turn)) if np.isfinite(turn).any() else None
        per_stock[m["isin"]] = {
            "symbol": m["symbol"], "series": m["series"], "status": done[m["instrument_key"]]["status"],
            "sessions": len(have), "of": len(ref_dates), "first": have[0] if have else None,
            "last": have[-1] if have else None, "conflicted_dates": len(bad), "off_calendar_dates": len(off),
            "history_eligible": len(have) >= c.MIN_HISTORY,
            "turnover_med_20_lacs_est": round(med, 2) if med is not None else None,
            "turnover_eligible": bool(med is not None and med >= c.MIN_ELIGIBLE_TURNOVER_LACS),
            "isin_ordinary": str(m["isin"]).startswith("INE")}
    seed_shas: dict[str, str] = {}
    for i, d in enumerate(ref_dates):
        have = ~np.isnan(arr[i, :, 3])
        rows = [{"isin": master[j]["isin"], "symbol": master[j]["symbol"], "series": master[j]["series"],
                 "open": float(arr[i, j, 0]), "high": float(arr[i, j, 1]), "low": float(arr[i, j, 2]),
                 "close": float(arr[i, j, 3]), "volume": float(arr[i, j, 4]), "label": SEED_LABEL}
                for j in np.flatnonzero(have)]
        if rows:
            seed_shas[d] = store.store_bars(date.fromisoformat(d), rows, seed=True)
    finished = clock()
    if finished >= seed_cutoff(start):
        raise c.CollectorIntegrityError("The seed finished after the start session's acquisition could begin")
    completeness_sha = _store_raw(store, ("receipts", "seed"), per_stock)
    counts = {"stocks": len(per_stock),
              "full_history": sum(1 for v in per_stock.values() if v["sessions"] == len(ref_dates)),
              "history_eligible": sum(1 for v in per_stock.values() if v["history_eligible"]),
              "turnover_eligible_and_ordinary": sum(1 for v in per_stock.values()
                                                    if v["history_eligible"] and v["turnover_eligible"]
                                                    and v["isin_ordinary"] and v["series"] == "EQ"),
              "no_history": sum(1 for v in per_stock.values() if v["sessions"] == 0)}
    record = {"as_of": as_of, "fetched_on": str(finished.astimezone(IST).date()), "finished_at": finished.isoformat(),
              "label": SEED_LABEL, "plan_sha256": c._sha(store.p("receipts", "seed", "PLAN.json").read_bytes()),
              "master_sha256": plan["master_sha256"], "reference_sessions": [d for d in ref_dates if d in seed_shas],
              "bars": seed_shas, "completeness_sha256": completeness_sha, "completeness_counts": counts,
              "requests_spent": spent, "cap": plan["cap"], "raw_index_sha256": c._sha(
                  store.p("raw", "seed", "index.jsonl").read_bytes()),
              "return_basis": "Upstox-adjusted daily candles as served on fetched_on; dividend treatment "
                              "UNDETERMINED (pilot); never pooled with live dividend-inclusive returns",
              "report": report}
    if clock() >= seed_cutoff(start):                   # after every artifact, before publication (F10)
        raise c.CollectorIntegrityError("The seed finished after the start session's acquisition could begin")
    seed_f = store.p("receipts", "seed", "SEED.json")
    c.write_once(seed_f, c._enc(record))
    if clock() >= seed_cutoff(start):                   # published late: withdrawn, never history
        _quarantine(store, seed_f, "SEED_PUBLISHED_AFTER_CUTOFF")
        raise c.CollectorIntegrityError("The seed was published after the start session's acquisition could begin")
    return {"complete": True, "seeded_sessions": len(record["reference_sessions"]), "requests_spent": spent,
            "cap": plan["cap"], "completeness": counts, **report}


# -------------------------------------------------------------------- acquire --
def _unavailable(prefix: str, exc: BaseException) -> str:
    """``PREFIX:CODE`` plus, for a transport failure, its sanitized category (``MASTER_UNAVAILABLE:TRANSPORT:DNS``).
    The pending reason is what the tick log keeps, so the category must be in it (1 Dec: 13 unclassifiable
    failures)."""
    code = getattr(exc, "code", "REFUSED") or "REFUSED"
    detail = getattr(exc, "detail", "")
    return f"{prefix}:{code}:{detail}" if detail else f"{prefix}:{code}"


def _diagnostic(stage: str, exc: BaseException, **extra) -> dict:
    """Sanitized failure facts for the tick log: categories, a class name and timings, never a message."""
    return {"stage": stage, "code": getattr(exc, "code", "REFUSED") or "REFUSED",
            "category": getattr(exc, "detail", "") or None, "exception_class": getattr(exc, "exception_class", "")
            or type(exc).__name__, "elapsed_s": getattr(exc, "elapsed_s", None),
            "http_status": getattr(exc, "status", None), **extra}


NOT_RECOVERABLE = "NOT_IN_QUOTES_AFTER_DEADLINE"


def _reference_probe(source) -> dict:
    """One quote of the reference index: which sessions its legs are dated (requests counted, not stored).

    Measured 7 Dec: after a four-day host outage the collector re-fetched the full master and every quote
    batch for two past-deadline dates on every tick (16 requests a tick), although no quote could carry
    either date any more. The probe answers that question with one request."""
    from data import upstox_client as U
    try:
        data, _prov = source.quotes_ohlc([REFERENCE_KEY])
    except (U.UpstoxError, U.UpstoxRefused) as exc:
        return {"requests": 1, "reason": _unavailable("REFERENCE_UNAVAILABLE", exc),
                "diagnostic": _diagnostic("reference", exc)}
    item = next((v for v in (data or {}).values()
                 if isinstance(v, dict) and str(v.get("instrument_token")) == REFERENCE_KEY), None)
    if item is None:
        return {"requests": 1, "reason": "REFERENCE_NOT_RETURNED"}
    legs = {leg: str(_ist_date(item[leg].get("ts"))) for leg in ("live_ohlc", "prev_ohlc")
            if isinstance(item.get(leg), dict)}
    return {"requests": 1, "item": item, "legs": legs}


def _past_deadline_receipt(store: UpstoxStore, d: date, probe: dict) -> dict | None:
    """PENDING without a request when the probe shows no quote can be dated ``d``; None means acquire in full.

    Nothing is inferred or filled: the date stays pending until ``finalize_pending`` records it as
    SESSION_MISSING once a later session is collected (the existing, honest route)."""
    base = {"date": str(d), "calendar": c.calendar_says(d, store.cv), "requests": 0, "status": "PENDING"}
    if probe.get("reason"):
        return {**base, "reason": probe["reason"],
                **({"diagnostic": probe["diagnostic"]} if probe.get("diagnostic") else {})}
    if bar_for(probe.get("item") or {}, d) is not None:
        return None
    live = (probe.get("legs") or {}).get("live_ohlc") or "UNKNOWN"
    return {**base, "reason": f"{NOT_RECOVERABLE}:LIVE_{live}"}


def acquire(store: UpstoxStore, d: date, source, now: datetime) -> dict:
    """Fetch and judge one date. Returns the (possibly final) source receipt."""
    from data import upstox_client as U
    verdict = c.calendar_says(d, store.cv)
    if verdict == "HOLIDAY":
        return {"date": str(d), "status": "NOT_A_SESSION", "reason": "CALENDAR_HOLIDAY", "calendar": verdict}
    receipt: dict = {"date": str(d), "calendar": verdict, "requests": 0}
    receipt["requests"] += 1                                         # attempts, not successes (UPX-07)
    try:
        master_rows, mprov = source.instrument_master()
    except (U.UpstoxError, U.UpstoxRefused) as exc:
        receipt.update(status="PENDING", reason=_unavailable("MASTER_UNAVAILABLE", exc),
                       diagnostic=_diagnostic("master", exc))
        return receipt
    master = ordinary_master(master_rows)
    counts: dict[str, int] = {}
    for m in master:
        counts[m["isin"]] = counts.get(m["isin"], 0) + 1
    duplicate_isins = sorted(i for i, n in counts.items() if n > 1)
    if duplicate_isins:                  # one series per ISIN: an ambiguous identity is left out, never guessed
        master = [m for m in master if m["isin"] not in set(duplicate_isins)]
    master_sha = _store_raw(store, ("raw", "master"), master)
    keys = [REFERENCE_KEY] + [m["instrument_key"] for m in master]
    answered: dict[str, dict] = {}
    shas, provs = [], []
    for i in range(0, len(keys), QUOTE_BATCH):
        receipt["requests"] += 1
        try:
            data, prov = source.quotes_ohlc(keys[i:i + QUOTE_BATCH])
        except (U.UpstoxError, U.UpstoxRefused) as exc:
            receipt.update(status="PENDING", reason=_unavailable("QUOTES_UNAVAILABLE", exc),
                           diagnostic=_diagnostic("quotes", exc, batch=i // QUOTE_BATCH),
                           master={"sha256": master_sha, "n": len(master)})
            return receipt
        shas.append(_store_raw(store, ("raw", "quotes"), {"provenance": prov, "data": data}))
        provs.append(prov)
        for item in (data or {}).values():
            if isinstance(item, dict) and item.get("instrument_token"):
                answered[str(item["instrument_token"])] = item
    by_key = {m["instrument_key"]: m for m in master}
    bars, undated = [], 0
    for key in keys[1:]:
        item = answered.get(key)
        if item is None:
            continue
        bar = bar_for(item, d)
        if bar is None:
            undated += 1
            continue
        m = by_key[key]
        bars.append({"isin": m["isin"], "symbol": m["symbol"], "series": m["series"], **bar})
    asked = len(keys) - 1
    returned = sum(1 for k in keys[1:] if k in answered)
    dated = len(bars)
    # A dated bar with no volume carries a price nobody traded at (measured 30 Nov: 4 flat zero-volume bars);
    # it is not a trade, so it never enters history, entries or exits.
    no_trade = [b for b in bars if not b["volume"] or b["volume"] <= 0]
    bars = [b for b in bars if b["volume"] and b["volume"] > 0]
    ref_bar = bar_for(answered.get(REFERENCE_KEY, {}), d)
    last = max(provs, key=lambda p: p.get("completed_at") or p.get("fetched_at") or "")
    quotes = {"responses": shas, "asked": asked, "returned": returned, "dated": dated, "undated": undated,
              "no_trade": len(no_trade), "traded": len(bars),
              "missing_sample": [k for k in keys[1:] if k not in answered][:10],
              "returned_share": round(returned / asked, 6) if asked else 0.0,
              "dated_share": round(dated / returned, 6) if returned else 0.0,
              "reference_bar": ref_bar, "fetched_at": last.get("completed_at") or last.get("fetched_at"),
              "server_date": last.get("server_date"), "clock_skew_s": _skew(last),
              "legs": {k: int(v) for k, v in pd.Series([b["leg"] for b in bars]).value_counts().items()}}
    receipt.update(master={"sha256": master_sha, "n": len(master), "body_sha256": mprov.get("body_sha256"),
                           "duplicate_isins_excluded": duplicate_isins[:20]}, quotes=quotes)
    if not asked or quotes["returned_share"] < MIN_RETURNED_SHARE:
        receipt.update(status="PENDING", reason="QUOTES_INCOMPLETE")
        return receipt
    if ref_bar is None or quotes["dated_share"] < MIN_DATED_SHARE:
        receipt.update(status="PENDING", reason="BARS_NOT_DATED_THIS_SESSION")
        return receipt
    for b in bars:
        b.pop("leg", None)
    history = [s for s in store.history_sessions() if s < d]
    prior = history[-1] if history else None
    consecutive = calendar_consecutive(prior, d, store.cv) if prior else False
    adjacency = {"prior": str(prior) if prior else None, "calendar_consecutive": consecutive,
                 "adjacent": consecutive, "proof": "verified calendar; reference candles confirm later"}
    if prior is not None and prior in store.seed_bars() and prior not in set(store.sessions()):
        # Seeded (Upstox-adjusted, as served when seeded) and live bars never form one return.
        adjacency.update(adjacent=False, reason="SEED_BOUNDARY")
    receipt.update(status="SESSION", bars_sha256=store.store_bars(d, bars), adjacency=adjacency)
    return receipt


# ------------------------------------------------------------------ features --
def _panel(store: UpstoxStore, sessions: Sequence[date]) -> pd.DataFrame:
    frames = [store.bars(s).assign(date=pd.Timestamp(s)) for s in sessions]
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(columns={"isin": "key"}).assign(symbol=lambda x: x["key"])
    panel["prev_close"] = np.nan                       # no exchange PREV_CLOSE: adjacency comes from receipts
    panel["turnover_lacs"] = (panel["high"] + panel["low"] + panel["close"]) / 3.0 * panel["volume"] / 1e5
    return panel.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)


def compute_features(store: UpstoxStore, d: date) -> tuple[pd.DataFrame, dict]:
    hist = [s for s in store.history_sessions() if s <= d][-(c.HISTORY_SESSIONS + 1):]
    panel = _panel(store, hist)
    adjacency = store.adjacency_frame(hist)
    rets = fp.daily_returns(panel, store.actions(), adjacency)
    rets = rets.astype({"ret": "float64", "gap_ret": "float64", "intraday": "float64"})
    df = panel.merge(rets[["date", "symbol", "ret", "gap_ret", "intraday", "status"]], on=["date", "symbol"])
    wide_r = df.pivot(index="date", columns="symbol", values="ret").astype("float64")
    turn = df.pivot(index="date", columns="symbol", values="turnover_lacs").astype("float64")
    close = df.pivot(index="date", columns="symbol", values="close")
    today = df[df["date"] == pd.Timestamp(d)].set_index("symbol")

    def comp(n, lag=0):
        w = wide_r.iloc[len(wide_r) - n - lag: len(wide_r) - lag] if lag else wide_r.iloc[-n:]
        ok = w.notna().sum() >= int(0.9 * n)
        return ((1 + w.fillna(0)).prod() - 1).where(ok)

    idx = (1 + wide_r.fillna(0)).cumprod()
    n_hist = wide_r.notna().sum()
    feats = pd.DataFrame({
        "ret_1": wide_r.iloc[-1], "ret_5": comp(5), "ret_20": comp(20), "ret_60": comp(60),
        "mom_12_1": comp(231, lag=21) if len(wide_r) >= 252 else np.nan,
        "dist_52wh": (idx.iloc[-1] / idx.iloc[-252:].max() - 1).where(n_hist >= 240),
        "vol_20": wide_r.iloc[-20:].std(), "vol_60": wide_r.iloc[-60:].std(),
        "max_ret_20": wide_r.iloc[-20:].max(),
        "turnover_med_20_lacs": turn.iloc[-20:].median(),
        "turnover_ratio_5_20": turn.iloc[-5:].mean() / turn.iloc[-20:].mean(),
        "amihud_20": (wide_r.abs() / (turn / 100.0)).iloc[-20:].mean(),
        "history_sessions": n_hist,
    })
    feats["gap_ret_0"] = today["gap_ret"]
    feats["intraday_0"] = today["intraday"]
    feats["traded_today"] = close.iloc[-1].notna()
    feats["series_today"] = today["series"]
    liquid = feats.index[(feats["turnover_med_20_lacs"] >= c.MIN_ELIGIBLE_TURNOVER_LACS)]
    basket = wide_r[liquid].iloc[-60:].mean(axis=1)
    r60 = wide_r.iloc[-60:]
    var = basket.var()
    feats["beta_60"] = (r60.sub(r60.mean()).mul(basket - basket.mean(), axis=0).sum() / (len(basket) - 1) / var
                        if var and np.isfinite(var) else np.nan)
    meta = {"history_first": str(hist[0]), "history_last": str(hist[-1]), "history_sessions": len(hist),
            "non_adjacent_pairs": [str(x.date()) for x in adjacency.loc[~adjacency["adjacent"], "date"]]
            if len(adjacency) else [],
            "bars_sha256": {str(s): c._sha(store.bars_bytes(s)) for s in hist[-c.HORIZONS[-1]:]}}
    return feats, meta


def build_freeze(store: UpstoxStore, d: date, now: datetime, receipt: dict) -> dict:
    feats, meta = compute_features(store, d)
    today = store.bars(d).set_index("isin")
    rows = []
    for isin, f in feats[feats["traded_today"]].sort_index().iterrows():
        if isin not in today.index or not str(isin).startswith("INE"):
            continue                      # not an ordinary equity on the day's master
        reasons = []
        if f["series_today"] != "EQ":
            reasons.append(f"SERIES_{f['series_today']}")
        if not (f["history_sessions"] >= c.MIN_HISTORY):
            reasons.append("SHORT_HISTORY")
        if not (f["turnover_med_20_lacs"] >= c.MIN_ELIGIBLE_TURNOVER_LACS):
            reasons.append("ILLIQUID")
        rows.append({"isin": str(isin), "symbol": today.loc[isin, "symbol"], "eligible": not reasons,
                     "reasons": reasons, "features": {k: c._clean(f[k]) for k in FEATURE_SPEC}})
    deadline = c.freeze_deadline(d, store.cv)
    return {"schema": SCHEMA, "kind": "FREEZE", "session": str(d), "label": "PROSPECTIVE", "source": SOURCE_ID,
            "config_sha256": c._sha((store.root / "CONFIG.json").read_bytes()), "code": c.code_identity(),
            "prev_sha256": store.chain_tail(), "source_receipt_sha256": c._sha(c._enc(receipt)),
            "master_sha256": receipt["master"]["sha256"], "deadline": deadline.isoformat(),
            "denominator": len(rows), "eligible": sum(r["eligible"] for r in rows), "history": meta, "rows": rows}


# ------------------------------------------------------------------ maturing --
def mature(store: UpstoxStore, d: date, h: int) -> dict | None:
    sessions = store.sessions()
    after = [s for s in sessions if s > d][:h]
    if len(after) < h:
        return None
    for prev, s in zip([d] + after, after):
        # Both receipts must name the ACTUAL preceding session of this window (UPX-01).
        adj = (store.source_receipt(s) or {}).get("adjacency") or {}
        if not adj.get("adjacent") or adj.get("prior") != str(prev):
            return {"status": "UNRESOLVED_MISSING_SESSION", "window": [str(x) for x in after], "at": str(s)}
        ref = store.ref_receipt(s)
        if ref is None:
            return None                                  # Upstox's own candles have not confirmed it yet
        if not ref.get("confirmed") or ref.get("prior") != str(prev):
            return {"status": "UNRESOLVED_MISSING_SESSION", "window": [str(x) for x in after], "at": str(s),
                    "reason": "REFERENCE_DID_NOT_CONFIRM"}
    chain = [d] + after
    official = None
    exit_next = None
    if official_protocol(store):
        official = store.official_receipt(after[-1])
        if official is None:
            return None                                  # captured once the exit's next session opens
        if official.get("status") != "OK":
            return {"status": "UNRESOLVED_OFFICIAL_CLOSE", "window": [str(x) for x in after],
                    "at": str(after[-1]), "reason": official.get("reason")}
        exit_next = date.fromisoformat(official["quote_session"])
    freeze = json.loads(store.p("freezes", f"{d}.json").read_bytes())
    # Corporate-action coverage through the window end for every eligible name (UPX-02): a list fetched on or
    # after the last window session holds any action with an ex-date inside the window. Until then the
    # outcome waits; after CA_GRACE_SESSIONS more sessions, names still uncovered settle UNRESOLVED.
    cover = store.ca_coverage()
    eligible = [r["isin"] for r in freeze["rows"] if r["eligible"]]
    # With the official exit, coverage must reach past the exit's NEXT session: an ex-date there may make the
    # exchange's previous close an adjusted base, and a list fetched then shows it only if listed in time
    # (unmeasured), hence the buffer.
    through = after[-1]
    if exit_next is not None:
        through = exit_next
        for _ in range(CA_LISTING_BUFFER_SESSIONS):
            through = c.next_calendar_session(through, store.cv)
            if through is None:
                return None                              # calendar not verified that far yet: wait
    uncovered = {i for i in eligible if i not in cover or cover[i][0] < through}
    if uncovered:
        later = [x for x in sessions if x > through]
        if len(later) < CA_GRACE_SESSIONS:
            return None
    panel = _panel(store, chain)
    # Exit at the exchange's official close. Only the exit session's close is replaced: intermediate closes
    # cancel in the compounded path exactly for share factors; with a cash dividend inside the window the
    # dividend yield is taken on that day's last-trade close (second order, measured < 0.03 pp). Names without
    # an official close, or whose next session is an ex-date (the exchange's previous close is then the
    # ADJUSTED base), are never given the last-trade close instead.
    acts = store.actions()
    off_vals = official["values"] if official is not None else None
    ex_next: set[str] = set()
    if off_vals is not None:
        at_exit = panel["date"] == pd.Timestamp(after[-1])
        panel.loc[at_exit, "close"] = panel.loc[at_exit, "key"].map(off_vals).astype("float64")
        for frame in acts.values():
            if len(frame):
                hit = frame[pd.to_datetime(frame["ex_date"]).dt.date == exit_next]
                ex_next.update(hit["symbol"].astype(str))
    rets = fp.daily_returns(panel, acts, store.adjacency_frame(chain))
    rets = rets.astype({"ret": "float64", "gap_ret": "float64", "intraday": "float64"})
    rets = rets.set_index(["symbol", "date"]).sort_index()
    rows = []
    for item in (r for r in freeze["rows"] if r["eligible"]):
        key = item["isin"]
        if key in uncovered:
            rows.append({"isin": key, "status": "UNRESOLVED_CA_UNAVAILABLE", "gross": None})
            continue
        if key in ex_next:
            rows.append({"isin": key, "status": "UNRESOLVED_EXIT_EX_DATE_NEXT", "gross": None})
            continue
        if off_vals is not None and key not in off_vals:
            rows.append({"isin": key, "status": "UNRESOLVED_OFFICIAL_CLOSE", "gross": None})
            continue
        try:
            path = rets.loc[key]
        except KeyError:
            path = pd.DataFrame()
        first = pd.Timestamp(after[0])
        if first not in path.index or not np.isfinite(path.loc[first, "intraday"]):
            rows.append({"isin": key, "status": "NO_ENTRY", "gross": None})
            continue
        gross, status = 1 + path.loc[first, "intraday"], "OK"
        for s in after[1:]:
            ts = pd.Timestamp(s)
            if ts not in path.index:
                continue
            r = path.loc[ts]
            if r["status"] != "OK" or not np.isfinite(r["ret"]):
                status = f"UNRESOLVED_{r['status']}"
                break
            gross *= 1 + r["ret"]
        if status == "OK" and pd.Timestamp(after[-1]) not in path.index:
            status = "EXIT_UNAVAILABLE"
        rows.append({"isin": key, "status": status, "gross": c._clean(gross - 1) if status == "OK" else None})
    ok = [r["gross"] for r in rows if r["status"] == "OK"]
    coverage = len(ok) / len(rows) if rows else 0.0
    basket = float(np.mean(ok)) if ok and coverage >= c.BASKET_MIN_COVERAGE else None
    cost = store.config["cost_bps_round_trip"] / 1e4
    for r in rows:
        r["net"] = c._clean(r["gross"] - cost) if r["gross"] is not None else None
        r["excess"] = c._clean(r["gross"] - basket) if (r["gross"] is not None and basket is not None) else None
    return {"schema": SCHEMA, "kind": "OUTCOME", "session": str(d), "horizon": h, "label": "PROSPECTIVE",
            "freeze_sha256": c._sha(store.p("freezes", f"{d}.json").read_bytes()),
            "window": [str(x) for x in after], "entry": "open of first window session (bar-simulated)",
            **({"exit_close": EXIT_CLOSE,
                "official_sha256": c._sha(store.p("receipts", "official", f"{after[-1]}.json").read_bytes())}
               if official is not None else {"exit_close": "LAST_TRADE (root initialised before the official exit)"}),
            "coverage": round(coverage, 6), "basket_gross": c._clean(basket), "status": "MATURED",
            "bars_sha256": {str(s): c._sha(store.bars_bytes(s)) for s in chain}, "rows": rows,
            "ca_sha256": {i: cover[i][1] for i in eligible if i in cover and i not in uncovered},
            "counts": pd.Series([r["status"] for r in rows]).value_counts().to_dict() if rows else {}}


# -------------------------------------------------- after-freeze upkeep (bounded) --
def official_values(items: dict, session: date, next_session: date, evening: dict[str, float]) -> dict:
    """Official closes for ``session`` from full quotes taken during ``next_session`` (pure: verify reruns it).

    A quote counts only if its live bar is dated ``next_session``, so its prev_close_price names ``session``."""
    values, suspect, wrong, returned = {}, [], 0, 0
    for item in (items or {}).values():
        if not isinstance(item, dict):
            continue
        key = str(item.get("instrument_token") or "")
        isin = key.split("|", 1)[1] if key.startswith("NSE_EQ|") else None
        if isin is None or isin not in evening:
            continue
        returned += 1
        if _ist_date((item.get("ohlc") or {}).get("ts")) != next_session:
            wrong += 1
            continue
        try:
            pc = float(item["prev_close_price"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(pc) or pc <= 0:
            continue
        if abs(pc / evening[isin] - 1) > OFFICIAL_SUSPECT_MOVE:
            suspect.append(isin)
            continue
        values[isin] = pc
    return {"values": dict(sorted(values.items())), "suspect": sorted(suspect), "returned": returned,
            "wrong_session": wrong}


def official_protocol(store: UpstoxStore) -> bool:
    """Only roots initialised with the official exit use it: a frozen protocol never changes mid-study."""
    return "exit_close" in store.config


def _attempts(store: UpstoxStore, d: date) -> list[str]:
    f = store.p("log", "official_attempts.jsonl")
    if not f.exists():
        return []
    return [r["at"] for r in (json.loads(x) for x in f.read_text().splitlines() if x.strip())
            if r.get("session") == str(d)]


def capture_official(store: UpstoxStore, source, now: datetime, budget: int) -> list[dict]:
    """Write-once official-close receipts for stored sessions whose next session is open now. Bounded.

    Two attempts a day at most: the first tick after 09:20 (written only if every returned name is already
    dated the next session), and after 15:45 (the day's dated set is final; undated names stay UNRESOLVED)."""
    from data import upstox_client as U
    out = []
    if not official_protocol(store):
        return out
    start = date.fromisoformat(store.config["start"])
    for d in (s for s in store.sessions() if s >= start):
        if store.official_receipt(d) is not None:
            continue
        nxt = c.next_calendar_session(d, store.cv)
        if nxt is None or now < datetime.combine(nxt, OFFICIAL_AFTER, IST):
            break                                          # chronological: later sessions are not ready either
        nxt2 = c.next_calendar_session(nxt, store.cv)
        closes = datetime.combine(nxt2 or nxt + timedelta(days=1), time(9, 0), IST)
        base = {"schema": SCHEMA, "kind": "OFFICIAL_CLOSE", "session": str(d), "quote_session": str(nxt)}
        if now >= closes:
            rec = {**base, "status": "UNAVAILABLE", "reason": "CAPTURE_WINDOW_PASSED", "detected_at": now.isoformat()}
            c.write_once(store.p("receipts", "official", f"{d}.json"), c._enc(rec))
            out.append({"session": str(d), "status": "UNAVAILABLE"})
            continue
        final = now >= datetime.combine(nxt, OFFICIAL_FINAL_AFTER, IST)
        tried = _attempts(store, d)
        if (not final and tried) or len(tried) >= OFFICIAL_MAX_ATTEMPTS:
            break                                          # one morning attempt; then after 15:45, bounded
        evening = {r.isin: float(r.close) for r in store.bars(d).itertuples(index=False)}
        keys = [REFERENCE_KEY] + [f"NSE_EQ|{i}" for i in sorted(evening)]
        need = -(-len(keys) // QUOTE_BATCH)
        if budget < need:
            out.append({"session": str(d), "status": "PENDING", "reason": "BUDGET"})
            break
        items, shas, provs, failed = {}, [], [], None
        for i in range(0, len(keys), QUOTE_BATCH):
            budget -= 1
            try:
                data, prov = source.quotes_full(keys[i:i + QUOTE_BATCH])
            except (U.UpstoxError, U.UpstoxRefused) as exc:
                failed = _unavailable("QUOTES_UNAVAILABLE", exc)
                break
            shas.append(_store_raw(store, ("raw", "official"), {"provenance": prov, "data": data}))
            provs.append(prov)
            items.update(data or {})
        if failed:
            out.append({"session": str(d), "status": "PENDING", "reason": failed, "requests": len(shas) + 1})
            break
        _append_line(store.p("log", "official_attempts.jsonl"), {"session": str(d), "at": now.isoformat(),
                                                                  "responses": shas})
        got = official_values(items, d, nxt, evening)
        asked = len(keys) - 1
        dated = got["returned"] - got["wrong_session"]
        reason = None
        if got["returned"] < MIN_RETURNED_SHARE * asked:
            reason = "QUOTES_INCOMPLETE"
        elif got["wrong_session"] and not final:
            reason = "NOT_ALL_DATED_YET"                   # names not yet traded today: retried after the close
        elif dated < MIN_DATED_SHARE * got["returned"] and not final:
            reason = "NOT_DATED_NEXT_SESSION"
        if reason:
            out.append({"session": str(d), "status": "PENDING", "reason": reason, "requests": len(shas)})
            break
        # Evidence that prev_close names the stored session: the reference index's previous close against the
        # stored evening index close (recorded; not yet a gate until measured over the first sessions).
        ref_item = next((v for v in items.values() if isinstance(v, dict)
                         and v.get("instrument_token") == REFERENCE_KEY), {})
        ref_bar = ((store.source_receipt(d) or {}).get("quotes") or {}).get("reference_bar") or {}
        try:
            ref_diff = round(float(ref_item["prev_close_price"]) - float(ref_bar["close"]), 4)
        except (KeyError, TypeError, ValueError):
            ref_diff = None
        last = max(provs, key=lambda p: p.get("completed_at") or p.get("fetched_at") or "")
        vals = got["values"]
        rec = {**base, "status": "OK", "source": "v3 full quote prev_close_price", "responses": shas,
               "requests": len(shas), "asked": asked, "returned": got["returned"], "dated": dated,
               "wrong_session": got["wrong_session"], "suspect": got["suspect"], "final_attempt": final,
               "reference_prev_close_minus_evening": ref_diff,
               "differs_from_evening": sum(1 for k, v in vals.items() if abs(v - evening[k]) > 0.005),
               "captured_at": last.get("completed_at") or last.get("fetched_at"),
               "server_date": last.get("server_date"), "values": vals}
        c.write_once(store.p("receipts", "official", f"{d}.json"), c._enc(rec))
        out.append({"session": str(d), "status": "OK", "requests": len(shas), "differs": rec["differs_from_evening"]})
    return out


def confirm_reference(store: UpstoxStore, source, now: datetime, budget: int) -> list[dict]:
    """Upstox's own reference candles confirm each stored pair; a few bars are checked against candles."""
    from data import upstox_client as U
    out = []
    today = now.astimezone(IST).date()
    for s in store.sessions():
        if budget <= 0:
            break
        if s >= today or store.ref_receipt(s) is not None:
            continue
        rec = store.source_receipt(s) or {}
        prior = (rec.get("adjacency") or {}).get("prior")
        lo = (s - timedelta(days=REF_LOOKBACK_DAYS)).isoformat()
        hi = min(today - timedelta(days=1), s + timedelta(days=REF_LOOKAHEAD_DAYS)).isoformat()
        budget -= 1                                       # every attempt is debited (UPX-07)
        try:
            data, prov = source.candles(REFERENCE_KEY, lo, hi)
        except (U.UpstoxError, U.UpstoxRefused) as exc:
            out.append({"session": str(s), "error": getattr(exc, "code", "REFUSED")})
            break
        rows, _ = U.candles_to_rows((data or {}).get("candles") or [])
        dates = sorted({r["date"] for r in rows})
        if str(s) not in dates and not any(x > str(s) for x in dates):
            continue                                     # not yet served: try again on a later tick
        # Served past it but not it: the reference skipped this session, which is recorded, never waited on.
        between = [x for x in dates if prior and prior < x < str(s)]
        confirmed = str(s) in dates and bool(prior) and prior in dates and not between
        ref_sha = _store_raw(store, ("raw", "ref"), {"provenance": prov, "data": data})
        quote_ref = (rec.get("quotes") or {}).get("reference_bar") or {}
        cand = next((r for r in rows if r["date"] == str(s)), None)
        checks = [{"key": REFERENCE_KEY, "close_equal": bool(cand) and abs(cand["close"] - quote_ref.get("close", -1)) < 0.005}]
        sample = sorted(store.bars(s).itertuples(index=False),
                        key=lambda r: hashlib.sha256(f"{r.isin}{s}".encode()).hexdigest())[:SPOT_CHECKS]
        for r in sample:
            if budget <= 0:
                break
            budget -= 1
            try:
                sd, _ = source.candles(f"NSE_EQ|{r.isin}", s.isoformat(), s.isoformat())
            except (U.UpstoxError, U.UpstoxRefused) as exc:
                checks.append({"isin": r.isin, "error": getattr(exc, "code", "REFUSED")})
                continue
            crow, _ = U.candles_to_rows((sd or {}).get("candles") or [])
            crow = [x for x in crow if x["date"] == str(s)]
            if len(crow) != 1:
                checks.append({"isin": r.isin, "candle": "absent_or_duplicate"})
                continue
            x = crow[0]
            checks.append({"isin": r.isin, **{f"{f}_diff": round(x[f] - getattr(r, f), 4)
                                              for f in ("open", "high", "low", "close")},
                           "volume_diff": (x["volume"] or 0) - r.volume})
        receipt = {"session": str(s), "prior": prior, "confirmed": confirmed, "reference_between": between,
                   "reference_raw_sha256": ref_sha, "checks": checks, "checked_at": now.isoformat()}
        c.write_once(store.p("receipts", "ref", f"{s}.json"), c._enc(receipt))
        out.append({"session": str(s), "confirmed": confirmed})
    return out


def refresh_corporate_actions(store: UpstoxStore, source, now: datetime, budget: int = CA_PER_TICK) -> dict:
    """Bounded rotation of Upstox CA lists: names with a large latest move first, then never/oldest fetched."""
    from data import upstox_client as U
    hist = store.history_sessions()
    if not hist or budget <= 0:
        return {"requested": 0}
    last = store.bars(hist[-1]).set_index("isin")
    flagged: set[str] = set()
    if len(hist) > 1:
        prev = store.bars(hist[-2]).set_index("isin")["close"]
        move = (last["close"] / prev.reindex(last.index) - 1).abs()
        flagged = set(move[move >= CA_FLAG_MOVE].index)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    fetched: dict[str, datetime] = {}
    for rec in store.ca_index():
        try:
            at = datetime.fromisoformat(rec["fetched_at"])
        except (KeyError, TypeError, ValueError):
            continue
        fetched[rec["isin"]] = max(fetched.get(rec["isin"], epoch), at)
    stale_before = now - timedelta(days=CA_STALE_DAYS)
    session_close = datetime.combine(hist[-1], time(15, 30), IST)
    cands = [i for i in last.index if str(i).startswith("INE")]

    def due(i):
        f = fetched.get(i)
        return f is None or f < stale_before or (i in flagged and f < session_close)
    # Names an outcome is waiting for come first: eligible in the latest freeze and not covered through the
    # latest session (one fetch a day settles every pending window of that name).
    needed: set[str] = set()
    freezes = sorted(store.p("freezes").glob("*.json"))
    if freezes:
        latest_freeze = json.loads(freezes[-1].read_bytes())
        cover = store.ca_coverage()
        needed = {r["isin"] for r in latest_freeze["rows"]
                  if r["eligible"] and (r["isin"] not in cover or cover[r["isin"]][0] < hist[-1])}
    order = sorted((i for i in set(cands) | needed if i in needed or due(i)),
                   key=lambda i: (i not in needed, i not in flagged, fetched.get(i, epoch), i))
    rep = {"requested": 0, "ok": 0, "errors": {}, "flagged": len(flagged), "needed": len(needed)}
    for isin in order[:budget]:
        rep["requested"] += 1                              # attempts, not successes (UPX-07)
        try:
            data, prov = source.corporate_actions(isin)
        except (U.UpstoxError, U.UpstoxRefused) as exc:
            code = getattr(exc, "code", "REFUSED")
            rep["errors"][code] = rep["errors"].get(code, 0) + 1
            if code == "RATE_LIMITED" or isinstance(exc, U.UpstoxRefused):
                break
            continue
        ok = isinstance(data, list)
        sha = _store_raw(store, ("ca", "raw"), data if ok else {"malformed": data})
        line = {"isin": isin, "fetched_at": prov.get("completed_at") or now.astimezone(timezone.utc).isoformat(),
                "sha256": sha,
                "status": "OK" if ok else "MALFORMED", "n": len(data) if ok else None}
        with open(store.p("ca", "index.jsonl"), "a") as fh:
            fh.write(json.dumps(line, sort_keys=True) + "\n")
        rep["ok"] += ok
    store.invalidate()
    return rep


# ----------------------------------------------------------------------- tick --
def tick(root, *, source=None, now: datetime | None = None, ephemeral_test=False,
         min_free_bytes: int = 2 * 1024**3, upkeep_budget: int = CA_PER_TICK, shadow_root=None,
         intel_root=None, intel: frozenset = frozenset()) -> dict:
    root = _root(root, ephemeral_test=ephemeral_test)
    store = UpstoxStore(root)
    source = source or UpstoxEodSource()
    now = now or datetime.now(IST)
    report = {"tick_at": now.isoformat(), "fetched": [], "frozen": [], "missed": [], "matured": [], "pending": [],
              "errors": [], "requests": 0}
    blocking: list[str] = []          # pending dates that hold upkeep back (an unrecoverable one never does)
    with c.tick_lock(root):
        store.recover_chain()
        free = c.free_bytes(root)
        report["free_bytes"] = free
        if free < min_free_bytes:
            report["errors"].append("DISK_FLOOR: intake stopped")
        else:
            probe: dict | None = None
            for d in due_dates(store, now)[:MAX_DATES_PER_TICK]:
                if now >= c.freeze_deadline(d, store.cv) and c.calendar_says(d, store.cv) != "HOLIDAY":
                    # Bounded recovery (7 Dec): a date past its deadline is fetched in full only while the
                    # reference quote still carries a bar dated it. One reference quote per tick answers
                    # every such date; it is a gate, never evidence, so nothing of it is stored.
                    if probe is None:
                        probe = _reference_probe(source)
                        report["requests"] += probe["requests"]
                        report["probe"] = {k: v for k, v in probe.items() if k != "item"}
                    rec = _past_deadline_receipt(store, d, probe) or acquire(store, d, source, now)
                else:
                    rec = acquire(store, d, source, now)
                report["requests"] += rec.get("requests", 0)
                if rec["status"] == "PENDING":
                    final = c.finalize_pending(store, d, now, store.cv)
                    if final is None:
                        report["pending"].append(f"{d}:{rec.get('reason')}")
                        if not str(rec.get("reason") or "").startswith(NOT_RECOVERABLE):
                            blocking.append(str(d))
                        if rec.get("diagnostic"):
                            report.setdefault("diagnostics", []).append({"date": str(d), **rec["diagnostic"]})
                        if now < c.freeze_deadline(d, store.cv):
                            break              # chronology: never acquire past a still-open date
                        continue
                    rec = {**rec, **final}
                c.write_once(store.p("receipts", "source", f"{d}.json"), c._enc(rec))
                store.invalidate()
                report["fetched"].append({"date": str(d), "status": rec["status"]})
        start = date.fromisoformat(store.config["start"])
        # A verified session never collected gets exactly one chained MISSED (UPX-08).
        for f in sorted(store.p("receipts", "source").glob("*.json")):
            d = date.fromisoformat(f.name[:10])
            if d < start or store.p("freezes", f"{d}.json").exists() or store.p("missed", f"{d}.json").exists():
                continue
            if json.loads(f.read_bytes()).get("status") != "SESSION_MISSING":
                continue
            deadline = c.freeze_deadline(d, store.cv)
            payload = c._enc({"schema": SCHEMA, "kind": "MISSED", "session": str(d), "reason": "SESSION_MISSING",
                              "deadline": deadline.isoformat(), "detected_at": now.isoformat(),
                              "prev_sha256": store.chain_tail()})
            c.write_once(store.p("missed", f"{d}.json"), payload)
            store.chain_append("MISSED", str(d), payload)
            report["missed"].append({"date": str(d), "reason": "SESSION_MISSING"})
        for d in (s for s in store.sessions() if s >= start):
            if store.p("freezes", f"{d}.json").exists() or store.p("missed", f"{d}.json").exists():
                continue
            rec = store.source_receipt(d)
            deadline = c.freeze_deadline(d, store.cv)
            fetched = datetime.fromisoformat(rec["quotes"]["fetched_at"])
            skew = rec["quotes"].get("clock_skew_s")
            reason = None
            if c.next_calendar_session(d, store.cv) is None:
                reason = "CALENDAR_UNVERIFIED"
            elif fetched >= deadline - c.FREEZE_MARGIN:
                reason = "QUOTES_FETCHED_AFTER_DEADLINE"
            elif now >= deadline:
                reason = "NOT_FROZEN_BEFORE_DEADLINE"
            elif skew is None or abs(skew) > c.MAX_CLOCK_SKEW_S:
                reason = "CLOCK_UNTRUSTED"
            if reason:
                payload = c._enc({"schema": SCHEMA, "kind": "MISSED", "session": str(d), "reason": reason,
                                  "deadline": deadline.isoformat(), "detected_at": now.isoformat(),
                                  "prev_sha256": store.chain_tail()})
                c.write_once(store.p("missed", f"{d}.json"), payload)
                store.chain_append("MISSED", str(d), payload)
                report["missed"].append({"date": str(d), "reason": reason})
                continue
            try:
                freeze = build_freeze(store, d, now, rec)
                commit = datetime.now(IST) if not ephemeral_test else now
                if commit >= deadline - c.FREEZE_MARGIN:
                    raise c.CollectorIntegrityError("deadline margin passed during computation")
                freeze["committed_at"] = commit.isoformat()
                freeze["clock_skew_s"] = skew
                payload = c._enc(freeze)
                target = store.p("freezes", f"{d}.json")
                c.write_once(target, payload)
                # The time that counts is sampled AFTER the file is visible (UPX-05).
                published = datetime.now(IST) if not ephemeral_test else now
                on_time = published < deadline
                c.write_once(store.p("receipts", "publish", f"{d}.json"),
                             c._enc({"session": str(d), "freeze_sha256": c._sha(payload),
                                     "published_at": published.isoformat(), "deadline": deadline.isoformat(),
                                     "on_time": on_time}))
                if not on_time:
                    _quarantine(store, target, "PUBLISHED_AFTER_DEADLINE")
                    missed = c._enc({"schema": SCHEMA, "kind": "MISSED", "session": str(d),
                                     "reason": "PUBLISHED_AFTER_DEADLINE", "deadline": deadline.isoformat(),
                                     "detected_at": published.isoformat(), "prev_sha256": store.chain_tail()})
                    c.write_once(store.p("missed", f"{d}.json"), missed)
                    store.chain_append("MISSED", str(d), missed)
                    report["missed"].append({"date": str(d), "reason": "PUBLISHED_AFTER_DEADLINE"})
                    continue
                store.chain_append("FREEZE", str(d), payload)
                report["frozen"].append({"date": str(d), "denominator": freeze["denominator"],
                                         "eligible": freeze["eligible"]})
            except c.CollectorIntegrityError:
                raise
            except Exception as exc:          # retry next tick while the deadline is open
                report["errors"].append(f"FREEZE {d}: {type(exc).__name__}: {str(exc)[:160]}")
        if shadow_root is not None:
            # Shadow predictions IMMEDIATELY after the freeze, before any upkeep can spend the time to the open
            # (F11), into a ledger OUTSIDE this root. A ledger failure is reported and never blocks collection.
            try:
                from research.prospective import shadow_upstox
                report["shadow"] = shadow_upstox.run(root, shadow_root, now=now if ephemeral_test else None)
            except Exception as exc:
                report["errors"].append(f"SHADOW: {type(exc).__name__}: {str(exc)[:160]}")
        # Upkeep runs only after every due freeze is committed, and never close to an open deadline.
        # A deadline already passed is not open: counting it (negative < margin) kept upkeep off for as long
        # as any past-deadline date stayed pending (7 Dec, measured on a copy of the live root).
        open_deadlines = [dl for dl in _open_deadlines(store, now)
                          if now <= dl and dl - now < c.OPTIONAL_DEADLINE_MARGIN]
        # A date proven unrecoverable (past its deadline, absent from every quote leg) cannot change by
        # waiting, so it no longer stops the official-close window, reference checks and CA lists (7 Dec).
        if free >= min_free_bytes and not open_deadlines and not blocking:
            official = capture_official(store, source, now, budget=OFFICIAL_BUDGET)
            report["official"] = official
            report["requests"] += sum(o.get("requests", 0) for o in official)
            refs = confirm_reference(store, source, now, budget=1 + SPOT_CHECKS)
            report["reference"] = refs
            report["corporate_actions"] = refresh_corporate_actions(store, source, now, budget=upkeep_budget)
            if intel and intel_root is not None:
                report["intel"] = run_intel(store, source, now, Path(intel_root), intel)
        for f in sorted(store.p("freezes").glob("*.json")):
            d = date.fromisoformat(f.name[:10])
            for h in c.HORIZONS:
                out = store.p("outcomes", str(d), f"h{h:02d}.json")
                if out.exists():
                    continue
                try:
                    res = mature(store, d, h)
                except Exception as exc:
                    report["errors"].append(f"MATURE {d} h{h}: {type(exc).__name__}: {str(exc)[:160]}")
                    continue
                if res is None:
                    continue
                if res.get("status") in ("UNRESOLVED_MISSING_SESSION", "UNRESOLVED_OFFICIAL_CLOSE"):
                    res = {"schema": SCHEMA, "kind": "OUTCOME", "session": str(d), "horizon": h, **res}
                c.write_once(out, c._enc(res))
                report["matured"].append({"date": str(d), "h": h, "status": res["status"]})
        status = summarize(store)
        status["last_tick"] = report
        atomic_write_text(root / "status.json", json.dumps(status, indent=1, default=str))
        (root / "log").mkdir(exist_ok=True)
        with open(root / "log" / f"ticks-{now:%Y-%m}.jsonl", "a") as fh:
            fh.write(json.dumps(report, default=str) + "\n")
    return report


INTEL_CAPABILITIES = frozenset({"fundamentals", "news", "depth"})
INTEL_BUDGET = {"fundamentals": 100, "news": 40}


def run_intel(store: UpstoxStore, source, now: datetime, root: Path, enabled: frozenset) -> dict:
    """Opt-in prospective intelligence (F-A fundamentals, F-B news, F-C depth), each in its own sibling root.

    Runs after every due freeze, through the same client and rate limiter; every
    capability is bounded by its own budget and day cap, and a failure is
    reported without touching collection."""
    unknown = set(enabled) - INTEL_CAPABILITIES
    if unknown:
        return {"error": f"unknown capabilities {sorted(unknown)}"}
    if root.resolve().is_relative_to(store.root.resolve()) or store.root.resolve().is_relative_to(root.resolve()):
        return {"error": "the intelligence root must be a sibling of the collector root"}
    client = getattr(source, "c", source)
    freezes = sorted(store.p("freezes").glob("*.json"))
    if not freezes:
        return {"skipped": "NO_FREEZE_YET"}
    eligible = [r["isin"] for r in json.loads(freezes[-1].read_bytes())["rows"] if r["eligible"]]
    out: dict[str, Any] = {}
    for cap in sorted(enabled):
        try:
            if cap == "fundamentals":
                from research.sources import upstox_fundamentals as F
                out[cap] = F.run(root / "fundamentals", client, eligible, budget=INTEL_BUDGET[cap], now=now)
            elif cap == "news":
                from research.sources import upstox_intel as I
                out[cap] = I.news_run(root / "news", client, [f"NSE_EQ|{i}" for i in eligible], now=now,
                                      budget=INTEL_BUDGET[cap])
            elif cap == "depth":
                from research.sources import upstox_intel as I
                out[cap] = I.depth_run(root / "depth", client, [f"NSE_EQ|{i}" for i in eligible], now=now)
        except Exception as exc:                    # reported; collection is never affected
            out[cap] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return out


def _open_deadlines(store: UpstoxStore, now: datetime) -> list[datetime]:
    start = date.fromisoformat(store.config["start"])
    out = [c.freeze_deadline(d, store.cv) for d in store.sessions()
           if d >= start and not (store.p("freezes", f"{d}.json").exists() or store.p("missed", f"{d}.json").exists())]
    return out + [c.freeze_deadline(d, store.cv) for d in due_dates(store, now)]


def summarize(store: UpstoxStore) -> dict:
    sess = store.sessions()
    return {"root": str(store.root), "schema": SCHEMA, "start": store.config["start"],
            "sessions_verified": len(sess), "last_session": str(sess[-1]) if sess else None,
            "seeded_as_of": str(store.seed_as_of()) if store.seed_as_of() else None,
            "freezes": len(list(store.p("freezes").glob("*.json"))),
            "missed": sorted(f.name[:10] for f in store.p("missed").glob("*.json")),
            "outcomes": len(list(store.p("outcomes").glob("*/*.json"))),
            "reference_confirmed": len(list(store.p("receipts", "ref").glob("*.json"))),
            "official_closes": {st: n for st, n in pd.Series(
                [json.loads(f.read_bytes()).get("status") for f in store.p("receipts", "official").glob("*.json")],
                dtype="object").value_counts().items()},
            "ca_lists": len({r["isin"] for r in store.ca_index()})}


def ca_listing_lag(store: UpstoxStore) -> dict:
    """How late Upstox lists actions: for each event first seen in a LATER list of its ISIN, fetch day minus
    ex-date (negative = listed ahead). A first list establishes the baseline and says nothing about timing."""
    from data import upstox_client as U
    seen: dict[str, set] = {}
    lags: list[int] = []
    for rec in store.ca_index():
        if rec.get("status") != "OK":
            continue
        try:
            day = datetime.fromisoformat(rec["fetched_at"]).astimezone(IST).date()
            data = json.loads(gzip.decompress(store.p("ca", "raw", f"{rec['sha256']}.json.gz").read_bytes()))
        except (KeyError, TypeError, ValueError, OSError, EOFError, zlib.error):
            continue
        events, _ = U.corporate_actions_to_events(data if isinstance(data, list) else [])
        keys = {(e["kind"], e["ex_date"], str(e.get("amount")), str(e.get("ratio"))) for e in events}
        if rec["isin"] in seen:
            lags += [(day - date.fromisoformat(k[1])).days for k in keys - seen[rec["isin"]]]
            seen[rec["isin"]] |= keys
        else:
            seen[rec["isin"]] = keys
    late = [x for x in lags if x > 0]
    return {"isins": len(seen), "new_events": len(lags), "listed_after_ex_date": len(late),
            "max_days_after_ex": max(late) if late else None,
            "buffer_sessions": CA_LISTING_BUFFER_SESSIONS}


# --------------------------------------------------------------------- verify --
def verify(root) -> dict:
    """Re-hash the chain and every binding a freeze or outcome makes."""
    root = Path(root)
    store = UpstoxStore(root)
    problems: list[str] = []
    prev = None
    for i, e in enumerate(store.chain()):
        sub = "freezes" if e["kind"] == "FREEZE" else "missed"
        f = store.p(sub, f"{e['session']}.json")
        if e.get("seq") != i:
            problems.append(f"chain seq {i}")
        if not f.exists():
            problems.append(f"chain names a missing {sub}/{e['session']}")
            continue
        payload = f.read_bytes()
        if c._sha(payload) != e["sha256"]:
            problems.append(f"{sub}/{e['session']} changed after chaining")
        rec = json.loads(payload)
        if rec.get("prev_sha256") != prev:
            problems.append(f"{sub}/{e['session']} does not extend its predecessor")
        prev = e["sha256"]
        if e["kind"] == "FREEZE":
            pub = store.publish_receipt(date.fromisoformat(e["session"]))
            if pub is None or pub.get("freeze_sha256") != e["sha256"] or pub.get("on_time") is not True:
                problems.append(f"freeze {e['session']}: no on-time publication receipt")
            src = store.p("receipts", "source", f"{e['session']}.json")
            if not src.exists() or c._sha(src.read_bytes()) != rec["source_receipt_sha256"]:
                problems.append(f"freeze {e['session']}: source receipt changed or missing")
            for s, digest in rec["history"]["bars_sha256"].items():
                try:
                    if c._sha(store.bars_bytes(date.fromisoformat(s))) != digest:
                        problems.append(f"freeze {e['session']}: bars {s} changed")
                except OSError:
                    problems.append(f"freeze {e['session']}: bars {s} missing")
    for f in sorted(store.p("receipts", "official").glob("*.json")):
        rec = json.loads(f.read_bytes())
        if rec.get("status") != "OK":
            continue
        try:
            items = {}
            for sha in rec["responses"]:
                raw = gzip.decompress(store.p("raw", "official", f"{sha}.json.gz").read_bytes())
                if c._sha(raw) != sha:
                    raise ValueError("changed")
                items.update(json.loads(raw).get("data") or {})
            s = date.fromisoformat(rec["session"])
            evening = {r.isin: float(r.close) for r in store.bars(s).itertuples(index=False)}
            again = official_values(items, s, date.fromisoformat(rec["quote_session"]), evening)
            if again["values"] != rec["values"]:
                problems.append(f"official {rec['session']}: values do not derive from its raw responses")
        except (OSError, EOFError, ValueError, KeyError, gzip.BadGzipFile, zlib.error):
            problems.append(f"official {f.name[:10]}: raw responses missing or changed")
    for f in store.p("outcomes").glob("*/*.json"):
        rec = json.loads(f.read_bytes())
        if rec.get("status") != "MATURED":
            continue
        if "official_sha256" in rec:
            of = store.p("receipts", "official", f"{rec['window'][-1]}.json")
            if not of.exists() or c._sha(of.read_bytes()) != rec["official_sha256"]:
                problems.append(f"outcome {f.parent.name}/{f.name}: official close receipt changed or missing")
        fz = store.p("freezes", f"{rec['session']}.json")
        if not fz.exists() or c._sha(fz.read_bytes()) != rec["freeze_sha256"]:
            problems.append(f"outcome {f.parent.name}/{f.name}: freeze binding broken")
        for s, digest in rec["bars_sha256"].items():
            try:
                if c._sha(store.bars_bytes(date.fromisoformat(s))) != digest:
                    problems.append(f"outcome {f.parent.name}/{f.name}: bars {s} changed")
            except OSError:
                problems.append(f"outcome {f.parent.name}/{f.name}: bars {s} missing")
    seed = store.seed_record()

    def rehash(path: Path, label: str) -> None:
        try:
            if c._sha(gzip.decompress(path.read_bytes())) != path.name.split(".")[0]:
                problems.append(f"{label} changed")
        except (OSError, EOFError, ValueError, gzip.BadGzipFile, zlib.error):
            problems.append(f"{label} missing or unreadable")
    if seed:
        plan_f = store.p("receipts", "seed", "PLAN.json")
        if not plan_f.exists() or c._sha(plan_f.read_bytes()) != seed.get("plan_sha256"):
            problems.append("seed plan missing or changed")
        rehash(store.p("raw", "master", f"{seed.get('master_sha256')}.json.gz"), "seed master")
        rehash(store.p("receipts", "seed", f"{seed.get('completeness_sha256')}.json.gz"), "seed completeness")
        for d, sha in seed.get("bars", {}).items():
            f = store.p("raw", "seed_bars", d, f"{sha}.json.gz")
            if not f.exists() or c._sha(gzip.decompress(f.read_bytes())) != sha:
                problems.append(f"seed bars {d} missing or changed")
        idx = store.p("raw", "seed", "index.jsonl")
        if not idx.exists() or c._sha(idx.read_bytes()) != seed.get("raw_index_sha256"):
            problems.append("seed raw index missing or changed")
        else:
            for line in idx.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("sha256"):
                    rehash(store.p("raw", "seed", f"{rec['sha256']}.json.gz"), f"seed raw response for {rec['key']}")
    for rec in store.ca_index():
        if rec.get("status") == "OK" and not store.p("ca", "raw", f"{rec['sha256']}.json.gz").exists():
            problems.append(f"ca list {rec['isin']} {rec['sha256'][:12]} missing")
    return {"ok": not problems, "problems": problems[:50], "chain": len(store.chain())}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.prospective.upstox_collector",
                                 description="Upstox-sourced prospective EOD collector (A2-b; prepared, not deployed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("init", "seed", "tick", "status", "verify", "ca-lag"):
        sp = sub.add_parser(name)
        sp.add_argument("--root", required=True)
        sp.add_argument("--ephemeral-test", action="store_true")
        if name == "init":
            sp.add_argument("--start", required=True)
        if name == "seed":
            sp.add_argument("--as-of", required=True)
            sp.add_argument("--owner-approved-seed", action="store_true",
                            help="the owner approved this one-time bulk acquisition (~3,000 requests)")
        if name == "tick":
            sp.add_argument("--min-free-gib", type=float, default=3.0)
            sp.add_argument("--shadow-root", default=None,
                            help="write shadow predictions to this ledger root (outside the collector root)")
            sp.add_argument("--intel-root", default=None, help="sibling root for opt-in intelligence logs")
            sp.add_argument("--intel", default="", help="comma list of fundamentals,news,depth (default: none)")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        out = init(a.root, start=date.fromisoformat(a.start), ephemeral_test=a.ephemeral_test)
    elif a.cmd == "seed":
        out = seed(a.root, as_of=date.fromisoformat(a.as_of), owner_approved=a.owner_approved_seed,
                   ephemeral_test=a.ephemeral_test)
    elif a.cmd == "tick":
        out = tick(a.root, ephemeral_test=a.ephemeral_test, min_free_bytes=int(a.min_free_gib * 1024**3),
                   shadow_root=a.shadow_root, intel_root=a.intel_root,
                   intel=frozenset(x for x in a.intel.split(",") if x))
    elif a.cmd == "status":
        root = _root(a.root, ephemeral_test=a.ephemeral_test)
        f = root / "status.json"
        out = json.loads(f.read_text()) if f.exists() else summarize(UpstoxStore(root))
    elif a.cmd == "ca-lag":
        out = ca_listing_lag(UpstoxStore(_root(a.root, ephemeral_test=a.ephemeral_test)))
    else:
        out = verify(a.root)
    print(json.dumps(out, indent=1, default=str))
    if a.cmd == "verify" and not out["ok"]:
        return 3
    if a.cmd == "seed" and out.get("refused"):
        return 2
    if a.cmd == "seed" and out.get("complete") is False:
        return 5
    if a.cmd == "tick" and out.get("errors"):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
