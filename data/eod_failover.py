"""Permitted-source EOD continuity for the desk (owner directive 20 Dec 2026).

NSE's website stays refused (``nse_web`` UNRESOLVED; the owner keeps NSE automated research restrictions). The
desk's daily official bhavcopy therefore cannot be downloaded, so this module supplies the session from permitted
sources, with every check the owner asked for and without ever pretending to be official:

* **Production roles** (separate from research permissions): Upstox is the production EOD source (its usage
  policy allows private storage and paper trading). Kite is a cross-check only: its terms 4(b) forbid building a
  permanent database, so Kite values are compared in memory and never written. DalalOS may supply delivery data
  within its credit cap. NSE official files are used when they exist on disk; they always win.
* **Checks**: freshness (bars dated exactly the expected session), coverage against the previous session's
  universe, corporate-action screen (a move beyond the exchange band without a known event is excluded and
  counted), and price reconciliation against an independent cross-check when one is available.
* **Levels, never silent**: ``VENDOR_PROVISIONAL`` (evening: Upstox's close is NOT the official close; measured
  on 18 Dec 2026: 53% equal, 83% within 50 bp, while open/high/low matched 99.8% and volume 100%),
  ``VENDOR_FINAL`` (next session after 09:20 IST: each close replaced by Upstox's ``prev_close_price``, the
  exchange's official close). Delivery fields are written EMPTY (unavailable), never zero.
* Accepted sessions are written to their own directory (``logs/bhav_vendor``) with a provenance sidecar; the
  official ``logs/bhav`` directory is never touched. A rejected session writes only its decision.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

IST = timezone(timedelta(hours=5, minutes=30))

#: production permission profile for EOD history (research permissions are separate and unchanged)
PRODUCTION_EOD_ROLES: dict[str, dict[str, Any]] = {
    "nse_bhavcopy": {"source_id": "nse_web", "role": "OFFICIAL", "stored": True,
                     "note": "used only when the official file is already on disk; never downloaded while refused"},
    "upstox_eod": {"source_id": "upstox_api", "role": "VENDOR_PRIMARY", "stored": True,
                   "note": "usage policy: private storage, backtesting and paper trading allowed"},
    "kite_quote": {"source_id": "kite_api", "role": "CROSS_CHECK_ONLY", "stored": False,
                   "note": "Kite terms 4(b): no permanent database; compared in memory only"},
    "dalalos": {"source_id": "dalalos_api", "role": "DELIVERY_SUPPLEMENT", "stored": True,
                "note": "credit-capped; delivery for covered names only"},
}

ORDINARY_SERIES = ("EQ", "BE", "BZ")
MIN_COVERAGE = 0.97          # present / previous-session universe
CA_BAND = 0.20               # NSE's widest daily price band; beyond it without a known event = suspect
MAX_SUSPECT_SHARE = 0.01     # more suspect names than this rejects the whole session
RECON_TOL = 0.005            # close agreement tolerance with the cross-check (50 bp)
RECON_MIN_SHARE = 0.80       # measured 83% within 50 bp for a provisional (last-trade) close
RECON_MIN_N = 200
FINAL_AFTER = time(9, 20)    # the next session has opened: prev_close_price names the stored session

PROVISIONAL, FINAL, OFFICIAL = "VENDOR_PROVISIONAL", "VENDOR_FINAL", "OFFICIAL"
BHAV_FIELDS = ("SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "LAST_PRICE",
               "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER")


@dataclass
class Bar:
    symbol: str
    series: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_basis: str = "LAST_TRADE"      # LAST_TRADE (evening) or OFFICIAL (prev_close_price next session)
    provisional_close: float | None = None   # the evening value a decision before finalization could see (PIT)
    finalized_at: str = ""                   # when the official close replaced it (IST ISO); "" = never


@dataclass
class Decision:
    session: str
    source: str
    accepted: bool
    level: str
    reasons: list[str] = field(default_factory=list)
    coverage: float | None = None
    present: int = 0
    expected: int = 0
    suspect: list[str] = field(default_factory=list)
    ca_flagged: list[str] = field(default_factory=list)
    reconciliation: dict[str, Any] = field(default_factory=dict)
    finalized: int = 0
    still_provisional: int = 0
    decided_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ist_date(ts: Any) -> date | None:
    try:
        return datetime.fromtimestamp(int(ts) / 1000, IST).date()
    except (TypeError, ValueError, OverflowError):
        return None


def _finite_positive(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values)


def bars_from_upstox(quotes: Mapping[str, Mapping[str, Any]], master: Mapping[str, Mapping[str, str]],
                     session: date) -> dict[str, Bar]:
    """Upstox v3 ``ohlc`` quotes -> {symbol: Bar} for bars dated exactly ``session`` (other dates are never used).

    ``master`` maps instrument key -> {"symbol", "series"} from the day's instrument master. A bar with
    non-finite, non-positive or inconsistent OHLC is dropped (it counts against coverage)."""
    out: dict[str, Bar] = {}
    for key, item in quotes.items():
        ident = master.get(key) or master.get(str((item or {}).get("instrument_token") or ""))
        if not ident or ident.get("series") not in ORDINARY_SERIES:
            continue
        bar = None
        for leg in ("live_ohlc", "prev_ohlc"):
            b = (item or {}).get(leg)
            if isinstance(b, Mapping) and _ist_date(b.get("ts")) == session:
                bar = b
                break
        if bar is None:
            continue
        try:
            o, h, l, c = (float(bar[k]) for k in ("open", "high", "low", "close"))
            v = float(bar.get("volume") or 0.0)
        except (TypeError, ValueError, KeyError):
            continue
        if not _finite_positive(o, h, l, c) or h < max(o, c) or l > min(o, c) or v < 0:
            continue
        if v <= 0:
            # No trade, no bar: Upstox carries the previous price forward (o=h=l=c, volume 0) for names the
            # exchange's bhavcopy omits that day (18 Dec 2026: 16 such names, all absent from the official file).
            continue
        out[ident["symbol"]] = Bar(ident["symbol"], ident["series"], o, h, l, c, v)
    return out


def validate(session: date, bars: Mapping[str, Bar], *, expected_universe: Iterable[str],
             previous_close: Mapping[str, float], ca_symbols: Iterable[str] = (),
             cross_check: Mapping[str, float] | None = None, source: str = "upstox_eod") -> Decision:
    """Freshness, coverage, corporate-action screen and reconciliation. Accepts only a complete, sane session."""
    expected = set(expected_universe)
    ca = set(ca_symbols)
    d = Decision(session=session.isoformat(), source=source, accepted=False, level=PROVISIONAL,
                 decided_at=datetime.now(IST).isoformat(timespec="seconds"))
    if not bars:
        d.reasons.append("STALE_OR_EMPTY: no bar is dated the expected session")
        return d
    if not expected:
        d.reasons.append("NO_REFERENCE_UNIVERSE: the previous session's universe is unknown")
        return d
    present = expected & set(bars)
    d.present, d.expected = len(present), len(expected)
    d.coverage = round(len(present) / len(expected), 4)
    if d.coverage < MIN_COVERAGE:
        d.reasons.append(f"INCOMPLETE: coverage {d.coverage:.1%} < {MIN_COVERAGE:.0%}")
    for sym in sorted(bars):
        prev = previous_close.get(sym)
        if not prev or not _finite_positive(prev):
            continue
        move = bars[sym].close / prev - 1.0
        if abs(move) > CA_BAND:
            (d.ca_flagged if sym in ca else d.suspect).append(sym)
    if bars and len(d.suspect) / len(bars) > MAX_SUSPECT_SHARE:
        d.reasons.append(f"SUSPECT_PRICES: {len(d.suspect)} moves beyond ±{CA_BAND:.0%} without a known event")
    if cross_check is not None:
        common = [s for s in bars if s not in d.suspect and _finite_positive(cross_check.get(s) or 0)]
        within = sum(1 for s in common if abs(bars[s].close / cross_check[s] - 1.0) <= RECON_TOL)
        share = within / len(common) if common else 0.0
        d.reconciliation = {"against": "kite_quote (in memory only)", "compared": len(common), "within_tol": within,
                            "share": round(share, 4), "tolerance": RECON_TOL}
        if len(common) < RECON_MIN_N or share < RECON_MIN_SHARE:
            d.reasons.append(f"RECONCILIATION_FAILED: {within}/{len(common)} closes within {RECON_TOL:.1%}")
    else:
        d.reconciliation = {"against": None, "status": "UNRECONCILED: no independent cross-check this session"}
    d.accepted = not d.reasons
    return d


OFFICIAL_SUSPECT_MOVE = 0.20   # an official close this far from the evening close is not trusted (CA base, error)
MAX_CANDLE_TOPUP = 300         # daily-candle requests allowed in one morning finalization (names not yet traded)


def finalize(bars: Mapping[str, Bar], full_quotes_next: Mapping[str, Mapping[str, Any]],
             master: Mapping[str, Mapping[str, str]], session: date, next_session: date,
             *, now: datetime | None = None, exclude: Iterable[str] = ()) -> tuple[dict[str, Bar], int]:
    """Replace each provisional close with the exchange's official close (next session's ``prev_close_price``).

    A quote counts only if its live bar is dated ``next_session`` (so its previous close names ``session``).
    Returns (bars, number finalized); names without an official close keep close_basis LAST_TRADE."""
    out = {s: Bar(**asdict(b)) for s, b in bars.items()}
    skip = set(exclude)                                     # names with a corporate action ex next session
    done = 0
    for key, item in full_quotes_next.items():
        ident = master.get(key)
        if not ident or ident["symbol"] not in out:
            continue
        # Upstox's v3 FULL quote dates its bar in ``ohlc.ts`` (``live_ohlc`` exists only in the ohlc endpoint):
        # the 21 Dec real-data proof finalized nothing while this read ``live_ohlc`` alone.
        live = (item or {}).get("ohlc") or (item or {}).get("live_ohlc") or {}
        if _ist_date(live.get("ts")) != next_session or ident["symbol"] in skip:
            continue
        try:
            official = float(item["prev_close_price"])
        except (TypeError, ValueError, KeyError):
            continue
        if not _finite_positive(official):
            continue
        b = out[ident["symbol"]]
        if abs(official / b.close - 1.0) > OFFICIAL_SUSPECT_MOVE:
            continue                                        # stays provisional (an ex-date base or a bad value)
        if b.provisional_close is None:
            b.provisional_close = b.close                   # kept for point-in-time replays of earlier decisions
        b.finalized_at = (now or datetime.now(IST)).isoformat(timespec="seconds")
        b.close, b.close_basis = official, "OFFICIAL"
        b.high, b.low = max(b.high, official), min(b.low, official)
        done += 1
    return out, done


def vendor_dir(logs: Path) -> Path:
    return logs / "bhav_vendor"


class StorageUnavailable(RuntimeError):
    """The runtime logs directory is absent (volume disconnected). Nothing is created in its place."""


def _vendor_root(logs: Path) -> Path:
    """logs/bhav_vendor, creating only that leaf. The runtime logs directory must already exist: a vanished volume
    must never become a fresh directory on the internal disk (split durable state)."""
    if not Path(logs).is_dir():
        raise StorageUnavailable(f"runtime logs directory is unavailable: {logs}")
    root = vendor_dir(logs)
    root.mkdir(exist_ok=True)
    return root


def _quarantine_unreadable(path: Path) -> None:
    """Move an unreadable evidence file aside (never overwrite it): power loss can leave a damaged file."""
    if not path.exists():
        return
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return
    except (OSError, ValueError, UnicodeError):
        pass
    q = path.parent / "quarantine"
    q.mkdir(exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%dT%H%M%S%f")
    path.rename(q / f"{path.name}.{stamp}")


def write_session(logs: Path, session: date, bars: Mapping[str, Bar], decision: Decision) -> Path | None:
    """Write an ACCEPTED session in the bhavcopy column layout (delivery empty) plus its provenance sidecar.

    Always records the decision; writes the day file only when accepted. Never writes to logs/bhav."""
    from core.atomic_io import atomic_write_text
    root = _vendor_root(logs)
    stem = session.strftime("%d%m%Y")
    _quarantine_unreadable(root / f"{stem}.decision.json")
    decision.still_provisional = sum(1 for b in bars.values() if b.close_basis != "OFFICIAL")
    decision.finalized = len(bars) - decision.still_provisional
    if decision.accepted and bars and decision.still_provisional == 0:
        decision.level = FINAL
    atomic_write_text(root / f"{stem}.decision.json", json.dumps(decision.as_dict(), indent=1), durable=True)
    if not decision.accepted:
        return None
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(BHAV_FIELDS + ("CLOSE_BASIS", "PROVISIONAL_CLOSE", "FINALIZED_AT"))
    day = session.strftime("%d-%b-%Y")
    for sym in sorted(bars):
        b = bars[sym]
        prov = b.provisional_close if b.provisional_close is not None else (b.close if b.close_basis != "OFFICIAL" else None)
        w.writerow([b.symbol, b.series, day, "", f"{b.open:.2f}", f"{b.high:.2f}", f"{b.low:.2f}", "",
                    f"{b.close:.2f}", "", f"{b.volume:.0f}", "", "", "", "",
                    b.close_basis, "" if prov is None else f"{prov:.2f}", b.finalized_at])
    path = root / f"{stem}.csv"
    atomic_write_text(path, buf.getvalue(), durable=True)
    return path


def session_provenance(logs: Path, session: date) -> dict[str, Any]:
    """Provenance of ``session``: OFFICIAL when the NSE file is on disk, else the vendor decision, else MISSING."""
    stem = session.strftime("%d%m%Y")
    if (logs / "bhav" / f"{stem}.csv").is_file():
        return {"session": session.isoformat(), "level": OFFICIAL, "source": "nse_bhavcopy"}
    dec = vendor_dir(logs) / f"{stem}.decision.json"
    try:
        data = json.loads(dec.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"session": session.isoformat(), "level": "MISSING", "source": None}
    return {"session": session.isoformat(), "level": data.get("level") if data.get("accepted") else "REJECTED",
            "source": data.get("source"), "accepted": bool(data.get("accepted")), "reasons": data.get("reasons", []),
            "coverage": data.get("coverage"), "reconciliation": data.get("reconciliation", {}),
            "still_provisional": data.get("still_provisional")}


# ----------------------------------------------------------------------------- acquisition (network: Upstox only)
def previous_day(logs: Path, session: date, *, max_back: int = 10) -> tuple[date | None, dict[str, float]]:
    """The latest day before ``session`` on disk (official preferred, else an accepted vendor day): {symbol: close}."""
    for back in range(1, max_back + 1):
        d = session - timedelta(days=back)
        stem = d.strftime("%d%m%Y")
        for path in (logs / "bhav" / f"{stem}.csv", vendor_dir(logs) / f"{stem}.csv"):
            if path.parent.name == "bhav_vendor" and not session_provenance(logs, d).get("accepted"):
                continue
            if not path.is_file():
                continue
            closes: dict[str, float] = {}
            with path.open(newline="", encoding="latin-1") as fh:
                for row in csv.DictReader(fh, skipinitialspace=True):
                    row = {(k or "").strip().upper(): (v or "").strip() for k, v in row.items()}
                    if row.get("SERIES") in ORDINARY_SERIES:
                        try:
                            closes[row["SYMBOL"].upper()] = float(row["CLOSE_PRICE"])
                        except (KeyError, ValueError):
                            continue
            if closes:
                return d, closes
    return None, {}


def ca_symbols_on(logs: Path, session: date) -> set[str]:
    """Symbols with a corporate-action event whose ex-date is ``session`` (from the desk's verified event list)."""
    try:
        raw = json.loads((logs / "ca_events.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    out = set()
    for row in raw if isinstance(raw, list) else []:
        if str(row.get("ex_date", ""))[:10] == session.isoformat() and row.get("symbol"):
            out.add(str(row["symbol"]).strip().upper())
    return out


def _upstox_master(client) -> dict[str, dict[str, str]]:
    rows, _ = client.instrument_file(
        "NSE.json.gz", keep=lambda r: r.get("segment") == "NSE_EQ" and r.get("instrument_type") in ORDINARY_SERIES
        and r.get("isin"))
    return {f"NSE_EQ|{r['isin']}": {"symbol": str(r.get("trading_symbol") or "").upper(),
                                     "series": r.get("instrument_type")} for r in rows}


def _quotes(client, keys: Sequence[str], kind: str) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    keys = sorted(keys)
    for i in range(0, len(keys), 500):
        for item in (client.quotes(keys[i:i + 500], kind=kind).data or {}).values():
            k = item.get("instrument_token") or item.get("instrument_key")
            if k:
                out[str(k)] = item
    return out


def acquire(logs: Path, session: date, *, client=None, cross_check: Mapping[str, float] | None = None) -> Decision:
    """Evening acquisition of ``session`` from Upstox: validate, then write it (accepted) or only its decision."""
    from data.upstox_client import UpstoxClient
    client = client or UpstoxClient()
    master = _upstox_master(client)
    bars = bars_from_upstox(_quotes(client, list(master), "ohlc"), master, session)
    prev_day, prev = previous_day(logs, session)
    decision = validate(session, bars, expected_universe=set(prev), previous_close=prev,
                        ca_symbols=ca_symbols_on(logs, session), cross_check=cross_check)
    decision.reasons += [] if prev_day else ["NO_PREVIOUS_SESSION_ON_DISK"]
    decision.accepted = decision.accepted and prev_day is not None
    write_session(logs, session, {s: b for s, b in bars.items() if s not in decision.suspect}, decision)
    return decision


def finalize_session(logs: Path, session: date, next_session: date, *, client=None, now: datetime | None = None) -> Decision:
    """Next-session finalization: official closes from ``prev_close_price``; refuses before 09:20 IST of next_session."""
    now = now or datetime.now(IST)
    if now < datetime.combine(next_session, FINAL_AFTER, IST):
        raise ValueError("official closes are available only after 09:20 IST of the next session")
    stem = session.strftime("%d%m%Y")
    decision = Decision(**json.loads((vendor_dir(logs) / f"{stem}.decision.json").read_text(encoding="utf-8")))
    if not decision.accepted:
        raise ValueError("cannot finalize a rejected session")
    bars: dict[str, Bar] = {}
    with (vendor_dir(logs) / f"{stem}.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            prov = row.get("PROVISIONAL_CLOSE") or ""
            bars[row["SYMBOL"]] = Bar(row["SYMBOL"], row["SERIES"], float(row["OPEN_PRICE"]), float(row["HIGH_PRICE"]),
                                      float(row["LOW_PRICE"]), float(row["CLOSE_PRICE"]), float(row["TTL_TRD_QNTY"]),
                                      close_basis=row.get("CLOSE_BASIS") or "LAST_TRADE",
                                      provisional_close=float(prov) if prov else None,
                                      finalized_at=row.get("FINALIZED_AT") or "")
    from data.upstox_client import UpstoxClient
    client = client or UpstoxClient()
    master = _upstox_master(client)
    wanted = [k for k, v in master.items() if v["symbol"] in bars]
    ca_next = ca_symbols_on(logs, next_session)
    final, _ = finalize(bars, _quotes(client, wanted, "quotes"), master, session, next_session, now=now,
                        exclude=ca_next)
    # Names that have not traded yet this morning carry no quote dated next_session: their official close comes
    # from the session's daily candle (measured equal to the official close). Bounded; never for CA names.
    key_of = {v["symbol"]: k for k, v in master.items()}
    remaining = [s for s, b in final.items() if b.close_basis != "OFFICIAL" and s not in ca_next]
    stamp = (now or datetime.now(IST)).isoformat(timespec="seconds")
    if remaining and len(remaining) <= MAX_CANDLE_TOPUP:
        for sym in remaining:
            key = key_of.get(sym)
            if key is None:
                continue
            try:
                resp = client.historical_candles(key, "days", 1, session.isoformat(), session.isoformat())
            except Exception:
                continue
            for c in ((resp.data or {}).get("candles") or []):
                try:
                    if datetime.fromisoformat(str(c[0])).date() != session:
                        continue
                    official = float(c[4])
                except (TypeError, ValueError, IndexError):
                    continue
                b = final[sym]
                if _finite_positive(official) and abs(official / b.close - 1.0) <= OFFICIAL_SUSPECT_MOVE:
                    if b.provisional_close is None:
                        b.provisional_close = b.close
                    b.close, b.close_basis, b.finalized_at = official, "OFFICIAL", stamp
                    b.high, b.low = max(b.high, official), min(b.low, official)
    # A name with a corporate action ex next_session has no trustworthy official close yet (the published previous
    # close is the adjusted base): it is dropped from this vendor day, exactly like a name that did not trade, so
    # nothing is ever ranked or entered on an unconfirmed price. Any other unconfirmed name keeps the session
    # provisional for a later pass.
    unconfirmed = [s for s, b in final.items() if b.close_basis != "OFFICIAL"]
    if unconfirmed and set(unconfirmed) <= set(ca_next):
        decision.reasons = [r for r in decision.reasons if not r.startswith("DROPPED_UNCONFIRMED")]
        decision.ca_flagged = sorted(set(decision.ca_flagged) | set(unconfirmed))
        final = {s: b for s, b in final.items() if s not in set(unconfirmed)}
    write_session(logs, session, final, decision)
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    from core.runtime_paths import logs_dir
    ap = argparse.ArgumentParser(description="Permitted-source EOD continuity (Upstox; Kite cross-check in memory only)")
    ap.add_argument("cmd", choices=("acquire", "finalize", "status"))
    ap.add_argument("--session", required=True, type=date.fromisoformat)
    ap.add_argument("--next-session", type=date.fromisoformat)
    ap.add_argument("--logs", type=Path)
    a = ap.parse_args(argv)
    logs = a.logs or logs_dir()
    if a.cmd == "acquire":
        d = acquire(logs, a.session)
    elif a.cmd == "finalize":
        if not a.next_session:
            ap.error("--next-session is required for finalize")
        d = finalize_session(logs, a.session, a.next_session)
    else:
        print(json.dumps(session_provenance(logs, a.session), indent=1))
        return 0
    print(json.dumps({k: v for k, v in d.as_dict().items() if k not in ("suspect", "ca_flagged")}
                     | {"suspect": len(d.suspect), "ca_flagged": len(d.ca_flagged)}, indent=1))
    return 0 if d.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())


# ----------------------------------------------------------------------------- store integration (desk history)
CONFIRMED_LEVELS = frozenset({OFFICIAL, FINAL})


def vendor_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Host setting QT_EOD_VENDOR_FAILOVER=1 lets the desk's history use accepted vendor sessions."""
    import os
    return str((env if env is not None else os.environ).get("QT_EOD_VENDOR_FAILOVER", "")).strip() == "1"


def _csv_sha(path: Path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def vendor_day_file(logs: Path, session: date) -> Path | None:
    """The accepted vendor CSV for ``session`` when no official archive exists; else None."""
    stem = session.strftime("%d%m%Y")
    if (logs / "bhav" / f"{stem}.csv").is_file():
        return None
    prov = session_provenance(logs, session)
    path = vendor_dir(logs) / f"{stem}.csv"
    return path if prov.get("accepted") and path.is_file() else None


def vendor_days(logs: Path, candidates: Iterable[date]) -> list[date]:
    """Candidate sessions served by an accepted vendor file (official archive absent)."""
    return sorted(d for d in candidates if vendor_day_file(logs, d) is not None)


def _applied_path(logs: Path) -> Path:
    return vendor_dir(logs) / "applied.json"


def applied(logs: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_applied_path(logs).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def stale_applied_days(logs: Path, days: Iterable[date]) -> list[date]:
    """Vendor days whose file changed since the store merged it (e.g. provisional -> final)."""
    held = applied(logs)
    out = []
    for d in days:
        path = vendor_day_file(logs, d)
        rec = held.get(d.isoformat())
        if path is not None and (rec is None or rec.get("sha256") != _csv_sha(path)):   # unknown = re-merge (idempotent)
            out.append(d)
    return sorted(out)


def record_applied(logs: Path, days: Iterable[date]) -> None:
    """Remember which vendor file content the store merged for each day (official days are dropped)."""
    from core.atomic_io import atomic_write_text
    held = applied(logs)
    changed = False
    for d in days:
        path = vendor_day_file(logs, d)
        key = d.isoformat()
        if path is None:
            changed |= held.pop(key, None) is not None
            continue
        held[key] = {"sha256": _csv_sha(path), "level": session_provenance(logs, d).get("level"),
                     "applied_at": datetime.now(IST).isoformat(timespec="seconds")}
        changed = True
    if changed:
        _vendor_root(logs)
        _quarantine_unreadable(_applied_path(logs))
        atomic_write_text(_applied_path(logs), json.dumps(held, indent=1, sort_keys=True), durable=True)


def session_level(logs: Path, session: date) -> str:
    """OFFICIAL | VENDOR_FINAL | VENDOR_PROVISIONAL | REJECTED | MISSING for ``session``."""
    return str(session_provenance(logs, session).get("level") or "MISSING")


def accepted_vendor_sessions(logs: Path) -> dict[date, str]:
    """{session: level} for accepted vendor decisions with no official archive (the desk's vendor history)."""
    out: dict[date, str] = {}
    root = vendor_dir(logs)
    try:
        names = [p.name for p in root.glob("*.decision.json")]
    except OSError:
        return out
    for name in names:
        try:
            d = datetime.strptime(name.split(".", 1)[0], "%d%m%Y").date()
        except ValueError:
            continue
        if vendor_day_file(logs, d) is not None:
            out[d] = session_level(logs, d)
    return out


# ----------------------------------------------------------------------------- gap repair, retries, scheduling
#: measured 20 Dec 2026 (17 Dec, 40-name sample): Upstox's daily historical candle close equals the official close
#: (40/40; it equalled the last trade only 11/40), and open/high/low and volume matched 40/40.
CANDLE_CLOSE_IS_OFFICIAL = True
CANDLE_WIRE_CAP = 1800          # per pass: under Upstox's 2,000 standard requests per 30 minutes
MAX_ATTEMPTS_PER_DAY = 6
RETRY_SPACING = timedelta(minutes=15)
REPAIR_LOOKBACK_SESSIONS = 10
EVENING_AFTER = time(15, 45)


def repair_from_candles(logs: Path, session: date, *, client=None, wire_cap: int = CANDLE_WIRE_CAP) -> Decision | None:
    """Rebuild ``session`` from Upstox daily candles (official closes), resumable across passes.

    Returns the Decision once every universe key was attempted, else None (resume next pass). Never more than
    ``wire_cap`` requests per call."""
    from data.upstox_client import UpstoxClient, UpstoxRefused
    client = client or UpstoxClient()
    stem = session.strftime("%d%m%Y")
    root = _vendor_root(logs)
    work = root / f"{stem}.candles.partial.json"
    _quarantine_unreadable(work)
    try:
        state = json.loads(work.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {"master": None, "bars": {}, "tried": []}
    master = state.get("master") or _upstox_master(client)
    state["master"] = master
    tried = set(state.get("tried") or [])
    failures = dict(state.get("failures") or {})            # key -> consecutive failed attempts across passes
    kinds = dict(state.get("error_kinds") or {})
    spent, streak, sent0 = 0, 0, int(getattr(client, "wire_sent", 0) or 0)
    from core.atomic_io import atomic_write_text

    def checkpoint() -> None:
        state["tried"], state["failures"], state["error_kinds"] = sorted(tried), failures, kinds
        atomic_write_text(work, json.dumps(state), durable=True)
    for key in sorted(master):
        if key in tried:
            continue
        spent = int(getattr(client, "wire_sent", 0) or 0) - sent0 if hasattr(client, "wire_sent") else spent
        if spent >= wire_cap:
            break
        try:
            resp = client.historical_candles(key, "days", 1, session.isoformat(), session.isoformat())
            if not hasattr(client, "wire_sent"):
                spent += 1
            streak = 0
            failures.pop(key, None)
        except UpstoxRefused:
            break                                       # budget, circuit open or refused path: stop this pass
        except Exception as exc:
            if not hasattr(client, "wire_sent"):
                spent += 1
            kinds[type(exc).__name__] = kinds.get(type(exc).__name__, 0) + 1
            failures[key] = failures.get(key, 0) + 1
            streak += 1
            if failures[key] >= 3:
                tried.add(key)                          # a key failing 3 times is abandoned (coverage shows it)
            if streak >= 20:
                break                                   # systemic (rate limit, outage): resume next pass
            continue
        for c in ((resp.data or {}).get("candles") or []):
            try:
                if datetime.fromisoformat(str(c[0])).date() != session:
                    continue
                o, h, l, cl, v = (float(x) for x in c[1:6])
            except (TypeError, ValueError, IndexError):
                continue
            ident = master[key]
            if (ident.get("series") in ORDINARY_SERIES and _finite_positive(o, h, l, cl) and v > 0
                    and h >= max(o, cl) and l <= min(o, cl)):
                state["bars"][ident["symbol"]] = [ident["series"], o, h, l, cl, v]
        tried.add(key)                                    # only after its bar is recorded (checkpoint consistency)
        if spent % 200 == 0:
            checkpoint()                                  # a power cut loses at most 200 requests of work
    checkpoint()
    if len(tried) < len(master):
        return None
    basis = "OFFICIAL" if CANDLE_CLOSE_IS_OFFICIAL else "LAST_TRADE"
    repaired_at = datetime.now(IST).isoformat(timespec="seconds")   # strict PIT: unknown to any earlier decision
    bars = {s: Bar(s, v[0], v[1], v[2], v[3], v[4], v[5], close_basis=basis, finalized_at=repaired_at)
            for s, v in state["bars"].items()}
    _, prev = previous_day(logs, session)
    decision = validate(session, bars, expected_universe=set(prev), previous_close=prev,
                        ca_symbols=ca_symbols_on(logs, session), source="upstox_candles")
    if not prev:
        decision.reasons.append("NO_PREVIOUS_SESSION_ON_DISK")
        decision.accepted = False
    write_session(logs, session, {s: b for s, b in bars.items() if s not in decision.suspect}, decision)
    work.unlink(missing_ok=True)
    return decision


def _attempts_path(logs: Path) -> Path:
    return vendor_dir(logs) / "attempts.json"


def _may_attempt(logs: Path, session: date, now: datetime) -> bool:
    try:
        rec = json.loads(_attempts_path(logs).read_text(encoding="utf-8")).get(session.isoformat()) or {}
    except (OSError, ValueError):
        rec = {}
    if rec.get("day") == now.date().isoformat() and int(rec.get("n") or 0) >= MAX_ATTEMPTS_PER_DAY:
        return False
    try:
        return now - datetime.fromisoformat(rec["last"]) >= RETRY_SPACING
    except (KeyError, TypeError, ValueError):
        return True


def _note_attempt(logs: Path, session: date, now: datetime, outcome: str) -> None:
    from core.atomic_io import atomic_write_text
    path = _attempts_path(logs)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    rec = data.get(session.isoformat()) or {}
    n = int(rec.get("n") or 0) + 1 if rec.get("day") == now.date().isoformat() else 1
    data[session.isoformat()] = {"day": now.date().isoformat(), "n": n, "last": now.isoformat(), "outcome": outcome[:300]}
    _vendor_root(logs)
    _quarantine_unreadable(path)
    atomic_write_text(path, json.dumps(data, indent=1, sort_keys=True), durable=True)


def run_scheduled(logs: Path, *, now: datetime | None = None, client=None, sessions: Sequence[date] | None = None,
                  next_session_of=None) -> dict[str, Any]:
    """One scheduled pass (market ops DATA_PREPARE). Idempotent; official files always win; never raises.

    For each recent session not yet OFFICIAL or VENDOR_FINAL, oldest first:
      * the latest completed session, evening (after 15:45 IST, before the next session's 09:20): quote snapshot
        -> VENDOR_PROVISIONAL (preliminary rankings only);
      * the latest completed session after 09:20 IST of the next session: prev_close_price -> VENDOR_FINAL;
      * anything older, or a quote path that failed: daily candles (official closes) -> VENDOR_FINAL, bounded.
    Each session is retried at most MAX_ATTEMPTS_PER_DAY times a day, RETRY_SPACING apart."""
    now = now or datetime.now(IST)
    out: dict[str, Any] = {"enabled": vendor_enabled(), "actions": [], "states": {}}
    if not out["enabled"]:
        return out
    if sessions is None or next_session_of is None:
        from research.intelligence.data.nse_calendar import is_session, load_holidays, publication_window
        hols = load_holidays()
        completed = publication_window(now, hols)["completed_session"]
        recent, d = [], completed
        while len(recent) < REPAIR_LOOKBACK_SESSIONS:
            if is_session(d, hols):
                recent.append(d)
            d -= timedelta(days=1)
        sessions = sorted(recent)

        def next_session_of(day: date) -> date:          # noqa: F811
            nxt = day + timedelta(days=1)
            while not is_session(nxt, hols):
                nxt += timedelta(days=1)
            return nxt
    latest = max(sessions)
    for d in sorted(sessions):
        level = session_level(logs, d)
        out["states"][d.isoformat()] = level
        if level in CONFIRMED_LEVELS or not _may_attempt(logs, d, now):
            continue
        nxt = next_session_of(d)
        final_time = datetime.combine(nxt, FINAL_AFTER, IST)
        try:
            if d == latest and level != PROVISIONAL and datetime.combine(d, EVENING_AFTER, IST) <= now < final_time:
                dec = acquire(logs, d, client=client)
                action = "acquire_quotes"
            elif d == latest and level == PROVISIONAL and now >= final_time:
                dec = finalize_session(logs, d, nxt, client=client, now=now)
                action = "finalize_prev_close"
            elif now >= final_time:
                dec = repair_from_candles(logs, d, client=client)
                action = "repair_candles" if dec is not None else "repair_candles_partial"
            else:
                continue
            outcome = "partial" if dec is None else ("accepted " + dec.level if dec.accepted else "rejected " + "; ".join(dec.reasons))
        except Exception as exc:                          # retried on a later pass
            action, outcome = "error", f"{type(exc).__name__}: {exc}"
        try:
            _note_attempt(logs, d, now, outcome)
        except Exception as exc:                          # storage gone: report, never create a fallback
            outcome += f" (attempt not recorded: {type(exc).__name__})"
        out["actions"].append({"session": d.isoformat(), "action": action, "outcome": outcome[:300]})
        out["states"][d.isoformat()] = session_level(logs, d)
    return out


def close_as_of(logs: Path, session: date, symbol: str, as_of: datetime) -> tuple[float | None, str]:
    """Point-in-time close of ``symbol`` for ``session`` as it was knowable at ``as_of`` (owner directive item 7).

    Official archive: its close (basis OFFICIAL). Vendor session: the provisional evening close for any ``as_of``
    before the row was finalized, the official close only from ``finalized_at`` on. Unknown: (None, "MISSING")."""
    stem = session.strftime("%d%m%Y")
    official = logs / "bhav" / f"{stem}.csv"
    path = official if official.is_file() else vendor_day_file(logs, session)
    if path is None:
        return None, "MISSING"
    with path.open(newline="", encoding="latin-1") as fh:
        for row in csv.DictReader(fh, skipinitialspace=True):
            row = {(k or "").strip().upper(): (v or "").strip() for k, v in row.items()}
            if row.get("SYMBOL", "").upper() != symbol.upper():
                continue
            if path == official:
                return float(row["CLOSE_PRICE"]), "OFFICIAL"
            fin = row.get("FINALIZED_AT") or ""
            if row.get("CLOSE_BASIS") == "OFFICIAL" and (not fin or datetime.fromisoformat(fin) <= as_of):
                return float(row["CLOSE_PRICE"]), "OFFICIAL"
            prov = row.get("PROVISIONAL_CLOSE") or ""
            return (float(prov), "PROVISIONAL") if prov else (None, "UNKNOWN_AT_AS_OF")
    return None, "MISSING"


def finalization_due(session: date, now: datetime | None = None, holidays=None) -> bool:
    """True from 09:20 IST of the session after ``session``: Upstox's prev_close_price then names ``session``."""
    if holidays is None:
        from research.intelligence.data.nse_calendar import load_holidays
        holidays = load_holidays()
    from research.intelligence.data.nse_calendar import is_session
    nxt = session + timedelta(days=1)
    while not is_session(nxt, holidays):
        nxt += timedelta(days=1)
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    return now >= datetime.combine(nxt, FINAL_AFTER, IST)
