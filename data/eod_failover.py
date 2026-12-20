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


def finalize(bars: Mapping[str, Bar], full_quotes_next: Mapping[str, Mapping[str, Any]],
             master: Mapping[str, Mapping[str, str]], session: date, next_session: date) -> tuple[dict[str, Bar], int]:
    """Replace each provisional close with the exchange's official close (next session's ``prev_close_price``).

    A quote counts only if its live bar is dated ``next_session`` (so its previous close names ``session``).
    Returns (bars, number finalized); names without an official close keep close_basis LAST_TRADE."""
    out = {s: Bar(**asdict(b)) for s, b in bars.items()}
    done = 0
    for key, item in full_quotes_next.items():
        ident = master.get(key)
        if not ident or ident["symbol"] not in out:
            continue
        live = (item or {}).get("live_ohlc") or {}
        if _ist_date(live.get("ts")) != next_session:
            continue
        try:
            official = float(item["prev_close_price"])
        except (TypeError, ValueError, KeyError):
            continue
        if not _finite_positive(official):
            continue
        b = out[ident["symbol"]]
        b.close, b.close_basis = official, "OFFICIAL"
        b.high, b.low = max(b.high, official), min(b.low, official)
        done += 1
    return out, done


def vendor_dir(logs: Path) -> Path:
    return logs / "bhav_vendor"


def write_session(logs: Path, session: date, bars: Mapping[str, Bar], decision: Decision) -> Path | None:
    """Write an ACCEPTED session in the bhavcopy column layout (delivery empty) plus its provenance sidecar.

    Always records the decision; writes the day file only when accepted. Never writes to logs/bhav."""
    from core.atomic_io import atomic_write_text
    root = vendor_dir(logs)
    root.mkdir(parents=True, exist_ok=True)
    stem = session.strftime("%d%m%Y")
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
    w.writerow(BHAV_FIELDS)
    day = session.strftime("%d-%b-%Y")
    for sym in sorted(bars):
        b = bars[sym]
        w.writerow([b.symbol, b.series, day, "", f"{b.open:.2f}", f"{b.high:.2f}", f"{b.low:.2f}", "",
                    f"{b.close:.2f}", "", f"{b.volume:.0f}", "", "", "", ""])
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
            bars[row["SYMBOL"]] = Bar(row["SYMBOL"], row["SERIES"], float(row["OPEN_PRICE"]), float(row["HIGH_PRICE"]),
                                      float(row["LOW_PRICE"]), float(row["CLOSE_PRICE"]), float(row["TTL_TRD_QNTY"]))
    from data.upstox_client import UpstoxClient
    client = client or UpstoxClient()
    master = _upstox_master(client)
    wanted = [k for k, v in master.items() if v["symbol"] in bars]
    final, _ = finalize(bars, _quotes(client, wanted, "quotes"), master, session, next_session)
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
