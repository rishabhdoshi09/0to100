"""NSE CM trading-holiday list for a year from Upstox (a permitted source), as a CANDIDATE for the calendar manifest.

    PYTHONPATH=. python -m research.calendar_vendor probe 2027 --out <dir>

Why: data/nse_holidays.json and data/nse_calendar_manifest.json cover 2026 only, and nse_web is refused. Every outcome
window that touches 2027 is unverifiable (research.intelligence.data.nse_calendar.forward_sessions -> None), so
settlements from mid-December stay PENDING. Upstox publishes NSE holidays through /v2/market/holidays; its 2026 list
equals the NSE manifest exactly (16/16 weekday trading holidays, checked 25 Dec 2026).

``probe`` never edits the manifest. It writes ``candidate_<year>.json`` with the weekday holiday list, its count and
sha256 in the manifest's own format, the 2026 parity proof, and status ``CANDIDATE_VENDOR_UPSTOX``. Promotion to
VERIFIED_COMPLETE is a separate, deliberate change (owner decision or a cross-check against NSE's own circular).
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SENTINELS = ("01-26", "08-15", "10-02")          # national holidays that close NSE whenever they fall on a weekday


def _closes_nse(item: dict) -> bool:
    if str(item.get("holiday_type") or "") != "TRADING_HOLIDAY":
        return False
    closed = item.get("closed_exchanges") or []
    return any((c.get("exchange") if isinstance(c, dict) else c) == "NSE" for c in closed)


def _rows(resp) -> list:
    d = getattr(resp, "data", resp)
    rows = d.get("data") if isinstance(d, dict) else d
    return [r for r in (rows or []) if isinstance(r, dict)]


def weekday_holidays_for(client, year: int) -> tuple[list[str], dict]:
    """(sorted weekday NSE trading holidays, diagnostics) by querying every weekday of ``year``."""
    found, special, calls = [], [], 0
    d = date(year, 1, 1)
    while d.year == year:
        if d.weekday() < 5:
            calls += 1
            for item in _rows(client.holidays(d.isoformat())):
                if str(item.get("date"))[:10] != d.isoformat():
                    continue
                if _closes_nse(item):
                    found.append(d.isoformat())
                elif str(item.get("holiday_type")) == "SPECIAL_TIMING":
                    special.append(f"{d.isoformat()} {item.get('description') or ''}".strip())
        d += timedelta(days=1)
    return sorted(set(found)), {"calls": calls, "special_timing": special}


def published(client, year: int) -> bool:
    for md in SENTINELS:
        day = date.fromisoformat(f"{year}-{md}")
        if day.weekday() < 5:
            return any(_closes_nse(i) for i in _rows(client.holidays(day.isoformat())))
    return False


def parity_2026(client) -> dict:
    from research.intelligence.data import nse_calendar as C
    vendor = sorted({str(i.get("date"))[:10] for i in _rows(client.holidays()) if _closes_nse(i)
                     and str(i.get("date")).startswith("2026") and date.fromisoformat(str(i["date"])[:10]).weekday() < 5})
    count, digest = C.weekday_holiday_digest(vendor, 2026)
    entry = C.load_manifest().get("years", {}).get("2026", {})
    return {"vendor_count": count, "vendor_sha256": digest, "manifest_count": entry.get("weekday_holidays"),
            "manifest_sha256": entry.get("weekday_holidays_sha256"),
            "equal": count == entry.get("weekday_holidays") and digest == entry.get("weekday_holidays_sha256")}


def probe(year: int, out: Path, client=None) -> dict:
    from research.intelligence.data import nse_calendar as C
    if client is None:
        from data.upstox_client import UpstoxClient
        client = UpstoxClient()
    now = datetime.now(timezone.utc).isoformat()
    res = {"year": year, "checked_utc": now, "source": "upstox /v2/market/holidays", "parity_2026": parity_2026(client)}
    if not published(client, year):
        res["status"] = "NOT_PUBLISHED"
    else:
        days, diag = weekday_holidays_for(client, year)
        count, digest = C.weekday_holiday_digest(days, year)
        res.update(status="CANDIDATE_VENDOR_UPSTOX", weekday_holidays=days, diagnostics=diag,
                   manifest_entry={"status": "CANDIDATE_VENDOR_UPSTOX", "source": "https://api.upstox.com/v2/market/holidays",
                                   "retrieved_at": now, "weekday_holidays": count, "weekday_holidays_sha256": digest,
                                   "special_session_markers": diag["special_timing"],
                                   "note": "Upstox-published NSE CM trading holidays; promote only after an NSE circular cross-check or owner decision"})
        if not res["parity_2026"]["equal"]:
            res["status"] = "CANDIDATE_REJECTED_NO_2026_PARITY"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"candidate_{year}.json"
    from core.atomic_io import atomic_write_text
    atomic_write_text(f, json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("year", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = probe(a.year, Path(a.out))
    print(json.dumps({k: r.get(k) for k in ("year", "status", "parity_2026")} | {"n": len(r.get("weekday_holidays") or [])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
