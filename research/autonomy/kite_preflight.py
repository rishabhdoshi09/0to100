"""One-shot, quote-only Kite market-data preflight with a sanitized verdict.

    python -m research.autonomy.kite_preflight [--env /Users/apple/0to100/.env] [--dry-clock]

Why: the 29 Nov preflight returned HTTP 403 and the cause was recorded as
unknown.  Kite answers 403 for BOTH an expired session (``TokenException``) and
a missing market-data entitlement (``PermissionException``).  Access tokens
expire at 06:00 IST the day after login, and that request ran ~42 h after the
last ``.env`` write, so the session was already dead by the clock.

This tool (1) proves expiry from the clock without spending a request, and
(2) otherwise sends exactly one GET to the fixed quote endpoint through
``QuoteOnlyKite`` (no order surface) and reports the documented exception
class, HTTP status and exchange-timestamp freshness.  It never prints, logs or
persists the API key, access token, response message or account data.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
SESSION_ROLLOVER = time(6, 0)   # Kite access tokens are invalidated at 06:00 IST
PROBE_SYMBOLS = ("RELIANCE", "TCS")

REMEDY = {
    "TOKEN_EXPIRED_BY_CLOCK": "Run the normal owner login (venv/bin/python main.py login), then re-run "
                              "this preflight the same day before 06:00 IST tomorrow.",
    "SESSION_REJECTED": "Kite rejected the session (TokenException). Log in again with the normal flow; "
                        "if a fresh login still fails, regenerate the session for this API key.",
    "ENTITLEMENT_MISSING": "Session is valid but the app lacks market-data permission (PermissionException). "
                           "Check the Kite Connect plan for this API key includes quotes; see the support "
                           "request draft in docs/takeover/.",
    "QUOTES_OK": "Quote access and same-session exchange timestamps verified.",
    "QUOTES_STALE": "Quotes returned but exchange timestamps are not from the current session "
                    "(expected outside market hours).",
    "TRANSPORT_FAILED": "Network/transport failure; no broker verdict. Retry only after connectivity changes.",
    "OTHER_REJECTION": "Kite rejected the request for another documented reason; see error_type.",
}


def _read_env(path: Path) -> dict:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in {"KITE_API_KEY", "KITE_ACCESS_TOKEN"}:
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def last_rollover(now: datetime) -> datetime:
    """The most recent 06:00 IST at or before ``now``."""
    local = now.astimezone(IST)
    roll = datetime.combine(local.date(), SESSION_ROLLOVER, tzinfo=IST)
    return roll if local >= roll else roll - timedelta(days=1)


def token_expired_by_clock(token_written_at: datetime, now: datetime) -> bool:
    """True when the token was written before the latest 06:00 IST rollover."""
    return token_written_at < last_rollover(now)


def classify(status: int | None, error_type: str | None) -> str:
    if status is None:
        return "TRANSPORT_FAILED"
    if error_type == "TokenException":
        return "SESSION_REJECTED"
    if error_type == "PermissionException":
        return "ENTITLEMENT_MISSING"
    return "OTHER_REJECTION"


def run(env_path: Path, *, now: datetime | None = None, client_factory=None, dry_clock=False) -> dict:
    now = now or datetime.now(IST)
    written = datetime.fromtimestamp(env_path.stat().st_mtime, tz=IST)
    report = {"checked_at": now.isoformat(), "credential_file_written_at": written.isoformat(),
              "last_session_rollover": last_rollover(now).isoformat(), "requests_sent": 0}
    if token_expired_by_clock(written, now):
        report["verdict"] = "TOKEN_EXPIRED_BY_CLOCK"
    elif dry_clock:
        report["verdict"] = "CLOCK_OK_NOT_PROBED"
    else:
        from research.autonomy.prospective_collection import QuoteOnlyKite, QuotePreflightError
        creds = _read_env(env_path)
        factory = client_factory or QuoteOnlyKite
        client = factory(creds.get("KITE_API_KEY", ""), creds.get("KITE_ACCESS_TOKEN", ""))
        report["requests_sent"] = 1
        try:
            data = client.get_quote(list(PROBE_SYMBOLS))
        except QuotePreflightError as exc:
            report.update(status=exc.status, error_type=exc.error_type,
                          verdict=classify(exc.status, exc.error_type))
        else:
            received = datetime.now(IST)
            stamps = {}
            for sym in PROBE_SYMBOLS:
                packet = data.get(f"NSE:{sym}") if isinstance(data, dict) else None
                raw = packet.get("timestamp") if isinstance(packet, dict) else None
                try:
                    stamp = datetime.fromisoformat(str(raw)).replace(tzinfo=IST)
                except ValueError:
                    stamp = None
                stamps[sym] = None if stamp is None else round((received - stamp).total_seconds(), 1)
            report["exchange_timestamp_age_s"] = stamps
            fresh = all(v is not None and 0 <= v <= 30 for v in stamps.values())
            report["verdict"] = "QUOTES_OK" if fresh else "QUOTES_STALE"
    report["remedy"] = REMEDY.get(report["verdict"], "")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=os.environ.get("QT_ENV_FILE", "/Users/apple/0to100/.env"))
    ap.add_argument("--dry-clock", action="store_true", help="never send a request")
    a = ap.parse_args(argv)
    report = run(Path(a.env), dry_clock=a.dry_clock)
    print(json.dumps(report, indent=1))
    return 0 if report["verdict"] in {"QUOTES_OK", "QUOTES_STALE", "CLOCK_OK_NOT_PROBED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
