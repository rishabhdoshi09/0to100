"""Opt-in research ledger adapter. No scheduler or broker is started here."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from core.atomic_io import atomic_write_text
from core.live_volume import on_live_volume
from product import challenger_shadow as shadow
from product.learning_observations import writer_lock
from research.intelligence.data import nse_calendar as calendar

HORIZONS = (1, 5, 10, 20, 60)
MAX_NAMES = 600
MAX_BYTES = 512 * 1024
SOURCE = "PROSPECTIVE_RESEARCH_FIXTURE"


def _encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _scratch(root, name):
    root = Path(root).resolve(strict=True)
    temp = Path("/tmp").resolve()
    if (root == temp or not root.is_relative_to(temp) or on_live_volume(root)
            or os.statvfs(root).f_flag & os.ST_RDONLY):
        raise ValueError("A dedicated writable scratch root under /tmp is required")
    path = root / name
    related = [path.with_name(path.name + suffix) for suffix in ("", "-wal", "-journal", "-shm", ".lock")]
    if any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1)) for p in related):
        raise ValueError("Unsafe scratch ledger path")
    return path


def _stamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("Source timestamp must carry an offset")
    return parsed


def freeze(root, *, scan, candidates, market, ohlcv, holidays, now, spec_sha256, cost_bps=32, commit_clock=None):
    """Exercise the complete roster freeze with the existing shadow transaction.

    The upstream adapter must independently audit that roster for completeness.
    Unmeasured predictions remain in the denominator. This entry point accepts
    fixture clocks and cannot establish genuine prospective evidence.
    """
    path = _scratch(root, "prospective-research.sqlite")
    if now.utcoffset() is None or not re.fullmatch(r"[0-9a-f]{64}", spec_sha256):
        raise ValueError("A timezone-aware clock and frozen specification hash are required")
    gate = shadow.prospective_gate(scan, now=now, holidays=holidays)
    if not gate["ok"]:
        return gate
    if type(cost_bps) is not int or not 0 <= cost_bps <= 1000:
        raise ValueError("Invalid frozen costs")
    manifest_hash = hashlib.sha256(_encoded(calendar.load_manifest())).hexdigest()
    day = gate["session"]
    known = _stamp(gate["scan_completed_at"])
    ids = [row["symbol"] for row in candidates]
    if (not 0 < len(ids) <= MAX_NAMES or len(set(ids)) != len(ids)
            or any(not re.fullmatch(r"[A-Z0-9&._-]{1,30}", symbol) for symbol in ids)):
        raise ValueError("Invalid prospective roster")
    if {row["symbol"] for row in scan["records"]} - set(ids):
        raise ValueError("Scan contains candidates outside the roster")
    for row in (*candidates, market):
        stamp = _stamp(row["as_of"])
        if (row["source"] != "KITE" or stamp.astimezone(shadow.IST).date().isoformat() != day
                or not stamp <= known <= now):
            raise ValueError("Incoherent point-in-time Kite provenance")
    for row in candidates:
        if (type(row["eligible"]) is not bool or row["decision"] not in {"SELECTED", "REJECTED", "UNMEASURED"}
                or (row["decision"] == "SELECTED" and not row["eligible"])):
            raise ValueError("Candidate needs a consistent eligibility decision")
        for key in ("baseline", "experimental"):
            estimates = row[key]
            if (not isinstance(estimates, dict) or set(estimates) - {str(h) for h in HORIZONS}
                    or any(type(v) not in {float, int} or not math.isfinite(v)
                           for v in estimates.values())):
                raise ValueError("Horizon forecasts must be finite or absent")
    frozen = {"source": SOURCE, "spec_sha256": spec_sha256, "candidate_snapshot": candidates,
              "market_snapshot": market, "horizons": HORIZONS, "cost_bps": cost_bps,
              "calendar_sha256": manifest_hash, "promotion_eligible": False}
    if len(_encoded(frozen)) > MAX_BYTES:
        raise ValueError("Prospective snapshot exceeds resource limit")
    rows, exclusions, _ = shadow.build_predictions(day, scan["records"], ohlcv)
    model = shadow.model_version(scan, HORIZONS[-1])
    header = {"session": day, "status": shadow.FROZEN, "reason": SOURCE,
              "frozen_at": now.isoformat(), "entry_deadline": gate["entry_deadline"],
              "scan_id": gate["scan_id"], "scan_completed_at": gate["scan_completed_at"],
              "model_version": model, "candidates": len(ids), "exclusions": exclusions,
              "universe": frozen}
    header["payload_sha256"] = shadow._payload_sha(day, model, gate["scan_id"], rows, frozen)
    def admit(pending, latest):
        written_at = commit_clock() if commit_clock is not None else now
        if (written_at.utcoffset() is None or written_at < now
                or written_at >= _stamp(gate["entry_deadline"]) - shadow.FREEZE_MARGIN):
            return "ENTRY_DEADLINE_PASSED_AT_WRITE"
        if latest is not None and day < latest:
            return "RETROSPECTIVE_FREEZE_REFUSED"
        pending["frozen_at"] = written_at.isoformat()
        return ""

    return {"status": shadow._write(path, header, rows, admission=admit), "session": day,
            "candidates": len(ids), "ranked": len(rows), "promotion_eligible": False}


def mature(root, *, session, horizon, published_through, calendar_manifest, holidays,
           archives, verified_hashes, actions_sha256, cost_bps):
    """Mature one frozen cohort from Gauntlet-validated, continuity-safe frames."""
    path = _scratch(root, "prospective-research.sqlite")
    first = date.fromisoformat(session)
    if horizon not in HORIZONS or not (0 <= cost_bps <= 1000):
        raise ValueError("Invalid horizon or costs")
    if not re.fullmatch(r"[0-9a-f]{64}", actions_sha256):
        raise ValueError("Historical reconciliation receipt required")
    if not 1 <= (published_through-first).days <= 180:
        raise ValueError("Bound maturation to the next 180 calendar days")
    special = calendar.documented_special_sessions(calendar_manifest)
    covered = calendar.covered_years(holidays, calendar_manifest)
    window = []
    for elapsed in range(1, (published_through-first).days+1):
        day = first + timedelta(days=elapsed)
        if day.year not in covered:
            return {"status": "CALENDAR_PENDING"}
        if calendar.is_session(day, holidays) or day.isoformat() in special:
            window.append(day)
        if len(window) == horizon:
            break
    if len(window) != horizon:
        return {"status": "PENDING"}
    headers, preds = shadow.load_ledger(path)
    header = next((r for r in headers if r["session"] == session), None)
    if not header or shadow._admissible(header, preds.get(session, []), holidays):
        return {"status": "NO_ADMISSIBLE_FREEZE"}
    frozen = json.loads(header["universe"])
    if frozen.get("source") != SOURCE:
        raise ValueError("Expected an isolated research freeze")
    calendar_sha = hashlib.sha256(_encoded(calendar_manifest)).hexdigest()
    if calendar_sha != frozen["calendar_sha256"]:
        return {"status": "CALENDAR_GENERATION_MISMATCH"}
    if cost_bps != frozen["cost_bps"]:
        raise ValueError("Maturation costs differ from the frozen costs")
    cohort = [r for r in frozen["candidate_snapshot"] if r["eligible"]]
    packets = []
    for day in (first, *window):
        text = day.isoformat()
        raw = archives.get(text)
        if raw is None or verified_hashes.get(text) is None:
            return {"status": "ARCHIVE_PENDING", "date": text}
        if len(raw) > 3 * 1024**2 or hashlib.sha256(raw).hexdigest() != verified_hashes[text]:
            raise ValueError("Historical archive does not match its verified receipt")
        packets.append((day, raw))
    from data.corporate_actions import load_events_with_digest
    action_path = _scratch(root, "research-actions.json")
    if not action_path.is_file() or action_path.stat().st_size > 4 * 1024**2:
        return {"status": "ACTION_LEDGER_PENDING"}
    actions, actual_actions_sha256 = load_events_with_digest(action_path)
    if actions_sha256 != actual_actions_sha256:
        raise ValueError("Corporate-action ledger does not match its verified receipt")
    from gauntlet.validator import scoped_equity_frames
    frames, integrity = scoped_equity_frames(packets, [r["symbol"] for r in cohort], actions)
    if integrity["market_wide_excluded_sessions"]:
        return {"status": "ARCHIVE_INVALID", "dates": integrity["market_wide_excluded_sessions"]}
    archive_sha256 = hashlib.sha256(_encoded({
        "actions": actions_sha256, "archives": {d.isoformat(): verified_hashes[d.isoformat()] for d, _ in packets},
    })).hexdigest()
    unsupported = window[0].isoformat() in special
    rows = []
    for record in cohort:
        raw = shadow.session_outcomes(session, [record], frames.get, window)["complete"] if not unsupported else []
        gross = raw[0][1] if raw else None
        net = gross-cost_bps/10000 if gross is not None else None
        rows.append({"symbol": record["symbol"], "decision": record["decision"],
                     "status": "SIMULATED" if raw else ("SPECIAL_ENTRY_UNMEASURED" if unsupported else "PATH_UNRESOLVED"),
                     "gross": gross, "net": net,
                     "live_entry_availability": "UNMEASURED"})
    complete = [r["net"] for r in rows if r["net"] is not None]
    # Suppress relative statistics unless the fixed eligible cross-section has
    # complete outcomes. An available-case basket would hide unresolved names.
    basket = sum(complete)/len(complete) if complete and len(complete) == len(rows) else None
    for row, record in zip(rows, cohort):
        row["basket_relative_net"] = row["net"]-basket if basket is not None else None
        if row["basket_relative_net"] is not None:
            row["squared_errors"] = {
                model: (row["basket_relative_net"]-record[model][str(horizon)])**2
                for model in ("baseline", "experimental") if str(horizon) in record[model]}
    result = {"status": "MATURED", "source": "FIXTURE_COUNTERFACTUAL", "promotion_eligible": False,
              "session": session, "horizon": horizon, "window": [d.isoformat() for d in window],
              "freeze_sha256": header["payload_sha256"], "archive_sha256": archive_sha256,
              "calendar_sha256": calendar_sha,
              "cost_bps_round_trip": cost_bps, "basket_net": basket, "rows": rows}
    dest = _scratch(root, f"outcomes-{first.isoformat()}-{horizon}.json")
    lock = _scratch(root, f"evidence-{session}")
    with writer_lock(lock):
        opening = _scratch(root, f"opening-{session}.json")
        if opening.exists():
            if opening.stat().st_size > MAX_BYTES:
                raise ValueError("Opening receipt exceeds resource limit")
            raw_opening = opening.read_bytes()
            recorded = json.loads(raw_opening)
            if (recorded.get("source") != "OPENING_QUOTE_FIXTURE_ONLY"
                    or recorded.get("freeze_sha256") != header["payload_sha256"]
                    or recorded.get("opening_session") != window[0].isoformat()
                    or set(recorded.get("quotes", {})) != {r["symbol"] for r in cohort}):
                raise ValueError("Opening receipt does not belong to this freeze")
            result["opening_receipt_sha256"] = hashlib.sha256(raw_opening).hexdigest()
        payload = _encoded(result)
        if dest.exists() and dest.read_bytes() != payload:
            raise ValueError("Matured research receipt already exists with different evidence")
        if not dest.exists():
            atomic_write_text(dest, payload.decode(), durable=True)
    return result


def opening_roster(ordinary_equities, instruments, *, session, previous_session):
    """Join a dated verified eligibility receipt to the current Kite master.

    Upstream official equity classification is required independently of Kite
    EQ types. Missing Kite identities remain in the eligible denominator.
    """
    if not previous_session < session:
        raise ValueError("Liquidity data must predate the opening session")
    tickers = {}
    for instrument in instruments:
        if (instrument.get("exchange"), instrument.get("segment"), instrument.get("instrument_type")) != (
                "NSE", "NSE", "EQ"):
            continue
        symbol = instrument["tradingsymbol"]
        token = instrument["instrument_token"]
        if symbol in tickers or type(token) is not int or token <= 0:
            raise ValueError("Ambiguous Kite instrument identity")
        tickers[symbol] = token
    roster = {}
    for row in ordinary_equities:
        symbol = row["symbol"]
        if (symbol in roster or not re.fullmatch(r"[A-Z0-9&._-]{1,30}", symbol)
                or not re.fullmatch(r"IN[A-Z0-9]{10}", row["isin"])
                or row["identity_date"] != session.isoformat()
                or row["liquidity_as_of"] != previous_session.isoformat()
                or not math.isfinite(row["mean_turnover_20"])
                or row["mean_turnover_20"] < 100_000_000):
            raise ValueError("Invalid or ambiguous point-in-time equity eligibility receipt")
        roster[symbol] = {"isin": row["isin"], "instrument_token": tickers.get(symbol),
                          "mean_turnover_20": row["mean_turnover_20"]}
    if not 0 < len(roster) <= MAX_NAMES:
        raise ValueError("Opening roster exceeds the operating envelope")
    tokens = [row["instrument_token"] for row in roster.values() if row["instrument_token"] is not None]
    if len(tokens) != len(set(tokens)):
        raise ValueError("Kite token is shared by multiple eligible symbols")
    return roster


def _packet_timestamp(value):
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    # Kite full-quote exchange timestamps are expressed in exchange local time.
    return stamp.replace(tzinfo=shadow.IST) if stamp.utcoffset() is None else stamp.astimezone(shadow.IST)


def _quote_observation(symbol, expected, payload, received, opens, cutoff):
    result = {"symbol": symbol, **expected, "received_at": received.isoformat(),
              "entry": "UNMEASURED", "status": "QUOTE_MISSING"}
    if expected["instrument_token"] is None:
        return {**result, "status": "IDENTITY_UNMAPPED"}
    if payload is None:
        return result
    if not isinstance(payload, dict):
        return {**result, "status": "INVALID_QUOTE_PACKET"}
    token = payload.get("instrument_token")
    if type(token) is not int or token != expected["instrument_token"]:
        return {**result, "status": "IDENTITY_MISMATCH"}
    stamp = _packet_timestamp(payload.get("timestamp"))
    if (stamp is None or not opens <= stamp <= received <= cutoff
            or received-stamp > timedelta(seconds=30)):
        return {**result, "status": "QUOTE_OUTSIDE_WINDOW"}
    asks = []
    depth = payload.get("depth")
    levels = depth.get("sell", []) if isinstance(depth, dict) else []
    if not isinstance(levels, list):
        return {**result, "status": "INVALID_DEPTH_PACKET"}
    for item in levels[:5]:
        if not isinstance(item, dict):
            continue
        price, quantity = item.get("price"), item.get("quantity")
        if (type(price) in {int, float} and math.isfinite(price) and price > 0
                and type(quantity) is int and quantity > 0):
            asks.append({"price": price, "quantity": quantity})
    asks.sort(key=lambda row: row["price"])
    return {**result, "status": "OBSERVED" if asks else "NO_DISPLAYED_ASK",
            "as_of": stamp.isoformat(), "asks": asks}


def collect_opening_quotes(client, roster, *, session, holidays, manifest):
    """Read opening depth through Kite's quote endpoint only; no order interface."""
    from datetime import time
    from time import sleep

    from kiteconnect.exceptions import KiteException
    from requests import RequestException

    if (session.year not in calendar.covered_years(holidays, manifest)
            or session.isoformat() in calendar.documented_special_sessions(manifest)
            or not calendar.is_session(session, holidays)):
        raise ValueError("An independently verified regular NSE session is required")
    if not 0 < len(roster) <= MAX_NAMES:
        raise ValueError("Opening roster exceeds the operating envelope")
    tokens = []
    for symbol, item in roster.items():
        if not re.fullmatch(r"[A-Z0-9&._-]{1,30}", symbol):
            raise ValueError("Opening collector only accepts bare NSE symbols")
        token = item["instrument_token"]
        if token is not None:
            if type(token) is not int or token <= 0:
                raise ValueError("Invalid opening token")
            tokens.append(token)
    if len(tokens) != len(set(tokens)):
        raise ValueError("Ambiguous opening token")
    opens = datetime.combine(session, time(9, 15), tzinfo=shadow.IST)
    cutoff = opens + timedelta(minutes=5)
    if not opens <= datetime.now(shadow.IST) <= cutoff:
        raise ValueError("Opening quote window is closed")
    rows = {}
    symbols = sorted(roster)
    for offset in range(0, len(symbols), 100):
        batch = symbols[offset:offset+100]
        mapped = [s for s in batch if roster[s]["instrument_token"] is not None]
        now = datetime.now(shadow.IST)
        error = ""
        packets = {}
        if mapped and now <= cutoff:
            try:
                packets = client.get_quote(mapped, exchange="NSE")
            except (KiteException, RequestException, TimeoutError, QuotePreflightError):
                error = "QUOTE_BATCH_ERROR"
            if not isinstance(packets, dict):
                error, packets = "INVALID_QUOTE_BATCH", {}
        received = datetime.now(shadow.IST)
        for symbol in batch:
            row = _quote_observation(symbol, roster[symbol], packets.get(f"NSE:{symbol}"),
                                     received, opens, cutoff)
            if symbol in mapped:
                if now > cutoff:
                    row["status"] = "QUOTE_WINDOW_ELAPSED"
                elif error:
                    row["status"] = error
            rows[symbol] = row
        if offset+100 < len(symbols) and received <= cutoff:
            sleep(1)
    return rows


def persist_opening_fixture(root, *, session, quotes, holidays, manifest):
    """Bind a disposable opening receipt to its prior freeze and exact roster."""
    path = _scratch(root, "prospective-research.sqlite")
    first = date.fromisoformat(session)
    headers, preds = shadow.load_ledger(path)
    header = next((row for row in headers if row["session"] == session), None)
    if header is None or shadow._admissible(header, preds.get(session, []), holidays):
        raise ValueError("An admissible prior freeze is required")
    frozen = json.loads(header["universe"])
    generation = hashlib.sha256(_encoded(manifest)).hexdigest()
    if frozen.get("source") != SOURCE or frozen["calendar_sha256"] != generation:
        raise ValueError("Opening evidence must use the frozen calendar generation")
    covered = calendar.covered_years(holidays, manifest)
    specials = calendar.documented_special_sessions(manifest)
    opening_session = first
    for _ in range(10):
        opening_session += timedelta(days=1)
        if opening_session.year not in covered:
            raise ValueError("Unverified opening session calendar")
        if opening_session.isoformat() in specials:
            raise ValueError("Special session opening remains unmeasured")
        if calendar.is_session(opening_session, holidays):
            break
    else:
        raise ValueError("Opening session unavailable")
    cohort = {row["symbol"] for row in frozen["candidate_snapshot"] if row["eligible"]}
    if set(quotes) != cohort:
        raise ValueError("Opening quote evidence differs from the eligible denominator")
    from datetime import time

    opened = datetime.combine(opening_session, time(9, 15), tzinfo=shadow.IST)
    closes = opened + timedelta(minutes=5)
    statuses = {"OBSERVED", "NO_DISPLAYED_ASK", "QUOTE_MISSING", "IDENTITY_UNMAPPED",
                "IDENTITY_MISMATCH", "INVALID_QUOTE_PACKET", "QUOTE_OUTSIDE_WINDOW",
                "INVALID_DEPTH_PACKET", "QUOTE_WINDOW_ELAPSED", "QUOTE_BATCH_ERROR", "INVALID_QUOTE_BATCH"}
    for symbol, quote in quotes.items():
        status = quote["status"]
        asks = quote.get("asks", [])
        if (status not in statuses or not isinstance(asks, list) or len(asks) > 5
                or bool(asks) != (status == "OBSERVED")
                or any(not isinstance(a, dict) or type(a.get("price")) not in {int, float}
                       or not math.isfinite(a["price"]) or a["price"] <= 0
                       or type(a.get("quantity")) is not int or a["quantity"] <= 0 for a in asks)):
            raise ValueError("Invalid opening evidence status or displayed depth")
        received = _stamp(quote["received_at"])
        if (quote["symbol"] != symbol or received < opened
                or received.astimezone(shadow.IST).date() != opening_session or quote["entry"] != "UNMEASURED"):
            raise ValueError("Invalid opening evidence identity, clock or entry status")
        if quote["status"] in {"OBSERVED", "NO_DISPLAYED_ASK"}:
            stamped = _stamp(quote["as_of"])
            if not opened <= stamped <= received <= closes or received-stamped > timedelta(seconds=30):
                raise ValueError("Opening quote was not available inside the expected window")
    result = {"source": "OPENING_QUOTE_FIXTURE_ONLY", "session": session,
              "opening_session": opening_session.isoformat(),
              "freeze_sha256": header["payload_sha256"],
              "calendar_sha256": generation, "promotion_eligible": False,
              "quotes": quotes}
    dest = _scratch(root, f"opening-{session}.json")
    data = _encoded(result)
    if len(data) > MAX_BYTES:
        raise ValueError("Opening receipt exceeds resource limit")
    lock = _scratch(root, f"evidence-{session}")
    with writer_lock(lock):
        if dest.exists():
            if dest.read_bytes() != data:
                raise ValueError("Opening receipt already exists with different evidence")
        else:
            if any(_scratch(root, f"outcomes-{session}-{horizon}.json").exists()
                   for horizon in HORIZONS):
                raise ValueError("Opening receipt arrived after outcome maturation")
            atomic_write_text(dest, data.decode(), durable=True)
    return result


def run_fixture_maturation(root, *, session, **validated_inputs):
    """Run one bounded leased maturity cycle without the production supervisor."""
    from research.autonomy import job_store as jobs

    session = date.fromisoformat(session).isoformat()
    headers, _ = shadow.load_ledger(_scratch(root, "prospective-research.sqlite"))
    if [row["session"] for row in headers] != [session]:
        raise ValueError("Maturation exercise requires a disposable single-session ledger")
    path = _scratch(root, "prospective-fixture-jobs.sqlite")
    lock = _scratch(root, "prospective-fixture-worker")
    with writer_lock(lock):
        store = jobs.JobStore(path)
        try:
            store.unblock_dependency("fixture-publication")
            for horizon in HORIZONS:
                store.enqueue("FIXTURE_MATURATION", idempotency_key=f"{session}:{horizon}")
            report = {}
            # A tick considers at most one full set of horizons.
            for _ in HORIZONS:
                job = store.lease_due("prospective-fixture", lease_seconds=300)
                if not job:
                    break
                if job.job_type != "FIXTURE_MATURATION":
                    store.release_unstarted(job.job_id, "prospective-fixture")
                    raise ValueError("Unexpected job in research-only queue")
                raw_session, raw_horizon = job.idempotency_key.split(":")
                try:
                    result = mature(root, session=raw_session, horizon=int(raw_horizon), **validated_inputs)
                except OSError as exc:
                    result = {"status": "IO_RETRY", "errno": exc.errno}
                except ValueError:
                    result = {"status": "INVALID_MATURATION_EVIDENCE"}
                status = result["status"]
                report[job.idempotency_key] = status
                if status == "MATURED":
                    store.complete(job.job_id, jobs.SUCCEEDED,
                                   output_snapshot_id=hashlib.sha256(_encoded(result)).hexdigest())
                elif status in {"PENDING", "ARCHIVE_PENDING", "ACTION_LEDGER_PENDING", "IO_RETRY", "CALENDAR_PENDING"}:
                    store.block(job.job_id, dependency="fixture-publication",
                                reason=status, dependency_version=validated_inputs["published_through"].isoformat())
                else:
                    store.complete(job.job_id, jobs.PERMANENT_FAILED, error_code=status)
            return report
        finally:
            store.close()


class QuotePreflightError(ValueError):
    """Sanitized failure from the restricted quote transport.

    ``error_type`` is Kite's documented exception class when the broker sent
    one (allowlisted below), never its free-text message or any credential.
    """

    def __init__(self, message, *, status=None, error_type=None):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


# Kite Connect v3 documented exception classes. 403 is shared by an expired or
# invalid session (TokenException) and a missing plan entitlement
# (PermissionException), so the class is the only reliable discriminator.
KITE_ERROR_TYPES = frozenset({
    "TokenException", "PermissionException", "UserException", "OrderException", "InputException",
    "MarginException", "HoldingException", "NetworkException", "DataException", "GeneralException",
})


def _kite_error_type(response):
    try:
        body = response.json()
    except Exception:
        return None
    value = body.get("error_type") if isinstance(body, dict) else None
    return value if value in KITE_ERROR_TYPES else None


class QuoteOnlyKite:
    """Isolated preflight transport with a fixed GET allowlist and no SDK mutations."""

    def __init__(self, api_key, access_token):
        if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value)
               for value in (api_key, access_token)):
            raise ValueError("Isolated Kite credentials are required in valid token format")
        self._authorization = f"token {api_key}:{access_token}"

    def get_quote(self, symbols, *, exchange="NSE"):
        import requests

        if (exchange != "NSE" or not 1 <= len(symbols) <= 100 or len(set(symbols)) != len(symbols)
                or any(not re.fullmatch(r"[A-Z0-9&._-]{1,30}", symbol) for symbol in symbols)):
            raise ValueError("Quote preflight requires up to 100 distinct bare NSE symbols")
        try:
            with requests.Session() as client:
                client.trust_env = False
                with client.get(
                    "https://api.kite.trade/quote",
                    params=[("i", "NSE:" + symbol) for symbol in symbols],
                    headers={"X-Kite-Version": "3", "Authorization": self._authorization},
                    timeout=(5, 8), allow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        kind = _kite_error_type(response)
                        raise QuotePreflightError(
                            f"Kite quote preflight failed with HTTP {response.status_code}"
                            + (f" ({kind})" if kind else ""),
                            status=response.status_code, error_type=kind)
                    body = response.json()
        except requests.RequestException:
            raise QuotePreflightError("Kite quote transport failed") from None
        if not isinstance(body, dict) or body.get("status") != "success" or not isinstance(body.get("data"), dict):
            raise QuotePreflightError("Invalid Kite quote response")
        return body["data"]
