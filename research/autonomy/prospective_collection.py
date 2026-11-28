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
    with writer_lock(dest):
        payload = _encoded(result)
        if dest.exists() and dest.read_bytes() != payload:
            raise ValueError("Matured research receipt already exists with different evidence")
        if not dest.exists():
            atomic_write_text(dest, payload.decode(), durable=True)
    return result
