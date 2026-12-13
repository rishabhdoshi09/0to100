"""Resumable acquisition for a frozen liquid-equity cohort in scratch PIT."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from data import egress_guard as _egress_guard  # noqa: E402,F401  importing data installs the source-registry guard
from core.atomic_io import atomic_write_text
from core.live_volume import on_live_volume
from core.runtime_paths import runtime_root
from product import pit_warehouse as warehouse, pit_xbrl
from product.learning_observations import writer_lock
from research.autonomy import economic_readiness as readiness, outcome_discovery as scope

COHORT_DATE = "2024-02-21"
QUARTERS = tuple(f"{year}-{day}" for year in (2023, 2024) for day in ("03-31", "06-30", "09-30", "12-31"))
LISTING = "https://www.nseindia.com/api/corporates-financial-results"
ACCEPTED_HOSTS = {"archives.nseindia.com", "nsearchives.nseindia.com"}
MAX_ARTIFACT = 1024 * 1024
MAX_PER_SYMBOL = 16
MAX_BATCH = 8
BATCH_SECONDS = 90
MAX_CACHED_BYTES = 128 * 1024**2


def frozen_cohort(base, frontier):
    base, frontier = (scope._isolated_checkpoint(path) for path in (base, frontier))
    if any(path.stat().st_size > 64 * 1024**2 for path in (base, frontier)):
        raise ValueError("Unbounded Gauntlet checkpoint")
    paths = (base, frontier)
    identities = [scope._identity(path) for path in paths]
    base_sha, frontier_sha = [scope._digest(path, stamp) for path, stamp in zip(paths, identities)]
    with closing(sqlite3.connect(base.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        _, end, _, _, binding = json.loads(db.execute("SELECT spec FROM geometry_config").fetchone()[0])
    sessions = binding["sessions"]
    if (end != scope.END or sessions[-1] != end or not binding["exploratory"]
            or sessions != sorted(set(sessions)) or COHORT_DATE not in sessions):
        raise ValueError("Gauntlet input includes unverified or reserved scope")
    with closing(sqlite3.connect(frontier.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        spec, report = db.execute("SELECT spec,report FROM frontier_binding WHERE id=1").fetchone()
        if json.loads(spec)[0] != base_sha or not report:
            raise ValueError("Incomplete or mismatched frontier checkpoint")
        names = [name for (name,) in db.execute(
            "SELECT symbol FROM frontier_observations WHERE day=?", (COHORT_DATE,))]
    if [scope._identity(path) for path in paths] != identities:
        raise ValueError("Gauntlet inputs changed during cohort extraction")
    # Fixed hash order samples eligible names without conditioning on forward
    # outcomes or the availability of filings. The upstream universe is scoped.
    ranked = sorted(names, key=lambda name: hashlib.sha256(f"{COHORT_DATE}:{name}".encode()).digest())
    if len(ranked) < 64:
        raise ValueError("Insufficient historical eligibility roster")
    return {"date": COHORT_DATE, "base_sha256": base_sha, "frontier_sha256": frontier_sha,
            "eligible_universe": len(ranked), "symbols": ranked[:64], "quarters": list(QUARTERS)}, binding


def _source_day(value):
    return datetime.strptime(value, "%d-%b-%Y").date().isoformat()


def _listing_entries(rows, symbol, sessions, special):
    if not isinstance(rows, list) or len(rows) > 300:
        raise ValueError("Unexpected or unbounded exchange listing")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Unexpected exchange listing row")
        if (row.get("symbol") != symbol or str(row.get("consolidated")).casefold() != "consolidated"
                or str(row.get("cumulative")).casefold().replace("-", "") != "noncumulative"
                or str(row.get("period")).casefold() != "quarterly"):
            continue
        url = urlsplit(row.get("xbrl") or "")
        if (url.scheme != "https" or url.netloc not in ACCEPTED_HOSTS
                or not re.fullmatch(r"/corporate/xbrl/[A-Za-z0-9_.-]+\.xml", url.path)
                or url.query or url.fragment):
            continue
        try:
            period = _source_day(row["toDate"])
            public = datetime.strptime(row["broadCastDate"], "%d-%b-%Y %H:%M:%S").replace(tzinfo=readiness.IST)
            if period not in QUARTERS or not period < public.date().isoformat() < scope.END:
                continue
        except (KeyError, TypeError, ValueError):
            # A filing date, exchange receipt, or board approval cannot replace
            # the published broadcast field.
            continue
        entry = readiness._daily_entry(public.date().isoformat(), sessions, special, {
            "disseminated_at": public.isoformat(), "availability_class": "EXACT_PUBLIC_TIMESTAMP",
        })
        yield period, url.geturl(), entry


def _qualified(xml, symbol, period):
    if b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
        raise ValueError("Unexpected XBRL document type")
    source = xml.decode("utf-8-sig")
    root = ET.fromstring(source)
    if pit_xbrl._local(root.tag) != "xbrl":
        raise ValueError("Expected native XBRL instance")
    tags = [(pit_xbrl._local(node.tag), node) for node in root.iter()]
    symbols = {(node.text or "").strip() for tag, node in tags if tag == "Symbol"}
    if symbols != {symbol}:
        raise ValueError("Issuer identity not corroborated in original instance")
    contexts = [node for tag, node in tags if tag == "context" and node.get("id") == "OneD"]
    if len(contexts) != 1 or any(pit_xbrl._local(el.tag) in {"segment", "scenario"} for el in contexts[0].iter()):
        raise ValueError("Unverified undimensioned quarter context")
    dates = {pit_xbrl._local(el.tag): (el.text or "") for el in contexts[0].iter()}
    start, end = (date.fromisoformat(dates[key]) for key in ("startDate", "endDate"))
    if not 80 <= (end-start).days <= 100 or end.isoformat() != period:
        raise ValueError("Instance context is not the listed quarter")
    inr = [node for tag, node in tags if tag == "unit" and node.get("id") == "INR"]
    if len(inr) != 1 or [el.text for el in inr[0]] != ["iso4217:INR"]:
        raise ValueError("Explicit INR currency unit required")
    revenue = [node for tag, node in tags if tag == "RevenueFromOperations" and node.get("contextRef") == "OneD"]
    if len(revenue) != 1 or revenue[0].get("unitRef") != "INR":
        raise ValueError("Quarterly revenue is absent, duplicated or has unknown units")
    result = pit_xbrl.parse_xbrl(source)
    value = result["facts"].get("revenue")
    if (not result["nature"].casefold().startswith("consolidated")
            or result["source_tags"].get("revenue") != "RevenueFromOperations"
            or value is None or not math.isfinite(value) or value <= 0):
        raise ValueError("Consolidated quarterly revenue failed validation")
    return {"revenue_crore": value, "period_start": start.isoformat()}


class SourceBlocked(Exception):
    pass


class ArtifactUnavailable(Exception):
    pass


def _fetch(session, url, size):
    time.sleep(0.35)
    deadline = time.monotonic() + 15
    with session.get(url, timeout=(5, 8), stream=True, allow_redirects=False) as response:
        if response.status_code in {401, 403, 429}:
            raise SourceBlocked(f"HTTP {response.status_code}")
        if response.status_code in {404, 410}:
            raise ArtifactUnavailable(f"HTTP {response.status_code}")
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if time.monotonic() > deadline:
                raise SourceBlocked("response exceeded acquisition time limit")
            if len(data) > size:
                raise ValueError("Source payload exceeds byte limit")
        return bytes(data)


def run(base, frontier, *, batch=MAX_BATCH, session=None, retry_source=False):
    import requests

    if not 1 <= batch <= MAX_BATCH:
        raise ValueError("Batch must be between one and eight issuers")
    cohort, binding = frozen_cohort(base, frontier)
    root = runtime_root().resolve()
    state, db = root / "financial-cohort.json", root / "financial-pit.db"
    lock, artifacts = root / "financial-cohort", root / "financial-artifacts"
    targets = (state, db, artifacts, root / "financial-cohort.lock",
               *(root / ("financial-pit.db" + s) for s in ("-wal", "-shm", "-journal")))
    if any(path.is_symlink() or path.resolve().parent != root or on_live_volume(path)
           or path.resolve() in {base.resolve(), frontier.resolve()} for path in targets):
        raise ValueError("Acquisition paths must stay in isolated scratch")
    with writer_lock(lock), (requests.Session() if session is None else closing(session)) as http:
        report = json.loads(state.read_bytes()) if state.exists() else {"cohort": cohort, "attempts": {}}
        if report["cohort"] != cohort:
            raise ValueError("Cannot change an existing acquisition cohort")
        def save():
            atomic_write_text(state, json.dumps(report, indent=2, allow_nan=False), durable=True)

        save()  # freeze the denominator before the first network call
        if report.get("source_blocked") and not retry_source:
            return report
        report.pop("source_blocked", None)
        artifacts.mkdir(exist_ok=True)
        remaining_bytes = MAX_CACHED_BYTES - sum(path.stat().st_size for path in artifacts.iterdir())
        deadline = time.monotonic() + BATCH_SECONDS
        pending = [name for name in cohort["symbols"] if not report["attempts"].get(name, {}).get("complete")]
        sessions = binding["sessions"][:-1]
        special = readiness.documented_special_sessions(binding["calendar_manifest"])
        for symbol in pending[:batch]:
            started = time.monotonic()
            if started >= deadline or remaining_bytes < MAX_ARTIFACT:
                break
            attempt = report["attempts"].setdefault(symbol, {"filings": [], "seconds": 0})
            details = attempt["filings"]
            metadata_url = LISTING + "?" + urlencode({
                "index": "equities", "period": "Quarterly", "symbol": symbol,
                "from_date": "01-01-2023", "to_date": "31-03-2025",
            })
            try:
                metadata_sha = attempt.get("metadata_sha256")
                if metadata_sha:
                    if not re.fullmatch(r"[0-9a-f]{64}", metadata_sha):
                        raise ValueError("Invalid exchange listing cache identity")
                    cache = artifacts / (metadata_sha + ".json")
                    if cache.is_symlink() or cache.stat().st_size > MAX_ARTIFACT:
                        raise ValueError("Unsafe exchange listing cache")
                    payload = cache.read_bytes()
                    if hashlib.sha256(payload).hexdigest() != metadata_sha:
                        raise ValueError("Exchange listing changed after checkpoint")
                else:
                    payload = _fetch(http, metadata_url, MAX_ARTIFACT)
                    remaining_bytes -= len(payload)
                    metadata_sha = _save_artifact(artifacts, payload, ".json")
                    attempt["metadata_sha256"] = metadata_sha
                    save()
                rows = json.loads(payload)
                if isinstance(rows, dict):
                    rows = rows.get("data")
                entries = list(_listing_entries(rows, symbol, sessions, special))
                bindings = {}
                for period, url, entry in entries:
                    bindings.setdefault(url, set()).add((period, entry["disseminated_at"]))
                unique = {}
                for period, url, entry in entries:
                    if len(bindings[url]) == 1:
                        unique[url] = (period, url, entry)
                attempt["ambiguous_attachment_urls"] = len(bindings) - len(unique)
                ordered = sorted(unique.values(), key=lambda item: (item[0], item[2]["disseminated_at"], item[1]))
                for period, url, entry in ordered[:MAX_PER_SYMBOL]:
                    if any(item["url"] == url for item in details):
                        continue
                    if time.monotonic() >= deadline or remaining_bytes < MAX_ARTIFACT:
                        break
                    item = _ingest(http, artifacts, db, symbol, period, url, entry,
                                   metadata_url, metadata_sha)
                    details.append(item)
                    remaining_bytes -= item.get("bytes", 0)
                    save()
                else:
                    attempt["complete"] = True
                attempt["attachments_omitted_by_cap"] = max(0, len(ordered) - MAX_PER_SYMBOL)
            except (SourceBlocked, ArtifactUnavailable, requests.RequestException, ValueError) as exc:
                report["source_blocked"] = f"{type(exc).__name__}: {exc}"[:240]
            attempt["seconds"] += round(time.monotonic() - started, 3)
            save()
            if report.get("source_blocked"):
                break
        return report


def _save_artifact(directory, raw, suffix):
    from core.atomic_io import atomic_write_bytes

    digest = hashlib.sha256(raw).hexdigest()
    path = directory / (digest + suffix)
    if path.is_symlink() or (path.exists() and (path.stat().st_size != len(raw)
                            or hashlib.sha256(path.read_bytes()).hexdigest() != digest)):
        raise ValueError("Cached artifact changed")
    if not path.exists():
        atomic_write_bytes(path, raw)
    return digest


def _ingest(http, artifacts, db, symbol, period, url, entry, metadata_url, metadata_sha):
    try:
        raw = _fetch(http, url, MAX_ARTIFACT)
    except ArtifactUnavailable as exc:
        return {"period_end": period, "url": url, "quarantined": str(exc)}
    digest = _save_artifact(artifacts, raw, ".xml")
    path = artifacts / (digest + ".xml")
    archive = warehouse.persist_artifact({
        "symbol": symbol, "source_url": url, "content_sha": digest, "local_path": str(path),
        "bytes": len(raw), "document_type": "XBRL", "parser_version": pit_xbrl.PARSER_VERSION,
    }, path=db)
    result = {"period_end": period, "url": url, "artifact_sha256": digest, "bytes": len(raw)}
    try:
        facts = _qualified(raw, symbol, period)
    except (ValueError, KeyError, ET.ParseError) as exc:
        return {**result, "quarantined": str(exc)[:160]}
    if not entry["earliest_actionable_daily_session"]:
        return {**result, "quarantined": entry["exclusion"]}
    listing_entry = entry["earliest_actionable_daily_session"]
    # A current listing confirms its own clock, but does not corroborate that
    # the currently served bytes were the version available at that clock.
    exclusion = ("PRE_COHORT_COMPARATIVE_ONLY" if listing_entry <= COHORT_DATE
                 else "HISTORICAL_ATTACHMENT_VERSION_UNVERIFIED")
    # Bulk research never acquires general warehouse or forward-paper authority.
    row = warehouse.persist({
        "symbol": symbol, "period_start": facts["period_start"], "period_end": period,
        "evidence_type": warehouse.DOC_QUARTERLY_RESULT, "source_url": url,
        "source_identity": f"bulk_xbrl:{digest}:{entry['disseminated_at']}",
        "raw_artifact_id": archive["artifact_id"], "parser_version": pit_xbrl.PARSER_VERSION,
        "pit_status": "PIT_UNVERIFIED", "reason_code": exclusion,
        "extracted": {**facts, "availability_class": "UNVERIFIED", "basis": "Consolidated",
                      "listing_broadcast_at": entry["disseminated_at"], "listing_daily_entry": listing_entry,
                      "metadata_url": metadata_url,
                      "metadata_sha256": metadata_sha, "historical_research_only": True},
    }, path=db)
    return {**result, "evidence_id": row["evidence_id"], "quarantined": exclusion}


if __name__ == "__main__":
    from data import egress_guard

    egress_guard.install()   # names nse_web (UNRESOLVED; D2): the registry decides before any request (13 Dec)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("frontier", type=Path)
    parser.add_argument("--batch", type=int, default=MAX_BATCH)
    parser.add_argument("--retry-source", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.frontier, batch=args.batch, retry_source=args.retry_source), indent=2, allow_nan=False))
