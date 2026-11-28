"""Admit a reviewed, hash-pinned batch of original historical PDFs into scratch PIT."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from core.atomic_io import atomic_write_text
from core.runtime_paths import logs_path, runtime_root
from product import pit_warehouse as warehouse
from product.learning_observations import writer_lock
from research.autonomy import outcome_discovery as scope

VERSION = "original_pdf_transcription.v1"
MAX_FILES, FILE_LIMIT, TOTAL_LIMIT = 16, 8 * 1024**2, 64 * 1024**2
HOSTS = {"archives.nseindia.com", "nsearchives.nseindia.com", "www.bseindia.com",
         "www.basf.com", "www.infosys.com", "www.niftyindices.com"}
TO_CRORE = {"INR_million": 0.1, "INR_crore": 1.0}
FIELDS = {"revenue", "pat", "pbt", "tax_expense", "pbt_before_exceptional", "basic_eps",
          "other_income", "finance_costs", "bs_total_debt", "cash_flow_operating"}


def _facts(item):
    facts = item["facts"]
    required = {"revenue", "pat", "pbt", "tax_expense", "basic_eps"}
    start, end = (date.fromisoformat(item[k]) for k in ("period_start", "period_end"))
    scale = TO_CRORE.get(item["currency_unit"])
    if (item["basis"] not in {"Consolidated", "Standalone"} or not 80 <= (end-start).days <= 100
            or type(item["page"]) is not int or item["page"] < 1 or scale is None
            or not required <= facts.keys() <= FIELDS or any(type(v) not in {int, float} or not math.isfinite(v)
                                                           for v in facts.values())
            or facts["revenue"] <= 0 or abs(facts["pbt"]-facts["tax_expense"]-facts["pat"]) > 0.21):
        raise ValueError("Unverified quarter, units, or profit reconciliation")
    return {k: v if k == "basic_eps" else round(v * scale, 6) for k, v in facts.items()}


def _extraction(item, facts):
    return {
        "facts": facts, "numbers_parsed": True, "nature": item["basis"],
        "rounding": "crores", "reporting_period": "Quarterly", "page": item["page"],
        "document_date": item["document_date"], "historical_identity": item.get("identity"),
        "comparison_notes": item.get("notes"), "public_dissemination": None,
        "earliest_actionable_session": None,
    }


def ingest(manifest: Path):
    manifest = scope._isolated_checkpoint(manifest)
    if manifest.stat().st_size > 64_000:
        raise ValueError("Unbounded acquisition manifest")
    root = runtime_root().resolve()
    output = logs_path("economic-acquisition.json")
    db_path = logs_path("product/pit_warehouse.db")
    lock = logs_path("original-filing-import")
    write_paths = [output, db_path, lock.with_suffix(".lock"),
                   *(db_path.with_name(db_path.name+s) for s in ("-wal", "-journal", "-shm"))]
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) or p.resolve() == manifest for p in write_paths):
        raise ValueError("Acquisition output aliases input or escapes scratch storage")
    raw_manifest = manifest.read_bytes()
    batch = json.loads(raw_manifest)
    if not isinstance(batch, list) or not 0 < len(batch) <= MAX_FILES:
        raise ValueError("Unbounded original-filing batch")
    verified = []
    used = 0
    for raw_item in batch:
        item = dict(raw_item)
        item["symbol"] = str(item["symbol"]).strip().upper()
        item["document_date"] = date.fromisoformat(item["document_date"]).isoformat()
        if not item["symbol"]:
            raise ValueError("Missing historical filing symbol")
        if "facts" in item:
            if item["kind"] != warehouse.DOC_QUARTERLY_RESULT:
                raise ValueError("Quarterly facts require a quarterly artifact")
            for field in ("period_start", "period_end"):
                item[field] = date.fromisoformat(item[field]).isoformat()
        url = urlsplit(item["url"])
        if url.scheme != "https" or url.netloc not in HOSTS:
            raise ValueError("Unauthorized original filing source")
        if not date.fromisoformat(item["document_date"]) < date.fromisoformat(scope.END):
            raise ValueError("Reserved period original filing")
        filename = item["filename"]
        if Path(filename).name != filename:
            raise ValueError("Original filename escapes the receipt directory")
        path = root / "artifacts" / filename
        if path.is_symlink() or not path.resolve().is_relative_to(root) or path.resolve() in map(Path.resolve, write_paths):
            raise ValueError("Original artifact escapes scratch")
        identity = scope._identity(path)
        size = identity[-1]
        used += size
        if size > FILE_LIMIT or used > TOTAL_LIMIT:
            raise ValueError("Original filing exceeds acquisition budget")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != size or not raw.startswith(b"%PDF-") or digest != item["sha256"]:
            raise ValueError(f"Original filing digest or format mismatch: {filename}")
        facts = _facts(item) if "facts" in item else None
        if facts is not None and not date.fromisoformat(item["period_end"]) < date.fromisoformat(item["document_date"]):
            raise ValueError("Document predates its reported quarter")
        verified.append((item, path, size, digest, facts, identity))

    with writer_lock(lock):
        results, quarter_keys = [], set()
        seen = {}
        if any(scope._digest(path, identity) != digest for _, path, _, digest, _, identity in verified):
            raise ValueError("Original filing changed before import")
        for item, _, _, digest, facts, _ in verified:
            if facts is not None:
                identity = f"original_pdf:{digest}:{item['basis']}"
                key = (item["symbol"], identity)
                complete = (item["period_start"], item["period_end"], item["url"], _extraction(item, facts))
                previous = seen.setdefault(key, complete)
                if previous != complete:
                    raise ValueError("Conflicting transcriptions of one original artifact and basis")
                for record in warehouse.get_evidence_raw(item["symbol"], path=db_path):
                    if record["source_identity"] == identity:
                        stored = (record["period_start"], record["period_end"], record["source_url"], record["extracted"])
                        if stored != complete:
                            raise ValueError("Transcription conflicts with an immutable warehouse row")

        # Prefer the single verified transcription for an issuer and artifact.
        # Alternate exchange copies retain their own artifact provenance only.
        for item, path, size, digest, facts, _ in verified:
            artifact = warehouse.persist_artifact({
                "symbol": item["symbol"], "source_url": item["url"], "content_sha": digest,
                "local_path": str(path), "bytes": size, "document_type": item["kind"],
                "parser_version": VERSION,
            }, path=db_path)
            evidence = None
            if facts is not None:
                key = (item["symbol"], item["period_end"], item["basis"])
                quarter_keys.add(key)
                evidence = warehouse.persist({
                    "symbol": item["symbol"], "period_start": item["period_start"], "period_end": item["period_end"],
                    "evidence_type": warehouse.DOC_QUARTERLY_RESULT,
                    "source": "Original public filing PDF", "source_url": item["url"],
                    "source_identity": f"original_pdf:{digest}:{item['basis']}",
                    "raw_artifact_id": artifact["artifact_id"], "parser_version": VERSION,
                    "pit_status": "PIT_UNVERIFIED", "reason_code": "EXACT_ARTIFACT_DISSEMINATION_UNVERIFIED",
                    "extracted": _extraction(item, facts),
                }, path=db_path)
            results.append({"filename": path.name, "sha256": digest, "source_url": item["url"],
                            "kind": item["kind"], "artifact_id": artifact["artifact_id"],
                            "evidence_id": evidence["evidence_id"] if evidence else None,
                            "facts_in_crore_except_eps": facts, "notes": item.get("notes")})
        result = {
            "status": "BLOCKED_ON_ARTIFACT_DISSEMINATION_AND_CONTROLS", "predictive_looks_used": 0,
            "acquisition_budget": {"max_files": MAX_FILES, "max_bytes_per_file": FILE_LIMIT,
                                   "max_batch_bytes": TOTAL_LIMIT, "network_retries": 0},
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
            "downloaded_files": len(verified), "distinct_original_payloads": len({r[3] for r in verified}),
            "issuer_quarters_with_validated_transcriptions": len(quarter_keys),
            "transcribed_issuers": len({s for s, _, _ in quarter_keys}),
            "verified_artifact_dissemination": 0, "promotion_eligible": False,
            "dependencies": {
                "earnings": {"next": "MATCH_EXACT_ATTACHMENT_TO_PUBLIC_EXCHANGE_CLOCK",
                             "resume_when": "Then verify comparable periods and matched controls before preregistration."},
                "events": {"next": "ACQUIRE_DATED_ATTACHMENT_LINKED_ANNOUNCEMENTS",
                           "resume_when": "A verified event inventory supports non-event controls."},
                "membership": {"next": "ACQUIRE_DATED_COMPLETE_BASELINE_AND_CHANGE_NOTICES",
                               "resume_when": "Resolve historical identity and sector coverage for all controls."},
                "earlier_prices": {"next": "REUSE_2021_2022_ARCHIVE_AUDITS_FOR_DATED_EVENTS",
                                   "resume_when": "Original period-matched filings and verified calendars are available."},
                "economic_returns": {"next": "VERIFY_ENTITLEMENT_DATES_AND_REALIZED_CONSIDERATION",
                                     "resume_when": "Cash or new share basis can be reconciled without inventing proceeds."},
            },
            "files": results,
        }
        atomic_write_text(output, json.dumps(result, indent=2, sort_keys=True)+"\n", durable=True)
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(ingest(parser.parse_args().manifest), allow_nan=False))
