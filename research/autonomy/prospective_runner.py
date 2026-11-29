"""Run the isolated prospective lifecycle on disposable, synthetic inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

from core.atomic_io import atomic_write_text
from research.autonomy import prospective_collection as collection
from research.intelligence.data import nse_calendar as calendar

SESSION = date(2026, 1, 12)
SYMBOLS = {"SIMAAA": "SELECTED", "SIMBBB": "REJECTED", "SIMCCC": "UNMEASURED"}
COLUMNS = "SYMBOL,SERIES,DATE1,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,TTL_TRD_QNTY,PREV_CLOSE\n"


def _hash(payload):
    return hashlib.sha256(payload).hexdigest()


def _report(root):
    headers, preds = collection.shadow.load_ledger(collection._scratch(root, "prospective-research.sqlite"))
    if not headers:
        return {"source": "LIFECYCLE_FIXTURE_ONLY", "status": "EMPTY", "promotion_eligible": False}
    if len(headers) != 1 or headers[0]["session"] != SESSION.isoformat():
        raise ValueError("The fixture runner owns exactly one synthetic session")
    header = headers[0]
    session = header["session"]
    holidays = set(json.loads((Path(__file__).resolve().parents[2] / "data/nse_holidays.json").read_text()))
    frozen = json.loads(header["universe"])
    if (collection.shadow._admissible(header, preds.get(session, []), holidays)
            or frozen.get("source") != collection.SOURCE or frozen.get("promotion_eligible") is not False
            or {r["symbol"] for r in frozen["candidate_snapshot"] if r["eligible"]} != set(SYMBOLS)):
        raise ValueError("Fixture freeze failed integrity verification")
    job_path = collection._scratch(root, "prospective-fixture-jobs.sqlite")
    acknowledged = {}
    if job_path.is_file():
        with closing(sqlite3.connect(job_path.as_uri()+"?mode=ro", uri=True)) as db:
            acknowledged = dict(db.execute(
                "SELECT idempotency_key,output_snapshot_id FROM jobs WHERE status='SUCCEEDED'"))
    opening = collection._scratch(root, f"opening-{session}.json")
    opening_bytes = opening.read_bytes() if opening.is_file() else None
    opening_content = json.loads(opening_bytes) if opening_bytes else {}
    if opening_bytes is not None and (
            opening_content.get("source") != "OPENING_QUOTE_FIXTURE_ONLY"
            or opening_content.get("promotion_eligible") is not False
            or opening_content.get("freeze_sha256") != header["payload_sha256"]
            or set(opening_content.get("quotes", {})) != set(SYMBOLS)):
        raise ValueError("Opening fixture failed integrity verification")
    evidence = {}
    for h in collection.HORIZONS:
        path = collection._scratch(root, f"outcomes-{session}-{h}.json")
        expected = acknowledged.get(f"{session}:{h}")
        if expected is None:
            continue
        if not path.is_file():
            raise ValueError("Acknowledged maturity receipt is missing")
        raw = path.read_bytes()
        if _hash(raw) != expected:
            raise ValueError("Maturity bytes differ from acknowledged job")
        row = json.loads(raw)
        if (row.get("source") != "FIXTURE_COUNTERFACTUAL" or row.get("promotion_eligible") is not False
                or row.get("freeze_sha256") != header["payload_sha256"] or row.get("horizon") != h):
            raise ValueError("Matured fixture is not bound to this run")
        if not opening_bytes or row.get("opening_receipt_sha256") != _hash(opening_bytes):
            raise ValueError("Matured fixture is missing its opening receipt")
        if len(row["rows"]) != len(SYMBOLS) or {r["symbol"] for r in row["rows"]} != set(SYMBOLS):
            raise ValueError("Matured fixture lost an eligible candidate")
        evidence[str(h)] = {
            "sha256": _hash(raw),
            "resolved": sum(r["net"] is not None for r in row["rows"]),
            "learning_inputs": [
                {"observation_id": _hash(f"{expected}:{r['symbol']}".encode()),
                 "model_version": header["model_version"], "source": row["source"],
                 "matured_session": row["window"][-1], "authority": "FIXTURE_DIAGNOSTICS_ONLY",
                 "observed_entry": r["live_entry_availability"],
                 "symbol": r["symbol"], "decision": r["decision"], "net": r["net"],
                 "basket_relative_net": r["basket_relative_net"], "squared_errors": r.get("squared_errors", {})}
                for r in row["rows"] if r["net"] is not None
            ],
        }
    return {"source": "LIFECYCLE_FIXTURE_ONLY", "status": "COMPLETE" if len(evidence) == 5 else "PENDING",
            "session": session, "matured": evidence, "promotion_eligible": False, "affects_selection": False,
            "learning_assessment": {"candidate_model": None, "execution_evidence": "UNMEASURED",
                                    "research_dependency": "VERIFIED_ENTRY_OUTCOMES"},
            "opening_states": {name: row["status"] for name,row in opening_content.get("quotes", {}).items()}}


def run(root):
    from core.runtime_paths import REPO_ROOT

    holidays = set(json.loads((REPO_ROOT / "data/nse_holidays.json").read_text()))
    manifest = calendar.load_manifest()
    special = calendar.documented_special_sessions(manifest)
    days = [SESSION + timedelta(days=i) for i in range(120)]
    days = [d for d in days if calendar.is_session(d, holidays) or d.isoformat() in special][:61]
    if len(days) != 61 or days[0] != SESSION or days[1].isoformat() in special:
        raise ValueError("Unexpected fixture calendar")
    session = SESSION.isoformat()
    stamp = f"{session}T16:00:00+05:30"
    scan = {"records": [], "as_of_session": session, "provenance": {
        "scan_id": "prospective-lifecycle-fixture-v1", "scan_completed_at": stamp, "data_current": True,
    }}
    roster = [{"symbol": symbol, "isin": f"INE000A0100{i}", "identity_date": days[1].isoformat(),
               "liquidity_as_of": session, "mean_turnover_20": 100_000_000}
              for i, symbol in enumerate(SYMBOLS, 1)]
    instruments = [{"tradingsymbol": symbol, "instrument_token": i,
                    "exchange": "NSE", "segment": "NSE", "instrument_type": "EQ"}
                   for i, symbol in enumerate(SYMBOLS, 1)]
    identities = collection.opening_roster(roster, instruments, session=days[1], previous_session=SESSION)
    decision = [{"symbol": symbol, "source": "KITE", "as_of": stamp, "eligible": True, "decision": label,
                 "baseline": dict.fromkeys(map(str, collection.HORIZONS), 0.),
                 "experimental": {}, "fixture": True}
                for symbol, label in SYMBOLS.items()]
    result = collection.freeze(root, scan=scan, candidates=decision,
                               market={"source": "KITE", "as_of": stamp, "fixture": True},
                               ohlcv=lambda _: None, holidays=holidays, now=datetime.fromisoformat(stamp),
                               spec_sha256=_hash(b"prospective-lifecycle-fixture-v1"))
    if result.get("status") not in {True, "already_recorded"}:
        raise ValueError(f"Fixture freeze rejected: {result.get('status', result.get('reason'))}")
    opens = datetime.fromisoformat(f"{days[1]}T09:15:00+05:30")
    packets = {}
    for symbol, identity in identities.items():
        raw = {"instrument_token": identity["instrument_token"], "timestamp": opens.isoformat(),
               "depth": {"sell": [{"price": 100, "quantity": 20}]}} if symbol == "SIMAAA" else None
        packets[symbol] = collection._quote_observation(symbol, identity, raw, opens, opens, opens+timedelta(minutes=5))
    collection.persist_opening_fixture(root, session=session, quotes=packets, holidays=holidays, manifest=manifest)
    path = collection._scratch(root, "research-actions.json")
    if not path.exists():
        atomic_write_text(path, "[]")
    archives = {}
    for i, day in enumerate(days):
        values = []
        for j, symbol in enumerate(SYMBOLS, 1):
            op = 100 + j*max(0, i-1)
            close = 100 + j*i
            values.append(f"{symbol},EQ,{day:%d-%b-%Y},{op},{close+1},{op-1},{close},1000,{op}\n")
        archives[day.isoformat()] = (COLUMNS+"".join(values)).encode()
    collection.run_fixture_maturation(root, session=session, published_through=days[-1],
                                      calendar_manifest=manifest, holidays=holidays, archives=archives,
                                      verified_hashes={day: _hash(raw) for day, raw in archives.items()},
                                      actions_sha256=_hash(b"[]"), cost_bps=32)
    return _report(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "status", "model-fixture"))
    parser.add_argument("--root", required=True, type=Path, help="Dedicated existing scratch directory under /tmp")
    parser.add_argument("--regime", choices=("persistent", "reversing", "noisy", "contradictory"), default="persistent")
    args = parser.parse_args(argv)
    if args.mode == "model-fixture":
        from research.autonomy.prospective_model_fixture import run_model_fixture

        print(json.dumps(run_model_fixture(args.root, args.regime), sort_keys=True, allow_nan=False))
        return 0
    result = run(args.root) if args.mode == "run" else _report(args.root)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
