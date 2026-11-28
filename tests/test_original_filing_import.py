from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from product import pit_warehouse
from research import registry
from scripts.phase_a_original_filing_import import ingest


@pytest.fixture
def filing(monkeypatch):
    with TemporaryDirectory(dir="/tmp") as scratch:
        root = Path(scratch).resolve()
        monkeypatch.setenv("QT_RUNTIME_ROOT", str(root))
        monkeypatch.setattr(registry, "_DB_PATH", root / "experiments.sqlite")
        artifacts = root / "artifacts"
        artifacts.mkdir()
        payload = b"%PDF-1.4\nfixture"
        (artifacts / "result.pdf").write_bytes(payload)
        manifest = root / "receipt.json"
        row = {
            "url": "https://archives.nseindia.com/corporate/result.pdf",
            "filename": "result.pdf", "kind": "QUARTERLY_RESULT", "symbol": "TEST",
            "document_date": "2025-02-01", "period_start": "2024-10-01", "period_end": "2024-12-31",
            "basis": "Consolidated", "page": 1, "currency_unit": "INR_million", "sha256": sha256(payload).hexdigest(),
            "facts": {"revenue": 123, "pbt": 80, "pat": 50, "tax_expense": 30, "basic_eps": 2.50},
        }
        manifest.write_text(json.dumps([row]))
        yield root, manifest, row


@pytest.mark.parametrize(("unit", "expected"), [("INR_million", 12.3), ("INR_crore", 123)])
def test_stores_values_but_never_grants_asof_visibility(filing, unit, expected):
    root, manifest, row = filing
    row["currency_unit"] = unit
    manifest.write_text(json.dumps([row]))
    first = ingest(manifest)
    second = ingest(manifest)
    assert first["files"][0]["evidence_id"] == second["files"][0]["evidence_id"]
    db = root / "logs/product/pit_warehouse.db"
    records = pit_warehouse.get_evidence_raw("TEST", path=db)
    assert len(records) == 1
    assert records[0]["extracted"]["facts"]["revenue"] == expected
    assert records[0]["extracted"]["facts"]["basic_eps"] == 2.50
    assert records[0]["available_from"] == ""
    assert pit_warehouse.get_evidence("TEST", as_of="2025-10-31", path=db) == []
    row["facts"]["revenue"] = 124
    manifest.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="immutable warehouse"):
        ingest(manifest)


def test_refuses_invalid_profit_or_hash_before_warehouse_writes(filing):
    root, manifest, row = filing
    row["facts"]["pat"] = 80
    manifest.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="reconciliation"):
        ingest(manifest)
    row["sha256"] = "unverified"
    manifest.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="digest"):
        ingest(manifest)
    assert not (root / "logs/product/pit_warehouse.db").exists()
