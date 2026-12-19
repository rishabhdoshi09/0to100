"""Shared credit ledger and private transfer. Synthetic fixtures only: no key, no network, no market data."""
import gzip
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from data import credit_ledger as CL
from data import private_transfer as PT

REPO = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)


def _row(path, params, credits, sha="a" * 64, at="2026-12-10T05:00:00+00:00", **extra):
    return dict({"at": at, "path": path, "params": params, "status": 200, "bytes": 10, "sha256": sha, "credits": credits,
                 "credits_basis": "header", "headers": {"X-Dalalos-Credits-Charged": str(credits)}}, **extra)


def _mac_root(tmp_path, rows, name="dalalos-forward-delivery"):
    root = tmp_path / "mac" / "QuantTermResearch"
    (root / name / "raw").mkdir(parents=True)
    (root / name / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


def _export_from_mac(tmp_path, root):
    home = tmp_path / "home"
    (home / "Desktop").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOME=str(home), QT_DALALOS_LEDGER_ROOT=str(root))
    out = subprocess.run([sys.executable, str(REPO / "scripts" / "export_dalalos_ledgers.py")], env=env, capture_output=True, text=True)
    return out, home / "Desktop" / "dalalos_request_ledgers.tar.gz"


def test_the_approved_mac_export_imports_and_blocks_duplicates_and_respects_budgets(tmp_path):
    rows = [_row("/quotes", {"symbols": "TCS,INFY"}, 3, sha="b" * 64),
            _row("/prices", {"symbol": "TCS", "api_key": "isk_SECRETSECRETSECRET1234"}, 2, sha="c" * 64, Authorization="Bearer zzz"),
            _row("/custom", {"oddparam": "x"}, 5, sha="d" * 64)]
    out, tar = _export_from_mac(tmp_path, _mac_root(tmp_path, rows))
    assert out.returncode == 0, out.stderr
    text = b"".join(tarfile.open(tar).extractfile(m).read() for m in tarfile.open(tar).getmembers()).decode()
    assert "isk_" not in text and "Bearer" not in text and "SECRET" not in text
    cloud = CL.SharedLedger(tmp_path / "cloud", "cloud")
    cloud.root.mkdir()
    assert cloud.authorise("/quotes", {"symbols": "TCS"}, 1, now=NOW).action == CL.BLOCKED            # nothing before the import
    rep = cloud.import_export(tar)
    assert rep["ledgers"]["dalalos-forward-delivery"]["credits_by_month"] == {"2026-12": 10}
    assert cloud.month_total("2026-12") == 10 and cloud.status()["holds_market_data"] is False
    dup = cloud.authorise("/quotes", {"symbols": "TCS,INFY"}, 3, now=NOW)
    assert dup.action == CL.FIND_COPY and not dup.may_buy                                           # bought on the Mac: never again
    assert cloud.authorise("/custom", {"oddparam": "x"}, 5, now=NOW).action == CL.NEEDS_OWNER        # withheld parameter: owner decides
    assert cloud.authorise("/quotes", {"symbols": "HDFCBANK"}, 1, now=NOW).may_buy
    assert cloud.authorise("/quotes", {"symbols": "SBIN"}, CL.CLOUD_TOTAL_CAP + 1, now=NOW).action == CL.REFUSED


def test_restore_instead_of_rebuying_and_reserve_for_the_mac(tmp_path):
    root = tmp_path / "cloud"
    own = root / "dalalos-cloud-backfill"
    (own / "raw").mkdir(parents=True)
    (own / "requests.jsonl").write_text(json.dumps(_row("/prices", {"symbol": "TCS"}, 4, sha="e" * 64)) + "\n")
    (own / "raw" / ("e" * 64 + ".json.gz")).write_bytes(gzip.compress(b"{}"))
    mac = root / "dalalos-mac-forward-delivery"
    mac.mkdir()
    (mac / "requests.jsonl").write_text(json.dumps(_row("/quotes", {"symbols": "A"}, 100)) + "\n")
    (mac / "IMPORTED_FROM").write_text("mac\n")
    led = CL.SharedLedger(root, "cloud")
    d = led.authorise("/prices", {"symbol": "TCS"}, 4, now=NOW)
    assert d.action == CL.RESTORE and d.body_path.endswith("e" * 64 + ".json.gz")
    assert led.spent_by("cloud") == 4 and led.month_total("2026-12") == 104
    big = CL.MONTHLY_CAP - 104 - (CL.MAC_FORWARD_RESERVE - 100)
    assert led.authorise("/x", {"a": 1}, min(big, 4000), now=NOW).may_buy
    assert led.authorise("/x", {"a": 2}, CL.MONTHLY_CAP - 104 - 300, now=NOW).action == CL.REFUSED    # would eat the Mac's reserve
    led.export(tmp_path / "cloud_export.tar.gz")
    mac_side = CL.SharedLedger(tmp_path / "mac2", "mac")
    mac_side.root.mkdir()
    assert mac_side.import_export(tmp_path / "cloud_export.tar.gz")["ledgers"]["dalalos-cloud-backfill"]["rows"] == 1
    assert mac_side.authorise("/prices", {"symbol": "TCS"}, 4, now=NOW).action == CL.FIND_COPY


def test_transfer_is_encrypted_resumable_and_verifies_every_piece(tmp_path):
    src = tmp_path / "ledger" / "dalalos-cloud-backfill"
    (src / "raw").mkdir(parents=True)
    (src / "requests.jsonl").write_text("{}\n")
    payload = os.urandom(300_000)
    (src / "raw" / ("f" * 64 + ".json.gz")).write_bytes(payload)
    files = PT.purchased_files(tmp_path / "ledger")
    man = PT.pack(files, tmp_path / "out", "correct horse battery", bundle="b1", piece_bytes=64_000)
    assert len(man["pieces"]) >= 5 and payload[:64] not in b"".join((tmp_path / "out" / p["name"]).read_bytes() for p in man["pieces"])
    drive = PT.FolderTransport(tmp_path / "drive")

    class Flaky(PT.FolderTransport):
        calls = 0

        def put(self, name, data):
            Flaky.calls += 1
            if Flaky.calls == 3:
                raise OSError("network dropped")
            super().put(name, data)
    with pytest.raises(OSError):
        PT.send(tmp_path / "out", Flaky(tmp_path / "drive"), bundle="b1")
    rep = PT.send(tmp_path / "out", drive, bundle="b1")
    assert rep["already_verified"] == 2 and rep["moved"] == len(man["pieces"]) - 2                    # resumed, not restarted
    PT.receive(drive, tmp_path / "in", bundle="b1")
    with pytest.raises(PT.TransferError):
        PT.unpack(tmp_path / "in", "wrong passphrase 123", tmp_path / "dest", bundle="b1")
    got = PT.unpack(tmp_path / "in", "correct horse battery", tmp_path / "dest", bundle="b1")
    assert got["verified"] and (tmp_path / "dest" / "dalalos-cloud-backfill" / "raw" / ("f" * 64 + ".json.gz")).read_bytes() == payload
    piece = tmp_path / "in" / man["pieces"][1]["name"]
    piece.write_bytes(piece.read_bytes()[:-1] + b"\x00")
    with pytest.raises(PT.TransferError):
        PT.unpack(tmp_path / "in", "correct horse battery", tmp_path / "dest2", bundle="b1")
