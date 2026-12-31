"""Offline company review and outcome checks with synthetic provider records."""
import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from research.prospective import company_review as cr, decision_sheet as ds, shadow_research as sr
from research.prospective.review_outcomes import follow_up
from research.sources.upstox_fundamentals import SnapshotStore
from tests.test_fundamental_quality import _firm, _put, T0
from tests.test_prospective_shadow_upstox import _collector, _freeze, _outcome, EVENING


def quarter(label, revenue, profit, basis="consolidated"):
    return {"type": basis, "income_statement": [
        {"category": k, "history": [{"period": label, "value": v}]}
        for k, v in [("revenue", revenue), ("net_profit", profit)]]}


def review(st):
    return cr.reviews({"A": {"mom_12_1": .3}}, T0.isoformat(), st.root)["A"]


def test_mixed_evidence_and_restatement_cutoff(tmp_path):
    st = SnapshotStore(tmp_path)
    _firm(st, "A", pat=(5, 9, 10), cfo=(2, 3, 5), ta=(100, 110, 120), stype="consolidated")
    _put(st, "A", "is_q", quarter("Sep 2025", 100, 10), T0 - timedelta(days=365))
    _put(st, "A", "is_q", quarter("Sep 2026", 120, 6), T0)
    _put(st, "A", "kr", [{"name": "P/E", "company_value": 15, "sector_value": 20}], T0)
    r = review(st)
    assert r["state"] == "MIXED"
    assert r["facts"]["revenue_yoy"] == pytest.approx(.2)
    assert r["facts"]["net_margin_change"] == pytest.approx(-.05)
    assert r["facts"]["cash_conversion"] == .5
    assert r["facts"]["pe_to_sector"] == .75
    _put(st, "A", "is_q", quarter("Sep 2026", 10, 4), T0 + timedelta(seconds=1))
    assert review(st) == r


def test_offset_ordering_and_price_divergence(tmp_path):
    st = SnapshotStore(tmp_path)
    _put(st, "A", "is_q", quarter("Sep 2025", 100, 10), T0 - timedelta(days=360))
    _put(st, "A", "is_q", quarter("Sep 2026", 140, 14), T0 - timedelta(minutes=1))
    _put(st, "A", "is_q", quarter("Sep 2026", 90, 9), T0.astimezone(timezone.utc))
    assert "shrinking sales" in review(st)["next_checks"][0]


@pytest.mark.parametrize("basis,age", [("standalone", 0), ("consolidated", 22), ("unknown", 0)])
def test_no_splicing_or_stale_facts(tmp_path, basis, age):
    st = SnapshotStore(tmp_path)
    _put(st, "A", "is_q", quarter("Sep 2025", 100, 10), T0 - timedelta(days=360))
    _put(st, "A", "is_q", quarter("Sep 2026", 120, 10, basis), T0 - timedelta(days=age))
    assert review(st)["state"] == "INSUFFICIENT"


def test_wrong_digest_or_clock_refused(tmp_path):
    st = SnapshotStore(tmp_path)
    _put(st, "A", "is_q", quarter("Sep 2026", 120, 10), T0)
    next((tmp_path / "raw").glob("*.gz")).write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="digest"):
        review(st)
    with pytest.raises(ValueError, match="timezone"):
        cr.reviews({}, "2026-12-08")


def test_rounding_tie_respects_book_and_rejects_inconsistent_flags():
    m = {"book": ["B"], "rows": [{"isin": i, "rank": .81, "in_book": i == "B"} for i in "AB"]}
    assert ds._ordered(m, set("AB"), 1)[0]["isin"] == "B"
    m["rows"][0]["in_book"] = True
    with pytest.raises(ValueError):
        ds._ordered(m, set("AB"), 1)


DAY = "2026-12-08"
CID = "R2_residual_momentum"


@pytest.fixture
def case(tmp_path, monkeypatch):
    c = _collector(tmp_path)
    ledger, out, intel = [tmp_path / name for name in ("ledger", "reports", "intel")]
    _freeze(c, DAY)
    f = c / "freezes" / (DAY + ".json")
    f.write_text(json.dumps(dict(json.loads(f.read_text()), committed_at=T0.isoformat())))
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    (c / "chain.jsonl").write_text(json.dumps(dict(kind="FREEZE", session=DAY, sha256=digest)))
    (c / "receipts" / "publish" / f.name).write_text(json.dumps(dict(freeze_sha256=digest, on_time=True)))
    monkeypatch.setattr(sr, "code_sha256", lambda root=None: "c"*64)
    sr.run(c, ledger, now=EVENING(DAY))
    pred = json.loads((ledger / "predictions" / f.name).read_text())
    book = pred["models"][CID]["book"]
    st = SnapshotStore(intel / "fundamentals")
    _firm(st, book[0], pat=(5, 9, 10), cfo=(2, 3, 14), ta=(100, 110, 120), stype="consolidated")
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (EVENING(DAY) + timedelta(minutes=5)).astimezone(tz)
    monkeypatch.setattr(ds, "datetime", Clock)
    return (c, ledger, out, DAY), intel, book


def test_private_sheet_replay_and_verified_outcomes(case):
    args, intel, book = case
    md = ds.write(*args, intel_root=intel)
    assert "1.40× earnings" in md.read_text()
    assert follow_up(*args)["candidates"][CID]["status"] == "PENDING"
    record = args[2] / "reviews" / (DAY + ".json")
    before = record.read_bytes()
    ds.write(*args, intel_root=intel)
    assert record.read_bytes() == before
    window = [(T0.date() + timedelta(days=k)).isoformat() for k in range(1, 61)]
    _outcome(args[0], DAY, 60, window, {i: .01*j for j, i in enumerate(book)})
    path = args[0] / "outcomes" / DAY / "h60.json"
    res = dict(json.loads(path.read_text()), horizon=60, session=DAY)
    path.write_text(json.dumps(res))
    result = follow_up(*args)["candidates"][CID]
    assert result["book_net"] == pytest.approx(.021 - ds.ROUND_TRIP)
    assert result["groups"]["SUPPORT_ONLY"]["vs_book"] == pytest.approx(-.02)
    res["rows"][0]["gross"] = None
    path.write_text(json.dumps(res))
    assert follow_up(*args)["candidates"][CID]["status"] == "INCOMPLETE"
    receipt = record.parent / "receipts" / record.name
    receipt.chmod(0o600)
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), published_at=EVENING(window[0]).isoformat())))
    assert follow_up(*args)["candidates"][CID]["status"] == "INADMISSIBLE"
    record.chmod(0o600)
    record.write_bytes(before + b" ")
    with pytest.raises(ValueError, match="digest"):
        follow_up(*args)


def test_tampered_prediction_blocked(case):
    args, intel, _ = case
    p = args[1] / "predictions" / (DAY + ".json")
    p.chmod(0o600)
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="unverified"):
        ds.write(*args, intel_root=intel)


def test_daily_retry_and_missing_next_prediction(case, monkeypatch):
    from research.prospective import review_outcomes as ro

    args, intel, book = case
    class Clock(datetime):
        day = DAY

        @classmethod
        def now(cls, tz=None):
            return EVENING(cls.day).astimezone(tz)

    monkeypatch.setattr(ro, "datetime", Clock)
    first = ro.daily(*args[:3], intel)
    assert first["status"] == "RECORDED" and not first["errors"]
    assert first == ro.daily(*args[:3], intel)
    Clock.day = "2026-12-09"
    later = ro.daily(*args[:3], intel)
    assert later["status"] == "AWAITING_PREDICTION"
    assert list(later["sessions"]) == [DAY]
    (args[2] / "reviews" / "receipts" / (DAY + ".json")).unlink()
    failed = ro.daily(*args[:3], intel)
    assert failed["errors"] and not failed["sessions"]


def test_replay_refuses_backdated_observation(case):
    args, intel, book = case
    ds.write(*args, intel_root=intel)
    st = SnapshotStore(intel / "fundamentals")
    _put(st, book[0], "kr", [{"name": "P/E", "company_value": 10, "sector_value": 20}], T0)
    with pytest.raises(ValueError, match="changed"):
        ds.write(*args, intel_root=intel)
