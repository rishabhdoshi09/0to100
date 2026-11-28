from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research.autonomy import prospective_collection as p

HOLIDAYS = set(json.loads(Path("data/nse_holidays.json").read_text()))
SESSION = "2026-11-18"
ASOF = "2026-11-18T15:30:00+05:30"


def freeze(root, *, now="2026-11-18T20:00:00+05:30", stamp=ASOF, session=SESSION, **kwargs):
    records = [{"symbol": "AAA", "score": 1}]
    scan = {"records": records, "as_of_session": session, "provenance": {
        "scan_id": f"probe-{session}", "scan_completed_at": f"{session}T18:00:00+05:30", "data_current": True,
    }}
    candidates = [
        {"symbol": name, "source": "KITE", "as_of": stamp, "decision": decision,
         "eligible": True, "baseline": {"1": 0.}, "experimental": {}}
        for name, decision in (("AAA", "SELECTED"), ("BBB", "REJECTED"))
    ]
    return p.freeze(root, scan=scan, candidates=candidates, market={"source": "KITE", "as_of": stamp},
                    ohlcv=lambda _: None, holidays=HOLIDAYS, now=datetime.fromisoformat(now), spec_sha256="a"*64, **kwargs)


def packet(day, names):
    columns = "SYMBOL,SERIES,DATE1,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,TTL_TRD_QNTY,PREV_CLOSE\n"
    return (columns + "".join(f"{s},EQ,{day},100,101,99,100,1000,100\n" for s in names)).encode()


def evaluate(root, *, names=("AAA", "BBB"), cost=32, missing=False):
    (Path(root) / "research-actions.json").write_bytes(b"[]")
    archives = {SESSION: packet("18-Nov-2026", ("AAA", "BBB"))}
    if not missing:
        archives["2026-11-19"] = packet("19-Nov-2026", names)
    return p.mature(root, session=SESSION, horizon=1, published_through=date(2026, 11, 19),
                    calendar_manifest=json.loads(Path("data/nse_calendar_manifest.json").read_text()), holidays=HOLIDAYS, archives=archives,
                    verified_hashes={day: sha256(body).hexdigest() for day, body in archives.items()},
                    actions_sha256=sha256(b"[]").hexdigest(), cost_bps=cost)


def test_freeze_and_mature_without_paper_authority():
    with TemporaryDirectory(dir="/tmp") as temp:
        root = Path(temp)
        assert freeze(root)["candidates"] == 2
        assert freeze(root)["status"] == "already_recorded"
        assert evaluate(root, missing=True)["status"] == "ARCHIVE_PENDING"
        result = evaluate(root)
        assert result == evaluate(root)
        assert result["basket_net"] == -.0032
        assert [r["decision"] for r in result["rows"]] == ["SELECTED", "REJECTED"]
        assert all(r["live_entry_availability"] == "UNMEASURED" for r in result["rows"])
        assert not result["promotion_eligible"]
        with pytest.raises(ValueError, match="frozen costs"):
            evaluate(root, cost=0)


def test_incomplete_symbol_does_not_change_basket_denominator():
    with TemporaryDirectory(dir="/tmp") as temp:
        freeze(temp)
        result = evaluate(temp, names=("AAA",))
        assert result["basket_net"] is None
        assert [r["status"] for r in result["rows"]] == ["SIMULATED", "PATH_UNRESOLVED"]


def test_refuses_late_future_timestamp_and_linked_ledger():
    with TemporaryDirectory(dir="/tmp") as temp:
        root = Path(temp)
        assert not freeze(root, now="2026-11-19T08:50:00+05:30")["ok"]
        with pytest.raises(ValueError, match="Kite provenance"):
            freeze(root, stamp="2026-11-19T08:50:00+05:30")
        (root/"prospective-research.sqlite").symlink_to(root/"paper.db")
        with pytest.raises(ValueError, match="Unsafe"):
            freeze(root)


def test_all_horizons_against_exact_calendar():
    from datetime import timedelta
    from research.intelligence.data import nse_calendar

    with TemporaryDirectory(dir="/tmp") as temp:
        root = Path(temp)
        # January fixture gives enough verified 2026 weekdays for all horizons.
        session = date(2026, 1, 12)
        text = session.isoformat()
        stamp = f"{text}T16:00:00+05:30"
        scan = {"records": [], "as_of_session": text, "provenance": {
            "scan_id": "all-horizons", "scan_completed_at": stamp, "data_current": True,
        }}
        candidate = {"symbol": "AAA", "source": "KITE", "as_of": stamp,
                     "decision": "UNMEASURED", "eligible": True, "baseline": {}, "experimental": {}}
        assert p.freeze(root, scan=scan, candidates=[candidate], market=candidate, ohlcv=lambda _: None,
                        holidays=HOLIDAYS, now=datetime.fromisoformat(stamp),
                        spec_sha256="a"*64)["status"]
        manifest = json.loads(Path("data/nse_calendar_manifest.json").read_text())
        special = nse_calendar.documented_special_sessions(manifest)
        days = [session + timedelta(days=i) for i in range(120)]
        days = [d for d in days if nse_calendar.is_session(d, HOLIDAYS) or d.isoformat() in special][:61]
        packets = {d.isoformat(): packet(d.strftime("%d-%b-%Y"), ("AAA",)) for d in days}
        (root / "research-actions.json").write_bytes(b"[]")
        for horizon in p.HORIZONS:
            result = p.mature(root, session=text, horizon=horizon, published_through=days[horizon],
                              calendar_manifest=manifest, holidays=HOLIDAYS, archives=packets,
                              verified_hashes={d: sha256(raw).hexdigest() for d, raw in packets.items()},
                              actions_sha256=sha256(b"[]").hexdigest(), cost_bps=32)
            assert result["window"] == [d.isoformat() for d in days[1:horizon+1]]
            assert result["source"] == "FIXTURE_COUNTERFACTUAL"
            assert "squared_errors" in result["rows"][0]


def test_rechecks_deadline_at_transaction_boundary():
    with TemporaryDirectory(dir="/tmp") as temp:
        result = freeze(temp, commit_clock=lambda: datetime.fromisoformat("2026-11-19T08:50:00+05:30"))
        assert result["status"] == "ENTRY_DEADLINE_PASSED_AT_WRITE"
        assert not p.shadow.load_ledger(Path(temp) / "prospective-research.sqlite")[0]
        assert freeze(temp)["status"] is True


def test_refuses_retrospective_insert_even_with_fixture_clock():
    with TemporaryDirectory(dir="/tmp") as temp:
        assert freeze(temp)["status"] is True
        result = freeze(temp, session="2026-11-17", stamp="2026-11-17T15:30:00+05:30",
                        now="2026-11-17T20:00:00+05:30")
        assert result["status"] == "RETROSPECTIVE_FREEZE_REFUSED"
        assert len(p.shadow.load_ledger(Path(temp) / "prospective-research.sqlite")[0]) == 1
