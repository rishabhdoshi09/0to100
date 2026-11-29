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


def test_opening_roster_keeps_unmapped_equities_and_rejects_future_eligibility():
    from datetime import timedelta

    day = date(2026, 11, 19)
    prior = day-timedelta(days=1)
    equities = [{"symbol": name, "isin": "INE000A01001", "identity_date": day.isoformat(),
                 "liquidity_as_of": prior.isoformat(), "mean_turnover_20": 110_000_000}
                for name in ("AAA", "BBB")]
    instruments = [{"tradingsymbol": "AAA", "instrument_token": 123,
                    "exchange": "NSE", "segment": "NSE", "instrument_type": "EQ"}]
    roster = p.opening_roster(equities, instruments, session=day, previous_session=prior)
    assert roster["AAA"]["instrument_token"] == 123
    assert roster["BBB"]["instrument_token"] is None
    equities[0]["liquidity_as_of"] = day.isoformat()
    with pytest.raises(ValueError, match="point-in-time"):
        p.opening_roster(equities, instruments, session=day, previous_session=prior)


def test_opening_quote_retains_displayed_depth_without_claiming_a_fill():
    opens = datetime.fromisoformat("2026-11-19T09:15:00+05:30")
    cutoff = datetime.fromisoformat("2026-11-19T09:20:00+05:30")
    received = datetime.fromisoformat("2026-11-19T09:15:08+05:30")
    expected = {"instrument_token": 123}
    payload = {"instrument_token": 123, "timestamp": "2026-11-19 09:15:03", "depth": {
        "sell": [{"price": 100., "quantity": 18}, {"price": 0, "quantity": 0}],
    }}
    observe = lambda value: p._quote_observation("AAA", expected, value, received, opens, cutoff)
    row = observe(payload)
    assert row["entry"] == "UNMEASURED"
    assert row["status"] == "OBSERVED"
    assert row["asks"] == [{"price": 100., "quantity": 18}]
    assert observe(payload | {"timestamp": "2026-11-18 09:15:03"})["status"] == "QUOTE_OUTSIDE_WINDOW"
    assert observe(payload | {"instrument_token": 567})["status"] == "IDENTITY_MISMATCH"
    assert observe(None)["status"] == "QUOTE_MISSING"
    assert observe(payload | {"depth": {}})["status"] == "NO_DISPLAYED_ASK"


def test_opening_collection_refuses_holidays_without_any_network_call():
    class Denied:
        def get_quote(self, *args, **kwargs):
            pytest.fail("invalid calendar called Kite")

    with pytest.raises(ValueError, match="verified regular"):
        p.collect_opening_quotes(Denied(), {"AAA": {"instrument_token": 123}},
                                 session=date(2026, 11, 22), holidays=HOLIDAYS,
                                 manifest=json.loads(Path("data/nse_calendar_manifest.json").read_text()))


def test_opening_batch_failure_keeps_every_eligible_row(monkeypatch):
    from requests import Timeout

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat("2026-11-19T09:15:08+05:30")

    class QuoteOnly:
        def __init__(self):
            self.calls = 0

        def get_quote(self, names, *, exchange):
            assert exchange == "NSE"
            self.calls += 1
            if self.calls == 1:
                raise Timeout("fixture")
            return {"NSE:S100": {"instrument_token": 101, "timestamp": "2026-11-19 09:15:05"}}

    monkeypatch.setattr(p, "datetime", FixedClock)
    monkeypatch.setattr("time.sleep", lambda _: None)
    roster = {f"S{i:03d}": {"instrument_token": i+1} for i in range(101)}
    rows = p.collect_opening_quotes(QuoteOnly(), roster, session=date(2026, 11, 19), holidays=HOLIDAYS,
                                    manifest=json.loads(Path("data/nse_calendar_manifest.json").read_text()))
    assert set(rows) == set(roster)
    assert rows["S000"]["status"] == "QUOTE_BATCH_ERROR"
    assert rows["S100"]["status"] == "NO_DISPLAYED_ASK"
    assert all(row["entry"] == "UNMEASURED" for row in rows.values())


def test_receipt_io_error_never_looks_like_success_and_is_retryable(monkeypatch):
    import errno

    def broken(*args, **kwargs):
        raise OSError(errno.EIO, "simulated storage disconnect")

    with TemporaryDirectory(dir="/tmp") as temp:
        root = Path(temp)
        freeze(root)
        with monkeypatch.context() as patch:
            patch.setattr(p, "atomic_write_text", broken)
            with pytest.raises(OSError, match="storage disconnect"):
                evaluate(root)
        assert not list(root.glob("outcomes-*.json"))
        assert evaluate(root)["status"] == "MATURED"
        assert len(list(root.glob("outcomes-*.json"))) == 1


def test_opening_receipt_is_bound_to_freeze_and_complete_denominator():
    manifest = json.loads(Path("data/nse_calendar_manifest.json").read_text())
    quotes = {name: {"symbol": name, "status": "QUOTE_MISSING", "entry": "UNMEASURED",
                     "received_at": "2026-11-19T09:15:08+05:30"} for name in ("AAA", "BBB")}

    with TemporaryDirectory(dir="/tmp") as root:
        freeze(root)
        def save(rows):
            return p.persist_opening_fixture(root, session=SESSION, quotes=rows,
                                             holidays=HOLIDAYS, manifest=manifest)
        with pytest.raises(ValueError, match="denominator"):
            save({"AAA": quotes["AAA"]})
        receipt = save(quotes)
        assert receipt == save(quotes)
        assert not receipt["promotion_eligible"]
        assert "opening_receipt_sha256" in evaluate(root)
        with pytest.raises(ValueError, match="status or displayed depth"):
            save(quotes | {"AAA": quotes["AAA"] | {"status": "FILLED"}})
        with pytest.raises(ValueError, match="different evidence"):
            save(quotes | {"AAA": quotes["AAA"] | {"status": "IDENTITY_MISMATCH"}})


def test_research_only_queue_retries_pending_publication_without_rewriting(monkeypatch):
    with TemporaryDirectory(dir="/tmp") as root:
        freeze(root)
        calls = []
        ready = False

        def maturity(*args, session, horizon, **kwargs):
            calls.append(horizon)
            return {"status": "MATURED" if ready else "ARCHIVE_PENDING"}

        monkeypatch.setattr(p, "mature", maturity)
        options = {"session": SESSION, "published_through": date(2026, 11, 19)}
        assert set(p.run_fixture_maturation(root, **options).values()) == {"ARCHIVE_PENDING"}
        ready = True
        assert set(p.run_fixture_maturation(root, **options).values()) == {"MATURED"}
        assert p.run_fixture_maturation(root, **options) == {}
        assert sorted(calls) == sorted(p.HORIZONS * 2)


def test_maturity_receipt_survives_failure_before_queue_acknowledgement(monkeypatch):
    from research.autonomy import job_store

    with TemporaryDirectory(dir="/tmp") as temp:
        root = Path(temp)
        freeze(root)
        (root / "research-actions.json").write_bytes(b"[]")
        archives = {SESSION: packet("18-Nov-2026", ("AAA", "BBB")),
                    "2026-11-19": packet("19-Nov-2026", ("AAA", "BBB"))}
        options = dict(session=SESSION, published_through=date(2026, 11, 19), holidays=HOLIDAYS,
                       calendar_manifest=json.loads(Path("data/nse_calendar_manifest.json").read_text()),
                       archives=archives, verified_hashes={d: sha256(v).hexdigest() for d,v in archives.items()},
                       actions_sha256=sha256(b"[]").hexdigest(), cost_bps=32)
        clock = [10.]
        store_class = job_store.JobStore
        monkeypatch.setattr(job_store, "JobStore", lambda path: store_class(path, clock=lambda: clock[0]))
        with monkeypatch.context() as patch:
            def interrupted(store, *args, **kwargs):
                raise OSError("fixture lost acknowledgement")

            patch.setattr(store_class, "complete", interrupted)
            with pytest.raises(OSError, match="lost acknowledgement"):
                p.run_fixture_maturation(root, **options)
        receipt = root / f"outcomes-{SESSION}-1.json"
        before = receipt.read_bytes()
        clock[0] += 301.
        outcomes = p.run_fixture_maturation(root, **options)
        assert outcomes[f"{SESSION}:1"] == "MATURED"
        assert receipt.read_bytes() == before


def test_quote_only_transport_uses_one_fixed_endpoint_and_never_follows_redirects(monkeypatch):
    import requests

    calls = []

    class Transport:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, **kwargs):
            calls.append((url, kwargs, self.trust_env))
            return self

        status_code = 307

    with pytest.raises(ValueError, match="valid token format"):
        p.QuoteOnlyKite("x", "forged\r\nHeader: unrelated")
    client = p.QuoteOnlyKite("dummy", "dummy")
    monkeypatch.setattr(requests, "Session", Transport)
    assert not hasattr(client, "place_order")
    with pytest.raises(ValueError, match="bare NSE"):
        client.get_quote(["BSE:AAA"])
    assert calls == []
    with pytest.raises(ValueError, match="HTTP 307"):
        client.get_quote(["AAA"])
    [(url, options, trusted_proxy)] = calls
    assert url == "https://api.kite.trade/quote"
    assert options["params"] == [("i", "NSE:AAA")]
    assert options["allow_redirects"] is False
    assert trusted_proxy is False


def test_late_opening_cannot_change_an_already_matured_fixture():
    manifest = json.loads(Path("data/nse_calendar_manifest.json").read_text())
    quotes = {name: {"symbol": name, "status": "QUOTE_MISSING", "entry": "UNMEASURED",
                     "received_at": "2026-11-19T09:15:08+05:30"} for name in ("AAA", "BBB")}
    with TemporaryDirectory(dir="/tmp") as root:
        freeze(root)
        outcome = evaluate(root)
        with pytest.raises(ValueError, match="after outcome maturation"):
            p.persist_opening_fixture(root, session=SESSION, quotes=quotes,
                                      holidays=HOLIDAYS, manifest=manifest)
        assert evaluate(root) == outcome


def test_quote_failure_keeps_only_the_documented_kite_exception_class(monkeypatch):
    import requests

    class Response:
        status_code = 403

        def json(self):
            return {"status": "error", "message": "Incorrect `api_key` or `access_token`.",
                    "error_type": "TokenException"}

    class Transport:
        trust_env = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, **kwargs):
            return Wrapped()

    class Wrapped(Response):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(requests, "Session", Transport)
    with pytest.raises(p.QuotePreflightError) as caught:
        p.QuoteOnlyKite("dummy", "dummy").get_quote(["AAA"])
    assert caught.value.status == 403 and caught.value.error_type == "TokenException"
    assert "Incorrect" not in str(caught.value)          # broker message is never surfaced
    Wrapped.json = lambda self: {"error_type": "<script>"}
    with pytest.raises(p.QuotePreflightError) as caught:
        p.QuoteOnlyKite("dummy", "dummy").get_quote(["AAA"])
    assert caught.value.error_type is None                # unknown classes are dropped


def test_kite_preflight_proves_expiry_from_the_clock_without_a_request(tmp_path):
    import os
    from datetime import datetime
    from research.autonomy import kite_preflight as kp

    env = tmp_path / ".env"
    env.write_text("KITE_API_KEY=dummy\nKITE_ACCESS_TOKEN=dummy\n")
    written = datetime(2026, 11, 27, 8, 50, tzinfo=kp.IST)
    os.utime(env, (written.timestamp(), written.timestamp()))
    calls = []
    factory = lambda *a: calls.append(a)
    # The 29 Nov 02:36 preflight: token written before the 28 Nov 06:00 rollover.
    report = kp.run(env, now=datetime(2026, 11, 29, 2, 36, tzinfo=kp.IST), client_factory=factory)
    assert report["verdict"] == "TOKEN_EXPIRED_BY_CLOCK" and report["requests_sent"] == 0 and calls == []
    # Same-day after login: probed once; a PermissionException is an entitlement verdict.

    class Client:
        def __init__(self, *a):
            pass

        def get_quote(self, symbols):
            raise p.QuotePreflightError("x", status=403, error_type="PermissionException")

    report = kp.run(env, now=datetime(2026, 11, 27, 9, 30, tzinfo=kp.IST), client_factory=Client)
    assert report["verdict"] == "ENTITLEMENT_MISSING" and report["requests_sent"] == 1
    assert "dummy" not in json.dumps(report)
