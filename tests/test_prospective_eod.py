"""Live EOD prospective collector: lifecycle, immutability, chronology, recovery.

Network-free: a fake official source serves synthetic archives on a simulated
clock. The real-source path is exercised separately against NSE.
"""
import io
import json
import zipfile
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime
from tempfile import TemporaryDirectory

import pytest

from research.prospective import collector as c

IST = c.IST
N = 260  # symbols; adjacency needs >= 200 continuing names
HOLIDAYS = {date(2026, 11, 10), date(2026, 11, 24)}   # real verified 2026 NSE holidays
HOLIDAY = date(2026, 11, 24)
SESSIONS = [date(2026, 11, d) for d in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27)]
SESSIONS = [s for s in SESSIONS if s not in HOLIDAYS]
HISTORY = []
d = date(2026, 6, 1)
while len(HISTORY) < 110:
    if d.weekday() < 5:
        HISTORY.append(d)
    d += timedelta(days=1)
HISTORY = [h for h in HISTORY if h < SESSIONS[0]]
ALL = HISTORY + SESSIONS



@pytest.fixture(autouse=True)
def _pit_log_enabled(monkeypatch):
    """The suite exercises the successor insider log; production default leaves it off (F1)."""
    monkeypatch.setenv("QT_COLLECTOR_PIT_LOG", "1")

def _price(i, k):
    return round(100 + i * 0.5 + (k % 7) * 0.3 + (i % 5) * 0.1 * (k % 3), 2)


def sec_bytes(day, *, drop=()):
    k = ALL.index(day)
    lines = ["SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
             "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"]
    for i in range(N):
        sym = f"S{i:03d}"
        if sym in drop:
            continue
        prev = _price(i, k - 1) if k else _price(i, 0)
        close = _price(i, k)
        lines.append(f"{sym}, EQ, {day:%d-%b-%Y}, {prev:.2f}, {prev:.2f}, {close:.2f}, {prev:.2f}, {close:.2f}, "
                     f"{close:.2f}, {close:.2f}, 100000, {2000 if i < 200 else 50}.00, 100, 50000, 50.00")
    return ("\n".join(lines) + "\n").encode()


def cm_zip(day):
    rows = ["TradDt,TckrSymb,SctySrs,ISIN"] + [f"{day:%Y-%m-%d},S{i:03d},EQ,INE{i:03d}A01011" for i in range(N)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv", "\n".join(rows) + "\n")
    return buf.getvalue()


class FakeSource:
    def __init__(self, clock, *, skew_s=0, missing=(), drop=None, no_identity=(), integrated=None, fail_if_page=None,
                 pit=None):
        self.clock, self.skew_s, self.missing, self.drop, self.calls = clock, skew_s, set(missing), drop or {}, []
        self.pit = pit                              # rows served by the SEBI-PIT endpoint (None: legacy b"[]")
        self.no_identity = set(no_identity)
        self.integrated = integrated or []          # rows served by the paginated Integrated Filing endpoint
        self.fail_if_page = fail_if_page

    def _f(self, url, status, body):
        now = self.clock()
        server = format_datetime((now - timedelta(seconds=self.skew_s)).astimezone(timezone.utc), usegmt=True)
        return c.Fetched(url, status, body, None, server, now.astimezone(timezone.utc).isoformat())

    def archive(self, url):
        self.calls.append(url)
        for day in ALL + sorted(HOLIDAYS):
            if url == c.SEC_URL.format(d=day):
                if day in HOLIDAYS:                     # NSE re-serves the prior session on holidays
                    prior = max(x for x in ALL if x < day)
                    return self._f(url, 200, sec_bytes(prior))
                if day in self.missing or self.clock().date() < day:
                    return self._f(url, 404, b"<html>")
                return self._f(url, 200, sec_bytes(day, drop=self.drop.get(day, ())))
            if url == c.CM_URL.format(d=day):
                if day in self.no_identity:
                    return self._f(url, 404, b"")
                return self._f(url, 200, cm_zip(day))
        if url.startswith(c.PIT_XML_PREFIX):            # one synthetic Regulation 7 XBRL file per filing
            if url in getattr(self, "xml_missing", ()):
                return self._f(url, 404, b"")
            app = url.rsplit("_", 1)[-1].split(".")[0]
            return self._f(url, 200, (f'<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
                                      f'xmlns:x="http://example.invalid/x">'
                                      f'<x:Symbol contextRef="MainI">S{app}</x:Symbol>'
                                      f'<x:CategoryOfPerson contextRef="Disclosure1">Director</x:CategoryOfPerson>'
                                      f'</xbrli:xbrl>').encode())
        return self._f(url, 404, b"")

    def api(self, url, params):
        if url == c.IF_URL:
            page, size = int(params["page"]), int(params["size"])
            if page == self.fail_if_page:
                return self._f(url, 503, b"")
            rows = self.integrated[(page - 1) * size: page * size]
            return self._f(url, 200, json.dumps({"data": rows, "totalCount": len(self.integrated),
                                                 "page": page, "size": size}).encode())
        if url == c.PIT_URL and self.pit is not None:
            return self._f(url, 200, json.dumps({"acqNameList": [], "data": self.pit}).encode())
        return self._f(url, 200, b"[]")


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def evening(day, hh=19):
    return datetime(day.year, day.month, day.day, hh, 0, tzinfo=IST)


def _history_dir(tmp):
    for day in HISTORY:
        (tmp / f"{day:%d%m%Y}.csv").write_bytes(sec_bytes(day))
    return str(tmp)


def _init(root, hist, start, clock):
    clock.t = evening(start, 10)
    return c.init(root, start=start, history_dir=hist, ephemeral_test=True, source=FakeSource(clock), now=clock.t)


def run_days(root, days, clock, **kw):
    reports = []
    for day in days:
        clock.t = evening(day)
        reports.append(c.tick(root, source=FakeSource(clock, **kw), now=clock.t, ephemeral_test=True,
                              min_free_bytes=0))
    return reports


def test_live_root_refuses_tmp_and_external_volumes(tmp_path):
    with pytest.raises(c.CollectorIntegrityError, match="periodic cleanup"):
        c.check_root(tmp_path, ephemeral_test=False)          # macOS $TMPDIR under /var/folders
    with TemporaryDirectory(dir="/tmp") as scratch:
        with pytest.raises(c.CollectorIntegrityError, match="periodic cleanup"):
            c.check_root(scratch, ephemeral_test=False)
    with pytest.raises(c.CollectorIntegrityError, match="internal native"):
        c.check_root("/Volumes/Expansion/QuantTermResearch/x", ephemeral_test=False)


def test_past_start_is_refused_and_protocol_is_frozen(tmp_path):
    clock = Clock(evening(SESSIONS[5]))
    with pytest.raises(c.CollectorIntegrityError, match="never be prospective"):
        c.init(tmp_path / "r", start=SESSIONS[0], history_dir=None, ephemeral_test=True,
               source=FakeSource(clock), now=clock.t)
    # Friday's close may still start a protocol on Sunday: its deadline is Monday 09:00.
    friday = date(2026, 11, 27)
    assert c.freeze_deadline(friday) == datetime(2026, 11, 30, 9, 0, tzinfo=IST)
    sunday = datetime(2026, 11, 29, 17, 0, tzinfo=IST)
    assert sunday < c.freeze_deadline(friday)


def test_full_lifecycle_freezes_matures_and_survives_restart(tmp_path):
    hist = _history_dir(tmp_path / "hist" if (tmp_path / "hist").mkdir() is None else tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    reports = run_days(root, SESSIONS, clock)
    status = json.loads((root / "status.json").read_text())
    assert status["freezes"] == len(SESSIONS) and status["missed"] == []
    holiday = json.loads((root / "receipts/source" / f"{HOLIDAY}.json").read_text())
    assert holiday["status"] == "NOT_A_SESSION" and holiday["reason"].startswith("CALENDAR_HOLIDAY_REPLAY_OF_")
    first = json.loads((root / "freezes" / f"{SESSIONS[0]}.json").read_text())
    assert first["label"] == "PROSPECTIVE" and first["denominator"] == N
    assert first["eligible"] == 200                       # 60 illiquid names stay in the denominator
    assert {tuple(r["reasons"]) for r in first["rows"] if not r["eligible"]} == {("ILLIQUID",)}
    h1 = json.loads((root / "outcomes" / str(SESSIONS[0]) / "h01.json").read_text())
    h5 = json.loads((root / "outcomes" / str(SESSIONS[0]) / "h05.json").read_text())
    assert h1["window"] == [str(SESSIONS[1])] and len(h5["window"]) == 5
    assert h5["counts"] == {"OK": 200} and h5["basket_gross"] is not None
    assert c.verify(root)["ok"]
    # restart: a repeat tick is a no-op and every receipt is byte-identical
    before = {p: p.read_bytes() for p in root.rglob("*.json") if p.parent.name != "log" and p.name != "status.json"}
    again = c.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert again["frozen"] == [] and again["matured"] == []
    assert all(p.read_bytes() == b for p, b in before.items())


def test_tampering_is_detected(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:7], clock)
    f = root / "freezes" / f"{SESSIONS[1]}.json"
    obj = json.loads(f.read_text())
    obj["rows"][0]["eligible"] = not obj["rows"][0]["eligible"]
    f.write_bytes(c._enc(obj))
    v = c.verify(root)
    assert not v["ok"] and any("chain break" in p for p in v["problems"])
    assert any("not bound to its freeze" in p for p in v["problems"])


def test_late_freeze_becomes_an_immutable_miss_never_a_backfill(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:2], clock)
    # host offline for Nov 4 evening; next tick is Nov 5 at 10:00, after Nov 4's deadline
    clock.t = datetime(2026, 11, 5, 10, 0, tzinfo=IST)
    rep = c.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["missed"] == [{"date": "2026-11-04", "reason": "ARCHIVE_FETCHED_AFTER_DEADLINE"}]
    assert not (root / "freezes" / "2026-11-04.json").exists()
    run_days(root, SESSIONS[3:5], clock)
    assert (root / "freezes" / f"{SESSIONS[3]}.json").exists()
    assert c.verify(root)["ok"]


def test_untrusted_clock_refuses_the_freeze(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    rep = run_days(root, SESSIONS[:1], clock, skew_s=600)[0]
    assert rep["missed"] == [{"date": str(SESSIONS[0]), "reason": "CLOCK_UNTRUSTED"}]


def test_unfilled_entry_and_basket_suppression(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    drop = {SESSIONS[1]: tuple(f"S{i:03d}" for i in range(10))}  # 10 eligible names absent next day
    run_days(root, SESSIONS[:3], clock, drop=drop)
    h1 = json.loads((root / "outcomes" / str(SESSIONS[0]) / "h01.json").read_text())
    assert h1["counts"]["NO_ENTRY"] == 10 and h1["basket_gross"] is None   # 95% < 98% coverage
    assert all(r["excess"] is None for r in h1["rows"])


def test_missing_session_blocks_maturation_explicitly(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:6], clock, missing={SESSIONS[2]})
    rec = json.loads((root / "receipts/source" / f"{SESSIONS[2]}.json").read_text())
    assert rec["status"] == "SESSION_MISSING"
    h5 = json.loads((root / "outcomes" / str(SESSIONS[0]) / "h01.json").read_text())
    assert h5["status"] == "MATURED"
    blocked = json.loads((root / "outcomes" / str(SESSIONS[1]) / "h01.json").read_text())
    assert blocked["status"] == "UNRESOLVED_MISSING_SESSION"


def test_backup_is_copy_only_and_verified(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:3], clock)
    dest = tmp_path / "bk"
    first = c.backup(root, dest)
    assert first["copied"] > 0
    run_days(root, SESSIONS[3:4], clock)
    second = c.backup(root, dest)
    assert second["copied"] > 0 and (dest / "chain.jsonl").read_bytes() == (root / "chain.jsonl").read_bytes()
    assert c.verify(dest)["ok"]


def test_missing_identity_retries_then_misses_never_freezes_an_empty_universe(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    d0 = SESSIONS[0]
    rep = run_days(root, [d0], clock, no_identity={d0})[0]
    assert rep["frozen"] == [] and f"{d0}:IDENTITY" in rep["pending"]
    clock.t = datetime(2026, 11, 3, 8, 0, tzinfo=IST)          # identity arrives before the deadline
    rep = c.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["frozen"][0]["date"] == str(d0) and rep["frozen"][0]["denominator"] == N
    clock.t = evening(SESSIONS[1])
    rep = c.tick(root, source=FakeSource(clock, no_identity={SESSIONS[1]}), now=clock.t, ephemeral_test=True,
                 min_free_bytes=0)
    clock.t = datetime(2026, 11, 4, 9, 30, tzinfo=IST)         # still missing after the deadline
    rep = c.tick(root, source=FakeSource(clock, no_identity={SESSIONS[1]}), now=clock.t, ephemeral_test=True,
                 min_free_bytes=0)
    assert {"date": str(SESSIONS[1]), "reason": "IDENTITY_UNAVAILABLE"} in rep["missed"]


def test_friday_freeze_closes_before_a_sunday_special_session():
    from research.intelligence.data import nse_calendar
    friday, sunday = date(2026, 11, 6), date(2026, 11, 8)            # QT-03 counterexample
    assert str(sunday) in nse_calendar.documented_special_sessions()
    assert c.freeze_deadline(friday) == datetime(2026, 11, 8, 9, 0, tzinfo=IST)


def test_matching_prices_cannot_erase_a_calendar_session():
    from types import SimpleNamespace
    mon, tue, wed = date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)   # QT-04 counterexample
    store = SimpleNamespace(sessions=lambda: [mon, wed], history_sessions=lambda: [mon, wed],
                            source_receipt=lambda _: {"adjacency": {"prior": str(mon), "adjacent": True}})
    result = c.finalize_pending(store, tue, evening(wed))
    assert result["status"] == "SESSION_MISSING"
    assert c.finalize_pending(store, HOLIDAY, evening(wed))["status"] == "NOT_A_SESSION"


def test_torn_chain_tail_is_repaired_before_recovery(tmp_path):
    (tmp_path / "CONFIG.json").write_text("{}")                     # QT-07 counterexample
    (tmp_path / "log").mkdir()
    store = c.Store(tmp_path)
    d0, d1 = map(str, SESSIONS[:2])

    def receipt(d):      # every real freeze binds a source receipt (verify checks it, RC-01)
        body = c._enc({"date": d, "status": "NOT_A_SESSION"})
        c.write_once(store.p("receipts", "source", f"{d}.json"), body)
        return c._sha(body)

    first = c._enc({"prev_sha256": None, "session": d0, "source_receipt_sha256": receipt(d0)})
    c.write_once(store.p("freezes", f"{d0}.json"), first)
    store.chain_append("FREEZE", d0, first)
    chain = store.p("chain.jsonl")
    chain.write_bytes(chain.read_bytes().removesuffix(b"\n"))      # complete object, no newline
    c.write_once(store.p("freezes", f"{d1}.json"), c._enc({"prev_sha256": c._sha(first), "session": d1,
                                                         "source_receipt_sha256": receipt(d1)}))
    store.recover_chain()
    assert c.verify(tmp_path)["ok"]
    chain.write_bytes(chain.read_bytes() + b'{"seq": 2, "kin')          # half-written entry
    store.recover_chain()
    assert c.verify(tmp_path)["ok"] and len(store.chain()) == 2


def _log(root, key, day):
    """The optional-log receipt (receipts/if or receipts/pit) of one session."""
    return json.loads((root / "receipts" / key / f"{day}.json").read_text())


def _if_rows(n):
    return [{"seq_Id": str(i), "symbol": f"S{i % N:03d}", "qe_Date": "30-SEP-2026", "type": c.IF_TYPE,
             "broadcast_Date": "02-Nov-2026 18:05:00", "consolidated": "Consolidated"} for i in range(n)]


def test_integrated_filing_results_are_paged_completely_and_accounted(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    clock.t = evening(SESSIONS[0])
    c.tick(root, source=FakeSource(clock, integrated=_if_rows(230)), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = _log(root, "if", SESSIONS[0])
    assert rec["complete"] and rec["unique_filings"] == 230 and rec["expected"] == 230
    assert [pg["rows"] for pg in rec["pages"] if not pg.get("recheck")] == [100, 100, 30]
    assert rec["pages"][-1]["recheck"] and not rec["problems"]          # page 1 re-read: listing stable
    names = sorted(x.name for x in (root / "raw/if").iterdir())          # content-addressed; re-read dedups
    assert [n.split("-p")[1][:3] for n in names] == ["001", "002", "003"]
    from research.events import earnings
    loaded = earnings.load_integrated(sorted((root / "raw/if").iterdir()))
    assert len(loaded) == 230 and loaded["broadcast"].notna().all()


def test_a_failed_integrated_page_is_recorded_as_incomplete(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    clock.t = evening(SESSIONS[0])
    rep = c.tick(root, source=FakeSource(clock, integrated=_if_rows(230), fail_if_page=2), now=clock.t,
                 ephemeral_test=True, min_free_bytes=0)
    assert rep["frozen"]                                    # results-log gaps never block the freeze
    rec = _log(root, "if", SESSIONS[0])
    failed = [pg for pg in rec["pages"] if pg["page"] == 2]
    assert not rec["complete"] and failed == [{**failed[0], "http": 503, "error": "UNREADABLE_PAGE"}]
    assert rec["unique_filings"] == 100


class ShiftingSource(FakeSource):
    """Integrated listing changes between page reads (RC-02)."""
    def __init__(self, clock, pages_by_call):
        super().__init__(clock)
        self.pages_by_call, self.n = pages_by_call, 0

    def api(self, url, params):
        if url != c.IF_URL:
            return super().api(url, params)
        rows, total = self.pages_by_call[min(self.n, len(self.pages_by_call) - 1)]
        self.n += 1
        page, size = int(params["page"]), int(params["size"])
        return self._f(url, 200, json.dumps({"data": rows[(page - 1) * size: page * size], "totalCount": total}).encode())


def _store(tmp_path):
    import types
    return types.SimpleNamespace(p=lambda *a: tmp_path.joinpath(*a))


def test_listing_shift_during_paging_is_never_certified_complete(tmp_path):
    clock = Clock(evening(SESSIONS[0]))
    first = _if_rows(101)
    shifted = [r for r in _if_rows(103) if r["seq_Id"] != "99"]          # 99 removed, 101/102 added
    rec = c._acquire_integrated(_store(tmp_path), SESSIONS[0], ShiftingSource(clock, [(first, 101), (shifted, 102),
                                                                                    (shifted, 102)]))
    assert not rec["complete"] and "LISTING_CHANGED_DURING_PAGING" in rec["problems"]


def test_bad_totals_missing_ids_and_page_cap_are_not_complete(tmp_path, monkeypatch):
    clock = Clock(evening(SESSIONS[0]))
    st = _store(tmp_path)
    src = ShiftingSource(clock, [([], False)])                         # totalCount false is not an int
    assert c._acquire_integrated(st, SESSIONS[0], src)["complete"] is False
    noid = [{"symbol": "S000"}, {"symbol": "S001"}]
    rec = c._acquire_integrated(st, SESSIONS[1], ShiftingSource(clock, [(noid, 2)]))
    assert not rec["complete"] and any(p.startswith("FILING_WITHOUT_ID") for p in rec["problems"])
    monkeypatch.setattr(c, "IF_MAX_PAGES", 2)
    rec = c._acquire_integrated(st, SESSIONS[2], ShiftingSource(clock, [(_if_rows(250), 200)]))
    assert rec["truncated_at_max_pages"] and not rec["complete"]


def test_malformed_rows_and_retries_never_crash_or_block_the_freeze(tmp_path):
    clock = Clock(evening(SESSIONS[0]))
    st = _store(tmp_path)
    rec = c._acquire_integrated(st, SESSIONS[0], ShiftingSource(clock, [([None, _if_rows(1)[0]], 2)]))
    assert "NON_OBJECT_ROWS_PAGE_1" in rec["problems"] and not rec["complete"]
    c._acquire_integrated(st, SESSIONS[1], ShiftingSource(clock, [(_if_rows(3), 3)]))
    c._acquire_integrated(st, SESSIONS[1], ShiftingSource(clock, [(_if_rows(4), 4)]))   # retry, new bytes
    assert len(list((tmp_path / "raw/if").glob(f"{SESSIONS[1]}-p001-*.json.gz"))) == 2
    hist = _history_dir(tmp_path / "h" if (tmp_path / "h").mkdir() is None else tmp_path)
    root = tmp_path / "root"
    _init(root, hist, SESSIONS[0], clock)

    class Boom(FakeSource):
        def api(self, url, params):
            if url == c.IF_URL:
                raise RuntimeError("endpoint exploded")
            return super().api(url, params)

    clock.t = evening(SESSIONS[0])
    rep = c.tick(root, source=Boom(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["frozen"] and "error" in _log(root, "if", SESSIONS[0])


def test_optional_logs_run_after_the_freeze_and_never_near_an_open_deadline(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    clock.t = datetime(2026, 11, 3, 8, 30, tzinfo=IST)               # 30 min before Nov 2's deadline
    rep = c.tick(root, source=FakeSource(clock, integrated=_if_rows(5)), now=clock.t, ephemeral_test=True,
                 min_free_bytes=0)
    assert rep["frozen"]                                            # freeze first ...
    assert _log(root, "if", SESSIONS[0])["complete"]                 # ... then the log, with no open deadline left
    src = json.loads((root / "receipts/source" / f"{SESSIONS[0]}.json").read_text())
    assert "if" not in src and "pit" not in src                      # optional logs are never bound into the freeze
    # an OPEN deadline within 30 minutes (Nov 3 acquired but still pending identity) skips the optional phase
    clock.t = datetime(2026, 11, 4, 8, 35, tzinfo=IST)
    rep = c.tick(root, source=FakeSource(clock, integrated=_if_rows(5), no_identity={SESSIONS[1]}), now=clock.t,
                 ephemeral_test=True, min_free_bytes=0)
    assert not rep["frozen"] and f"{SESSIONS[1]}:IDENTITY" in rep["pending"]
    assert {"skipped": "NEAR_AN_OPEN_FREEZE_DEADLINE_OR_NO_BUDGET"} in rep["optional"]
    assert not (root / "receipts/if" / f"{SESSIONS[1]}.json").exists()


def test_verify_detects_rewritten_raw_evidence_and_receipts(tmp_path):
    import gzip
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:2], clock, integrated=_if_rows(5))
    assert c.verify(root)["ok"]
    page = sorted((root / "raw/if").iterdir())[0]
    page.write_bytes(gzip.compress(b'{"data": [], "totalCount": 0}'))     # RC-01: substituted filing evidence
    v = c.verify(root)
    assert not v["ok"] and any("integrated page" in p for p in v["problems"])
    rf = root / "receipts/source" / f"{SESSIONS[1]}.json"
    rf.write_bytes(rf.read_bytes().replace(b'"SESSION"', b'"SESSION" ', 1))  # edited receipt
    assert any("not bound to its source receipt" in p for p in c.verify(root)["problems"])


def test_confirmation_review_counterexamples_are_closed(tmp_path, monkeypatch):
    import gzip
    clock = Clock(evening(SESSIONS[0]))
    st = _store(tmp_path)
    rows = _if_rows(101)
    changed = [dict(rows[0], xbrl="new.xml", broadcast_Date="02-Nov-2026 19:00:00")] + rows[1:]
    rec = c._acquire_integrated(st, SESSIONS[0], ShiftingSource(clock, [(rows, 101), (rows, 101), (changed, 101)]))
    assert not rec["complete"] and "LISTING_CHANGED_DURING_PAGING" in rec["problems"]           # QT-RC-01
    rec = c._acquire_integrated(st, SESSIONS[1], ShiftingSource(clock, [([None, _if_rows(1)[0]], 1)]))
    assert not rec["complete"]                                                                  # QT-RC-02
    dup = [{"symbol": "S000", "xbrl": "x.xml", "seq_Id": False}, {"symbol": "S000", "xbrl": "x.xml"}]
    assert c._acquire_integrated(st, SESSIONS[2], ShiftingSource(clock, [(dup, 2)]))["unique_filings"] == 1
    monkeypatch.setattr(c, "IF_MAX_PAGES", 2)
    rec = c._acquire_integrated(st, SESSIONS[3], ShiftingSource(clock, [(_if_rows(150), 150)]))
    assert rec["complete"] and not rec["truncated_at_max_pages"]                               # QT-RC-07
    rec = c._acquire_integrated(st, SESSIONS[4], ShiftingSource(clock, [(_if_rows(250), 200)]))
    assert not rec["complete"]                                         # underreported total at the cap
    assert rec["window"]["from_date"] == (SESSIONS[4] - timedelta(days=7)).strftime("%d-%m-%Y")   # QT-RC-04


def test_partial_pages_stay_bound_and_identity_is_bound_to_the_freeze(tmp_path):
    import gzip
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)

    class HalfBoom(FakeSource):                                       # page 1 fine, page 2 explodes
        def api(self, url, params):
            if url == c.IF_URL and int(params["page"]) == 2:
                raise RuntimeError("mid-paging failure")
            return super().api(url, params)

    clock.t = evening(SESSIONS[0])
    c.tick(root, source=HalfBoom(clock, integrated=_if_rows(150)), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = _log(root, "if", SESSIONS[0])
    assert "error" in rec and rec["pages"][0]["file"] and not rec["complete"]                  # QT-RC-03
    assert c.verify(root)["ok"]
    page = root / "raw/if" / rec["pages"][0]["file"]
    page.write_bytes(b"not gzip at all")                                                        # QT-RC-08
    assert any("integrated page" in p for p in c.verify(root)["problems"])
    zipf = root / "raw/cm" / f"{SESSIONS[0]}.zip"
    zipf.write_bytes(zipf.read_bytes() + b" ")                                                  # QT-RC-05b
    assert any("identity file does not match" in p for p in c.verify(root)["problems"])


def test_a_root_restored_from_backup_ticks_and_verifies(tmp_path):
    import shutil
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:2], clock)
    restored = tmp_path / "restored"
    c.backup(root, restored)                               # backups skip log/, tick.lock and status.json
    assert not (restored / "log").exists()
    assert c.verify(restored)["ok"]
    rep = run_days(restored, SESSIONS[2:3], clock)[0]       # disk-floor run first, then a normal tick
    assert rep["frozen"] and c.verify(restored)["ok"]
    floor = c.tick(restored, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=10**18)
    assert floor["errors"] == ["DISK_FLOOR: intake stopped"]


def test_matured_evidence_feeds_the_existing_lifecycle_without_authority(tmp_path):
    from research.autonomy import economic_ranking as economic
    from research.prospective import learning_feed as lf
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    drop = {SESSIONS[1]: tuple(f"S{i:03d}" for i in range(3))}       # 3 eligible names do not trade next day
    run_days(root, SESSIONS[:9], clock, drop=drop)
    cohort, rep = lf.cohort_from_collector(root, 1)
    assert cohort.source == "PROSPECTIVE_COUNTERFACTUAL" and cohort.protocol.horizon == 1
    frozen = sum(json.loads((root / "freezes" / f"{d}.json").read_text())["eligible"] for d in rep["matured_sessions"])
    assert len(cohort.eligible) == frozen and len(cohort.outcomes) == frozen   # full frozen denominator
    assert rep["rows"]["NO_ENTRY"] == 3 and rep["immature_sessions"] == [str(SESSIONS[8])]
    assert rep["overlap_skipped"] == [str(d) for d in SESSIONS[1:8:2]]   # h=1: every other formation
    with pytest.raises(ValueError, match="matured"):                  # same-day maturity is not usable
        economic.estimate(cohort, as_of=SESSIONS[7], minimum_periods=3)   # last selected maturity
    est = economic.estimate(cohort, as_of=SESSIONS[8] + timedelta(days=1), minimum_periods=3)
    assert isinstance(est, dict)
    with pytest.raises(ValueError):                                   # no fitting authority for real evidence
        economic.fit_fixture(cohort, as_of=SESSIONS[8], minimum_periods=3)


# --------------------------------------------------- SEBI-PIT insider log (C2) ---
def _pit_rows(n, start=0):
    """Successor-feed listing rows (corporates-pit-gg): one XBRL file per filing."""
    return [{"appId": str(1000 + i), "symbol": f"S{i % N:03d}", "regulation": "Regulation 7 (2)",
             "typeOfSubmission": "Original", "exchdisstime": "02-Nov-2026 19:35:00",
             "xmlFileName": f"{c.PIT_XML_PREFIX}IT_WebXMLFile_{1000 + i}.xml"}
            for i in range(start, start + n)]


class PitSource(FakeSource):
    """Serves a different SEBI-PIT listing on each read."""
    def __init__(self, clock, listings):
        super().__init__(clock)
        self.listings, self.n = listings, 0

    def api(self, url, params):
        if url != c.PIT_URL:
            return super().api(url, params)
        body = self.listings[min(self.n, len(self.listings) - 1)]
        self.n += 1
        return self._f(url, 200, body if isinstance(body, bytes) else json.dumps({"data": body}).encode())


def test_insider_log_is_complete_bound_and_verified(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    rows = _pit_rows(40) + [_pit_rows(1, start=3)[0] | {"secVal": "2600000"}]      # one revised duplicate id
    run_days(root, SESSIONS[:2], clock, pit=rows)
    rec = _log(root, "pit", SESSIONS[0])
    assert rec["complete"] and rec["unique_disclosures"] == 40 and not rec["problems"]
    assert [r["read"] for r in rec["reads"]] == [1, 2] and rec["reads"][0]["duplicate_ids"] == 1
    assert rec["window"]["to_date"] == SESSIONS[0].strftime("%d-%m-%Y")
    assert len(list((root / "raw/pit").glob(f"{SESSIONS[0]}-*.json.gz"))) == 1     # identical reads share a file
    assert c.verify(root)["ok"]
    import gzip
    f = sorted((root / "raw/pit").iterdir())[0]
    f.write_bytes(gzip.compress(b'{"data": []}'))                                  # substituted evidence
    assert any("insider listing" in p for p in c.verify(root)["problems"])


def test_insider_listing_change_bad_rows_and_failures_are_never_complete(tmp_path):
    clock = Clock(evening(SESSIONS[0]))
    st = _store(tmp_path)
    rec = c._acquire_pit(st, SESSIONS[0], PitSource(clock, [_pit_rows(5), _pit_rows(6)]))
    assert not rec["complete"] and "LISTING_CHANGED_BETWEEN_READS" in rec["problems"]
    assert len(list((tmp_path / "raw/pit").glob(f"{SESSIONS[0]}-*.json.gz"))) == 2   # both versions kept
    noid = [{"symbol": "S000"}]
    rec = c._acquire_pit(st, SESSIONS[1], PitSource(clock, [noid]))
    assert not rec["complete"] and "DISCLOSURE_WITHOUT_ID_READ_1" in rec["problems"]
    rec = c._acquire_pit(st, SESSIONS[2], PitSource(clock, [[None, _pit_rows(1)[0]]]))
    assert not rec["complete"] and "NON_OBJECT_ROWS_READ_1" in rec["problems"]
    rec = c._acquire_pit(st, SESSIONS[3], PitSource(clock, [b"<html>blocked</html>"]))
    assert not rec["complete"] and rec["reads"] == [{**rec["reads"][0], "error": "UNREADABLE_LISTING"}]
    assert len(rec["reads"]) == 1
    rec = c._acquire_pit(st, SESSIONS[4], PitSource(clock, [[{"appId": True, "symbol": "X"}]]))
    assert not rec["complete"]                                                      # a bool is not an id


def test_insider_log_failure_or_deadline_never_blocks_the_freeze(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)

    class Boom(FakeSource):
        def api(self, url, params):
            if url == c.PIT_URL:
                raise RuntimeError("endpoint exploded")
            return super().api(url, params)

    clock.t = evening(SESSIONS[0])
    rep = c.tick(root, source=Boom(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = _log(root, "pit", SESSIONS[0])
    assert rep["frozen"] and "error" in rec and rec["complete"] is False
    clock.t = datetime(2026, 11, 4, 8, 30, tzinfo=IST)                # 30 min before Nov 3's deadline
    rep = c.tick(root, source=FakeSource(clock, pit=_pit_rows(3)), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["frozen"] and _log(root, "pit", SESSIONS[1])["complete"]
    assert c.verify(root)["ok"]


# ------------------------------------------------ review QT-01/02/03/09 (cycle 3) ---
def test_slow_optional_logs_cannot_cost_a_live_freeze(tmp_path, monkeypatch):
    d = SESSIONS[0]
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, _history_dir(tmp_path), d, clock)
    cutoff = c.freeze_deadline(d) - c.FREEZE_MARGIN

    class LiveClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock().astimezone(tz)

    class SlowLogs(FakeSource):
        def api(self, url, params):
            if url == c.IF_URL:
                clock.t = cutoff - timedelta(seconds=1)
            if url == c.PIT_URL:
                clock.t += timedelta(seconds=2)
                raise TimeoutError("PIT timed out")
            return super().api(url, params)

    monkeypatch.setattr(c, "datetime", LiveClock)
    monkeypatch.setattr(c, "check_root", lambda path, **kwargs: path)
    clock.t = cutoff - timedelta(minutes=21)
    report = c.tick(root, source=SlowLogs(clock), now=clock.t, min_free_bytes=0)
    assert [item["date"] for item in report["frozen"]] == [str(d)]


def test_optional_log_stops_at_its_wall_clock_budget(tmp_path):
    clock = Clock(evening(SESSIONS[0]))

    class Slow(FakeSource):
        def api(self, url, params):
            clock.t += timedelta(minutes=4)
            return super().api(url, params)

    stop = clock.t + timedelta(minutes=10)
    rec = c._acquire_integrated(_store(tmp_path), SESSIONS[0], Slow(clock, integrated=_if_rows(950)),
                                stop_at=stop, clock=clock)
    assert "BUDGET_EXHAUSTED" in rec["problems"] and not rec["complete"] and len(rec["pages"]) == 3


@pytest.mark.parametrize("body", [
    b'{"data":[{"appId":"1"}],"totalCount":2}',
    b'{"data":[{"symbol":"AAA"}],"data":[{"appId":"1"}]}',
    b'{"data":[]}',
])
def test_stable_incomplete_pit_payload_is_not_certified(tmp_path, body):
    clock = Clock(evening(SESSIONS[0]))
    rec = c._acquire_pit(_store(tmp_path), SESSIONS[0], PitSource(clock, [body]))
    assert rec["complete"] is False and rec["reads"][0]["sha256"] == c._sha(body)   # bytes kept even if invalid


def test_published_pit_file_remains_accounted_for_after_sync_error(tmp_path, monkeypatch):
    d = SESSIONS[0]
    root, backup = tmp_path / "root", tmp_path / "backup"
    clock = Clock(None)
    _init(root, _history_dir(tmp_path), d, clock)
    pit_dir = root.resolve() / "raw" / "pit"
    original_open = c.os.open

    def fail_pit_directory_open(path, *args, **kwargs):
        from pathlib import Path
        if Path(path) == pit_dir:
            raise OSError("directory sync failed after rename")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(c.os, "open", fail_pit_directory_open)
        assert run_days(root, [d], clock, pit=_pit_rows(1))[0]["frozen"]
    c.backup(root, backup)
    raw = {p.name for p in (backup / "raw/pit").glob("*.json.gz")}
    referenced = {r.get("file") for r in _log(backup, "pit", d)["reads"]}
    assert raw and raw <= referenced and c.verify(backup)["ok"]


@pytest.mark.parametrize("damage", ["missing_digest", "bad_deflate", "200_without_file"])
def test_pit_verify_reports_unverifiable_read(tmp_path, damage):
    import gzip
    d = SESSIONS[0]
    (tmp_path / "CONFIG.json").write_text("{}")
    raw = b'{"data":[{"appId":"1"}]}'
    digest = c._sha(raw)
    name = f"{d}-{digest}.json.gz"
    read = {"read": 1, "http": 200, "file": name, "sha256": digest}
    if damage == "missing_digest":
        del read["sha256"]
    elif damage == "200_without_file":
        del read["file"], read["sha256"]
    else:
        path = tmp_path / "raw" / "pit" / name
        path.parent.mkdir(parents=True)
        broken = bytearray(gzip.compress(raw, mtime=0))
        broken[10] = 0x07
        path.write_bytes(broken)
    receipt = tmp_path / "receipts" / "pit" / f"{d}.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(c._enc({"session": str(d), "reads": [read], "complete": False}))
    assert any("insider listing" in problem for problem in c.verify(tmp_path)["problems"])


# ---------------------------------------------- successor feed: per-filing XBRL (C2 v2)
def test_every_listed_filing_xml_is_held_reused_and_verified(tmp_path):
    import gzip
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:2], clock, pit=_pit_rows(6))
    first, second = _log(root, "pit", SESSIONS[0]), _log(root, "pit", SESSIONS[1])
    assert first["complete"] and len([x for x in first["xmls"] if not x.get("reused")]) == 6
    assert second["complete"] and all(x.get("reused") for x in second["xmls"])       # same filings: no refetch
    assert len(list((root / "raw/pit_xml").glob("*.xml.gz"))) == 6 and c.verify(root)["ok"]
    victim = sorted((root / "raw/pit_xml").iterdir())[0]
    victim.write_bytes(gzip.compress(b"<xbrl>forged</xbrl>"))
    assert any("insider filing" in p for p in c.verify(root)["problems"])


def test_missing_or_unofficial_filing_xml_is_never_complete(tmp_path):
    clock = Clock(evening(SESSIONS[0]))
    st = _store(tmp_path)
    rows = _pit_rows(3)

    class Missing(PitSource):
        xml_missing = {rows[1]["xmlFileName"]}

    rec = c._acquire_pit(st, SESSIONS[0], Missing(clock, [rows]))
    assert not rec["complete"] and "XML_MISSING_1" in rec["problems"]
    assert [x.get("error") for x in rec["xmls"]] == [None, "UNREADABLE_XML", None]
    evil = [dict(rows[0], appId="77", xmlFileName="https://evil.example/corporate/xbrl/x.xml"),
            dict(rows[0], appId="../78")]
    rec = c._acquire_pit(st, SESSIONS[1], PitSource(clock, [evil]))
    assert not rec["complete"] and "XML_URL_NOT_OFFICIAL_77" in rec["problems"]
    assert "FILING_WITHOUT_SAFE_ID" in rec["problems"] and not any(x.get("url", "").startswith("https://evil")
                                                                   for x in rec["xmls"])



# ---------------------------------------------------------------- cycle-4 review (QT-01, QT-11)
@pytest.mark.parametrize("cached", [False, True])
def test_review_pit_requires_readable_xml(tmp_path, cached):
    day = SESSIONS[0]
    clock = Clock(evening(day))
    rows = _pit_rows(1)

    class BadXml(PitSource):
        def archive(self, url):
            return self._f(url, 200, b"<html>Service unavailable</html>")

    if cached:                                  # a stray file with the right name is never trusted
        path = tmp_path / "raw" / "pit_xml" / f"1000-{'0' * 64}.xml.gz"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"broken gzip")
    receipt = c._acquire_pit(_store(tmp_path), day, BadXml(clock, [rows]))
    assert not receipt["complete"]
    assert not any(x.get("reused") for x in receipt["xmls"])


def test_review_reuse_needs_a_verified_receipt_for_the_same_url(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:1], clock, pit=_pit_rows(2))
    moved = [dict(r, xmlFileName=r["xmlFileName"].replace("IT_WebXMLFile_", "IT_Moved_")) for r in _pit_rows(2)]
    run_days(root, SESSIONS[1:2], clock, pit=moved)
    second = _log(root, "pit", SESSIONS[1])
    assert second["complete"] and not any(x.get("reused") for x in second["xmls"])    # new URL -> refetched
    assert c.verify(root)["ok"]


def test_review_verify_reconciles_complete_receipts_with_their_listing(tmp_path):
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    run_days(root, SESSIONS[:1], clock, pit=_pit_rows(3))
    rf = root / "receipts/pit" / f"{SESSIONS[0]}.json"
    obj = json.loads(rf.read_text())
    obj["xmls"] = obj["xmls"][:-1]                  # drop one filing's record, keep complete=True
    rf.chmod(0o644)
    rf.write_bytes(c._enc(obj))
    assert any("lacks XML" in p for p in c.verify(root)["problems"])


def test_review_pit_final_fetch_cannot_certify_after_deadline(tmp_path):
    day = SESSIONS[0]
    clock = Clock(evening(day))
    stop = clock.t + timedelta(seconds=1)

    class Slow(PitSource):
        def archive(self, url):
            clock.t = stop + timedelta(seconds=1)
            return super().archive(url)

    receipt = c._acquire_pit(_store(tmp_path), day, Slow(clock, [_pit_rows(1)]), stop_at=stop, clock=clock)
    assert not receipt["complete"] and "BUDGET_EXHAUSTED" in receipt["problems"]


def test_insider_log_is_off_by_default_pending_owner_decision_f1(monkeypatch):
    monkeypatch.delenv("QT_COLLECTOR_PIT_LOG", raising=False)
    assert c.optional_log_keys() == ("if",)
    monkeypatch.setenv("QT_COLLECTOR_PIT_LOG", "1")
    assert c.optional_log_keys() == ("if", "pit")
    monkeypatch.setenv("QT_COLLECTOR_PIT_LOG", "yes")              # only the exact opt-in enables it
    assert c.optional_log_keys() == ("if",)


def test_default_tick_makes_no_insider_request_and_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("QT_COLLECTOR_PIT_LOG", raising=False)
    hist = _history_dir(tmp_path)
    root = tmp_path / "root"
    clock = Clock(None)
    _init(root, hist, SESSIONS[0], clock)
    seen = []

    class Watch(FakeSource):
        def api(self, url, params):
            seen.append(url)
            return super().api(url, params)

    clock.t = evening(SESSIONS[0])
    rep = c.tick(root, source=Watch(clock, integrated=_if_rows(2), pit=_pit_rows(3)), now=clock.t,
                 ephemeral_test=True, min_free_bytes=0)
    assert rep["frozen"] and c.PIT_URL not in seen and c.IF_URL in seen
    assert {"log": "pit", "skipped": "DISABLED_PENDING_OWNER_DECISION_F1"} in rep["optional"]
    assert not (root / "receipts" / "pit").exists() or not any((root / "receipts" / "pit").iterdir())
    assert c.verify(root)["ok"]


# ---------------------------------------------------------------- review 9 (QT-06)
def test_pit_xml_receipt_keeps_the_permission_refusal_reason(tmp_path):
    day = SESSIONS[0]
    clock = Clock(evening(day))

    class Refused(PitSource):
        def archive(self, url):
            return c.Fetched(url, None, b"", None, None, clock().isoformat(), "SOURCE_PERMISSION_UNRESOLVED:nse_web")

    receipt = c._acquire_pit(_store(tmp_path), day, Refused(clock, [_pit_rows(1)]))
    assert not receipt["complete"]
    assert [x.get("error") for x in receipt["xmls"]] == ["SOURCE_PERMISSION_UNRESOLVED:nse_web"]
