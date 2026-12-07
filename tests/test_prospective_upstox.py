"""Upstox-sourced prospective collector (A2-b, prepared): full lifecycle on a synthetic source. No network."""
from __future__ import annotations

import gzip
import json
from datetime import date, datetime, time, timedelta, timezone
from email.utils import format_datetime

import pytest

from data import upstox_client as U
from research.prospective import collector as c
from research.prospective import upstox_collector as X

IST = X.IST
N = 240
LIQUID = 200
CV = c.calendar_view()
ALL = [date(2026, 1, 1) + timedelta(days=i) for i in range(365)]
ALL = [d for d in ALL if c.calendar_says(d, CV) == "SESSION"]
# Synthetic 2025 weekdays before the verified calendar year, so a full 261-session seed exists.
ALL = [date(2025, 1, 1) + timedelta(days=i) for i in range(365)
       if (date(2025, 1, 1) + timedelta(days=i)).weekday() < 5] + ALL
START = date(2026, 11, 2)
PROSPECTIVE = [d for d in ALL if START <= d <= date(2026, 11, 20)]
SEED_AS_OF = START - timedelta(days=1)


@pytest.fixture(autouse=True)
def _short_seed(monkeypatch):
    """About 85 seeded sessions: enough history for eligibility (60), a third of the runtime."""
    monkeypatch.setattr(X, "SEED_DAYS", 125)


def key(i):
    return f"NSE_EQ|INE{i:03d}A01011"


def price(i, k):
    return round(100 + i * 0.5 + (k % 7) * 0.3 + (i % 5) * 0.1 * (k % 3), 2)


def bar(i, d):
    k = ALL.index(d)
    prev = price(i, k - 1) if k else price(i, 0)
    cl = price(i, k)
    vol = 2_000_000 if i < LIQUID else 5_000
    return {"open": prev, "high": max(prev, cl) + 0.5, "low": min(prev, cl) - 0.5, "close": cl, "volume": vol}


def ts(d):
    return int(datetime.combine(d, time(0, 0), IST).timestamp() * 1000)


class Clock:
    def __init__(self, t=None):
        self.t = t


class FakeSource:
    """Upstox as measured: quotes carry today's bar after the close; candles serve a day only from the next day."""

    def __init__(self, clock, *, drop=(), skew_s=0, stale=False, ca=None, ref_skip=(), official=None,
                 ca_from_ex=False, full_stale=()):
        self.clock, self.drop, self.skew, self.stale = clock, set(drop), skew_s, stale
        self.ca, self.ref_skip = ca or {}, set(ref_skip)
        self.ca_from_ex, self.full_stale = ca_from_ex, set(full_stale)   # full_stale: not yet traded today
        self.official = official or {}          # i -> rupees the exchange's official close differs from the LTP
        self.calls = []

    def _prov(self):
        now = self.clock.t
        return {"source_id": "upstox_api", "completed_at": now.astimezone(timezone.utc).isoformat(),
                "server_date": format_datetime((now - timedelta(seconds=self.skew)).astimezone(timezone.utc),
                                               usegmt=True), "body_sha256": "f" * 64}

    def instrument_master(self):
        self.calls.append("master")
        rows = [{"segment": "NSE_EQ", "instrument_type": "EQ", "isin": f"INE{i:03d}A01011", "instrument_key": key(i),
                 "trading_symbol": f"S{i:03d}", "name": f"S{i}"} for i in range(N)]
        rows.append({"segment": "NSE_INDEX", "instrument_type": "INDEX", "instrument_key": X.REFERENCE_KEY})
        return rows, self._prov()

    def _live(self):
        now = self.clock.t.astimezone(IST)
        done = [d for d in ALL if d < now.date() or (d == now.date() and now.time() >= time(9, 15))]
        live = done[-1]
        if self.stale:
            live = done[-2]
        return live, done[done.index(live) - 1]

    def quotes_ohlc(self, keys):
        self.calls.append(("quotes", len(keys)))
        live, prev = self._live()
        out = {}
        for k in keys:
            if k in self.drop:
                continue
            i = None if k == X.REFERENCE_KEY else int(k[-9:-6])
            mk = (lambda d: {"open": 25000.0, "high": 25100.0, "low": 24900.0, "close": 25050.0, "volume": 0,
                             "ts": ts(d)}) if i is None else (lambda d: {**bar(i, d), "ts": ts(d)})
            out[k.replace("|", ":")] = {"instrument_token": k, "last_price": mk(live)["close"],
                                        "live_ohlc": mk(live), "prev_ohlc": mk(prev)}
        return out, self._prov()

    def quotes_full(self, keys):
        """Full quote: ``ohlc`` is the live session's bar; ``prev_close_price`` the exchange's close before it."""
        self.calls.append(("full", len(keys)))
        live, prev = self._live()
        out = {}
        for k in keys:
            if k in self.drop:
                continue
            if k == X.REFERENCE_KEY:
                out["NSE_INDEX:Nifty 50"] = {"instrument_token": k, "ohlc": {"close": 25050.0, "ts": ts(live)},
                                             "prev_close_price": 25050.0}
                continue
            i = int(k[-9:-6])
            leg = prev if k in self.full_stale else live
            out[k.replace("|", ":")] = {"instrument_token": k, "ohlc": {**bar(i, leg), "ts": ts(leg)},
                                        "prev_close_price": round(bar(i, prev)["close"] + self.official.get(i, 0.0), 2)}
        return out, self._prov()

    def candles(self, k, frm, to):
        self.calls.append(("candles", k, frm, to))
        today = self.clock.t.astimezone(IST).date()
        days = [d for d in ALL if frm <= d.isoformat() <= to and d < today]
        if k == X.REFERENCE_KEY:
            days = [d for d in days if d not in self.ref_skip]
            rows = [[f"{d}T00:00:00+05:30", 25000.0, 25100.0, 24900.0, 25050.0, 0, 0] for d in days]
        else:
            i = int(k[-9:-6])
            rows = [[f"{d}T00:00:00+05:30", *(bar(i, d)[f] for f in ("open", "high", "low", "close", "volume")), 0]
                    for d in days]
        return {"candles": rows[::-1]}, self._prov()

    def corporate_actions(self, isin):
        self.calls.append(("ca", isin))
        rows = self.ca.get(isin, [])
        if self.ca_from_ex:                     # a list shows an action only from its ex-date (review finding 2)
            today = self.clock.t.astimezone(IST).date()
            rows = [r for r in rows if datetime.strptime(r["expiry_date"], "%d %b %Y").date() <= today]
        return rows, self._prov()


def evening(d, hh=19):
    return datetime.combine(d, time(hh, 0), IST)


def setup(tmp_path, clock, **kw):
    root = tmp_path / "root"
    clock.t = evening(SEED_AS_OF, 10)
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    out = X.seed(root, source=FakeSource(clock, **kw), as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True,
                 now=clock.t, guard=None)
    assert out.get("complete") is True, out
    return root, out


def run(root, days, clock, upkeep=500, **kw):
    """One tick per evening. Production ticks every 15 minutes, so a day's CA upkeep covers every eligible
    name; one synthetic tick a day gets the same coverage through a larger per-tick budget."""
    reps = []
    for d in days:
        clock.t = evening(d)
        reps.append(X.tick(root, source=FakeSource(clock, **kw), now=clock.t, ephemeral_test=True, min_free_bytes=0,
                           upkeep_budget=upkeep))
    return reps


def test_init_refuses_a_past_start_and_the_seed_needs_the_owner(tmp_path):
    clock = Clock(evening(PROSPECTIVE[3]))
    with pytest.raises(c.CollectorIntegrityError, match="never be prospective"):
        X.init(tmp_path / "r", start=PROSPECTIVE[0], ephemeral_test=True, now=clock.t)
    clock.t = evening(SEED_AS_OF, 10)
    X.init(tmp_path / "r", start=START, ephemeral_test=True, now=clock.t)
    cfg = json.loads((tmp_path / "r" / "CONFIG.json").read_text())
    assert cfg["schema"] == X.SCHEMA != c.SCHEMA and "deliv_pct_5" not in cfg["features"]
    src = FakeSource(clock)
    out = X.seed(tmp_path / "r", source=src, as_of=SEED_AS_OF, ephemeral_test=True)
    assert out["refused"] == "BULK_NOT_APPROVED" and out["plan"]["keys"] == N + 1
    assert src.calls == ["master"]                                    # no candle request without approval
    with pytest.raises(c.CollectorIntegrityError, match="before the first prospective"):
        X.seed(tmp_path / "r", source=src, as_of=START, owner_approved=True, ephemeral_test=True, now=clock.t)
    with pytest.raises(c.CollectorIntegrityError, match="Too late"):          # after the start's 16:30
        X.seed(tmp_path / "r", source=src, as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True,
               now=evening(START, 17), guard=None)


def test_full_lifecycle_freezes_confirms_matures_and_verifies(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "HttpSource", lambda *a, **k: (_ for _ in ()).throw(AssertionError("NSE host contacted")))
    clock = Clock()
    root, seeded = setup(tmp_path, clock)
    assert seeded["seeded_sessions"] >= 80 and seeded["errors"] == {} and seeded["requests_spent"] == N + 2
    reps = run(root, PROSPECTIVE, clock)
    status = json.loads((root / "status.json").read_text())
    assert status["freezes"] == len(PROSPECTIVE) and status["missed"] == []
    assert all(r["requests"] <= 3 for r in reps)       # master + quote batch + official-close batch
    first = json.loads((root / "freezes" / f"{PROSPECTIVE[0]}.json").read_text())
    assert first["source"] == "upstox_api" and first["denominator"] == N and first["eligible"] == LIQUID
    assert {tuple(r["reasons"]) for r in first["rows"] if not r["eligible"]} == {("ILLIQUID",)}
    rec = json.loads((root / "receipts/source" / f"{PROSPECTIVE[1]}.json").read_text())
    assert rec["adjacency"]["adjacent"] and rec["quotes"]["returned_share"] == 1.0
    ref = json.loads((root / "receipts/ref" / f"{PROSPECTIVE[0]}.json").read_text())
    assert ref["confirmed"] is True and all(ch.get("close_diff", 0) == 0 for ch in ref["checks"][1:])
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())
    h5 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h05.json").read_text())
    assert h1["status"] == "MATURED" and h1["window"] == [str(PROSPECTIVE[1])]
    assert h5["counts"] == {"OK": LIQUID} and h5["basket_gross"] is not None
    assert X.verify(root)["ok"]
    before = {p: p.read_bytes() for p in root.rglob("*.json") if p.parent.name != "log" and p.name != "status.json"}
    again = X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert again["frozen"] == [] and all(p.read_bytes() == b for p, b in before.items())


def test_incomplete_quotes_stay_pending_then_the_next_session_recovers_the_bar(tmp_path):
    """The next evening's quote carries the missed session as prev_ohlc: history is recovered, the freeze is not."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    gap = PROSPECTIVE[2]
    dropped = [key(i) for i in range(12)]                              # 5% of keys silently omitted
    rep = run(root, [gap], clock, drop=dropped)[0]
    assert rep["pending"] and "QUOTES_INCOMPLETE" in rep["pending"][0]
    rep = run(root, PROSPECTIVE[3:4], clock)[0]
    rec = json.loads((root / "receipts/source" / f"{gap}.json").read_text())
    assert rec["status"] == "SESSION" and rec["quotes"]["legs"] == {"prev_ohlc": N}
    assert {"date": str(gap), "reason": "QUOTES_FETCHED_AFTER_DEADLINE"} in rep["missed"]
    nxt = json.loads((root / "receipts/source" / f"{PROSPECTIVE[3]}.json").read_text())
    assert nxt["adjacency"]["adjacent"] is True


def test_a_session_never_recovered_is_missing_and_breaks_adjacency(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    gap = PROSPECTIVE[2]
    dropped = [key(i) for i in range(12)]
    run(root, PROSPECTIVE[2:4], clock, drop=dropped)                   # incomplete two evenings running
    run(root, PROSPECTIVE[4:6], clock)
    hole = json.loads((root / "receipts/source" / f"{gap}.json").read_text())
    after = json.loads((root / "receipts/source" / f"{PROSPECTIVE[3]}.json").read_text())
    assert hole["status"] == "SESSION_MISSING" and after["status"] == "SESSION"
    assert after["adjacency"]["adjacent"] is False                     # the calendar session in between is absent


def test_bars_not_dated_this_session_are_never_used(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    rep = run(root, PROSPECTIVE[:1], clock, stale=True)[0]
    assert rep["frozen"] == [] and "BARS_NOT_DATED_THIS_SESSION" in rep["pending"][0]


def test_late_acquisition_uses_prev_leg_and_is_an_immutable_miss(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    d = PROSPECTIVE[0]
    clock.t = datetime.combine(PROSPECTIVE[1], time(11, 0), IST)        # next session, market open
    rep = X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = json.loads((root / "receipts/source" / f"{d}.json").read_text())
    assert rec["status"] == "SESSION" and rec["quotes"]["legs"] == {"prev_ohlc": N}
    assert rep["missed"] == [{"date": str(d), "reason": "QUOTES_FETCHED_AFTER_DEADLINE"}]


def test_untrusted_clock_refuses_the_freeze(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    rep = run(root, PROSPECTIVE[:1], clock, skew_s=600)[0]
    assert rep["missed"] == [{"date": str(PROSPECTIVE[0]), "reason": "CLOCK_UNTRUSTED"}]


def test_reference_that_skips_a_session_is_recorded_not_waited_on(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:4], clock, ref_skip={PROSPECTIVE[1]})
    ref = json.loads((root / "receipts/ref" / f"{PROSPECTIVE[1]}.json").read_text())
    assert ref["confirmed"] is False
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())
    assert h1["status"] == "UNRESOLVED_MISSING_SESSION" and h1["reason"] == "REFERENCE_DID_NOT_CONFIRM"


def test_actions_apply_only_confirmed_factors_and_never_inside_the_seed():
    ev = lambda name, ex, ratio=None, amount=None, details=None: {
        "name": name, "expiry_date": ex, "ratio": ratio, "amount": amount,
        "event_details": [{"name": "Details", "value": details}] if details else []}
    lists = {"INE001A01011": [ev("Bonus", "10 Nov 2026", ratio="1:1", details="Bonus 1:1"),
                              ev("Dividend", "12 Nov 2026", amount=5.0),
                              ev("Bonus", "20 Oct 2026", ratio="1:1", details="Bonus 1:1")],      # inside the seed
             "INE002A01011": [ev("Split", "11 Nov 2026", ratio="10:1")],                            # ratio alone
             "INE003A01011": [ev("Rights", "13 Nov 2026", ratio="1:5")]}
    a = X.actions_from_lists(lists, date(2026, 11, 1))
    assert a["factors"][["symbol", "factor"]].values.tolist() == [["INE001A01011", 2.0]]
    assert a["dividends"]["amount"].tolist() == [5.0]
    assert sorted(a["unresolved"]["kind"]) == ["rights", "split:RATIO_ASSUMED_FORMAT"]


def test_ca_rotation_is_bounded_and_flags_large_moves_first(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:1], clock, upkeep=X.CA_PER_TICK)
    store = X.UpstoxStore(root)
    held = {r["isin"] for r in store.ca_index()}
    assert len(held) == X.CA_PER_TICK                                   # the tick's own upkeep is bounded
    src = FakeSource(clock)
    rep = X.refresh_corporate_actions(store, src, clock.t, budget=7)
    assert rep["requested"] == 7 and len([x for x in src.calls if x[0] == "ca"]) == 7
    rep2 = X.refresh_corporate_actions(store, src, clock.t, budget=500)
    assert rep2["requested"] == N - len(held) - 7                       # fresh lists are never re-fetched
    assert X.refresh_corporate_actions(store, src, clock.t, budget=500)["requested"] == 0


def test_tampered_bars_are_detected(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    f = X.UpstoxStore(root).bars_path(PROSPECTIVE[0])
    rows = json.loads(gzip.decompress(f.read_bytes()))
    rows[0]["close"] += 1
    f.write_bytes(gzip.compress(json.dumps(rows).encode()))
    v = X.verify(root)
    assert not v["ok"] and any("bars" in p for p in v["problems"])


def test_upstox_errors_leave_the_date_pending(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)

    class Down(FakeSource):
        def quotes_ohlc(self, keys):
            raise U.UpstoxError("rate limited", status=429, code="RATE_LIMITED")

    clock.t = evening(PROSPECTIVE[0])
    rep = X.tick(root, source=Down(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["pending"] == [f"{PROSPECTIVE[0]}:QUOTES_UNAVAILABLE:RATE_LIMITED"] and rep["frozen"] == []


def test_a_master_transport_failure_is_classified_in_the_tick_log(tmp_path):
    """1 Dec: 13 ticks said only MASTER_UNAVAILABLE:TRANSPORT. The category now reaches the pending reason and a
    sanitized diagnostic in the tick report; the date stays pending and nothing is frozen."""
    import requests
    import urllib3
    clock = Clock()
    root, _ = setup(tmp_path, clock)

    class NoDns(FakeSource):
        def instrument_master(self):
            exc = requests.exceptions.ReadTimeout(urllib3.exceptions.ReadTimeoutError(None, "/x", "Read timed out."))
            raise U.UpstoxError("x", code="TRANSPORT", detail=U.transport_category(exc), elapsed_s=30.0,
                                exception_class=type(exc).__name__)

    clock.t = evening(PROSPECTIVE[0])
    rep = X.tick(root, source=NoDns(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["pending"] == [f"{PROSPECTIVE[0]}:MASTER_UNAVAILABLE:TRANSPORT:READ_TIMEOUT"] and rep["frozen"] == []
    assert rep["diagnostics"] == [{"date": str(PROSPECTIVE[0]), "stage": "master", "code": "TRANSPORT",
                                   "category": "READ_TIMEOUT", "exception_class": "ReadTimeout", "elapsed_s": 30.0,
                                   "http_status": None}]


def test_first_session_without_history_or_actions_freezes_without_crashing(tmp_path):
    """Real rehearsal 30 Nov: a root with one session and no CA list made daily_returns object-typed (empty
    action frames, pandas 3), and a zero-volume name then raised ZeroDivisionError inside the freeze."""
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    rows = [{"isin": f"INE{i:03d}A01011", "symbol": f"S{i:03d}", "series": "EQ", "open": 10.0, "high": 10.0,
             "low": 10.0, "close": 10.0, "volume": 0.0 if i == 0 else 100.0} for i in range(5)]
    store = X.UpstoxStore(root)
    sha = store.store_bars(START, rows)
    assert store.history_sessions() == []                             # bars without a receipt are an orphan
    c.write_once(root / "receipts" / "source" / f"{START}.json",
                 c._enc({"date": str(START), "status": "SESSION", "bars_sha256": sha}))
    store.invalidate()
    assert X.actions_from_lists({}, None)["factors"]["factor"].dtype == "float64"
    feats, meta = X.compute_features(store, START)
    assert len(feats) == 5 and feats["ret_1"].isna().all() and meta["history_sessions"] == 1


def test_seed_never_follows_an_acquisition_and_its_fetch_date_bounds_the_actions(tmp_path):
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    (root / "receipts" / "source" / f"{START}.json").write_text("{}")
    with pytest.raises(c.CollectorIntegrityError, match="precede the first acquisition"):
        X.seed(root, source=FakeSource(clock), as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True,
               now=clock.t, guard=None)
    (root / "receipts" / "source" / f"{START}.json").unlink()
    as_of = SEED_AS_OF - timedelta(days=3)                              # fetched two days after its end
    X.seed(root, source=FakeSource(clock), as_of=as_of, owner_approved=True, ephemeral_test=True, now=clock.t,
           guard=None)
    store = X.UpstoxStore(root)
    assert store.seed_basis() == clock.t.date() > as_of
    ev = {"name": "Bonus", "expiry_date": (clock.t.date() - timedelta(days=1)).strftime("%d %b %Y"),
          "ratio": "1:1", "event_details": [{"name": "Details", "value": "Bonus 1:1"}]}
    assert X.actions_from_lists({"INE001A01011": [ev]}, store.seed_basis())["factors"].empty


def test_zero_volume_bars_are_not_trades(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)

    class Flat(FakeSource):
        def quotes_ohlc(self, keys):
            data, prov = super().quotes_ohlc(keys)
            data[key(0).replace("|", ":")]["live_ohlc"]["volume"] = 0
            return data, prov

    clock.t = evening(PROSPECTIVE[0])
    X.tick(root, source=Flat(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = json.loads((root / "receipts/source" / f"{PROSPECTIVE[0]}.json").read_text())
    assert rec["quotes"]["no_trade"] == 1 and rec["quotes"]["traded"] == N - 1 and rec["quotes"]["dated"] == N
    assert "INE000A01011" not in set(X.UpstoxStore(root).bars(PROSPECTIVE[0])["isin"])


def test_an_isin_listed_twice_in_the_master_is_left_out_not_guessed(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)

    class Twice(FakeSource):
        def instrument_master(self):
            rows, prov = super().instrument_master()
            rows.append({**rows[0], "instrument_key": "NSE_EQ|DUPLICATEKEY", "instrument_type": "BE"})
            return rows, prov

    clock.t = evening(PROSPECTIVE[0])
    rep = X.tick(root, source=Twice(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    rec = json.loads((root / "receipts/source" / f"{PROSPECTIVE[0]}.json").read_text())
    assert rec["master"]["duplicate_isins_excluded"] == ["INE000A01011"] and rep["errors"] == []
    assert "INE000A01011" not in set(X.UpstoxStore(root).bars(PROSPECTIVE[0])["isin"])


# ------------------------------------------------ Codex review of 6c648362..f1683377 (UPX-01..10)
def test_upx01_maturity_cannot_bridge_an_orphan_bar(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    d, orphan, later = PROSPECTIVE[:3]
    run(root, [d], clock)
    clock.t = evening(orphan)
    store = X.UpstoxStore(root)
    assert X.acquire(store, orphan, FakeSource(clock), clock.t)["status"] == "SESSION"
    assert store.source_receipt(orphan) is None                       # stopped before tick persisted it
    run(root, PROSPECTIVE[3:10], clock)                                 # long enough for every confirmation
    out = root / "outcomes" / str(d) / "h01.json"
    assert out.exists() and json.loads(out.read_bytes())["status"] != "MATURED"


def test_upx02_maturity_requires_corporate_action_coverage(tmp_path):
    class NoActions(FakeSource):
        def corporate_actions(self, isin):
            raise U.UpstoxError("unavailable", status=500, code="HTTP_500")

    clock = Clock()
    root, _ = setup(tmp_path, clock)
    for d in PROSPECTIVE[:7]:
        clock.t = evening(d)
        X.tick(root, source=NoActions(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    out = root / "outcomes" / str(PROSPECTIVE[0]) / "h05.json"
    assert not out.exists() or not any(r["status"] == "OK" for r in json.loads(out.read_bytes()).get("rows", []))


@pytest.mark.parametrize(("ratio", "copies", "expected"), [("N/A", 1, []), ("1:1", 2, [2.0])])
def test_upx03_share_factors_require_agreement_and_one_event(ratio, copies, expected):
    event = {"name": "Bonus", "expiry_date": "10 Nov 2026", "ratio": ratio,
             "event_details": [{"name": "Details", "value": "Bonus 1:1"}]}
    actions = X.actions_from_lists({"INE001A01011": [event] * copies}, None)
    assert actions["factors"]["factor"].tolist() == expected


def test_upx04_seed_cannot_be_acquired_after_prospective_start(tmp_path, monkeypatch):
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=evening(SEED_AS_OF, 10))
    clock = Clock(evening(START))

    class LateClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.t.astimezone(tz)

    monkeypatch.setattr(X, "datetime", LateClock)
    with pytest.raises(c.CollectorIntegrityError):
        X.seed(root, source=FakeSource(clock), as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True)


def test_upx05_freeze_published_after_deadline_is_never_chained(tmp_path, monkeypatch):
    from pathlib import Path
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    d = PROSPECTIVE[0]
    deadline = c.freeze_deadline(d)
    clock.t = deadline - timedelta(minutes=11)

    class TestClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.t.astimezone(tz)

    replace = c.os.replace

    def delayed_replace(src, dst):
        if Path(dst) == root / "freezes" / f"{d}.json":
            clock.t = deadline + timedelta(seconds=1)
        return replace(src, dst)

    monkeypatch.setattr(X, "datetime", TestClock)
    monkeypatch.setattr(c, "check_root", lambda path, **kw: path)
    monkeypatch.setattr(c.os, "replace", delayed_replace)
    try:
        X.tick(root, source=FakeSource(clock), now=clock.t, min_free_bytes=0)
    except c.CollectorIntegrityError:
        pass
    assert not any(r["kind"] == "FREEZE" and r["session"] == str(d) for r in X.UpstoxStore(root).chain())


def test_upx07_seed_budget_includes_the_master(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules[__name__], "N", 1)
    root = tmp_path / "root"
    clock = Clock(evening(SEED_AS_OF, 10))
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    src = FakeSource(clock)
    try:
        X.seed(root, source=src, as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True, max_requests=2,
               now=clock.t)
    except c.CollectorIntegrityError:
        pass
    assert len(src.calls) <= 2


def test_upx07_failed_reference_spot_checks_consume_budget(tmp_path):
    class SpotFailures(FakeSource):
        def candles(self, k, frm, to):
            if k != X.REFERENCE_KEY:
                self.calls.append(("candles", k, frm, to))
                raise U.UpstoxError("unavailable", status=500, code="HTTP_500")
            return super().candles(k, frm, to)

    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:1], clock)
    clock.t = evening(PROSPECTIVE[1])
    src = SpotFailures(clock)
    X.confirm_reference(X.UpstoxStore(root), src, clock.t, budget=2)
    assert len(src.calls) <= 2


def test_upx08_a_missing_session_gets_one_chained_missed(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    gap = PROSPECTIVE[2]
    run(root, PROSPECTIVE[2:4], clock, drop=[key(i) for i in range(12)])
    run(root, PROSPECTIVE[4:6], clock)
    assert sum(e["kind"] == "MISSED" and e["session"] == str(gap) for e in X.UpstoxStore(root).chain()) == 1


def test_upx09_collector_refuses_a_root_inside_a_checkout(tmp_path):
    import subprocess
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(c.CollectorIntegrityError, match="checkout"):
        X.init(repo / "root", start=START, ephemeral_test=True, now=evening(SEED_AS_OF, 10))



# ------------------------------------------------ the approved seed: resumable, bounded, labelled, guarded
def test_seed_pauses_on_the_host_guard_and_resumes_without_refetching(tmp_path):
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    calls = {"n": 0}

    def guard():
        calls["n"] += 1
        return "NOT_ON_AC_POWER" if calls["n"] > 50 else None

    src = FakeSource(clock)
    first = X.seed(root, source=src, as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True, now=clock.t,
                   guard=guard)
    # The guard also runs before the master request (F09), so 49 keys go before the 51st check pauses the run.
    assert first["complete"] is False and first["paused"] == "NOT_ON_AC_POWER" and first["requested_this_run"] == 49
    src2 = FakeSource(clock)
    second = X.seed(root, source=src2, as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True, now=clock.t,
                    guard=None)
    assert second["complete"] is True and second["resumed_from_disk"] == 49
    assert "master" not in src2.calls and len(src2.calls) == N + 1 - 49       # the plan's master is reused
    assert second["requests_spent"] == N + 2                                 # master + every key, once
    with pytest.raises(c.CollectorIntegrityError, match="in progress|Already seeded"):
        X.seed(root, source=src2, as_of=SEED_AS_OF - timedelta(days=1), owner_approved=True, ephemeral_test=True,
               now=clock.t, guard=None)


def test_seed_is_labelled_bounded_to_the_approved_scope_and_records_completeness(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SEED_DAYS", 400)                            # the production window
    clock = Clock()
    root, out = setup(tmp_path, clock)
    store = X.UpstoxStore(root)
    rec = store.seed_record()
    assert out["seeded_sessions"] == X.SEED_RETAINED_SESSIONS == 261 and len(rec["bars"]) == 261
    assert rec["label"] == "BACKFILL_NOT_PROSPECTIVE" and "UNDETERMINED" in rec["return_basis"]
    first = sorted(rec["bars"])[0]
    rows = json.loads(gzip.decompress(store.p("raw", "seed_bars", first, f"{rec['bars'][first]}.json.gz").read_bytes()))
    assert {r["label"] for r in rows} == {"BACKFILL_NOT_PROSPECTIVE"}
    comp = json.loads(gzip.decompress(store.p("receipts", "seed", f"{rec['completeness_sha256']}.json.gz").read_bytes()))
    assert len(comp) == N and comp["INE000A01011"]["sessions"] == 261 and comp["INE000A01011"]["turnover_eligible"]
    assert comp[f"INE{N - 1:03d}A01011"]["turnover_eligible"] is False
    assert rec["completeness_counts"]["turnover_eligible_and_ordinary"] == LIQUID
    assert X.verify(root)["ok"]


def test_seed_cap_is_never_exceeded_across_runs(tmp_path):
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=clock.t)

    class Flaky(FakeSource):
        def candles(self, k, frm, to):
            self.calls.append(("candles", k))
            raise U.UpstoxError("unavailable", status=500, code="HTTP_500")

    total = 0
    for _ in range(4):
        src = Flaky(clock)
        out = X.seed(root, source=src, as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True, now=clock.t,
                     guard=None)
        total += len([x for x in src.calls if x[0] == "candles"]) + ("master" in src.calls)
        assert out["complete"] is False
    cap = json.loads((root / "receipts" / "seed" / "PLAN.json").read_text())["cap"]
    assert total == cap and out["paused"] == "CAP_REACHED"


def test_first_live_session_after_the_seed_is_a_boundary_not_a_return(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    first = json.loads((root / "receipts/source" / f"{PROSPECTIVE[0]}.json").read_text())
    second = json.loads((root / "receipts/source" / f"{PROSPECTIVE[1]}.json").read_text())
    assert first["adjacency"]["reason"] == "SEED_BOUNDARY" and first["adjacency"]["adjacent"] is False
    assert first["adjacency"]["calendar_consecutive"] is True and second["adjacency"]["adjacent"] is True
    freeze = json.loads((root / "freezes" / f"{PROSPECTIVE[0]}.json").read_text())
    assert all(r["features"]["ret_1"] is None for r in freeze["rows"])       # no seeded->live return


def test_a_seed_on_the_start_day_must_finish_before_its_acquisition(tmp_path):
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    times = iter([evening(START, 8)] * 3 + [evening(START, 17)] * 10_000)
    out = X.seed(root, source=FakeSource(clock), as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True,
                 clock=lambda: next(times), guard=None)
    assert out["complete"] is False and out["paused"] == "START_CUTOFF"



def test_tick_writes_shadow_predictions_after_the_freeze_outside_the_root(tmp_path, monkeypatch):
    from research.prospective import shadow_upstox as su
    monkeypatch.setitem(su.SPEC, "first_session", str(PROSPECTIVE[0]))
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    clock.t = evening(PROSPECTIVE[0])
    rep = X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0,
                 upkeep_budget=500, shadow_root=tmp_path / "shadow")
    assert rep["shadow"]["written"] == [str(PROSPECTIVE[0])] and rep["errors"] == []
    pred = json.loads((tmp_path / "shadow" / "predictions" / f"{PROSPECTIVE[0]}.json").read_text())
    assert pred["eligible"] == LIQUID and pred["models"]["B4_reversal_5"]["predicted"] == LIQUID
    assert not any(p.name == "predictions" for p in root.rglob("*"))
    bad = X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0,
                 shadow_root=root / "inside")                                 # refused, reported, not fatal
    assert any(e.startswith("SHADOW:") for e in bad["errors"])


def test_rehearsal_key_limit_is_refused_on_a_live_root(tmp_path, monkeypatch):
    clock = Clock(evening(SEED_AS_OF, 10))
    root = tmp_path / "root"
    monkeypatch.setattr(c, "check_root", lambda path, **kw: path)
    X.init(root, start=START, ephemeral_test=True, now=clock.t)
    with pytest.raises(c.CollectorIntegrityError, match="rehearsals"):
        X.seed(root, source=FakeSource(clock), as_of=SEED_AS_OF, owner_approved=True, now=clock.t, guard=None,
               max_keys=5)



def test_intelligence_is_opt_in_bounded_and_isolated(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)

    class WithIntel(FakeSource):
        def fundamentals(self, isin, kind, **params):
            self.calls.append(("fund", isin, kind))
            return U.Response({"income_statement": [{"category": "revenue",
                                                     "history": [{"period": "Sep 2026", "value": 1.0}]}]}, {})

        def news(self, keys, page_number=1, page_size=100):
            self.calls.append(("news", len(keys)))
            return U.Response({k: [] for k in keys}, {})

    clock.t = evening(PROSPECTIVE[0])
    src = WithIntel(clock)
    off = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0, upkeep_budget=500)
    assert "intel" not in off and not any(c[0] in ("fund", "news") for c in src.calls if isinstance(c, tuple))
    clock.t = evening(PROSPECTIVE[1])
    src = WithIntel(clock)
    on = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0, upkeep_budget=500,
                intel_root=tmp_path / "intel", intel=frozenset({"fundamentals", "news", "depth"}))
    assert on["intel"]["fundamentals"]["requested"] == X.INTEL_BUDGET["fundamentals"]
    assert on["intel"]["news"]["requested"] == (LIQUID + 29) // 30
    assert on["intel"]["depth"]["skipped"] == "NOT_DUE"                     # evening: outside the depth window
    assert on["errors"] == [] and not (root / "fundamentals").exists()
    bad = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0,
                 intel_root=root / "intel", intel=frozenset({"news"}))
    assert "sibling" in bad["intel"]["error"]


# ------------------------------------------------ Codex review of cdd88ea8..6d0aa228 (F01, F06, F09-F11)
def test_f01_shadow_excludes_rehearsal_evidence(tmp_path, monkeypatch):
    from research.prospective import shadow_upstox as su
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    ledger = tmp_path / "shadow"
    monkeypatch.setitem(su.SPEC, "first_session", str(PROSPECTIVE[0]))
    for d in PROSPECTIVE[:3]:
        clock.t = evening(d)
        X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0, upkeep_budget=500,
               shadow_root=ledger)
    ev = su.evaluate(root, ledger)
    assert ev["horizons"]["1"]["formations"] == [] and ev["rehearsal"] is True


def test_f06_verify_hashes_seed_raw_responses(tmp_path):
    root, _ = setup(tmp_path, Clock())
    seed_raw = root / "raw" / "seed"
    rec = json.loads((seed_raw / "index.jsonl").read_text().splitlines()[0])
    (seed_raw / f"{rec['sha256']}.json.gz").write_bytes(gzip.compress(b'{"data":{"candles":[]}}'))
    assert X.verify(root)["ok"] is False


def test_f09_seed_cap_includes_real_client_retries(tmp_path):
    from tests.test_upstox_client import FakeResp, _client
    clock = Clock(evening(SEED_AS_OF, 10))
    X.init(tmp_path / "r", start=START, ephemeral_test=True, now=clock.t)
    master, _ = FakeSource(clock).instrument_master()
    candles, _ = FakeSource(clock).candles(key(0), str(SEED_AS_OF - timedelta(days=10)), str(SEED_AS_OF))
    client, _ = _client([FakeResp(raw=gzip.compress(json.dumps(master[:1]).encode())),
                         FakeResp(429, {}, {"Retry-After": "1"}), FakeResp(200, {"data": candles}),
                         FakeResp(200, {"data": candles})])
    X.seed(tmp_path / "r", source=X.UpstoxEodSource(client), as_of=SEED_AS_OF, owner_approved=True,
           ephemeral_test=True, now=clock.t, guard=None, max_requests=3)
    assert len(client._s.calls) <= 3


def test_f10_seed_cutoff_includes_completeness_write(tmp_path, monkeypatch):
    clock = Clock(evening(SEED_AS_OF, 10))
    X.init(tmp_path / "r", start=START, ephemeral_test=True, now=clock.t)
    original = X._store_raw

    def store_raw(store, sub, payload):
        sha = original(store, sub, payload)
        if tuple(sub) == ("receipts", "seed"):
            clock.t = X.seed_cutoff(START) + timedelta(seconds=1)
        return sha

    monkeypatch.setattr(X, "_store_raw", store_raw)
    try:
        X.seed(tmp_path / "r", source=FakeSource(clock), as_of=SEED_AS_OF, owner_approved=True, ephemeral_test=True,
               clock=lambda: clock.t, guard=None, max_keys=1)
    except c.CollectorIntegrityError:
        pass
    assert not (tmp_path / "r" / "receipts" / "seed" / "SEED.json").exists()


def test_f11_shadow_runs_before_optional_intel(tmp_path, monkeypatch):
    from research.prospective import shadow_upstox as su
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    clock.t = c.freeze_deadline(PROSPECTIVE[0]) - timedelta(minutes=15)
    order = []
    monkeypatch.setattr(X, "confirm_reference", lambda *a, **kw: [])
    monkeypatch.setattr(X, "refresh_corporate_actions", lambda *a, **kw: {})
    monkeypatch.setattr(X, "run_intel", lambda *a, **kw: order.append("intel"))
    monkeypatch.setattr(su, "run", lambda *a, **kw: order.append("shadow"))
    rep = X.tick(root, source=FakeSource(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0,
                 shadow_root=tmp_path / "shadow", intel_root=tmp_path / "intel", intel=frozenset({"news"}))
    assert rep["frozen"] and order[:1] == ["shadow"]


# ------------------------------------------------- official close (1 Dec A3) --
def _ca(name, ex, amount=None, ratio=None, details=None):
    return {"name": name, "expiry_date": ex.strftime("%d %b %Y"), "ratio": ratio, "amount": amount,
            "event_details": [{"name": "Details", "value": details}] if details else []}


def test_exit_uses_the_exchange_official_close_captured_the_next_session(tmp_path):
    """The evening quote close is the last trade; the exchange's official close (prev_close_price once the next
    session opens) differs for names without closing-session trades. Outcomes exit at the official close."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    shift = {i: 0.4 for i in range(0, LIQUID, 4)}
    run(root, PROSPECTIVE[:11], clock, official=shift)          # h=5 exits P5; lists must reach P6 + 3 sessions
    d, nxt = PROSPECTIVE[0], PROSPECTIVE[1]
    off = json.loads((root / "receipts/official" / f"{d}.json").read_text())
    assert off["status"] == "OK" and off["quote_session"] == str(nxt) and off["dated"] == N
    assert off["differs_from_evening"] == len(shift)
    assert off["values"]["INE000A01011"] == round(bar(0, d)["close"] + 0.4, 2)
    h1 = json.loads((root / "outcomes" / str(d) / "h01.json").read_text())
    assert h1["exit_close"].startswith("OFFICIAL") and h1["official_sha256"]
    row = {r["isin"]: r for r in h1["rows"]}
    exit_official = round(bar(0, nxt)["close"] + 0.4, 2)
    assert row["INE000A01011"]["gross"] == pytest.approx(exit_official / bar(0, nxt)["open"] - 1, abs=1e-6)
    assert row["INE001A01011"]["gross"] == pytest.approx(bar(1, nxt)["close"] / bar(1, nxt)["open"] - 1, abs=1e-6)
    assert off["reference_prev_close_minus_evening"] == 0.0
    # h >= 2: entry at the first window session's open, exit at the LAST window session's official close.
    h5 = json.loads((root / "outcomes" / str(d) / "h05.json").read_text())
    row5 = {r["isin"]: r for r in h5["rows"]}
    w = [date.fromisoformat(x) for x in h5["window"]]
    assert row5["INE000A01011"]["gross"] == pytest.approx(
        round(bar(0, w[-1])["close"] + 0.4, 2) / bar(0, w[0])["open"] - 1, abs=1e-6)
    assert row5["INE001A01011"]["gross"] == pytest.approx(bar(1, w[-1])["close"] / bar(1, w[0])["open"] - 1, abs=1e-6)
    assert X.verify(root)["ok"]


def test_official_close_from_another_session_is_never_captured(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:1], clock)
    store = X.UpstoxStore(root)
    clock.t = datetime.combine(PROSPECTIVE[1], time(9, 0), IST)                 # the next session has not opened
    assert X.capture_official(store, FakeSource(clock), clock.t, budget=5) == []
    clock.t = datetime.combine(PROSPECTIVE[1], time(9, 30), IST)
    out = X.capture_official(store, FakeSource(clock, stale=True), clock.t, budget=5)
    assert out[0]["status"] == "PENDING" and out[0]["reason"] == "NOT_ALL_DATED_YET"
    assert not (root / "receipts/official" / f"{PROSPECTIVE[0]}.json").exists()     # retried, never guessed
    clock.t = datetime.combine(PROSPECTIVE[1], time(11, 0), IST)
    assert X.capture_official(store, FakeSource(clock), clock.t, budget=5) == []      # one morning attempt only
    clock.t = datetime.combine(PROSPECTIVE[1], time(15, 50), IST)
    out = X.capture_official(store, FakeSource(clock, full_stale={key(5)}), clock.t, budget=5)
    off = json.loads((root / "receipts/official" / f"{PROSPECTIVE[0]}.json").read_text())
    assert out[0]["status"] == "OK" and off["final_attempt"] is True and "INE005A01011" not in off["values"]


def test_a_missed_capture_window_settles_the_exit_unresolved_not_evening(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:1], clock)
    d = PROSPECTIVE[0]
    run(root, PROSPECTIVE[2:9], clock)          # the host was down through the whole next session
    off = json.loads((root / "receipts/official" / f"{d}.json").read_text())
    assert off["status"] == "UNAVAILABLE" and off["reason"] == "CAPTURE_WINDOW_PASSED"


def test_an_ex_date_right_after_the_exit_never_uses_an_adjusted_base(tmp_path):
    """On an ex-date the exchange's previous close is the ADJUSTED base price: never an exit close."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    ca = {"INE004A01011": [_ca("Dividend", PROSPECTIVE[2], amount=2.0)]}
    run(root, PROSPECTIVE[:7], clock, ca=ca)
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())   # exits at PROSPECTIVE[1]
    row = {r["isin"]: r for r in h1["rows"]}
    assert row["INE004A01011"]["status"] == "UNRESOLVED_EXIT_EX_DATE_NEXT" and row["INE004A01011"]["gross"] is None
    assert row["INE008A01011"]["status"] == "OK"


def test_an_implausible_official_close_is_kept_out(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:7], clock, official={8: 60.0})         # an unannounced base adjustment, say
    off = json.loads((root / "receipts/official" / f"{PROSPECTIVE[0]}.json").read_text())
    assert "INE008A01011" in off["suspect"] and "INE008A01011" not in off["values"]
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())
    row = {r["isin"]: r for r in h1["rows"]}
    assert row["INE008A01011"]["status"] == "UNRESOLVED_OFFICIAL_CLOSE" and row["INE008A01011"]["gross"] is None
    assert row["INE012A01011"]["status"] == "OK"


def test_tampered_official_receipt_is_detected(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:3], clock)
    f = root / "receipts/official" / f"{PROSPECTIVE[0]}.json"      # bound by no outcome: only re-derivation
    rec = json.loads(f.read_text())
    rec["values"]["INE000A01011"] = 1.0
    f.chmod(0o644)
    f.write_text(json.dumps(rec))
    assert any("official" in p for p in X.verify(root)["problems"])


def test_unavailable_official_close_settles_the_outcome_unresolved_never_last_trade(tmp_path):
    class DownOnP2(FakeSource):
        def quotes_full(self, keys):
            if self.clock.t.astimezone(IST).date() == PROSPECTIVE[2]:
                raise U.UpstoxError("unavailable", status=500, code="HTTP_500")
            return super().quotes_full(keys)

    clock = Clock()
    root, _ = setup(tmp_path, clock)
    for d in PROSPECTIVE[:6]:
        clock.t = evening(d)
        X.tick(root, source=DownOnP2(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0, upkeep_budget=500)
    off = json.loads((root / "receipts/official" / f"{PROSPECTIVE[1]}.json").read_text())
    assert off["status"] == "UNAVAILABLE"
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())   # exits at PROSPECTIVE[1]
    assert h1["status"] == "UNRESOLVED_OFFICIAL_CLOSE" and "rows" not in h1


def test_ex_date_guard_waits_for_a_list_fetched_on_the_exit_next_session(tmp_path):
    """Review finding 2: a list shows an action only from its ex-date; a 09:35 tick must not mature first."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    ca = {"INE004A01011": [_ca("Dividend", PROSPECTIVE[2], amount=2.0)]}
    run(root, PROSPECTIVE[:2], clock, ca=ca, ca_from_ex=True)
    clock.t = datetime.combine(PROSPECTIVE[2], time(9, 35), IST)
    X.tick(root, source=FakeSource(clock, ca=ca, ca_from_ex=True), now=clock.t, ephemeral_test=True,
           min_free_bytes=0, upkeep_budget=500)
    assert (root / "receipts/official" / f"{PROSPECTIVE[1]}.json").exists()
    assert not (root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").exists()       # waits for the exit's next day
    run(root, PROSPECTIVE[2:7], clock, ca=ca, ca_from_ex=True)
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())
    row = {r["isin"]: r for r in h1["rows"]}
    assert row["INE004A01011"]["status"] == "UNRESOLVED_EXIT_EX_DATE_NEXT"


def test_corrupt_official_raw_is_reported_not_raised(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    rec = json.loads((root / "receipts/official" / f"{PROSPECTIVE[0]}.json").read_text())
    f = root / "raw/official" / f"{rec['responses'][0]}.json.gz"
    f.chmod(0o644)
    good = f.read_bytes()
    f.write_bytes(good[:10] + bytes(len(good) - 10))               # a gzip header, then a corrupt body
    out = X.verify(root)
    assert not out["ok"] and any("official" in p for p in out["problems"])


def test_a_root_initialised_before_the_official_exit_keeps_its_protocol(tmp_path):
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    cfg_f = root / "CONFIG.json"
    cfg = json.loads(cfg_f.read_text())
    cfg.pop("exit_close")
    cfg_f.chmod(0o644)
    cfg_f.write_text(json.dumps(cfg, indent=1, sort_keys=True))
    run(root, PROSPECTIVE[:4], clock, official={0: 0.4})
    assert not list((root / "receipts/official").glob("*.json"))
    h1 = json.loads((root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json").read_text())
    assert h1["exit_close"].startswith("LAST_TRADE") and h1["counts"] == {"OK": LIQUID}


def test_maturity_waits_for_the_listing_buffer_and_lag_is_measured(tmp_path):
    """Listing timeliness is unmeasured (A3): lists must be fetched CA_LISTING_BUFFER_SESSIONS after the exit's
    next session, and an action first listed after its ex-date is counted, never silently absorbed."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    late = {"INE006A01011": [_ca("Dividend", PROSPECTIVE[2], amount=1.0)]}
    run(root, PROSPECTIVE[:4], clock)                                       # the action is not listed yet
    h1 = root / "outcomes" / str(PROSPECTIVE[0]) / "h01.json"
    assert not h1.exists()                                                  # exit P1, next P2, buffer to P5
    run(root, PROSPECTIVE[4:7], clock, ca=late)                             # listed only from P4: 2 days late
    row = {r["isin"]: r for r in json.loads(h1.read_text())["rows"]}
    assert row["INE006A01011"]["status"] == "UNRESOLVED_EXIT_EX_DATE_NEXT"
    lag = X.ca_listing_lag(X.UpstoxStore(root))
    assert lag["listed_after_ex_date"] == 1 and lag["max_days_after_ex"] >= 1


class _NoPrevLeg(FakeSource):
    """Upstox as measured (A3, 1 Dec): the OHLC endpoint's prev_ohlc is null, so a session the host slept
    through can never be read from quotes once the next session has opened."""

    def quotes_ohlc(self, keys):
        out, prov = super().quotes_ohlc(keys)
        return {k: {**v, "prev_ohlc": None} for k, v in out.items()}, prov


def test_past_deadline_dates_cost_one_reference_request_then_finalize_missing(tmp_path):
    """7 Dec: after a four-day outage the collector re-fetched the full master and all quote batches for two
    unrecoverable dates on every tick. Now one reference quote per tick decides; nothing is filled in, and the
    dates become SESSION_MISSING (one chained MISSED each) once a later session is collected."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    slept = PROSPECTIVE[2:4]                       # the host was asleep for both evenings
    back = PROSPECTIVE[4]
    raw_before = sorted(p.name for p in (root / "raw" / "quotes").rglob("*") if p.is_file())

    clock.t = datetime.combine(back, time(14, 30), IST)       # host back during the next-but-one session
    src = _NoPrevLeg(clock)
    rep = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert src.calls[0] == ("quotes", 1) and "master" not in src.calls
    assert [c for c in src.calls if isinstance(c, tuple) and c[0] == "quotes"] == [("quotes", 1)]
    assert rep["pending"] == [f"{d}:NOT_IN_QUOTES_AFTER_DEADLINE:LIVE_{back}" for d in slept]
    assert "corporate_actions" in rep and "official" in rep     # unrecoverable dates no longer stop upkeep
    assert rep["probe"]["legs"] == {"live_ohlc": str(back)} and "item" not in rep["probe"]
    assert not (set(p.name for p in (root / "raw" / "quotes").rglob("*") if p.is_file())
                - set(raw_before))                                     # the probe is a gate, never stored
    assert not any((root / "receipts/source" / f"{d}.json").exists() for d in slept)

    clock.t = evening(back)                                    # the evening acquisition is unchanged
    src = _NoPrevLeg(clock)
    rep = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["fetched"] == [{"date": str(back), "status": "SESSION"}]
    assert src.calls[0] == ("quotes", 1) and "master" in src.calls

    clock.t = evening(back) + timedelta(minutes=15)
    rep = X.tick(root, source=_NoPrevLeg(clock), now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["fetched"] == [{"date": str(d), "status": "SESSION_MISSING"} for d in slept]
    chain = X.UpstoxStore(root).chain()
    for d in slept:
        assert sum(e["kind"] == "MISSED" and e["session"] == str(d) for e in chain) == 1
    after = json.loads((root / "receipts/source" / f"{back}.json").read_text())
    assert after["adjacency"]["adjacent"] is False


def test_a_reference_probe_failure_is_classified_and_costs_one_request(tmp_path):
    import requests
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    run(root, PROSPECTIVE[:2], clock)
    slept = PROSPECTIVE[2:4]

    class Offline(_NoPrevLeg):
        def quotes_ohlc(self, keys):
            self.calls.append(("quotes", len(keys)))
            exc = requests.exceptions.ConnectionError("Failed to resolve 'api.example' (nodename nor servname)")
            raise U.UpstoxError("x", code="TRANSPORT", detail=U.transport_category(exc), elapsed_s=0.1,
                                exception_class=type(exc).__name__)

        def instrument_master(self):
            raise AssertionError("no full acquisition while the reference cannot be read")

    clock.t = datetime.combine(PROSPECTIVE[4], time(14, 30), IST)
    src = Offline(clock)
    rep = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert rep["requests"] == 1 and src.calls == [("quotes", 1)]
    assert rep["pending"] == [f"{d}:REFERENCE_UNAVAILABLE:TRANSPORT:DNS" for d in slept]
    assert "corporate_actions" not in rep                              # a transport failure still holds upkeep
    assert [x["category"] for x in rep["diagnostics"]] == ["DNS", "DNS"]


def test_a_date_before_its_deadline_is_still_acquired_in_full(tmp_path):
    """The probe applies only past a date's freeze deadline; the evening path is unchanged."""
    clock = Clock()
    root, _ = setup(tmp_path, clock)
    clock.t = evening(PROSPECTIVE[0])
    src = FakeSource(clock)
    rep = X.tick(root, source=src, now=clock.t, ephemeral_test=True, min_free_bytes=0)
    assert "probe" not in rep and src.calls[0] == "master"
    assert rep["fetched"] == [{"date": str(PROSPECTIVE[0]), "status": "SESSION"}]
