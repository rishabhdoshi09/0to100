"""Universe fundamentals collector: provenance per field, honest evidence classes, incremental + bounded runs,
coverage maths, refused sources reported (never fetched). Synthetic values only (the repository is public)."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from data import upstox_client as U
from research.sources import fundamentals_collector as C

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
ID = {"isin": "INE000A01011", "symbol": "SYNTH"}
PROV = {"source_id": "upstox_api", "endpoint": "/v2/fundamentals/INE000A01011/x", "params": {},
        "completed_at": "2026-12-20T12:00:00+00:00", "body_sha256": "0" * 64}


def _hist(*vals, periods=("Sep 2026", "Jun 2026")):
    return [{"period": p, "value": v} for p, v in zip(periods, vals)]


def _payloads():
    return {
        "income-statement:quarterly": {
            "type": "consolidated", "time_period": "quarterly", "units_in": "crore",
            "income_statement": [{"category": "revenue", "history": _hist(200.0, 180.0)},
                                 {"category": "operating_profit", "history": _hist(50.0, 40.0)},
                                 {"category": "net_profit", "history": _hist(20.0, 15.0)}],
            "full_statement": [{"particular": "EPS - Basic", "history": _hist("2.5", "2.0")},
                               {"particular": "EPS - Diluted", "history": _hist(2.4, 1.9)}]},
        "income-statement:yearly": {"type": "standalone", "time_period": "yearly", "units_in": "crore",
                                    "income_statement": [{"category": "revenue",
                                                          "history": _hist(700.0, periods=("Mar 2026",))}]},
        "balance-sheet": {"type": "consolidated", "units_in": "crore",
                          "history": [{"period": "Mar 2025", "total_asset": 1.0, "total_liability": 1.0},
                                      {"period": "Mar 2026", "total_asset": 900.0, "total_liability": 900.0}],
                          "full_statement": [{"particular": "Equity Capital",
                                              "history": _hist(10.0, periods=("Mar 2026",))}]},
        "cash-flow": {"type": "consolidated", "units_in": "crore",
                      "cash_flow": [{"category": "operating", "history": _hist(60.0, periods=("Mar 2026",))}]},
        "key-ratios": [{"name": "P/E", "company_value": "25.5", "sector_value": "30.1"},
                       {"name": "ROE", "company_value": "14.2", "sector_value": "-"},
                       {"name": "Quick Ratio", "company_value": "1.1", "sector_value": "0.9"}],
        "share-holdings": [{"category": "promoters", "history": _hist(55.0, 55.0)},
                           {"category": "fii", "history": _hist(10.0, 9.0)},
                           {"category": "other_dii", "history": _hist(4.0, 4.0)},
                           {"category": "mutual_funds", "history": _hist(6.0, 6.0)}],
        "corporate-actions": [{"name": "Dividend", "expiry_date": "10 Aug 2026", "amount": 3.0, "ratio": None,
                               "event_details": [{"name": "Announcement Date", "value": "01 Jul 2026"}]}],
    }


class Fake:
    def __init__(self, fail=None):
        self.calls, self.fail, self.p = [], fail or {}, _payloads()

    def fundamentals(self, isin, kind, **params):
        key = f"{kind}:{params['time_period']}" if kind == "income-statement" else kind
        if params.get("type"):
            key += "@" + params["type"]
        self.calls.append((isin, key))
        if key in self.fail:
            code, status = self.fail[key]
            raise U.UpstoxError("synthetic", status=status, code=code)
        return U.Response(self.p[key], dict(PROV, endpoint=f"/v2/fundamentals/{isin}/{kind}", params=params))


def _members(n=2):
    return [{"symbol": f"S{i}", "isin": f"INE00{i}A01011", "instrument_key": f"NSE_EQ|INE00{i}A01011",
             "liquidity_decile": 1 + i % 10, "turnover_lakh_median": 100.0 - i} for i in range(n)]


def test_every_field_record_carries_provenance_units_period_identity_and_is_current_undated():
    f = C.normalise("is_q", _payloads()["income-statement:quarterly"], PROV, ID)
    r = f["revenue_q"]
    assert (r["value"], r["period"], r["period_end"], r["units"]) == (200.0, "Sep 2026", "2026-09-30", "crore")
    assert r["statement_type"] == "consolidated" and r["source_id"] == "upstox_api" and r["endpoint"]
    assert r["retrieved_at"] == PROV["completed_at"] and (r["isin"], r["symbol"]) == ("INE000A01011", "SYNTH")
    assert r["publication_date"] is None and r["dated"] is False and r["revision"] is None
    assert r["evidence_class"] == C.CURRENT
    assert f["eps_basic_q"]["value"] == 2.5 and f["eps_basic_q"]["units"] == "INR per share"
    assert f["operating_margin_q"]["value"] == 25.0 and f["net_margin_q"]["value"] == 10.0
    assert f["net_margin_q"]["derived_from"] == ["net_profit_q", "revenue_q"]


def test_latest_period_is_chosen_by_date_not_list_order_and_unparsable_values_are_dropped():
    f = C.normalise("bs", _payloads()["balance-sheet"], PROV, ID)
    assert f["total_assets"]["value"] == 900.0 and f["total_assets"]["period_end"] == "2026-03-31"
    ratios = C.normalise("ratios", _payloads()["key-ratios"], PROV, ID)
    assert ratios["pe"]["value"] == 25.5 and ratios["sector_pe"]["value"] == 30.1
    assert ratios["roe"]["units"] == "%" and "sector_roe" not in ratios          # '-' is not a value
    assert "sector_quick_ratio" not in ratios and ratios["pe"]["period"] is None
    assert C.normalise("is_q", {"weird": 1}, PROV, ID) == {} and C.normalise("ratios", {"x": 1}, PROV, ID) == {}


def test_holdings_dii_is_derived_only_for_a_common_period_and_ca_is_dated_but_not_pit():
    h = C.normalise("holdings", _payloads()["share-holdings"], PROV, ID)
    assert h["promoter_pct"]["value"] == 55.0 and h["dii_pct"]["value"] == 10.0
    ca = C.normalise("ca", _payloads()["corporate-actions"], PROV, ID)["corporate_actions"]
    assert ca["dated"] is True and ca["publication_date"] == "2026-07-01"
    assert ca["evidence_class"] == C.CURRENT                     # a vendor date is not an independent clock


def test_pit_eligible_requires_an_independent_clock():
    assert C.evidence_class("2026-07-01", None) == C.CURRENT
    assert C.evidence_class("2026-07-01", "upstox_vendor_announcement_date") == C.CURRENT
    assert C.evidence_class(None, "anything") == C.CURRENT


def test_collect_is_incremental_and_resumable(tmp_path):
    st = C.Store(tmp_path / "f")
    fake = Fake()
    rep = C.collect(st, fake, _members(2), budget=100, now=NOW)
    assert rep["requests"] == 2 * len(C.VARIANTS) and rep["companies_touched"] == 2 and not rep["stopped"]
    rec = st.load("INE000A01011")
    assert rec["fields"]["revenue_q"]["variant"] == "is_q" and rec["variants"]["ca"]["status"] == "OK"
    assert (tmp_path / "f" / "raw").exists()
    again = C.collect(st, Fake(), _members(2), budget=100, now=NOW + timedelta(days=1))
    assert again["requests"] == 0                                 # nothing stale: no request
    later = Fake()
    C.collect(st, later, _members(2), budget=100, now=NOW + timedelta(days=8))
    assert {k for _, k in later.calls} == {"income-statement:quarterly", "key-ratios", "share-holdings",
                                           "corporate-actions"}   # weekly variants only


def test_budget_bounds_a_run_and_the_next_run_resumes(tmp_path):
    st = C.Store(tmp_path / "f")
    rep = C.collect(st, Fake(), _members(3), budget=10, now=NOW)
    assert rep["requests"] == 10
    nxt = Fake()
    C.collect(st, nxt, _members(3), budget=100, now=NOW)
    assert len(nxt.calls) == 3 * len(C.VARIANTS) - 10


def test_terminal_codes_are_not_retried_and_rate_limit_stops_the_run(tmp_path):
    st = C.Store(tmp_path / "f")
    C.collect(st, Fake(fail={"key-ratios": ("UDAPI100011", 400)}), _members(1), budget=100, now=NOW)
    assert st.load("INE000A01011")["variants"]["ratios"]["status"] == "NOT_SERVED"
    nxt = Fake()
    C.collect(st, nxt, _members(1), budget=100, now=NOW + timedelta(days=8))
    assert ("INE000A01011", "key-ratios") not in nxt.calls
    st2 = C.Store(tmp_path / "g")
    rl = Fake(fail={"balance-sheet": ("RATE_LIMITED", 429)})
    rep = C.collect(st2, rl, _members(3), budget=100, now=NOW)
    assert rep["stopped"] == "RATE_LIMITED" and len(rl.calls) == 3   # stopped at the 3rd variant of name 1


def test_failed_variant_keeps_no_stale_fields_and_errors_are_retried(tmp_path):
    st = C.Store(tmp_path / "f")
    C.collect(st, Fake(), _members(1), budget=100, now=NOW)
    nxt = Fake(fail={"income-statement:quarterly": ("HTTP_500", 500)})
    C.collect(st, nxt, _members(1), budget=100, now=NOW + timedelta(days=8))
    rec = st.load("INE000A01011")
    assert rec["variants"]["is_q"]["status"] == "ERROR"
    assert "revenue_q" in rec["fields"]                            # last good value kept, with its retrieved_at
    assert any(v == "is_q" for v, _, _ in C.due_variants(rec, NOW + timedelta(days=8)))


def test_store_refuses_a_git_checkout(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    with pytest.raises(ValueError):
        C.Store(tmp_path / "repo" / "fundamentals")


def test_universe_liquidity_deciles_and_pilot_sample(tmp_path):
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    for day in ("01122026", "02122026"):
        lines = ["SYMBOL, SERIES, TURNOVER_LACS"] + [f"S{i}, EQ, {i + 1}.0" for i in range(100)] + ["X, SM, 9.0"]
        (bhav / f"{day}.csv").write_text("\n".join(lines) + "\n")
    t = C.liquidity(bhav)
    assert t["S0"] == 1.0 and "X" not in t
    hist = [{"symbol": f"S{i}", "listed": "2020-01-01"} for i in range(100)] + [
        {"symbol": "DEAD", "listed": "2020-01-01", "delisted": "2026-01-01"},
        {"symbol": "NOISIN", "listed": "2020-01-01"}]
    inst = [{"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": f"S{i}", "isin": f"INE{i:06d}A011",
             "instrument_key": "k"} for i in range(100)]
    u = C.build_universe(hist, inst, t, "2026-12-20")
    assert u["active"] == 101 and len(u["members"]) == 100 and u["unmatched"] == ["NOISIN"]
    by = {m["symbol"]: m["liquidity_decile"] for m in u["members"]}
    assert by["S0"] == 1 and by["S99"] == 10
    pilot = C.pilot_sample(u["members"])
    assert len(pilot) == 50 and len({m["symbol"] for m in pilot}) == 50
    assert sorted({m["liquidity_decile"] for m in pilot}) == list(range(1, 11))
    assert C.ordered(u["members"])[0]["symbol"] == "S99"


def test_coverage_report_maths_and_unavailable_sources_named(tmp_path):
    st = C.Store(tmp_path / "f")
    members = _members(4)
    C.collect(st, Fake(), members[:2], budget=100, now=NOW)
    universe = {"as_of": "2026-12-20", "active": 5, "members": members, "unmatched": ["Z"]}
    cov = C.coverage(st, universe, now=NOW + timedelta(days=2))
    r = cov["fields"]["revenue_q"]
    assert r["covered"] == 2 and r["pct_universe"] == 50.0 and r["pct_of_attempted"] == 100.0
    assert r["pct_dated"] == 0.0 and r["pct_pit_eligible"] == 0.0
    assert r["median_period_age_days"] == (NOW.date() + timedelta(days=2) - datetime(2026, 9, 30).date()).days
    assert cov["fields"]["corporate_actions"]["pct_dated"] == 100.0
    assert cov["fields"]["promoter_pledge_pct"]["covered"] == 0
    un = {u["field"]: u for u in cov["unavailable"]}
    assert {"announcements_text", "auditor_qualifications", "order_wins", "management_guidance"} <= set(un)
    assert {n["source"]: n["status"] for n in un["auditor_qualifications"]["needs"]}["nse_web"] == "UNRESOLVED"
    md = C.coverage_markdown(cov, [{"started_at": "t", "requests": 14, "companies_touched": 2}])
    assert "| revenue_q | quarterly | 2 | 50.0 |" in md and "UNAVAILABLE" in md
    json.dumps(cov)


def test_pledge_normalisation_is_current_undated():
    js = {"data": {"periods": [{"period_end": "2026-06-30", "pledged_pct": 1.5},
                               {"period_end": "2026-09-30", "pledged_pct": 2.5}]}}
    f = C.normalise_pledge(js, ID, "dalalos:/stocks/SYNTH/pledge-trend", "2026-12-20T12:00:00+00:00", "a" * 64)
    r = f["promoter_pledge_pct"]
    assert r["value"] == 2.5 and r["period_end"] == "2026-09-30" and r["source_id"] == "dalalos_api"
    assert r["dated"] is False and r["evidence_class"] == C.CURRENT
    assert C.normalise_pledge({"data": {"periods": []}}, ID, "e", "t", "s") == {}


def test_pledge_callable_is_used_once_per_window_and_failures_only_stop_pledges(tmp_path):
    st = C.Store(tmp_path / "f")
    calls = []

    def pledge(m):
        calls.append(m["symbol"])
        if len(calls) == 2:
            raise RuntimeError("credit cap")
        return "OK", C.normalise_pledge({"data": {"periods": [{"period_end": "2026-09-30", "pledged_pct": 1.0}]}},
                                        m, "e", "2026-12-20T12:00:00+00:00", "s")
    rep = C.collect(st, Fake(), _members(3), budget=100, now=NOW, pledge=pledge)
    assert calls == ["S0", "S1"] and rep["pledge_stopped"] == "RuntimeError" and not rep["stopped"]
    assert st.load("INE000A01011")["fields"]["promoter_pledge_pct"]["value"] == 1.0
    assert rep["requests"] == 3 * len(C.VARIANTS)


def test_collector_never_fetches_outside_the_upstox_client():
    src = open(C.__file__).read()
    assert "import requests" not in src and "urlopen" not in src
    assert "from data import egress_guard" in src


def test_eps_cadence_comes_from_the_period_labels_not_the_request():
    q = _payloads()["income-statement:quarterly"]
    q["full_statement"] = [{"particular": "EPS - Basic", "history": _hist(9.0, 8.0, periods=("Mar 2026", "Mar 2025"))}]
    f = C.normalise("is_q", q, PROV, ID)
    assert "eps_basic_q" not in f and f["eps_basic_y"]["value"] == 9.0 and f["eps_basic_y"]["period"] == "Mar 2026"
    assert f["revenue_q"]["period"] == "Sep 2026"
    y = C.normalise("is_y", {"type": "standalone", "units_in": "crore", "income_statement": [
        {"category": "revenue", "history": _hist(70.0, 60.0, periods=("Mar 2026", "Mar 2025"))},
        {"category": "net_profit", "history": _hist(7.0, 6.0, periods=("Mar 2026", "Mar 2025"))}]}, PROV, ID)
    assert y["revenue_y"]["statement_type"] == "standalone" and y["net_margin_y"]["value"] == 10.0


def test_empty_consolidated_statement_falls_back_to_standalone_and_remembers_it(tmp_path):
    st = C.Store(tmp_path / "f")
    fake = Fake()
    empty = {"type": "consolidated", "units_in": "crore", "time_period": "quarterly",
             "income_statement": [{"category": "revenue", "history": []}]}
    fake.p["income-statement:quarterly@standalone"] = dict(fake.p["income-statement:quarterly"], type="standalone")
    fake.p["income-statement:quarterly"] = empty
    rep = C.collect(st, fake, _members(1), budget=100, now=NOW)
    assert rep["requests"] == len(C.VARIANTS) + 1
    rec = st.load("INE000A01011")
    assert rec["fields"]["revenue_q"]["statement_type"] == "standalone"
    assert rec["variants"]["is_q"]["statement_type_used"] == "standalone"
    nxt = Fake()
    nxt.p["income-statement:quarterly@standalone"] = fake.p["income-statement:quarterly@standalone"]
    C.collect(st, nxt, _members(1), budget=100, now=NOW + timedelta(days=8))
    assert ("INE000A01011", "income-statement:quarterly@standalone") in nxt.calls
    assert ("INE000A01011", "income-statement:quarterly") not in nxt.calls      # remembered: one request


def test_renormalise_rebuilds_fields_from_raw_without_requests(tmp_path):
    st = C.Store(tmp_path / "f")
    C.collect(st, Fake(), _members(1), budget=100, now=NOW)
    rec = st.load("INE000A01011")
    rec["fields"]["revenue_q"]["value"] = -1.0
    st.save(rec)
    assert C.renormalise(st) == {"companies": 1, "rewritten": 1}
    assert st.load("INE000A01011")["fields"]["revenue_q"]["value"] == 200.0
