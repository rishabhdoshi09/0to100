"""Quarterly-results events: earliest public clock, day-0 mapping, dated ticker."""
import json

import pandas as pd

from research.events import earnings as e

SESSIONS = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17", "2024-01-19", "2024-01-22"])


def _legacy(tmp_path, rows):
    p = tmp_path / "fr.json"
    p.write_text(json.dumps(rows))
    return e.load_legacy([p])


def _row(isin, qe, stamp, symbol="AAA", consolidated="Consolidated"):
    return {"symbol": symbol, "isin": isin, "toDate": qe, "broadCastDate": stamp, "consolidated": consolidated,
            "audited": "Un-Audited", "seqNumber": "1"}


def test_earliest_broadcast_per_issuer_quarter_is_the_event(tmp_path):
    f = _legacy(tmp_path, [
        _row("INE001A01011", "31-Dec-2023", "16-Jan-2024 18:05:00", consolidated="Non-Consolidated"),
        _row("INE001A01011", "31-Dec-2023", "16-Jan-2024 17:40:00"),          # earlier: wins
        _row("INF001A01011", "31-Dec-2023", "16-Jan-2024 10:00:00", symbol="FUND"),  # fund: excluded
    ])
    ident = pd.DataFrame({"as_of": pd.to_datetime(["2023-12-29"]), "symbol": ["AAA"], "isin": ["INE001A01011"]})
    ev = e.first_releases(f, ident)
    assert len(ev) == 1 and ev.iloc[0]["broadcast"] == pd.Timestamp("2024-01-16 17:40:00")
    assert ev.iloc[0]["n_filings"] == 2


def test_day0_follows_the_trading_clock():
    ev = pd.DataFrame({"broadcast": pd.to_datetime([
        "2024-01-16 08:30:00",   # pre-open on a session      -> same day
        "2024-01-16 11:00:00",   # market hours               -> same day (partial)
        "2024-01-16 15:30:00",   # at the close               -> next session
        "2024-01-18 12:00:00",   # holiday (no session)       -> next session
        "2024-01-20 10:00:00",   # Saturday                   -> Monday
    ])})
    out = e.assign_day0(ev, SESSIONS)
    assert out["day0"].dt.strftime("%m-%d").tolist() == ["01-16", "01-16", "01-17", "01-19", "01-22"]
    assert out["release_bucket"].tolist() == ["PRE_OPEN", "MARKET_HOURS", "AFTER_CLOSE", "NON_SESSION_DAY",
                                              "NON_SESSION_DAY"]


def test_event_after_last_session_has_no_day0():
    ev = pd.DataFrame({"broadcast": pd.to_datetime(["2024-01-22 16:00:00"])})
    assert pd.isna(e.assign_day0(ev, SESSIONS).iloc[0]["day0"])


def test_event_uses_the_ticker_that_traded_the_isin_at_day0():
    ident = pd.DataFrame({"as_of": pd.to_datetime(["2023-12-29", "2024-06-28"]), "symbol": ["OLDNAME", "NEWNAME"],
                          "isin": ["INE001A01011", "INE001A01011"]})
    ev = pd.DataFrame({"isin": ["INE001A01011"], "symbol": ["NEWNAME"],
                       "day0": pd.to_datetime(["2024-01-17"])})
    assert e.map_symbol(ev, ident).iloc[0]["trading_symbol"] == "OLDNAME"


def test_integrated_filings_resolve_isin_without_touching_other_rows(tmp_path):
    legacy = _legacy(tmp_path, [_row("INE002B01011", "31-Dec-2024", "20-Jan-2025 18:00:00", symbol="BBB")])
    integrated = pd.DataFrame({"symbol": ["AAA"], "isin": [None], "quarter_end": pd.to_datetime(["2025-03-31"]),
                               "broadcast": pd.to_datetime(["2025-05-02 17:00:00"]), "consolidated": ["Standalone"],
                               "audited": ["Audited"], "source": ["integrated-filing-results"], "seq": ["9"]})
    ident = pd.DataFrame({"as_of": pd.to_datetime(["2025-04-30", "2025-04-30"]), "symbol": ["AAA", "BBB"],
                          "isin": ["INE001A01011", "INE002B01011"]})
    ev = e.first_releases(pd.concat([legacy, integrated], ignore_index=True), ident).set_index("symbol")
    assert ev.loc["AAA", "isin"] == "INE001A01011"
    assert ev.loc["BBB", "isin"] == "INE002B01011"      # the legacy row keeps its own ISIN


def test_future_identity_cannot_remap_a_historical_event():
    isin = "INE001A01011"                                              # QT-01 counterexample
    identity = pd.DataFrame({"as_of": pd.to_datetime(["2025-11-28"]), "symbol": ["AAA"], "isin": [isin]})
    event = pd.DataFrame({"isin": [isin], "symbol": ["REPORTED"], "day0": pd.to_datetime(["2025-10-30"])})
    out = e.map_symbol(event, identity).iloc[0]
    assert out["trading_symbol"] is None and out["identity_mapping"] == "UNMAPPED"


def test_loader_keeps_amendments_and_collapses_only_identical_documents(tmp_path):
    base = {"symbol": "AAA", "qe_Date": "30-SEP-2026", "type": "Integrated Filing- Financials",
            "consolidated": "Consolidated", "seq_Id": "7", "broadcast_Date": "02-Nov-2026 18:05:00", "xbrl": "a.xml"}
    amended = {**base, "xbrl": "a_rev.xml", "broadcast_Date": "05-Nov-2026 11:00:00", "revised_Date": "05-Nov-2026"}
    for name, rows in (("w1.json", [base]), ("w2.json", [base, amended])):    # overlapping windows
        (tmp_path / name).write_text(json.dumps({"data": rows}))
    df = e.load_integrated(sorted(tmp_path.glob("w*.json")))
    assert len(df) == 2 and set(df["doc"]) == {"a.xml", "a_rev.xml"}


def test_loader_keeps_distinct_issuers_without_ids(tmp_path):
    rows = [{"symbol": s, "qe_Date": "30-SEP-2026", "type": "Integrated Filing- Financials", "consolidated": "Standalone",
             "broadcast_Date": "02-Nov-2026 18:05:00"} for s in ("AAA", "BBB")] + [None]        # QT-RC-06 / RC-02
    (tmp_path / "p.json").write_text(json.dumps({"data": rows}))
    assert sorted(e.load_integrated([tmp_path / "p.json"])["symbol"]) == ["AAA", "BBB"]
