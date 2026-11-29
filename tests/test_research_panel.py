"""Full-universe research panel: content dating, adjacency proof, total returns.

Network-free. Every guarantee in research/panel/fullpanel.py has a test here.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from research.panel import fullpanel as fp

HEADER = ("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
          "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n")
N_FILLER = 250  # enough continuing symbols to clear ADJACENCY_MIN_CONTINUING


def _write(dirpath, fname, day, rows):
    lines = [HEADER]
    for sym, series, prev, opn, close in rows:
        lines.append(f"{sym}, {series}, {day:%d-%b-%Y}, {prev:.2f}, {opn:.2f}, {opn:.2f}, {opn:.2f}, "
                     f"{close:.2f}, {close:.2f}, {close:.2f}, 1000, 10.00, 10, 500, 50.00\n")
    (dirpath / fname).write_text("".join(lines))


def _filler(prev_closes, day_index):
    """Continuing symbols whose PREV_CLOSE chains to the prior archive."""
    rows = []
    for i in range(N_FILLER):
        prev = prev_closes.get(f"F{i}", 100.0)
        close = 100.0 + day_index + i * 0.01
        rows.append((f"F{i}", "EQ", prev, close, close))
    return rows


def _chain(tmp_path, days, extra_by_day, *, skip_chain_at=None):
    """Write consecutive archives whose filler PREV_CLOSE chains unless told not to."""
    closes = {}
    for k, day in enumerate(days):
        prev = {} if k == skip_chain_at else closes
        rows = _filler(prev if k else {}, k) + extra_by_day.get(day, [])
        _write(tmp_path, f"{day:%d%m%Y}.csv", day, rows)
        closes = {r[0]: r[4] for r in rows}


def test_holiday_replay_collapses_and_conflict_is_refused(tmp_path):
    d1 = date(2023, 3, 6)
    rows = [("AAA", "EQ", 10, 10, 11)]
    _write(tmp_path, "06032023.csv", d1, rows)
    _write(tmp_path, "07032023.csv", d1, rows)  # holiday replay: identical bytes
    sessions = fp.index_archives(tmp_path, start=date(2023, 1, 1), end=date(2023, 12, 31))
    assert [s.session for s in sessions] == [d1]
    assert sessions[0].path.name == "06032023.csv" and sessions[0].replays == ("07032023.csv",)
    _write(tmp_path, "08032023.csv", d1, [("AAA", "EQ", 10, 10, 12)])  # same date, different content
    with pytest.raises(fp.PanelIntegrityError):
        fp.index_archives(tmp_path, start=date(2023, 1, 1), end=date(2023, 12, 31))


def test_reserve_boundary_is_a_hard_error(tmp_path):
    with pytest.raises(fp.PanelIntegrityError):
        fp.index_archives(tmp_path, start=date(2025, 1, 1), end=fp.RESERVE_BOUNDARY)


def test_non_text_archive_is_reported_not_decoded(tmp_path):
    (tmp_path / "08082022.csv").write_bytes(b"PK\x03\x04garbage")
    assert fp.unreadable_archives(tmp_path) == ["08082022.csv"]
    assert fp.index_archives(tmp_path, start=date(2022, 1, 1), end=date(2022, 12, 31)) == []


def _build(tmp_path, actions=None):
    sessions = fp.index_archives(tmp_path, start=date(2020, 1, 1), end=date(2024, 12, 31))
    panel = fp.load_panel(sessions)
    adjacency = fp.verify_adjacency(panel)
    acts = fp.parse_corporate_actions(actions or [])
    return panel, adjacency, fp.daily_returns(panel, acts, adjacency)


def test_missing_session_is_detected_and_spanning_returns_withheld(tmp_path):
    days = [date(2022, 8, 4), date(2022, 8, 5), date(2022, 8, 10)]  # 8 Aug archive absent
    extra = {days[0]: [("AAA", "EQ", 50, 50, 50)], days[1]: [("AAA", "EQ", 50, 50, 51)],
             days[2]: [("AAA", "EQ", 55, 55, 56)]}  # PREV_CLOSE 55 = the unseen 8 Aug close
    _chain(tmp_path, days, extra, skip_chain_at=2)
    _, adjacency, rets = _build(tmp_path)
    assert adjacency["adjacent"].tolist() == [True, False]
    row = rets[(rets.symbol == "AAA") & (rets.date == pd.Timestamp(days[2]))].iloc[0]
    assert row.status == "NONADJACENT_SESSION" and np.isnan(row.ret)
    ok = rets[(rets.symbol == "AAA") & (rets.date == pd.Timestamp(days[1]))].iloc[0]
    assert ok.status == "OK" and ok.ret == pytest.approx(51 / 50 - 1)


def _ca(symbol, ex, subject, series="EQ"):
    return {"symbol": symbol, "series": series, "exDate": ex.strftime("%d-%b-%Y"), "subject": subject,
            "isin": "INE000A01011"}


def test_split_and_dividend_are_total_returns_and_unknowns_withheld(tmp_path):
    days = [date(2023, 5, 2), date(2023, 5, 3), date(2023, 5, 4), date(2023, 5, 5), date(2023, 5, 8)]
    extra = {
        days[0]: [("SPL", "EQ", 1000, 1000, 1000), ("DIV", "EQ", 200, 200, 200), ("DEM", "EQ", 80, 80, 80),
                  ("UNK", "EQ", 60, 60, 60)],
        # 1:5 split ex days[1]: PREV_CLOSE stays UNADJUSTED (1000), as NSE publishes it.
        days[1]: [("SPL", "EQ", 1000, 205, 204), ("DIV", "EQ", 200, 200, 201), ("DEM", "EQ", 80, 80, 80),
                  ("UNK", "EQ", 60, 60, 60)],
        days[2]: [("SPL", "EQ", 204, 204, 210), ("DIV", "EQ", 201, 195, 196), ("DEM", "EQ", 80, 50, 50),
                  ("UNK", "EQ", 60, 57, 57)],
        days[3]: [("SPL", "EQ", 210, 210, 999), ("DIV", "EQ", 196, 196, 196), ("DEM", "EQ", 50, 50, 50),
                  ("UNK", "EQ", 57, 57, 57)],
    }
    _chain(tmp_path, days, extra)
    actions = [
        _ca("SPL", days[1], "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"),
        _ca("DIV", days[2], "Annual General Meeting/Dividend - Rs 5 Per Share/Special Dividend - Rs 3 Per Share"),
        _ca("DEM", days[2], "Demerger"),
        _ca("UNK", days[2], "Annual General Meeting/Dividend - Rs  Per Share"),
        _ca("GSEC", days[2], "Interest Payment", series="GS"),
    ]
    _, _, rets = _build(tmp_path, actions)
    get = lambda s, d: rets[(rets.symbol == s) & (rets.date == pd.Timestamp(d))].iloc[0]
    spl = get("SPL", days[1])
    assert spl.status == "OK" and spl.factor == 5.0 and spl.ret == pytest.approx(204 * 5 / 1000 - 1)
    assert spl.gap_ret == pytest.approx(205 * 5 / 1000 - 1)
    div = get("DIV", days[2])
    assert div.dividend == 8.0 and div.ret == pytest.approx((196 + 8) / 201 - 1)
    assert div.gap_ret == pytest.approx((195 + 8) / 201 - 1)
    assert get("DEM", days[2]).status == "UNRESOLVED_ACTION" and np.isnan(get("DEM", days[2]).ret)
    assert get("UNK", days[2]).status == "UNRESOLVED_ACTION"   # unknown dividend is not zero
    # +376% with no action: a missed share-count event would look like this.
    assert get("SPL", days[3]).status == "SUSPECT_UNEXPLAINED_MOVE"


def test_prev_close_mismatch_is_withheld(tmp_path):
    days = [date(2021, 1, 4), date(2021, 1, 5)]
    extra = {days[0]: [("BAD", "EQ", 10, 10, 10)], days[1]: [("BAD", "EQ", 12, 12, 12)]}
    _chain(tmp_path, days, extra)
    _, _, rets = _build(tmp_path)
    row = rets[(rets.symbol == "BAD") & (rets.date == pd.Timestamp(days[1]))].iloc[0]
    assert row.status == "PREV_CLOSE_MISMATCH" and np.isnan(row.ret)


def test_identity_is_point_in_time_and_excludes_funds(tmp_path):
    import zipfile
    legacy = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN\n"
    legacy += "AAA,EQ,1,1,1,1,1,1,1,1,29-NOV-2019,1,INE111A01011\nETFX,EQ,1,1,1,1,1,1,1,1,29-NOV-2019,1,INF222B01011\n"
    with zipfile.ZipFile(tmp_path / "cm_2019-11-29.zip", "w") as z:
        z.writestr("cm29NOV2019bhav.csv", legacy)
    ident = fp.read_identity([tmp_path / "cm_2019-11-29.zip"])
    panel = pd.DataFrame({"date": pd.to_datetime(["2019-11-28", "2019-12-02", "2019-12-02"]),
                          "symbol": ["AAA", "AAA", "ETFX"]})
    out = fp.attach_identity(panel, ident)
    before = out[(out.symbol == "AAA") & (out.date == "2019-11-28")].iloc[0]
    assert pd.isna(before["isin"]) and not before["ordinary"]          # identity not yet known
    assert out[(out.symbol == "AAA") & (out.date == "2019-12-02")].iloc[0].ordinary
    assert not out[out.symbol == "ETFX"].iloc[0].ordinary          # fund ISIN excluded


def test_actions_resolve_to_the_symbol_that_traded_the_isin_on_the_ex_date():
    ident = pd.DataFrame({"as_of": pd.to_datetime(["2019-06-28", "2023-01-31", "2023-01-31"]),
                          "symbol": ["ESSELPACK", "EPL", "OTHER"],
                          "isin": ["INE255A01020", "INE255A01020", "INE999Z01011"]})
    acts = fp.parse_corporate_actions([
        {"symbol": "EPL", "series": "EQ", "exDate": "11-Jul-2019", "isin": "INE255A01020",
         "subject": "Dividend - Rs 1.25 Per Share"},
        # ISIN first appears after the ex-date under a ticker with no earlier same-issuer
        # identity: a later snapshot alone must not re-attribute it (QT-01)
        {"symbol": "NEWCO", "series": "EQ", "exDate": "10-Jan-2023", "isin": "INE999Z01011",
         "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"},
        {"symbol": "LONE", "series": "EQ", "exDate": "10-Jan-2023", "isin": "INE000X01011",
         "subject": "Dividend - Rs 2 Per Share"},
    ])
    out = fp.resolve_action_symbols(acts, ident)
    div = out["dividends"].set_index("reported_symbol")
    assert div.loc["EPL", "symbol"] == "ESSELPACK"      # the 2019 ticker, not today's
    assert div.loc["LONE", "symbol"] == "LONE"          # unmatched ISIN keeps reported symbol
    assert out["factors"].iloc[0]["mapping"] == "UNMAPPED"
    assert out["dividends"].set_index("reported_symbol").loc["EPL", "mapping"] == "BACKWARD"


def test_adjudicated_genuine_move_is_kept_not_withheld(tmp_path, monkeypatch):
    days = [date(2020, 3, 5), date(2020, 3, 6)]
    extra = {days[0]: [("YESBANK", "EQ", 37, 37, 36.8)], days[1]: [("YESBANK", "EQ", 36.8, 33.15, 16.15)]}
    _chain(tmp_path, days, extra)
    _, _, rets = _build(tmp_path)
    row = rets[(rets.symbol == "YESBANK") & (rets.date == pd.Timestamp(days[1]))].iloc[0]
    assert row.status == "OK" and row.ret == pytest.approx(16.15 / 36.8 - 1)
    monkeypatch.setattr(fp, "GENUINE_MOVES", {})
    _, _, rets = _build(tmp_path)
    row = rets[(rets.symbol == "YESBANK") & (rets.date == pd.Timestamp(days[1]))].iloc[0]
    assert row.status == "SUSPECT_UNEXPLAINED_MOVE"


@pytest.mark.parametrize("subject,close,expected", [
    ("Dividend - Rs 10 Per Share", 90, 0.0),
    ("Bonus 1:1", 50, 0.0),
    ("Demerger", 90, None),
])
def test_action_on_untraded_ex_date_counts_in_the_covering_span(tmp_path, subject, close, expected):
    d0, ex, resume = date(2023, 5, 2), date(2023, 5, 3), date(2023, 5, 4)   # QT-05 counterexample
    _chain(tmp_path, [d0, ex, resume], {d0: [("AAA", "EQ", 100, 100, 100)],
                                         resume: [("AAA", "EQ", 100, close, close)]})
    _, _, rets = _build(tmp_path, [_ca("AAA", ex, subject)])
    row = rets[rets["symbol"] == "AAA"].iloc[-1]
    assert row.span == 2
    if expected is None:
        assert row.status == "UNRESOLVED_ACTION" and np.isnan(row.ret)
    else:
        assert row.status == "OK" and row.ret == pytest.approx(expected)


def test_future_identity_cannot_remap_a_historical_action():
    isin = "INE001A01011"                                                   # QT-01 counterexample
    identity = pd.DataFrame({"as_of": pd.to_datetime(["2025-11-28"]), "symbol": ["AAA"], "isin": [isin]})
    acts = fp.parse_corporate_actions([{"symbol": "REPORTED", "isin": isin, "series": "EQ",
                                        "exDate": "30-Oct-2025", "subject": "Dividend - Rs 10 Per Share"}])
    out = fp.resolve_action_symbols(acts, identity)["dividends"].iloc[0]
    assert out["symbol"] != "AAA" and out["mapping"] == "UNMAPPED"
    # a split's new ISIN may resolve forward when the same ticker carried the issuer before
    identity2 = pd.DataFrame({"as_of": pd.to_datetime(["2025-09-30", "2025-10-31"]), "symbol": ["AAA", "AAA"],
                              "isin": ["INE001A01011", "INE001A01029"]})
    acts2 = fp.parse_corporate_actions([{"symbol": "NEWTICK", "isin": "INE001A01029", "series": "EQ",
                                         "exDate": "15-Oct-2025",
                                         "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"}])
    f = fp.resolve_action_symbols(acts2, identity2)["factors"].iloc[0]
    assert f["symbol"] == "AAA" and f["mapping"] == "FORWARD_SAME_ISSUER"


def _cm_zip(path, day, rows, isin=True, udiff=False):
    import zipfile
    if udiff:
        head = "TradDt,TckrSymb,SctySrs,ISIN,OpnPric,HghPric,LwPric,ClsPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd\n"
        body = "".join(f"{day:%Y-%m-%d},{s},EQ,INE{i:03d}A01011,{o},{o},{o},{c},{p},10,1000000,5\n"
                       for i, (s, p, o, c) in enumerate(rows))
    else:
        head = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP" + (",TOTALTRADES,ISIN\n" if isin else ",\n")
        body = "".join(f"{s},EQ,{o},{o},{o},{c},{c},{p},10,1000000,{day:%d-%b-%Y}".upper()
                       + (f",5,INE{i:03d}A01011\n" if isin else ",\n") for i, (s, p, o, c) in enumerate(rows))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.csv", head + body)
    return path


def test_cm_reader_handles_legacy_with_and_without_isin_and_udiff(tmp_path):
    d = date(2012, 6, 15)
    for kw in ({"isin": True}, {"isin": False}, {"udiff": True}):
        day, f = fp._read_cm_rows(_cm_zip(tmp_path / "a.zip", d, [("AAA", 10, 10.5, 11)], **kw))
        assert day == d and f.iloc[0]["close"] == 11 and f.iloc[0]["turnover_lacs"] == 10.0
        assert (f.iloc[0]["isin"] is None) == (kw == {"isin": False})


def test_cm_replays_collapse_and_identity_is_same_day(tmp_path):
    d1, d2 = date(2012, 6, 14), date(2012, 6, 15)
    _cm_zip(tmp_path / "cm_a.zip", d1, [("AAA", 10, 10, 10)])
    _cm_zip(tmp_path / "cm_b.zip", d2, [("AAA", 10, 10, 11)])
    (tmp_path / "cm_c.zip").write_bytes((tmp_path / "cm_b.zip").read_bytes())     # replay
    sessions = fp.index_cm_archives(tmp_path, start=date(2012, 1, 1), end=date(2012, 12, 31))
    assert [s.session for s in sessions] == [d1, d2] and sessions[1].replays == ("cm_c.zip",)
    panel, ident = fp.load_cm_panel(sessions)
    assert len(panel) == 2 and set(ident["as_of"]) == {pd.Timestamp(d1), pd.Timestamp(d2)}


def test_supplement_admits_only_double_chain_corroborated_rows(tmp_path):
    days = [date(2022, 3, 4), date(2022, 3, 7), date(2022, 3, 8)]
    panel = pd.DataFrame({"date": pd.to_datetime([days[0], days[2], days[0], days[2]]),
                          "symbol": ["GOOD", "GOOD", "BAD", "BAD"], "series": "EQ",
                          "prev_close": [9.0, 12.0, 9.0, 12.0], "open": 10.0, "high": 10.0, "low": 10.0,
                          "close": [10.0, 12.5, 10.0, 12.5], "volume": 1.0, "turnover_lacs": 1.0, "trades": 1.0,
                          "deliv_qty": 1.0, "deliv_pct": 1.0})
    filler = pd.DataFrame([{"date": pd.Timestamp(d), "symbol": f"F{i}", "series": "EQ", "prev_close": 1.0,
                            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "turnover_lacs": 1.0,
                            "trades": 1.0, "deliv_qty": 1.0, "deliv_pct": 1.0} for d in days for i in range(3)])
    panel = pd.concat([panel, filler], ignore_index=True)    # the session exists; two names are missing
    other = [(f"F{i}", 1, 1, 1) for i in range(3)]
    z = _cm_zip(tmp_path / "cm.zip", days[1], [("GOOD", 10.0, 11, 12.0), ("BAD", 10.0, 11, 11.0)] + other)
    out, rep = fp.supplement_from_cm(panel, [z])
    added = out[out["source"] == "CM_SUPPLEMENT"]
    assert list(added["symbol"]) == ["GOOD"]                 # BAD's close 11 != next PREV_CLOSE 12
    assert rep.iloc[0]["admitted"] == 1 and rep.iloc[0]["rejected"] == 1


# Verbatim subjects from the official 2014-2022 NSE corporate-action payloads.
@pytest.mark.parametrize("subject, expected", [
    ("Face Value Split Rs.10/- To Re.1/- Per Share", ("split", 10.0)),        # SBIN 2014
    ("Face Value Split Rs 10 To Rs 1", ("split", 10.0)),                      # GRANULES 2015
    ("Fv Splt Frm Rs 10 To Rs 2", ("split", 5.0)),                            # ICIL 2016
    ("Fv Splt Frm Rs 10 To Re 1", ("split", 10.0)),                           # JSWSTEEL 2017
    ("Fv Split Rs.10/- To Rs.2/-", ("split", 5.0)),
    ("Bonus- 1:2", ("bonus", 1.5)),                                           # AJANTPHARM 2022
    ("Bonus Issue 1 : 1", ("bonus", 2.0)),                                    # GRUH 2014
    ("Bonus Shares In The Ratio Of 1:1", ("bonus", 2.0)),
    ("Annual General Meeting / Dividend - Rs 3/- Per Share / Bonus - 1:2", ("bonus", 1.5)),  # MOTHERSON 2015
    ("Bon 1:1/Fv Spl Rs.5tors.2", ("bonus+split", 5.0)),                     # both legs, never half
    ("Bonus 1:1/Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
     ("bonus+split", 10.0)),                                                  # BAJFINANCE 2016
    ("Bonus 1:2 / Fv Splt Frm Rs 10 To Rs 5", ("bonus+split", 3.0)),         # QT-04: canonical bonus alone was 1.5
    ("Face Value Split From Rs 10 To Rs 5 / Bonus - 1:2", ("bonus+split", 3.0)),
    ("Bonus 1:1 / Bonus 1:2 / Face Value Split From Rs 10 To Rs 5", ("compound", None)),
    ("Bonus 1:1 In Debentures", None),
    ("Reduction Of Capital Rs 10 To Rs 3 / Fv Splt Frm Rs 3 To Re 1", None),  # QT-06
    ("Bonus 1:2 on Equity Shares (Preference Shares Excluded)", ("bonus", 1.5)),  # QT-07 analogue
    ("Face Value Split Rs.10/- To Re.1/- Per Share / Dividend Rs 2", ("split", 10.0)),
    ("Scheme Of Arrangement - Bonus Debentures 1:1", None),
    ("Sch Of Agmt- Bonus Deb1:1", None),
    ("Bonus Preference Shares 21:1", None),                                   # ZEEL 2014
    ("Bonus 1 Dvr : 10 Eq Share", None),
    ("Bonus 1:1 on NCRPS", None),
    ("Rights 1:4 @ Premium Rs 10", None),
    ("Spl Div-Rs.80/- Per Share", None),
    ("Capital Reduction Rs 10 To Rs 3.30 / Consolidation Rs 3.30 To Rs.10", None),  # MONNETISPA 2018
    # the canonical parser's results are kept exactly
    ("Bonus 1:5", ("bonus", 1.2)),
    ("Face Value Split (Sub-Division) - From Rs 10/- To Re 1/-", ("split", 10.0)),
    ("Consolidation of Face Value From Re 1 To Rs 10", ("consolidation", 0.1)),
])
def test_legacy_share_count_spellings(subject, expected):
    assert fp.parse_share_count_subject(subject) == expected


def test_compound_and_non_equity_bonus_are_withheld_not_applied():
    acts = fp.parse_corporate_actions([
        {"symbol": "STLTECH", "series": "EQ", "exDate": "09-Mar-2010", "isin": "INE089C01011",
         "subject": "Bon 1:1 / Bonus 1:2 / Fv Spl Rs.5tors.2"},
        {"symbol": "ZEEL", "series": "EQ", "exDate": "03-Mar-2014", "isin": "INE256A01028",
         "subject": "Bonus Preference Shares 21:1"},
        {"symbol": "SBIN", "series": "EQ", "exDate": "20-Nov-2014", "isin": "INE062A01020",
         "subject": "Face Value Split Rs.10/- To Re.1/- Per Share"},
    ])
    assert acts["factors"][["symbol", "factor"]].values.tolist() == [["SBIN", 10.0]]
    kinds = dict(zip(acts["unresolved"]["symbol"], acts["unresolved"]["kind"]))
    assert kinds == {"STLTECH": "compound_share_count", "ZEEL": "value_unknown"}


def test_builder_digest_changes_with_the_parser_source(monkeypatch, tmp_path):
    first = fp.builder_digest()
    assert len(first) == 64 and first == fp.builder_digest()
    import data.corporate_actions as ca
    fake = tmp_path / "corporate_actions.py"
    fake.write_text("# different parser\n")
    monkeypatch.setattr(ca, "__file__", str(fake))
    assert fp.builder_digest() != first


def _ca_row(symbol, ex, subject, isin="INE000A01011"):
    return {"symbol": symbol, "series": "EQ", "exDate": ex, "isin": isin, "subject": subject}


def test_reworded_duplicates_count_once_and_conflicts_are_withheld():
    # QT-05: the same bonus reworded across overlapping payloads must not compound to 2.25
    acts = fp.parse_corporate_actions([_ca_row("AAA", "03-May-2023", "Bonus 1:2"),
                                       _ca_row("AAA", "03-May-2023", "Bonus Issue 1 : 2"),
                                       _ca_row("BBB", "03-May-2023", "Dividend - Rs 6 Per Share"),
                                       _ca_row("BBB", "03-May-2023", "Interim Dividend - Rs 6 Per Share"),
                                       _ca_row("BBB", "03-May-2023", "Final Dividend - Rs 4 Per Share"),
                                       _ca_row("CCC", "03-May-2023", "Bonus 1:2"),
                                       _ca_row("CCC", "03-May-2023", "Bonus 1:1"),
                                       _ca_row("DDD", "03-May-2023", "Bonus 2:1"),
                                       _ca_row("DDD", "03-May-2023",
                                               "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share")])
    f = acts["factors"]
    assert f[f.symbol == "AAA"]["factor"].tolist() == [1.5]
    assert sorted(f[f.symbol == "DDD"]["factor"]) == [2.0, 3.0]          # distinct kinds stay separate
    assert "CCC" not in set(f.symbol)
    u = acts["unresolved"]
    assert set(u[u.symbol == "CCC"]["kind"]) == {"conflicting_terms"}
    assert sorted(acts["dividends"][acts["dividends"].symbol == "BBB"]["amount"]) == [4.0, 6.0]


def test_value_transfer_announced_with_a_dividend_is_still_withheld():
    acts = fp.parse_corporate_actions([_ca_row("COROMANDEL", "13-Jul-2012",
        "Annual General Meeting/Dividend Rs.3/- Per Share/Scheme Of Arrangement - Bonus Debentures 1:1 "
        "(Purpose Revised)")])
    assert acts["factors"].empty and acts["dividends"]["amount"].tolist() == [3.0]
    assert acts["unresolved"]["kind"].tolist() == ["value_unknown"]


def test_builder_digest_binds_the_cli_source(monkeypatch):
    from pathlib import Path
    from research.panel import __main__ as cli

    before = fp.builder_digest()
    original = Path.read_bytes
    cli_path = Path(cli.__file__).resolve()
    monkeypatch.setattr(Path, "read_bytes",
                        lambda p: original(p) + (b"\n# changed\n" if p.resolve() == cli_path else b""))
    assert fp.builder_digest() != before


def test_cli_manifest_lists_exactly_the_files_it_wrote(tmp_path):
    """QT-08: a stale parquet from an earlier run must not enter content_sha256."""
    import json
    from research.panel import __main__ as cli

    arch, acts, ident, out = (tmp_path / n for n in ("arch", "acts", "ident", "out"))
    for p in (arch, acts, ident, out):
        p.mkdir()
    _chain(arch, [date(2023, 5, 2), date(2023, 5, 3)], {})
    _cm_zip(ident / "cm_2023-05-02.zip", date(2023, 5, 2), [("F0", 100, 100, 100)])
    (acts / "ca_x.json").write_text("[]")
    (out / "stale.parquet").write_bytes(b"from an earlier run")
    assert cli.main(["--archives", str(arch), "--actions", str(acts), "--identity", str(ident),
                     "--out", str(out), "--start", "2023-01-01", "--end", "2023-12-31"]) == 0
    report = json.loads((out / "integrity.json").read_text())
    assert set(report["content_sha256"]) == {"bars.parquet", "returns.parquet", "actions_factors.parquet",
                                             "actions_dividends.parquet", "actions_unresolved.parquet"}
    assert len(report["builder_sha256"]) == 64
