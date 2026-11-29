"""H-INS-01 runner on synthetic worlds only (no market outcomes are read)."""
import json

import numpy as np
import pandas as pd
import pytest

from research.events import ins_study as ins

N_SYM, N_DAYS = 160, 1450


def world(effect=0.0, momentum=False, seed=3, n_sym=N_SYM):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=N_DAYS)
    syms = [f"S{i:03d}" for i in range(n_sym)]
    r = rng.normal(0.0002, 0.012, size=(N_DAYS, n_sym))
    if momentum:                                  # persistent drift: past winners keep winning
        drift = rng.normal(0, 0.0012, size=n_sym)
        r += drift
    events = []
    cum = np.cumsum(r, axis=0)
    for k in range(300, N_DAYS - 125, 4):
        if momentum:                              # insiders buy top-quintile 12-1 performers, no private info
            past = cum[k - 22] - cum[k - 253]
            j = int(rng.choice(np.argsort(past)[-n_sym // 5:]))
        else:
            j = int(rng.integers(0, n_sym))
        events.append({"symbol": syms[j], "entry": dates[k], "value": 5e6, "categories": "Promoters"})
        r[k:k + 120, j] += effect / 120
    close = 100 * np.cumprod(1 + r, axis=0)
    opn = np.vstack([np.full((1, n_sym), 100.0), close[:-1]])
    df = pd.DataFrame({"date": np.repeat(dates, n_sym), "symbol": np.tile(syms, N_DAYS), "ret": r.ravel(),
                       "open": opn.ravel(), "close": close.ravel()})
    df["intraday"] = df["close"] / df["open"] - 1
    df["gap_ret"], df["status"], df["factor"], df["dividend"] = 0.0, "OK", 1.0, 0.0
    bars = df[["date", "symbol", "open", "close"]].assign(turnover_lacs=600.0, ordinary=True, series="EQ")
    bars["isin"] = "INE" + bars["symbol"].str[1:] + "A01011"
    return df.drop(columns=["open", "close"]), bars, pd.DataFrame(events), dates


def _index(tmp_path, dates, daily=0.0002):
    lvl = 1000 * np.cumprod(np.full(len(dates), 1 + daily))
    opn = np.r_[1000.0, lvl[:-1]]
    pd.DataFrame({"Index Name": ins.FUND_INDEX, "Index Date": dates.strftime("%d-%m-%Y"), "Open Index Value": opn,
                  "Closing Index Value": lvl, "Div Yield": 1.2}).to_csv(tmp_path / "idx.csv", index=False)
    return tmp_path


def _auth(d):
    (d / "authorization.json").write_text(json.dumps({"protocol_sha256": ins.protocol_sha256()}))


def _go(tmp_path, **kw):
    rets, bars, ev, dates = world(**kw)
    idx = _index(tmp_path / "ix" if (tmp_path / "ix").mkdir() is None else tmp_path, dates)
    out = tmp_path / "out"
    out.mkdir()
    _auth(out)
    return ins.run(out, returns=rets, bars=bars, events=ev, index_dir=idx), out, (rets, bars, ev, idx)


def test_refuses_without_authorization_and_spends_once(tmp_path):
    rets, bars, ev, dates = world()
    with pytest.raises(PermissionError, match="not authorized"):
        ins.run(tmp_path, returns=rets, bars=bars, events=ev, index_dir=_index(tmp_path, dates))
    res, out, inputs = _go(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, effect=0.0)
    with pytest.raises(PermissionError, match="already claimed or spent"):
        ins.run(out, returns=inputs[0], bars=inputs[1], events=inputs[2], index_dir=inputs[3])


def test_planted_insider_effect_advances(tmp_path):
    res, _, _ = _go(tmp_path, effect=0.12)
    assert res["information"]["months"] >= 48 and res["mean_occupied_slots"] >= 20
    assert res["verdict"] == "ADVANCE_TO_PROSPECTIVE_CONFIRMATION", res["criteria"]


def test_null_world_is_not_advanced(tmp_path):
    res, _, _ = _go(tmp_path, effect=0.0)
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"


def test_momentum_tilt_without_insider_information_cannot_pass_the_information_gate(tmp_path):
    res, _, _ = _go(tmp_path, effect=0.0, momentum=True, n_sym=400)
    assert res["economics_base"]["mean"] > 0          # buying past winners beats the index here ...
    assert res["matching_balance"]["mean_abs_momentum_pct_gap"] <= 0.05
    assert res["criteria"][0] is False                # ... but not the balanced momentum-matched controls
    assert res["verdict"] != "ADVANCE_TO_PROSPECTIVE_CONFIRMATION"


def test_preflight_is_outcome_free_and_refuses_reserve(tmp_path):
    rets, bars, ev, dates = world()
    out = ins.preflight(rets, bars, ev, _index(tmp_path, dates))
    assert out["schedule"].get("SCHEDULED", 0) > 0 and not (tmp_path / "claim.lock").exists()
    late = ev.assign(entry=pd.Timestamp("2025-11-03"))
    with pytest.raises(ValueError, match="reserved"):
        ins.preflight(rets, bars, late, tmp_path)


# ----------------------------------------------- successor insider feed (corporates-pit-gg)
def _gg_xml(people, symbol="AAA", isin="INE000A01011"):
    """Structure-faithful synthetic Regulation 7(2) XBRL: MainI + one DisclosureN per person."""
    facts = [f'<in-capmkt:Symbol contextRef="MainI">{symbol}</in-capmkt:Symbol>',
             f'<in-capmkt:ISINCode contextRef="MainI">{isin}</in-capmkt:ISINCode>']
    for n, p in enumerate(people, 1):
        c = f"Disclosure{n}"
        for k, v in p.items():
            facts.append(f'<in-capmkt:{k} contextRef="{c}" decimals="INF">{v}</in-capmkt:{k}>')
    head = ('<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
            'xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/test/in-capmkt">')
    return (head + "".join(facts) + "</xbrli:xbrl>").encode()


def _person(cat="Director", mode="Market Purchase", txn="Buy", value=2_500_000, frm="2026-11-20"):
    return {"CategoryOfPerson": cat, "ModeOfAcquisitionOrDisposal": mode,
            "SecuritiesAcquiredOrDisposedTransactionType": txn, "TypeOfInstrument": "Equity",
            "SecuritiesAcquiredOrDisposedValueOfSecurity": value, "SecuritiesAcquiredOrDisposedNumberOfSecurity": 100,
            "DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyFromDate": frm,
            "DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyToDate": frm,
            "DateOfIntimationToCompany": frm, "NameOfThePerson": "Person X"}


def test_successor_feed_maps_onto_the_frozen_taxonomy_and_event_rules():
    import pandas as pd
    from research.events import insider
    listing = [{"appId": "11", "exchdisstime": "23-Nov-2026 09:14:59", "typeOfSubmission": "Original",
                "regulation": "Regulation 7 (2)", "symbol": "AAA"},
               {"appId": "12", "exchdisstime": "23-Nov-2026 18:02:10", "typeOfSubmission": "Original",
                "regulation": "Regulation 7 (2)", "symbol": "BBB"},
               {"appId": "13", "exchdisstime": "24-Nov-2026 10:00:00", "typeOfSubmission": "Revision",
                "prevAppId": "11", "regulation": "Regulation 7 (2)", "symbol": "AAA"}]
    xml = {"11": _gg_xml([_person("KMP"), _person("Promoter and Director")]),
           "12": _gg_xml([_person("Designated Person"), _person("Strange New Category")], symbol="BBB"),
           "13": _gg_xml([_person("KMP", value=2_600_000)])}
    df = insider.load_pit_gg(listing, xml)
    assert list(df["personCategory"]) == ["Key Managerial Personnel", "Promoters", "Employees/Designated Employees",
                                          "UNMAPPED:Strange New Category", "Key Managerial Personnel"]
    assert (df["klass"] == "OPEN_MARKET_PURCHASE").all() and df["secType"].eq("Equity Shares").all()
    assert df["disseminated"].iloc[0] == pd.Timestamp("2026-11-23 09:14")      # truncated, never later
    assert df["is_revision"].tolist() == [False, False, False, False, True]
    sessions = pd.bdate_range("2026-11-20", "2026-11-30")
    ev = insider.purchase_events(df[~df["is_revision"]], sessions)
    # AAA: disseminated 09:14:59 -> same-day 09:15 open; BBB: only a designated employee -> not an insider
    assert ev["symbol"].tolist() == ["AAA"] and ev["entry"].iloc[0] == pd.Timestamp("2026-11-23")
    assert ev["categories"].iloc[0] == "Key Managerial Personnel,Promoters"


def test_successor_feed_pledges_block_deals_and_bad_rows_never_become_purchases():
    from research.events import insider
    listing = [{"appId": "21", "exchdisstime": "23-Nov-2026 19:00:00", "typeOfSubmission": "Original", "symbol": "CCC"}]
    xml = {"21": _gg_xml([_person("Promoter", mode="Pledge Release", txn="Pledge Revoke"),
                          _person("Promoter", mode="Block Deal"),
                          _person("Promoter", txn="Sell")], symbol="CCC")}
    df = insider.load_pit_gg(listing, xml)
    assert df["klass"].tolist() == ["PLEDGE", "OTHER_OR_UNSPECIFIED", "INCONSISTENT"]
    bad = insider.load_pit_gg([{"appId": "22", "exchdisstime": "not a time", "symbol": "DDD"}],
                              {"22": _gg_xml([_person("Promoter")], symbol="DDD")})
    assert bad["disseminated"].isna().all()                                     # no public time -> no event


def test_review_revision_cannot_create_event():
    import pandas as pd
    from research.events import insider
    listing = [dict(appId="11", typeOfSubmission="Original", exchdisstime="23-Nov-2026 18:00:00"),
               dict(appId="12", typeOfSubmission="Revision", prevAppId="11", exchdisstime="24-Nov-2026 18:00:00")]
    xml = _gg_xml([_person()])
    frame = insider.load_pit_gg(listing, {"11": xml, "12": xml})
    events = insider.purchase_events(frame, pd.bdate_range("2026-11-23", "2026-11-27"))
    assert events["entry"].tolist() == [pd.Timestamp("2026-11-24")]


def test_review_gg_comments_are_not_facts():
    from research.events import insider
    inner = _gg_xml([_person()]).replace(b"<xbrli:xbrl", b"<wrapped").replace(b"</xbrli:xbrl>", b"</wrapped>")
    xml = b"<xbrl><!--" + inner + b"--></xbrl>"
    assert insider.parse_pit_gg_xml(xml, dict(appId="11", exchdisstime="23-Nov-2026 18:00:00")) == []
    assert insider.parse_pit_gg_xml(b"<not-closed", dict(appId="12", exchdisstime="23-Nov-2026 18:00:00")) == []
