"""The day's decision funnel (18 Dec 2026): exact, exclusive, reconciled; honest statuses and explanations."""
import sqlite3

from product import decision_funnel as DF


def _scan(rows, reasons=None, requested=None):
    reasons = reasons or {"NO_OHLCV": 2, "INSUFFICIENT_HISTORY": 1, "LOW_LIQUIDITY": 5, "PRICE_BELOW_20": 3,
                          "FALLING_KNIFE": 1, "NO_SETUP": 10}
    req = requested if requested is not None else sum(reasons.values()) + len({r["symbol"] for r in rows})
    return {"coverage": {"requested": req, "reason_counts": {**reasons, "QUALIFIED": len({r["symbol"] for r in rows})}},
            "records": rows, "provenance": {"market_session_date": "2026-12-17"}, "scanned_at": "2026-12-17T19:43:08Z",
            "evidence_binding": {"authority_id": "cal_x"}}


def _row(sym, **kw):
    base = {"symbol": sym, "verdict": "WATCH", "status": "Watch", "edge_gated": False, "chase_risk": False, "rsi": 60,
            "edge_r": -0.1, "edge_lower_r": -0.3, "signals": ["MOMENTUM"], "entry": 100, "stop": 95, "target": 110}
    return {**base, **kw}


def test_every_stock_is_counted_once_and_the_funnel_reconciles():
    rows = [_row("A", edge_gated=True, edge_r=0.052, edge_lower_r=-0.18), _row("B", chase_risk=True),
            _row("C", rsi=85), _row("D"), _row("A", chase_risk=True)]        # A twice: counted once
    f = DF.build_funnel(_scan(rows))
    st = {s["stage"]: s["count"] for s in f["stages"]}
    assert st["setups"] == 4 and st["technical"] == 3 and st["evidence"] == 1 and st["eligible"] == 0
    assert f["reconciled"] and f["unaccounted"] == 0
    assert st["universe"] == st["data_quality"] + st["policy"] + st["no_setup"] + st["setups"]


def test_no_trade_names_the_binding_constraint_and_what_would_change():
    f = DF.build_funnel(_scan([_row("A", edge_gated=True, edge_r=0.052, edge_lower_r=-0.178), _row("B")]))
    assert f["state"] == "NO_TRADE" and f["binding_constraint"] == "EVIDENCE"
    assert "+0.052R" in f["why"] and "-0.178R" in f["why"]
    assert "not lowered" in f["what_would_change"]
    assert [c["symbol"] for c in f["research_only"]] == ["A"]
    assert f["research_only"][0]["decision_status"] == "RESEARCH ONLY" and f["eligible"] == []


def test_statuses_are_never_mixed():
    rows = [_row("BUY1", verdict="BUY", status="Ready to buy"), _row("BUY2", verdict="BUY", status="Watch for breakout"),
            _row("G", edge_gated=True), _row("HOT", rsi=90, edge_gated=True), _row("W")]
    f = DF.build_funnel(_scan(rows))
    assert f["statuses"] == {"ENTER NOW": 1, "WAIT FOR TRIGGER": 1, "RESEARCH ONLY": 1, "AVOID": 1, "WATCH": 1}
    assert f["state"] == "TRADES" and {c["decision_status"] for c in f["eligible"]} == {"ENTER NOW", "WAIT FOR TRIGGER"}


def test_a_risk_block_on_an_eligible_trade_is_its_own_stage():
    rows = [_row("BUY1", verdict="BUY", status="Ready to buy")]
    f = DF.build_funnel(_scan(rows), paper={"rejections": [{"symbol": "BUY1", "reason_code": "PORTFOLIO_RISK_CAP"}]})
    st = {s["stage"]: s["count"] for s in f["stages"]}
    assert st["risk"] == 1 and st["eligible"] == 0


def test_stale_data_never_shows_a_trade():
    f = DF.build_funnel(_scan([_row("BUY1", verdict="BUY", status="Ready to buy")]), history_current=False)
    assert f["state"] == "DATA_STALE" and f["binding_constraint"] == "DATA"


def test_matured_rejections_summarise_net_of_costs(tmp_path):
    db = tmp_path / "s.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE signal_log (id INTEGER PRIMARY KEY, symbol TEXT, logged_at TEXT, signal_type TEXT, outcome_pct REAL)")
    con.executemany("INSERT INTO signal_log (symbol, logged_at, signal_type, outcome_pct) VALUES (?,?,?,?)",
                    [("A", "2026-12-02T10:00", "EDGE_GATED_SHADOW", 1.0), ("B", "2026-12-02T10:00", "EDGE_GATED_SHADOW", -2.0),
                     ("C", "2026-12-03T10:00", "EDGE_GATED_SHADOW", None), ("D", "2026-12-03T10:00", "UNIFIED_BUY", 5.0)])
    con.commit(); con.close()
    r = DF.matured_rejections(db)
    assert r["n"] == 2 and r["signal_days"] == 1 and r["mean_gross_pct"] == -0.5
    assert r["mean_net_pct"] == round(-0.5 - DF.ROUND_TRIP_COST_PCT, 3) and r["share_positive"] == 0.5
    assert DF.matured_rejections(tmp_path / "missing.db") == {"available": False}


def test_policy_agreement_is_labelled_never_a_probability():
    f = DF.build_funnel(_scan([]))
    assert "NOT a probability" in f["labels"]["policy_agreement"]
    assert f["state"] == "NO_TRADE" and f["binding_constraint"] == "NO_SETUP"


def test_home_carries_the_funnel_and_survives_its_failure(monkeypatch):
    from product import home_os as H
    monkeypatch.setattr(H, "_scan_evidence_index", lambda: {"funnel_source": _scan([_row("A", edge_gated=True)]),
                                                          "matured_rejections": {"available": False}})
    f = H.build_decision_funnel(history_current=True, paper={"why_no_trade": {"rejections": []}})
    assert f["state"] == "NO_TRADE" and f["stages"]
    monkeypatch.setattr(H, "_scan_evidence_index", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    bad = H.build_decision_funnel(history_current=True)
    assert bad["state"] == "UNAVAILABLE"
