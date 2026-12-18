"""Daily desk: honest probabilities, the labelled exploration top five, lanes, and the frozen scorecard."""
from __future__ import annotations

import pandas as pd

from product import daily_desk as dd
from product import selection_scorecard as sc


def _row(sym, *, entry=100.0, stop=95.0, target=112.0, rsi=60.0, verdict="WATCH", gated=True, chase=False, **kw):
    return {"symbol": sym, "company": sym, "price": entry, "entry": entry, "stop": stop, "target": target, "rsi": rsi,
            "verdict": verdict, "edge_gated": gated, "chase_risk": chase, "status": "Watch", "avg_vol20": 500_000,
            "volume_ratio": 1.5, "above_sma50": True, "above_sma200": True, "upside_pct": (target - entry) / entry * 100,
            "momentum_5d": kw.pop("mom", 1.0), "why": "test setup", "edge_r": 0.04, "edge_lower_r": -0.2, **kw}


def test_exploration_top_five_is_labelled_and_carries_no_probability_or_expectancy():
    rows = [_row(f"S{i}", target=105.0 + i) for i in range(8)]
    top = dd.build_top_five(rows, capital=1e7, exploration_risk_pct=0.5)
    assert top["mode"] == "EXPLORATION" and len(top["cards"]) == 5
    assert [c["rank"] for c in top["cards"]] == [1, 2, 3, 4, 5]
    scores = [c["exploration_rank"]["score"] for c in top["cards"]]
    assert scores == sorted(scores, reverse=True)
    for c in top["cards"]:
        assert c["lane"] == "EXPLORATION" and "not a validated signal" in c["label"]
        assert c["probability"] == {"available": False, "text": "insufficient evidence", "effective_n": 0.0,
                                    "needed_n": dd.MIN_EFFECTIVE_N}
        assert c["expectancy"] == {"available": False, "text": "insufficient evidence"}
        assert c["decision_state"] in dd.STATES
        assert c["rupee_risk"] <= 1e7 * 0.005 + 1e-6 and c["capital"] <= 1e7 * 0.10 + 1e-6
        assert abs(sum(p["points"] for p in c["exploration_rank"]["components"]) - c["exploration_rank"]["score"]) < 0.05
    assert "not a probability" in top["ranking_rule"]


def test_ranking_is_deterministic_and_every_rejection_has_a_reason():
    rows = [_row("A"), _row("B", chase=True), _row("C", rsi=85.0), _row("D", stop=None), _row("E")]
    one = dd.build_top_five(rows, capital=1e7, exploration_risk_pct=0.5)
    two = dd.build_top_five(list(reversed(rows)), capital=1e7, exploration_risk_pct=0.5)
    assert [c["symbol"] for c in one["cards"]] == [c["symbol"] for c in two["cards"]] == ["A", "E"]
    reasons = {r["symbol"]: r for r in one["rejected"]}
    assert set(reasons) == {"B", "C", "D"} and all(r["reason"] for r in reasons.values())
    assert reasons["C"]["decision_state"] == "AVOID" and reasons["D"]["decision_state"] == "NO TRADE"


def test_no_candidate_is_a_valid_no_trade_day_and_no_scan_is_not_ready():
    desk = dd.build_daily_desk(scan={"coverage": {"requested": 10}, "records": []}, capital=1e7, exploration_cap=8)
    assert desk["day_state"] == "NO TRADE" and desk["top_five"]["cards"] == []
    assert dd.build_daily_desk(scan={}, capital=1e7, exploration_cap=8)["day_state"] == "NOT READY"
    assert desk["lanes"]["VALIDATED"]["strategies"] == [] and desk["lanes"]["EXPLORATION"]["cap_per_day"] == 8
    assert desk["live_trading"] == "LOCKED"


def test_a_probability_needs_evidence_and_calibration_needs_forward_trades():
    assert dd.probability_view({"p_win": 0.7, "effective_n": 5})["available"] is False
    assert dd.probability_view(None)["text"] == "insufficient evidence"
    hist = dd.probability_view({"p_win": 0.55, "low_80": 0.5, "high_80": 0.6, "effective_n": 40,
                                "sources": [{"source": "HISTORICAL_REPLAY", "n": 80}]})
    assert hist["available"] and hist["calibrated"] is False and "NOT CALIBRATED" in hist["quality"]
    fwd = dd.probability_view({"p_win": 0.55, "low_80": 0.5, "high_80": 0.6, "effective_n": 40,
                               "sources": [{"source": "FORWARD_PAPER", "n": 35}]})
    assert fwd["calibrated"] is True
    assert "probability" not in dd.exploration_rank(_row("A"))            # a score is never a probability


def test_exploration_cap_is_a_cap_and_lanes_stay_separate():
    desk = dd.build_daily_desk(scan={"records": [_row("A")]}, capital=1e7, exploration_cap=8, exploration_used=["X"] * 8)
    assert desk["lanes"]["EXPLORATION"]["remaining"] == 0
    perf = dd.lane_performance(equity_closed=[{"decision_id": "d1", "realized_R": 1.0, "pnl": 500.0, "strategy_id": "E"}],
                               lane_by_decision={"d1": "EXPLORATION"},
                               fno_closed=[{"net_option_return_pct": -20.0, "net_pnl": -300.0}],
                               shadow={"n_settled": 2, "mean_net": 0.001})
    by = {p["lane"]: p for p in perf}
    assert by["VALIDATED"]["settled"] == 0 and by["EXPLORATION"]["equity"]["settled"] == 1
    assert by["EXPLORATION"]["index_fno"]["settled"] == 1 and by["EXPLORATION"]["net_pnl"] == 200.0
    assert by["SHADOW"]["evidence"] == "TRACKED, NO CAPITAL" and by["SHADOW"]["turn_of_month"]["settled"] == 2


def test_index_fno_needs_an_executable_quote_and_stock_fno_is_analysis_only(monkeypatch):
    monkeypatch.delenv("QT_FNO_PAPER_UNDERLYINGS", raising=False)
    def cand(sym, bid, ask, eligible=True):
        return {"symbol": sym, "decision": "PAPER_OPTION_CANDIDATE", "setup": {"expected_move": {"horizon": "INTRADAY"}},
                "selected_contract": {"symbol": sym + "CE", "bid": bid, "ask": ask, "eligible": eligible, "lot_size": 75,
                                      "trade_plan": {"entry": ask, "stop": 1, "target": 9}}}
    view = dd.fno_view({"candidates": [cand("NIFTY", 100, 101), cand("BANKNIFTY", 0, 0), cand("RELIANCE", 10, 11)]},
                       session_ready=True)
    states = {r["symbol"]: r for r in view["index"]}
    assert states["NIFTY"]["decision_state"] == "ENTER NOW"
    assert states["BANKNIFTY"]["decision_state"] == "NO TRADE" and "bid and ask" in states["BANKNIFTY"]["state_reason"]
    assert view["stock_analysis_only"][0]["decision_state"] == "RESEARCH ONLY"
    assert all(r["probability"]["available"] is False for r in view["index"])
    assert "no F&O paper trade can open" in dd.fno_view({}, session_ready=False)["text"]
    monkeypatch.setenv("QT_FNO_PAPER_UNDERLYINGS", "*")                      # the opt-in stock F&O paper lane
    opted = dd.fno_view({"candidates": [cand("RELIANCE", 10, 11)]}, session_ready=True)
    assert opted["index"][0]["decision_state"] == "ENTER NOW" and opted["stock_analysis_only"] == []


def _frame(days, closes):
    return pd.DataFrame({"close": closes, "volume": [1_000_000] * len(days)}, index=pd.to_datetime(days))


def test_scorecard_freezes_once_and_settles_against_the_universe(tmp_path):
    db = tmp_path / "sc.db"
    days = [str(d.date()) for d in pd.bdate_range("2026-01-01", periods=30)]
    session = days[22]
    prices = {"A": 1.02, "B": 1.00, "C": 0.99, "D": 1.01}                       # per-session growth
    hist = {s: _frame(days, [100 * g ** i for i in range(30)]) for s, g in prices.items()}
    rows = [_row(s, mom=m) for s, m in (("A", 3.0), ("B", 2.0), ("C", 1.0))]
    first = sc.freeze(session, [{"symbol": "A", "lane": "EXPLORATION"}], rows, path=db)
    assert first["frozen"] and sc.freeze(session, [{"symbol": "C"}], rows, path=db)["reason"] == "ALREADY_FROZEN"
    assert sc.summary(db)["last_top5"][0]["symbol"] == "A"
    out = sc.settle(history=hist.get, symbols=lambda: list(hist), calendar=days, path=db)
    assert out["settled"] == 2                                                 # 1 and 5 sessions matured, 20 not
    assert sc.settle(history=hist.get, symbols=lambda: list(hist), calendar=days, path=db)["settled"] == 0
    s = sc.summary(db)
    one = next(h for h in s["holdings"] if h["holding_sessions"] == 1)
    assert one["settled_sessions"] == 1 and one["verdict"] == "INSUFFICIENT EVIDENCE"
    assert round(one["recent"][0]["TOP5"], 3) == 2.0 and round(one["recent"][0]["MARKET"], 3) == 0.5
    assert round(one["mean_net_pct"]["TOP5"], 3) == round(2.0 - sc.COST_PCT, 3)
    assert next(h for h in s["holdings"] if h["holding_sessions"] == 20)["settled_sessions"] == 0


def test_scorecard_verdict_needs_twenty_sessions_and_can_say_worse():
    assert sc._verdict([1.0] * 19)["verdict"] == "INSUFFICIENT EVIDENCE"
    assert sc._verdict([-1.0, -1.2] * 12)["verdict"] == "WORSE THAN UNIVERSE"
    assert sc._verdict([1.0, -1.0] * 12)["verdict"] == "NOT DISTINGUISHABLE"
    assert sc._verdict([1.0, 1.2] * 12)["verdict"] == "BETTER THAN UNIVERSE"


class _Tg:
    def __init__(self):
        self.calls = []

    def notify_daily_desk(self, desk):
        self.calls.append(desk["session"])
        return {"sent": True}


def test_on_scan_freezes_the_session_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path))
    scan = {"records": [_row("A"), _row("B")], "provenance": {"market_session_date": "2026-12-18"}, "scanned_at": "t"}
    tg = _Tg()
    out = dd.on_scan(scan, notifier=tg)
    assert out["freeze"]["frozen"] is True and tg.calls == ["2026-12-18"]
    assert dd.on_scan(scan, notifier=tg)["freeze"]["reason"] == "ALREADY_FROZEN"
    assert isinstance(dd.on_scan({"records": "broken"}), dict)                # a broken scan never raises


class _Engine:
    def __init__(self):
        self.sent = []
        self.last_error = ""
        self.last_message_ids = []

    def is_configured(self):
        return True

    def send(self, message, reply_markup=None):
        self.sent.append(message)
        return True


def test_telegram_desk_and_pnl_alerts_are_sent_once_even_on_a_later_day_or_after_a_restart(tmp_path):
    from datetime import datetime, timedelta, timezone

    from research.autonomy.telegram_notifications import TelegramNotifier

    engine = _Engine()
    clock = {"now": datetime(2026, 12, 18, 9, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))}
    make = lambda: TelegramNotifier(tmp_path, engine_factory=lambda: engine, now_fn=lambda: clock["now"])  # noqa: E731
    desk = dd.build_daily_desk(scan={"records": [_row("AAA")], "provenance": {"market_session_date": "2026-12-17"}},
                               capital=1e7, exploration_cap=8)
    tg = make()
    assert tg.notify_daily_desk(desk)["sent"] is True
    assert tg.notify_daily_desk(desk) == {"sent": False, "reason": "already_sent"}
    clock["now"] += timedelta(days=1)                                    # the same data session scanned the next day
    assert make().notify_daily_desk(desk) == {"sent": False, "reason": "already_sent"}     # and after a restart
    assert len(engine.sent) == 1
    text = engine.sent[0]
    assert "AAA" in text and "EXPLORATION" in text and "insufficient evidence" in text and "LIVE broker order: <b>NO</b>" in text
    assert "not validated signals" in text
    pnl = {"day": "2026-12-18", "equity_closed": 1, "equity_pnl": -1200.0, "fno_closed": 0, "fno_pnl": 0.0,
           "total_pnl": -1200.0, "open_positions": 2}
    assert make().notify_daily_pnl(pnl)["sent"] is True and make().notify_daily_pnl(pnl)["sent"] is False
    assert len(engine.sent) == 2 and "-1,200.00" in engine.sent[1]
    empty = dd.build_daily_desk(scan={"coverage": {"requested": 5}, "records": [], "provenance": {"market_session_date": "2026-12-21"}},
                                capital=1e7, exploration_cap=8)
    assert make().notify_daily_desk(empty)["sent"] is True and "NO TRADE" in engine.sent[2]


def test_a_failed_send_is_not_marked_sent(tmp_path):
    from research.autonomy.telegram_notifications import TelegramNotifier

    engine = _Engine()
    engine.send = lambda message, reply_markup=None: False
    tg = TelegramNotifier(tmp_path, engine_factory=lambda: engine)
    desk = dd.build_daily_desk(scan={"records": [_row("AAA")], "provenance": {"market_session_date": "2026-12-17"}},
                               capital=1e7, exploration_cap=8)
    assert tg.notify_daily_desk(desk)["sent"] is False
    engine.send = lambda message, reply_markup=None: True
    assert tg.notify_daily_desk(desk)["sent"] is True


def test_overnight_research_reads_the_journal_and_says_when_it_is_not_configured(tmp_path):
    import json
    assert dd.overnight_research("")["available"] is False
    (tmp_path / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"at": "2026-12-17T23:24:00+05:30", "kind": "CONFIRMATION_REFUSED", "primitive": "reversal_5", "reason": "CONSUMED_PERIOD"},
        {"at": "2026-12-18T05:49:00+05:30", "kind": "LEARNED_CONFIRMATION", "mechanism": "M-RV-STR", "confirmed": False},
    ]) + "\n{torn")
    out = dd.overnight_research(tmp_path)
    assert out["available"] and out["learned"] == 1 and out["refused"] == 1 and out["total_actions"] == 2
    assert out["events"][0]["kind"] == "LEARNED_CONFIRMATION" and out["events"][0]["confirmed"] is False
