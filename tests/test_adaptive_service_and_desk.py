"""The adaptive lane in the product: service, desk wiring, autopilot ordering, data matrix, allocator, scorecard."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from product.adaptive import features as FX
from product.adaptive import service as SV

# The warm-start seed, the ALR-L1 registration and the recorded release reports are private evidence
# (derived from licensed data): stage.py / quantterm_restore.py restore them into a guarded checkout and
# they are never committed to the public repository. Tests that read them run wherever they are restored
# (the Mac staging, release and production checkouts) and are skipped, with this reason, where they are not.
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
_PRIVATE_EVIDENCE = [_ROOT / "product/adaptive" / n for n in ("seed_state.json", "fill_model.json", "lead_ALR-L1.json")] + [
    _ROOT / "docs/research/alpha_release_2026-12" / n
    for n in ("allocator_queue.json", "data_sufficiency.json", "scorecard_replay.json", "scorecard_synthetic.json")]
needs_private_evidence = pytest.mark.skipif(
    not all(p.is_file() for p in _PRIVATE_EVIDENCE),
    reason="private release evidence not restored in this checkout (never committed; restore with quantterm_restore.py)")


def _frames(n=40, T=330, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=T)
    out = {}
    for j in range(n):
        c = 100 * np.exp(np.cumsum(0.0005 * (j - n / 2) / n + 0.015 * rng.standard_normal(T)))
        o = np.concatenate([[c[0]], c[:-1]])
        out[f"S{j:02d}"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                                         "volume": np.full(T, 1e6)}, index=idx)
    return out, [str(d)[:10] for d in idx]


def _scan(frames, session, *, hollow=False):
    recs = []
    for j, (sym, f) in enumerate(sorted(frames.items())):
        px = float(f["close"][f.index <= session].iloc[-1])
        r = {"symbol": sym, "price": px, "entry": px * 1.01, "stop": px * 0.95, "target": px * 1.12, "rsi": 55 + j % 20, "avg_vol20": 1e6,
             "volume_ratio": 1 + (j % 5) / 5, "above_sma50": j % 2 == 0, "above_sma200": j % 3 == 0, "score": 40 + j, "reward_risk": 1.8,
             "momentum_5d": 1.0, "change_pct": 0.5, "pivot_distance_pct": 1.0 + j / 10, "upside_pct": 11.0, "downside_pct": 6.0,
             "breakout_conviction": 50, "status": FX.STATUS[j % 3], "verdict": "WATCH", "edge_gated": j % 4 == 0,
             "signals": [FX.SIGNALS[j % 16], FX.SIGNALS[(j + 5) % 16]]}
        if hollow:
            r = {k: r[k] for k in ("symbol", "price", "entry", "stop", "target", "rsi", "avg_vol20")}
        recs.append(r)
    return {"records": recs, "provenance": {"market_session_date": session}, "scanned_at": session + "T12:00:00Z"}


def test_live_ranking_matches_the_seed_ranking_and_the_shared_constants():
    from research.replay import dataset as DS
    assert FX.SIGNALS == DS.SIGNALS and FX.STATUS == DS.STATUS
    assert set(FX.LIVE_FEATURES) - {"log_turnover"} <= set(DS.FEATURES) | set(DS.OWN) | {"high_252", "low_vol_60"}
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((30, len(FX.LIVE_FEATURES)))
    raw[rng.random(raw.shape) < 0.1] = np.nan
    raw[:, 5] = np.round(raw[:, 5])                                      # ties
    df = pd.DataFrame(raw, columns=list(FX.LIVE_FEATURES)).assign(date=pd.Timestamp("2025-01-01"))
    mine, missing = FX.rank_matrix(raw)
    assert np.allclose(mine, DS.rank_features(df, FX.LIVE_FEATURES), atol=1e-6)
    assert 0.05 < missing < 0.15


def test_history_features_use_only_bars_up_to_the_session():
    frames, days = _frames(n=1)
    f = frames["S00"]
    a = FX.history_features(f, days[280])
    b = FX.history_features(f.iloc[:281], days[280])
    assert a == b and all(np.isfinite(list(a.values())))
    c = f["close"].to_numpy()
    assert a["mom_12_1"] == pytest.approx(c[280 - 21] / c[280 - 252] - 1)
    assert a["run_up_5"] == pytest.approx(c[280] / c[275] - 1)
    assert all(np.isnan(v) for v in FX.history_features(None, days[280]).values())


@needs_private_evidence
def test_freeze_is_once_per_session_and_settle_teaches_once(tmp_path):
    frames, days = _frames()
    svc = SV.Service(tmp_path)
    hist = lambda s: frames.get(s)                                       # noqa: E731
    session = days[300]
    out = svc.freeze(_scan(frames, session), history=hist)
    assert out["frozen"] and out["candidates"] == 40 and len(out["lane"]) == 5
    assert SV.Service(tmp_path).freeze(_scan(frames, session), history=hist)["reason"] == "ALREADY_FROZEN"
    lane = SV.Service(tmp_path).lane(session)
    assert lane["available"] and len(lane["order"]) == 40 and lane["lane"] == lane["order"][:5] and len(lane["fill_p"]) == 40
    assert all(0.0 < p < 1.0 for p in lane["fill_p"].values())
    before = SV.Service(tmp_path).load().ranker.cohorts
    assert SV.Service(tmp_path).settle(history=hist, calendar=days[:305])["settled"] == 0      # window not over
    done = SV.Service(tmp_path).settle(history=hist, calendar=days[:312])
    assert {k: done[k] for k in ("settled", "sessions")} == {"settled": 1, "sessions": [session]} and done["recovered"] == []
    assert SV.Service(tmp_path).settle(history=hist, calendar=days[:320])["settled"] == 0      # never twice
    after = SV.Service(tmp_path).load()
    assert after.ranker.cohorts == before + 1 and session not in after.ranker.pending
    fwd = SV.Service(tmp_path).forward()
    assert fwd["sessions_settled"] == 1 and fwd["evidence"].startswith("FORWARD SHADOW")
    row = fwd["last"][0]
    assert set(row["arms"]) == {"benchmark", "adaptive", "lane", "equal_weight", "lead"} and "fill_brier" in row
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    assert snap["settled"] and len(snap["y"]) == 40


@needs_private_evidence
def test_warm_start_comes_from_the_seed_and_suspensions_start_empty(tmp_path):
    svc = SV.Service(tmp_path).load()
    assert svc.meta["warm_start"]["cohorts_learned"] > 2000 and "HISTORICAL SIMULATION" in svc.meta["warm_start"]["evidence_class"]
    assert svc.ranker.features == list(FX.LIVE_FEATURES) and not svc.ranker.pending and svc.monitor.book == {}
    assert svc.ranker.comparison() == []                                 # the benchmark comparison restarts on forward sessions
    s = svc.summary()
    assert s["available"] and s["forward"]["sessions_settled"] == 0 and s["lead"]["id"] == "ALR-L1" and s["lead"]["verdict"] == "PENDING"
    assert any(e["action"] == "WARM_START" for e in s["learned"])


def test_a_hollow_scan_or_a_dead_price_store_is_a_safety_stop_not_a_guess(tmp_path):
    frames, days = _frames()
    svc = SV.Service(tmp_path)

    def dead(sym):
        raise OSError("price store unreachable")
    out = svc.freeze(_scan(frames, days[300], hollow=True), history=dead)
    assert out["frozen"] and out["state"] == "SAFETY_STOP" and out["influence"] == 0.0
    lane = svc.lane(days[300])
    assert lane["lane"] == lane["benchmark"]                             # the fixed ordering has control


def test_a_torn_state_file_falls_back_to_the_previous_save(tmp_path):
    frames, days = _frames()
    hist = lambda s: frames.get(s)                                       # noqa: E731
    SV.Service(tmp_path).freeze(_scan(frames, days[300]), history=hist)
    SV.Service(tmp_path).freeze(_scan(frames, days[301]), history=hist)
    (tmp_path / "state.json").write_text('{"ranker": {"features": [')    # torn write
    svc = SV.Service(tmp_path).load()
    assert days[300] in svc.ranker.pending and "recovered_from_backup_utc" in svc.meta
    assert SV.Service(tmp_path).freeze(_scan(frames, days[302]), history=hist)["frozen"]


@needs_private_evidence
def test_lead_verdict_only_at_registered_checkpoints(tmp_path):
    svc = SV.Service(tmp_path)
    rows = [{"session": f"d{i}", "arms": {"lead": 0.2 + 0.01 * ((i * 7) % 5), "benchmark": 0.0, "adaptive": 0.0, "lane": 0.0, "equal_weight": 0.0}}
            for i in range(59)]
    (tmp_path / "forward.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert svc.lead_status()["verdict"] == "PENDING" and "59 of 60" in svc.lead_status()["text"]
    with (tmp_path / "forward.jsonl").open("a") as fh:
        fh.write(json.dumps(rows[0]) + "\n")
    assert svc.lead_status()["verdict"] == "PENDING"
    assert svc.forward()["sessions_settled"] == 59
    with (tmp_path / "forward.jsonl").open("a") as fh:
        fh.write(json.dumps(dict(rows[0], session="d59")) + "\n")
    st = svc.lead_status()
    assert st["verdict"].startswith("PASSED") and st["reached"][0]["sessions"] == 60
    bad = [{"session": f"d{i}", "arms": {"lead": -0.1 if i % 2 else 0.08}} for i in range(120)]
    (tmp_path / "forward.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    assert svc.lead_status()["verdict"].startswith("FAILED")


# ----------------------------------------------------------------------- desk --
def _records(n=12):
    return [{"symbol": f"S{j:02d}", "price": 100.0, "entry": 101.0, "stop": 96.0, "target": 112.0, "rsi": 60, "avg_vol20": 1e6,
             "volume_ratio": 1.0 + j / 10, "above_sma50": True, "above_sma200": True, "status": "Watch", "verdict": "WATCH"} for j in range(n)]


def test_top_five_follows_the_adaptive_lane_and_falls_back_to_the_fixed_rule():
    from product import daily_desk as DD
    recs = _records()
    fixed = DD.build_top_five(recs, capital=1e7, exploration_risk_pct=0.5)
    assert fixed["ranking"] == "FIXED RULE" and [c["symbol"] for c in fixed["cards"]] == ["S11", "S10", "S09", "S08", "S07"]
    assert all(c["fill_probability"]["available"] is False and c["probability"]["available"] is False for c in fixed["cards"])
    lane = {"available": True, "order": ["S03", "S00", "S11", "S05", "S01", "S02"], "blocked": {"S00": "every setup suspended"},
            "lane_suspended": False, "fill_p": {"S03": 0.71}}
    top = DD.build_top_five(recs, capital=1e7, exploration_risk_pct=0.5, lane=lane)
    assert [c["symbol"] for c in top["cards"]] == ["S03", "S11", "S05", "S01", "S02"] and top["ranking"] == "ADAPTIVE"
    assert top["cards"][0]["fill_probability"] == DD.fill_view(0.71) and "NOT FORWARD-CALIBRATED" in top["cards"][0]["fill_probability"]["quality"]
    assert all(c["probability"]["available"] is False and c["expectancy"]["available"] is False and c["lane"] == "EXPLORATION" for c in top["cards"])
    assert {"symbol": "S00", "decision_state": "NO TRADE", "lane": "SHADOW", "reason": "every setup suspended"} in top["rejected"]
    off = DD.build_top_five(recs, capital=1e7, exploration_risk_pct=0.5, lane={**lane, "lane_suspended": True})
    assert off["mode"] == "NO TRADE" and off["cards"] == [] and off["shadow_only"] == 12 and "suspended" in off["text"]


def test_desk_never_applies_another_sessions_order_and_carries_the_new_panels():
    from product import daily_desk as DD
    scan = {"records": _records(), "provenance": {"market_session_date": "2026-12-18"}}
    lane = {"available": True, "session": "2026-12-17", "order": ["S03"], "blocked": {}, "fill_p": {}}
    desk = DD.build_daily_desk(scan=scan, capital=1e7, exploration_cap=8, lane=lane, adaptive={"available": True, "state": "TRUST"})
    assert desk["top_five"]["ranking"] == "FIXED RULE" and desk["adaptive"]["state"] == "TRUST"
    desk = DD.build_daily_desk(scan=scan, capital=1e7, exploration_cap=8, lane={**lane, "session": "2026-12-18"})
    assert desk["top_five"]["cards"][0]["symbol"] == "S03" and desk["live_trading"] == "LOCKED"
    for key in ("adaptive", "intelligence_scorecard", "data_sufficiency", "research_allocator", "learning_on_off"):
        assert key in desk
    assert desk["learning_on_off"]["forward"]["evidence"] == "FORWARD SHADOW"
    assert any(s["id"] == "ALR-L1" and s["lane"] == "SHADOW" and s["proof"] == "NOT PROVEN" for s in desk["strategies"])
    assert DD.VALIDATED_STRATEGIES == ()


def test_autopilot_exploration_uses_the_lane_order_and_respects_suspension(tmp_path):
    import product.paper_autopilot as PA

    def dec(symbol, score):
        return PA.AutopilotDecision(symbol, PA.WATCH, PA.LOW_QUALITY_SETUP, card={"symbol": symbol, "entry_state": "ready", "score": score, "reco_tier": "watch"})

    def enter(card):
        return PA.AutopilotDecision(card["symbol"], PA.ENTER_NOW, "OK", card=card, selection_score=1.0)
    ds = [dec("A", 90), dec("B", 80), dec("C", 70)]
    # 22 Dec 2026: the draw inside a bucket is randomised and logged (Plackett-Luce over the order); the lane's order
    # sets the draw weights, so the order is checked through the logged ranks and availability, not one fixed pick.
    first = PA._exploration_pick(ds, day="2026-12-18", evaluate=enter, path=tmp_path / "a.json")
    assert first.card["exploration_selection"]["available"] == ["A", "B", "C"]                # score order without a lane
    lane = {"available": True, "order": ["C", "B", "A"], "blocked": {}, "lane_suspended": False}
    laned = PA._exploration_pick(ds, day="2026-12-18", evaluate=enter, path=tmp_path / "b.json", lane=lane)
    assert laned.card["exploration_selection"]["available"] == ["C", "B", "A"]                # the adaptive order
    held = PA._exploration_pick(ds, day="2026-12-18", evaluate=enter, path=tmp_path / "c.json", lane={**lane, "blocked": {"C": "x"}})
    assert held.symbol != "C" and held.card["exploration_selection"]["available"] == ["B", "A"]
    assert PA._exploration_pick(ds, day="2026-12-18", evaluate=enter, path=tmp_path / "d.json", lane={**lane, "lane_suspended": True}) is None
    assert PA._adaptive_lane({"provenance": {"market_session_date": "1999-01-01"}}) is None


# ------------------------------------------------------- data matrix, allocator --
def test_matrix_states_and_a_passed_gate_releases_waiting_research(tmp_path, monkeypatch):
    from data import sufficiency as SF
    from research import allocator as AL
    monkeypatch.setattr(SF, "gates_path", lambda: tmp_path / "gates.json")
    monkeypatch.setattr(AL, "memory_path", lambda: tmp_path / "memory.jsonl")
    inv = {"daily_prices": {"ok": 10, "instruments": 5, "first": "2016-01-01", "last": "2025-10-31"}, "index_sector_history": {"ok": 3, "first": "2012", "last": "2025"},
           "intraday_bars": {}}
    rows = SF.matrix(inv)
    by = {r["dataset"]: r for r in rows}
    assert by["daily_prices"]["state"] == SF.HELD and by["india_vix"]["state"] == SF.HELD and by["intraday_bars"]["state"] == SF.MISSING
    assert by["delivery_volume"]["state"] == SF.MISSING and "ledgers" in by["delivery_volume"]["blocked_on"] and not by["delivery_volume"]["releases_research"]
    assert by["announcements_results"]["state"] == SF.QUARANTINED and by["bid_ask_depth"]["state"] == SF.UNAVAILABLE
    assert all(r["lawful_source"] and r["needed_by"] and r["expected_value"] and r["worth_acquiring"] for r in rows)
    q = AL.queue(rows, [])
    idea = next(i for i in q["ideas"] if i["id"] == "DELIVERY-DIVERGENCE")
    assert idea["status"] == "WAITING FOR DATA" and idea["score"] == 0.0 and idea["waiting_for"] == ["delivery_volume"]
    assert any(d["dataset"] == "delivery_volume" and d["obtainable"] for d in q["datasets"])
    SF.record_gate("delivery_volume", False, {"coverage": 0.4})
    assert not SF.ready("delivery_volume", SF.matrix(inv))                # arrived but failed validation: still held back
    SF.record_gate("delivery_volume", True, {"coverage": 0.97})
    rows = SF.matrix(inv)
    idea = next(i for i in AL.queue(rows, [])["ideas"] if i["id"] == "DELIVERY-DIVERGENCE")
    assert idea["status"] == "READY" and idea["score"] > 0               # released with no manual step


def test_allocator_blocks_a_repeated_failure_and_demotes_a_failing_family(tmp_path, monkeypatch):
    from data import sufficiency as SF
    from research import allocator as AL
    monkeypatch.setattr(SF, "gates_path", lambda: tmp_path / "gates.json")
    monkeypatch.setattr(AL, "memory_path", lambda: tmp_path / "memory.jsonl")
    monkeypatch.setattr(AL, "SEED_MEMORY", tmp_path / "none.jsonl")
    rows = SF.matrix({"daily_prices": {"ok": 10, "instruments": 5, "first": "2016-01-01", "last": "2025-10-31"}})
    fresh = {i["id"]: i for i in AL.queue(rows, [])["ideas"]}
    b = next(x for x in AL.BACKLOG if x["id"] == "DAILY-PV-MORE")
    data = AL.data_fingerprint(b["needs"], rows)
    for k in range(12):
        AL.remember(family="price_volume_daily", mechanism=f"family {k}", data=data, verdict="FAILED", failure_cause="did not hold")
    mem = AL.memory()
    assert len(mem) == 12 and AL.blocked_duplicate("price_volume_daily", "family 3", data, mem) and not AL.blocked_duplicate("price_volume_daily", "family 3", data + "+2026", mem)
    later = {i["id"]: i for i in AL.queue(rows, mem)["ideas"]}
    assert later["DAILY-PV-MORE"]["p_survives"] < fresh["DAILY-PV-MORE"]["p_survives"] / 2
    assert later["DAILY-PV-MORE"]["score"] < fresh["DAILY-PV-MORE"]["score"] / 2
    AL.remember(family=b["family"], mechanism=b["mechanism"], data=data, verdict="FAILED")
    assert next(i for i in AL.queue(rows)["ideas"] if i["id"] == "DAILY-PV-MORE")["status"].startswith("BLOCKED: DUPLICATE")
    grown = SF.matrix({"daily_prices": {"ok": 10, "instruments": 9, "first": "2016-01-01", "last": "2026-11-30"}})
    assert next(i for i in AL.queue(grown)["ideas"] if i["id"] == "DAILY-PV-MORE")["status"] == "READY"   # genuinely new evidence


@needs_private_evidence
def test_recorded_release_files_are_consistent():
    from data import sufficiency as SF
    from product import intelligence_scorecard as IS
    from research import allocator as AL
    view = SF.desk_view()
    assert view["available"] and len(view["matrix"]) == len(SF.CATALOGUE)
    q = AL.desk_view()
    assert q["available"] and q["experiments_remembered"] >= 20 and q["ideas"][0]["status"] == "READY"
    assert q["families"]["price_volume_daily"]["p_survives"] < 0.05
    s = IS.summary({"available": True, "forward": {"sessions_settled": 0}})
    assert s["replay"]["available"] and "HISTORICAL SIMULATION" in s["replay"]["evidence"]
    assert s["forward"]["sessions_settled"] == 0 and s["forward"]["net_expectancy"]["value"] is None
    assert set(s) >= {"forward", "replay", "synthetic", "history", "rule"}


def test_scorecard_history_is_one_row_a_day_and_survives(tmp_path):
    from product import intelligence_scorecard as IS
    p = tmp_path / "scorecard.jsonl"
    a = {"available": True, "state": "TRUST", "influence": 1.0, "forward": {"sessions_settled": 3, "r_per_slot": {"lane": {"n": 3, "mean": 0.02, "lower": -0.1, "upper": 0.14}},
                                                                           "lane_minus_equal_weight": {"n": 3, "mean": 0.01, "lower": -0.1, "upper": 0.1},
                                                                           "adaptive_minus_benchmark": {"n": 3, "mean": 0.03, "lower": -0.1, "upper": 0.2},
                                                                           "last": [{"arms": {"lane": 0.1}}, {"arms": {"lane": -0.3}}]}}
    assert IS.record("2026-12-18", adaptive=a, path=p)["recorded"] and not IS.record("2026-12-18", adaptive=a, path=p)["recorded"]
    assert IS.record("2026-12-21", adaptive=a, path=p)["recorded"]
    s = IS.summary(a, path=p)
    assert s["history_days"] == 2 and s["history"][0]["learning_contribution"] == 0.03 and s["forward"]["drawdown"]["value"] == pytest.approx(0.3 * 5 * 50_000)


# ------------------------------------------------------------------ book risk --
def test_sector_and_correlated_pair_concentration():
    from product import book_risk as BR
    held = [{"symbol": "AAA", "sector": "Banks", "qty": 1000, "entry_price": 1500.0, "approved_risk_pct": 1.0},
            {"symbol": "BBB", "sector": "Banks", "qty": 500, "entry_price": 1000.0, "risk_amount": 50_000.0}]
    card = {"symbol": "CCC", "sector": "Banks", "approved_quantity": 400, "entry": 1000.0, "approved_risk_pct": 0.5}
    assert BR.concentration_gate(card, held, capital=1e7)["ok"]                         # 24% of capital, 2.0% risk
    over_cap = BR.concentration_gate({**card, "approved_quantity": 600}, held, capital=1e7)
    assert not over_cap["ok"] and over_cap["reason_code"] == BR.SECTOR_CAP and "26.0% of capital" in over_cap["detail"]
    over_risk = BR.concentration_gate({**card, "approved_risk_pct": 0.6}, held, capital=1e7)
    assert not over_risk["ok"] and "open risk" in over_risk["detail"]
    other = {**card, "sector": "IT", "approved_risk_pct": 1.0}
    assert BR.concentration_gate(other, held, capital=1e7, correlations={"AAA|CCC": 0.59})["ok"]
    pair = BR.concentration_gate(other, held, capital=1e7, correlations={"AAA|CCC": 0.72})
    assert not pair["ok"] and pair["reason_code"] == BR.CORRELATION_CAP
    assert BR.concentration_gate({**other, "approved_risk_pct": 0.5}, held, capital=1e7, correlations={"AAA|CCC": 0.72})["ok"]   # 1.5% is the limit
    assert not BR.concentration_gate(card, held, capital=0)["ok"]                       # unknown capital fails closed
    view = BR.equity_concentration(held, capital=1e7)
    assert view["sectors"][0] == {"sector": "Banks", "names": 2, "capital_pct": 20.0, "risk_pct": 1.5, "headroom": "WITHIN LIMITS"}
    assert BR.equity_concentration([{"symbol": "X", "qty": 10, "entry_price": 10.0}], capital=1e7)["sectors"][0]["sector"] == BR.UNCLASSIFIED


def test_option_entries_count_at_full_underlying_value():
    from product import book_risk as BR
    assert BR.option_lots_allowed("NIFTY", level=25_000, lot_size=75, capital=1e7) == (1, "")          # 18.75 lakh a lot: one fits in 25%
    assert BR.option_lots_allowed("NIFTY", level=25_000, lot_size=25, capital=1e7) == (4, "")
    held = [{"underlying": "NIFTY", "strike": 25_000, "quantity": 75}]
    assert BR.option_lots_allowed("NIFTY", level=25_000, lot_size=75, capital=1e7, option_positions=held) == (0, "LIMIT_NOTIONAL_25PCT_PER_UNDERLYING")
    fut = [{"underlying": "BANKNIFTY", "notional": 2_400_000.0}]
    assert BR.option_lots_allowed("FINNIFTY", level=24_000, lot_size=65, capital=1e7, option_positions=held, futures_positions=fut) == \
        (0, "LIMIT_GROSS_FNO_NOTIONAL_50PCT")                                                          # 18.75 + 24 + 15.6 lakh > 50
    assert BR.option_lots_allowed("NIFTY", level=0, lot_size=75, capital=1e7) == (0, "FNO_NOTIONAL_UNKNOWN")


def test_greeks_match_black_scholes_and_only_warn():
    from datetime import date
    from product import book_risk as BR
    c = BR.bs_greeks("CE", spot=100, strike=100, days=365, iv_pct=20, rate=0.05)
    p = BR.bs_greeks("PE", spot=100, strike=100, days=365, iv_pct=20, rate=0.05)
    assert c["delta"] == pytest.approx(0.6368, abs=1e-4) and p["delta"] == pytest.approx(-0.3632, abs=1e-4)
    assert c["gamma"] == pytest.approx(0.018762, abs=1e-6) and c["vega"] == pytest.approx(0.37524, abs=1e-5)
    assert c["theta"] * 365 == pytest.approx(-6.4140, abs=1e-3) and p["theta"] * 365 == pytest.approx(-1.6579, abs=1e-3)
    assert BR.bs_greeks("CE", spot=100, strike=100, days=10, iv_pct=0) is None and BR.bs_greeks("FUT", spot=1, strike=1, days=1, iv_pct=10) is None
    pos = [{"trade_id": "t1", "option_symbol": "NIFTY26DEC25000CE", "underlying": "NIFTY", "option_type": "CE", "quantity": 75, "strike": 25_000.0,
            "expiry": "2026-12-24", "entry_underlying_spot": 24_900.0, "entry_iv_pct": 13.0, "opened_at": "2026-12-18T10:00:00+05:30"},
           {"trade_id": "t2", "option_symbol": "BANKNIFTY26DEC50000PE", "underlying": "BANKNIFTY", "option_type": "PE", "quantity": 30, "strike": 50_000.0,
            "expiry": "2026-12-19", "entry_underlying_spot": 50_100.0, "entry_iv_pct": 0.0}]
    g = BR.fno_greeks(pos, capital=1e7, as_of=date(2026, 12, 18), marks={"t1": {"spot": 25_050.0, "iv_pct": 12.5, "at": "2026-12-18T11:00:00+05:30"}})
    a, b = g["positions"]
    assert a["available"] and a["inputs"] == "LATEST QUOTE" and 0.5 < a["delta"] < 0.7 and a["theta_rupees_per_day"] < 0
    assert a["delta_rupees_per_1pct"] == pytest.approx(a["delta"] * 75 * 25_050 * 0.01, rel=1e-3)
    assert not b["available"] and any("unavailable" in w for w in g["warnings"])
    assert g["book"]["underlying_notional"] == 25_000 * 75 + 50_000 * 30 and g["book"]["underlying_notional_pct"] == 33.75
    assert "trigger no action" in g["text"] and BR.fno_greeks([], capital=1e7)["available"] is False


def test_desk_carries_book_risk():
    from product import daily_desk as DD
    risk = DD._book_risk({"open": [{"symbol": "AAA", "sector": "Banks", "qty": 100, "entry_price": 1000.0, "risk_amount": 5000.0}]}, 1e7)
    assert risk["equity"]["sectors"][0]["capital_pct"] == 1.0 and "options" in risk
    desk = DD.build_daily_desk(scan=None, capital=1e7, exploration_cap=8, book_risk=risk)
    assert desk["book_risk"]["equity"]["limits"]["sector_capital_pct"] == 25.0
