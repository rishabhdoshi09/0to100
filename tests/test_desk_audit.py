"""Read-only desk audit on fixture runtimes (no network, no broker)."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from scripts import desk_audit as A

IST = timezone(timedelta(hours=5, minutes=30))
DAY = "2026-12-15"


def _epoch(hh, mm):
    return datetime(2026, 12, 15, hh, mm, tzinfo=IST).timestamp()


def _jobs_db(logs, rows):
    path = logs / "autonomy" / "jobs.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE jobs (job_id TEXT, job_type TEXT, scheduled_for REAL, status TEXT, "
                 "idempotency_key TEXT, result_summary TEXT, error_code TEXT, error_message TEXT, "
                 "started_at REAL, finished_at REAL)")
    for i, r in enumerate(rows):
        seconds = r[6] if len(r) > 6 else 60.0
        conn.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (f"j{i}", r[0], r[1], r[2], r[3], r[4], r[5] if len(r) > 5 else None, None,
                      r[1], r[1] + seconds))
    conn.commit()
    conn.close()


def _fo_db(logs, *, open_rows=(), closed=()):
    path = logs / "product" / "fo_paper.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE fo_open_positions (trade_id TEXT, option_symbol TEXT, underlying TEXT, "
                 "payload_json TEXT, updated_at TEXT)")
    conn.execute("CREATE TABLE fo_closed_trades (trade_id TEXT, option_symbol TEXT, underlying TEXT, "
                 "context_key TEXT, evidence_lane TEXT, settled_at TEXT, production_evidence_eligible INTEGER, "
                 "net_pnl REAL, payload_json TEXT, created_at TEXT)")
    for p in open_rows:
        conn.execute("INSERT INTO fo_open_positions VALUES (?,?,?,?,?)",
                     (p["trade_id"], p["option_symbol"], p["underlying"], json.dumps(p), ""))
    for t in closed:
        conn.execute("INSERT INTO fo_closed_trades VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (t["trade_id"], t["option_symbol"], t["underlying"], "", "FORWARD_PAPER",
                      t["settled_at"], 0, t["net_pnl"], json.dumps(t), ""))
    conn.commit()
    conn.close()


def _card(sym, tier, score, **kw):
    return {"symbol": sym, "reco_tier": tier, "score": score, "entry_state": kw.pop("entry_state", "ready"),
            "edge_gated": kw.pop("edge_gated", False), "edge_r": kw.pop("edge_r", None),
            "edge_lower_r": kw.pop("edge_lower_r", None), **kw}


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


@pytest.fixture
def desk(tmp_path):
    """A desk where F&O holds the account and only management passes ran."""
    logs = tmp_path / "logs"
    _jobs_db(logs, [
        ("market_scan", _epoch(9, 31), "SUCCEEDED", "snapshot_slot_scan:s1:2026-12-15:0930", "scan ok"),
        ("paper_cycle", _epoch(9, 33), "SUCCEEDED", "snapshot_manage:s1:2026-12-15:0930",
         "paper cycle: BLOCKED_SAFETY · taken=0 rejected=3 wait=0 · reasons SIMULATION_APPROVAL_REQUIRED=3"),
        ("paper_cycle", _epoch(9, 48), "PERMANENT_FAILED", "snapshot_manage:s1:2026-12-15:0945", "x",
         "PAPER_CYCLE_UPSTREAM_UNSAFE", 1072.0),
        ("paper_cycle", datetime(2026, 12, 14, 10, 0, tzinfo=IST).timestamp(), "SUCCEEDED",
         "snapshot_slot_paper:s0:2026-12-14:1000", "yesterday · reasons LOW_QUALITY_SETUP=9"),
    ])
    _write(logs / "product" / "decision_simulation_gate.json", {"approved": False, "startup_id": "boot-1"})
    _write(logs / "product" / "latest_momentum_scan.json", {"scanned_at": "2026-12-15T09:31:00"})
    _write(logs / "product" / "latest_recommendations.json", {
        "schema_version": 4, "scan_scanned_at": "2026-12-15T09:31:00",
        "categories": [
            {"id": "breakouts", "cards": [_card("AAA", "good_setup", 70.0),
                                          _card("BBB", "watch", 90.0, edge_gated=True, edge_r=0.02,
                                                edge_lower_r=-0.04)]},
            {"id": "momentum", "cards": [_card("AAA", "watch", 10.0), _card("CCC", "high_conviction", 60.0,
                                                                             edge_gated=True)]},
        ]})
    cf = logs / "product" / "counterfactuals.jsonl"
    cf.write_text("\n".join([
        json.dumps({"symbol": "AAA", "as_of": DAY, "decision": "BLOCK", "reason_code": "MAX_PORTFOLIO_RISK",
                    "recorded_at": "2026-12-15T04:10:00+00:00",
                    "evidence": {"detail": "combined open risk over the 5% ceiling", "group": "REJECTED"}}),
        "{torn",
        json.dumps({"symbol": "BBB", "as_of": "2026-12-14", "decision": "WATCH",
                    "reason_code": "LOW_QUALITY_SETUP", "recorded_at": "2026-12-14T04:10:00+00:00"}),
    ]) + "\n")
    _write(logs / "intelligence" / "intel_book.json", {
        "capital": 10_000_000, "realized_pnl": 0.0, "equity_curve": [], "open": [],
        "closed": [{"symbol": "OLD", "pnl": 1200.0, "exit_date": "2026-12-10", "entry_date": "2026-12-01"}]})
    fno_open = [{"trade_id": f"t{i}", "option_symbol": f"U{i}26DEC100CE", "underlying": f"U{i}",
                 "quantity": 1000, "entry_price": 98.0, "stop_price": 70.0,
                 "premium_loss_exposure": 99_000.0, "opened_at": f"{DAY}T09:40:00+05:30"} for i in range(5)]
    _fo_db(logs, open_rows=fno_open, closed=[{
        "trade_id": "d1", "option_symbol": "DELHIVERY26DEC460CE", "underlying": "DELHIVERY",
        "option_type": "CE", "quantity": 1500, "entry_price": 30.0, "stop_price": 21.0,
        "target_price": 48.0, "exit_price": 11.4, "exit_reason": "GAP_THROUGH_STOP",
        "gross_pnl": -27_900.0, "costs": 660.26, "net_pnl": -28_560.26, "settled_at": "2026-12-15T09:20:00+05:30",
        "opened_at": "2026-12-12T10:05:00+05:30", "entry_iv_percentile": 81.0}])
    return logs


def test_names_the_blocking_layers_with_their_sources(desk):
    a = A.compose(desk, DAY, capital=10_000_000)
    codes = [f["code"] for f in a["equity"]["findings"]]
    assert "SIMULATION_APPROVAL_REQUIRED" in codes          # only management passes
    assert "PAPER_CYCLE_UPSTREAM_UNSAFE" in codes
    assert "SIMULATION_NOT_APPROVED" in codes
    assert "MAX_POSITIONS" in codes and "MAX_PORTFOLIO_RISK" in codes
    jobs = a["equity"]["paper_cycle_jobs"]
    assert jobs["paper_cycle_jobs"] == 2                     # yesterday's job is not today's
    assert jobs["entry_passes"] == 0 and jobs["management_only_passes"] == 2
    assert jobs["reason_counts_from_summaries"] == {"SIMULATION_APPROVAL_REQUIRED": 3}
    assert jobs["paper_cycle_seconds"] == {"max": 1072.0, "median": 1072.0, "over_900s": 1}
    assert "PAPER_CYCLE_OVERRUN" in codes
    assert all(f["source"] for f in a["equity"]["findings"])


def test_account_capacity_counts_fno_full_premium_and_slots(desk):
    cap = A.compose(desk, DAY, capital=10_000_000)["equity"]["account_capacity"]
    assert cap["slots_used"]["FNO"] == 5 and cap["slots_free_for_equity"] == 0
    assert cap["open_risk_rupees"]["FNO"] == 5 * 99_000.0   # max(qty × entry, exposure) per position
    assert cap["risk_free_rupees"] == 500_000.0 - 495_000.0


def test_validated_and_experimental_are_listed_apart_with_recorded_reasons(desk):
    eq = A.compose(desk, DAY, capital=10_000_000)["equity"]
    assert [r["symbol"] for r in eq["top_validated"]] == ["AAA"]
    assert eq["top_validated"][0]["reco_tier"] == "good_setup"   # best card per symbol
    assert eq["top_validated"][0]["recorded"]["reason_code"] == "MAX_PORTFOLIO_RISK"
    assert [r["symbol"] for r in eq["top_experimental"]] == ["CCC", "BBB"]
    # BBB's only decision is from another session: never shown as today's.
    assert eq["top_experimental"][1]["recorded"] == {"decision": "NO_DECISION_RECORDED_THIS_SESSION"}
    assert eq["frozen_decisions_note"] == "1 unreadable line(s) skipped"


def test_fo_trade_audit_reports_recorded_fields_and_named_derivations(desk):
    fo = A.compose(desk, DAY, fo_symbol="DELHIVERY26DEC460CE", capital=10_000_000)["fo_trade"]
    assert fo["status"] == "OK"
    t = fo["closed"][0]
    assert t["recorded"]["net_pnl"] == -28_560.26 and t["recorded"]["exit_reason"] == "GAP_THROUGH_STOP"
    d = t["derived"]
    assert d["planned_stop_risk_rupees"] == 13_500.0
    assert d["premium_paid_rupees"] == 45_000.0
    assert d["fill_past_stop_rupees"] == pytest.approx(1500 * 9.6)
    assert d["loss_vs_planned_risk_x"] == pytest.approx(28_560.26 / 13_500.0, abs=0.01)
    assert d["net_pnl_pct_of_capital"] == pytest.approx(-0.286, abs=0.001)
    assert set(d) <= set(t["derived_formulas"])             # every derived number names its formula
    assert A.compose(desk, DAY, fo_symbol="NOPE")["fo_trade"]["status"] == "NOT_FOUND"


def test_scorecards_are_separate_per_book(desk):
    sc = A.compose(desk, DAY, capital=10_000_000)["scorecards"]
    assert sc["equity"]["session"] == {"trades": 0} and sc["equity"]["all_time"]["net_pnl"] == 1200.0
    assert sc["fno"]["session"]["trades"] == 1 and sc["fno"]["session"]["net_pnl"] == -28_560.26
    assert sc["fno"]["session"]["costs"] == 660.26 and sc["fno"]["open_now"] == 5
    assert sc["fno_new_entries"].startswith("ALLOWED")


def test_missing_sources_are_unavailable_never_filled(tmp_path):
    logs = tmp_path / "empty"
    logs.mkdir()
    a = A.compose(logs, DAY, fo_symbol="X", capital=None)
    eq = a["equity"]
    assert eq["paper_cycle_jobs"]["status"] == A.UNAVAILABLE
    assert eq["recommendations"]["status"] == A.UNAVAILABLE
    assert eq["equity_paper_entries_this_session"]["status"] == A.UNAVAILABLE
    assert a["fo_trade"]["status"] == A.UNAVAILABLE
    assert a["scorecards"]["equity"]["status"] == A.UNAVAILABLE
    assert a["scorecards"]["fno"]["status"] == A.UNAVAILABLE
    assert eq["top_validated"] == [] and eq["top_experimental"] == []
    assert sorted(p.name for p in logs.rglob("*")) == []      # nothing created


def test_corrupt_database_is_unavailable(desk):
    (desk / "autonomy" / "jobs.db").write_bytes(b"not a database" * 50)
    jobs = A.compose(desk, DAY)["equity"]["paper_cycle_jobs"]
    assert jobs["status"] == A.UNAVAILABLE and "could not be read" in jobs["reason"]


def test_reads_never_change_the_logs_tree(desk, tmp_path):
    before = {p: p.read_bytes() for p in desk.rglob("*") if p.is_file()}
    A.main(["--logs-dir", str(desk), "--session", DAY, "--fo-symbol", "DELHIVERY26DEC460CE",
            "--capital", "10000000", "--json", str(tmp_path / "a.json"), "--md", str(tmp_path / "a.md")])
    after = {p: p.read_bytes() for p in desk.rglob("*") if p.is_file()}
    assert before == after
    md = (tmp_path / "a.md").read_text()
    assert "DELHIVERY26DEC460CE" in md and "Top experimental candidates" in md
    with pytest.raises(SystemExit):
        A.main(["--logs-dir", str(desk), "--json", str(desk / "out.json")])
    assert not (desk / "out.json").exists()


def test_reports_a_suspension_and_an_unreadable_switch(desk):
    path = desk / "product" / "fo_entry_suspension.json"
    from product import fo_entry_suspension as S
    S.suspend("F&O audit pending", path=path)
    assert A.compose(desk, DAY)["scorecards"]["fno_new_entries"].startswith("SUSPENDED (file")
    path.write_text("{torn")
    assert A.compose(desk, DAY)["scorecards"]["fno_new_entries"].startswith("SUSPENDED (unreadable")
