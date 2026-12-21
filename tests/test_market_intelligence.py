"""Market intelligence from settled counterfactuals: filters judged on independent, session-clustered evidence."""
from __future__ import annotations

from product import market_intelligence as MI


def _row(day, sym, r, *, reason="LOW_QUALITY_SETUP", cycle="c1", spec="sim:h10:be2:gap", prov="REAL_FORWARD_MARKET", state="watch"):
    return {"decision_id": f"{day}|{sym}|REJECTED|{reason}|{cycle}", "symbol": sym, "group": "REJECTED", "reason_code": reason,
            "market_timestamp": day, "provenance": prov, "entry_state": state,
            "later_outcome": {"eval_spec": spec, "counterfactual_R": r}}


def test_cycle_copies_count_once_and_simulated_or_legacy_rows_never():
    rows = [_row("2026-12-01", "A", 1.0, cycle=f"c{i}") for i in range(10)]            # ten cycle copies, one decision
    rows += [_row("2026-12-01", "B", -1.0, prov="BACKTEST"), _row("2026-12-01", "C", 5.0, spec=None)]
    s = MI.settled_decisions(rows)
    assert [r["symbol"] for r in s] == ["A"]


def test_a_filter_that_rejected_losers_helped_and_one_that_rejected_winners_hurt():
    rows = []
    for d in range(8):
        day = f"2026-12-{d + 1:02d}"
        rows += [_row(day, f"L{d}{i}", -0.5 - 0.01 * i, reason="LOW_QUALITY_SETUP") for i in range(5)]
        rows += [_row(day, f"W{d}{i}", 0.6 + 0.01 * i, reason="ENTRY_TOO_EXTENDED") for i in range(5)]
    att = MI.filter_attribution(rows)
    assert att["LOW_QUALITY_SETUP"]["verdict"] == "FILTER_HELPED" and att["LOW_QUALITY_SETUP"]["sessions"] == 8
    assert att["ENTRY_TOO_EXTENDED"]["verdict"] == "FILTER_HURT"
    cls = MI.filter_attribution(rows, by="restriction_class")
    assert set(cls) == {"UNPROVEN_PREFERENCE", "LIQUIDITY_EXECUTION"}


def test_thin_evidence_makes_no_claim_and_the_latest_session_lists_winners_and_losers():
    rows = [_row("2026-12-01", f"S{i}", (-1) ** i * (i + 1) / 10) for i in range(12)]
    rep = MI.report(rows)
    assert rep["all_rejections"]["verdict"] == "INSUFFICIENT_EVIDENCE" and rep["all_rejections"]["sessions"] == 1
    latest = rep["latest_session"]
    assert latest["session"] == "2026-12-01" and latest["missed_winners"][0]["counterfactual_R"] == 1.1
    assert latest["avoided_losses"][0]["counterfactual_R"] == -1.2 and rep["evidence"].startswith("COUNTERFACTUAL")


def test_the_brief_answers_every_question_with_an_evidence_class_and_never_guesses():
    from product import intelligence_brief as IB
    rows = []
    for d in range(6):
        day = f"2026-12-{d + 1:02d}"
        rows += [_row(day, f"L{d}{i}", -0.4 - 0.01 * i) for i in range(6)] + [_row(day, f"W{d}", 0.9)]
    brief = IB.build(market=MI.report(rows), closed_trades=[{"symbol": "RPEL", "pnl": 317.46, "realized_R": 0.83}])
    ids = [q["id"] for q in brief["questions"]]
    assert ids == [k for k, _ in IB.QUESTIONS] and len(ids) == 14
    by = {q["id"]: q for q in brief["questions"]}
    assert all(q["evidence"] for q in brief["questions"])
    assert by["filters"]["available"] and "LOW_QUALITY_SETUP: FILTER_HELPED" in by["filters"]["answer"]
    assert by["missed_winners"]["available"] and "W5 +0.90R" in by["missed_winners"]["answer"]
    assert by["economics"]["evidence"] == "OBSERVED" and "fewer than 30" in by["economics"]["answer"]
    assert not by["predictions_correct"]["available"] and by["predictions_correct"]["answer"].startswith(IB.NOT_YET)
    assert not by["research_next"]["available"]


def test_report_cached_recomputes_only_when_the_ledger_changes(tmp_path, monkeypatch):
    import json
    from product import forward_evidence as FE
    path = tmp_path / "fe.jsonl"
    path.write_text(json.dumps(_row("2026-12-01", "A", 0.5)) + "\n")
    monkeypatch.setenv("QT_FORWARD_LEDGER", str(path))
    MI._CACHE.clear()
    calls = []
    real = MI.report
    monkeypatch.setattr(MI, "report", lambda rows=None: (calls.append(1), real(rows))[1])
    MI.report_cached()
    MI.report_cached()
    assert len(calls) == 1
    with path.open("a") as fh:
        fh.write(json.dumps(_row("2026-12-02", "B", -0.5)) + "\n")
    assert MI.report_cached()["all_rejections"]["sessions"] == 2 and len(calls) == 2
    _ = FE
