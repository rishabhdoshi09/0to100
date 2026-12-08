"""Review relay 7 Dec: rejection-analysis independence diagnostics (synthetic ledger only)."""
import json

from research.rejection_independence import analyse, clusters, settled


def _row(sym, day, reason, R, spec="sim:h10:be2:gap"):
    return json.dumps({"symbol": sym, "as_of": day, "reason_code": reason, "counterfactual_R": R, "eval_spec": spec})


def test_only_rulebook_priced_settled_rows_are_used():
    lines = [_row("A", "2026-11-02", "X", -0.5), _row("A", "2026-11-02", "X", None),
             _row("B", "2026-11-02", "X", 0.2, spec="legacy5d"), "", "not json"]
    rows = settled(lines)
    assert len(rows) == 1 and rows[0]["symbol"] == "A"


def test_overlapping_windows_chain_per_symbol():
    rows = [{"symbol": "A", "day": d, "reason": "X", "R": 0.0} for d in ("2026-11-02", "2026-11-05", "2026-11-30")]
    rows.append({"symbol": "B", "day": "2026-11-02", "reason": "X", "R": 0.0})
    ids = clusters(rows, h=10)
    assert ids[0] == ids[1] != ids[2] and ids[3] not in (ids[0], ids[2])


def test_units_and_duplicates_across_reasons():
    lines = [_row("A", "2026-11-02", "X", -1.0), _row("A", "2026-11-02", "Y", -1.0),
             _row("A", "2026-11-02", "X", -1.0), _row("B", "2026-11-03", "X", 1.0)]
    rep = analyse(settled(lines))
    assert rep["settled_rows"] == 4
    assert rep["units"]["symbol_reason_day"] == 3 and rep["units"]["symbol_day"] == 2
    assert rep["reasons_per_symbol_day"] == {"1": 1, "2": 1}
    assert rep["mean_R"]["one_per_symbol_day"]["n"] == 2
