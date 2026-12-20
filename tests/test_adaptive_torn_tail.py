"""A power cut mid-append must not block the adaptive forward evidence for good (20 Dec 2026)."""
from __future__ import annotations

import json

from product.adaptive import service as SV


def _row(i):
    return {"session": f"d{i}", "arms": {"lead": 0.1, "benchmark": 0.0, "adaptive": 0.0, "lane": 0.0, "equal_weight": 0.0}}


def test_torn_final_fragment_is_ignored_then_quarantined_and_the_cohort_reappends_whole(tmp_path):
    ledger = tmp_path / "forward.jsonl"
    ledger.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(3)) + json.dumps(_row(3))[:17])
    svc = SV.Service(tmp_path)
    assert svc.forward()["sessions_settled"] == 3                     # the uncommitted fragment is not a row
    SV._append(ledger, _row(3))                                       # the unsettled cohort re-appends whole
    text = ledger.read_text()
    assert text.endswith("\n") and len(text.splitlines()) == 4
    assert svc.forward()["sessions_settled"] == 4
    assert (tmp_path / "forward.jsonl.torn").read_text().startswith('{"session": "d3"')


def test_a_damaged_row_in_the_middle_still_withholds_statistics(tmp_path):
    ledger = tmp_path / "forward.jsonl"
    ledger.write_text(json.dumps(_row(0)) + "\n{not json}\n" + json.dumps(_row(1)) + "\n")
    out = SV.Service(tmp_path).forward()
    assert out["available"] is False and out["error"] == "INVALID_FORWARD_ROW"


def test_without_the_repair_the_next_append_would_merge_into_the_fragment(tmp_path):
    ledger = tmp_path / "forward.jsonl"
    ledger.write_text(json.dumps(_row(0)) + "\n" + json.dumps(_row(1))[:10])
    with ledger.open("a") as fh:                                       # the old _append: no tail repair
        fh.write(json.dumps(_row(1)) + "\n")
    assert SV.Service(tmp_path).forward()["error"] == "INVALID_FORWARD_ROW"   # the defect this fix removes
