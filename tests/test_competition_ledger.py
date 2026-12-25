"""research.competition.ledger: freeze once, prospective only before the entry open, tamper-evident, settle from bars."""
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from research.competition import ledger as L


def test_freeze_is_once_prospective_and_tamper_evident(tmp_path):
    early = datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc)
    b = L.freeze("r1", "analyst", cutoff_session="2026-12-24", entry_session="2026-12-28",
                 picks=[{"symbol": "AAA", "rationale": "x"}], root=tmp_path, now=early)
    assert b["evidence_class"] == "PROSPECTIVE" and L.verify("r1", "analyst", tmp_path)
    with pytest.raises(ValueError):
        L.freeze("r1", "analyst", cutoff_session="2026-12-24", entry_session="2026-12-28", picks=[], root=tmp_path)
    late = datetime(2026, 12, 28, 4, 0, tzinfo=timezone.utc)                # 09:30 IST: after the open
    c = L.freeze("r1", "late", cutoff_session="2026-12-24", entry_session="2026-12-28", picks=[], root=tmp_path, now=late)
    assert c["evidence_class"] == "RETROSPECTIVE"
    p = tmp_path / "r1" / "analyst.json"
    body = json.loads(p.read_text())
    body["picks"][0]["symbol"] = "BBB"
    p.write_text(json.dumps(body))
    assert not L.verify("r1", "analyst", tmp_path)


def test_settle_uses_next_open_to_close_of_session_h_and_cash(tmp_path):
    days = [f"2026-12-{d:02d}" for d in (28, 29, 30, 31)] + [f"2027-01-{d:02d}" for d in (1, 4, 5, 6, 7, 8)]
    f = pd.DataFrame({"open": [100.0] * 10, "close": [100.0] * 9 + [110.0]}, index=days)
    early = datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc)
    L.freeze("r2", "a", cutoff_session="2026-12-24", entry_session="2026-12-28", picks=[{"symbol": "AAA"}],
             root=tmp_path, now=early)
    L.freeze("r2", "cash", cutoff_session="2026-12-24", entry_session="2026-12-28", picks=[], root=tmp_path, now=early)
    out = L.settle("r2", lambda s: f, days, root=tmp_path)
    assert out["a"]["net_return"] == pytest.approx(0.10 - 0.00456) and out["cash"]["net_return"] == 0.0
    assert L.settle("r2", lambda s: f, days[:5], root=tmp_path)["a"]["status"] == "PENDING"


def test_cutoff_must_precede_entry_and_picks_are_bounded(tmp_path):
    with pytest.raises(ValueError):
        L.freeze("r3", "a", cutoff_session="2026-12-28", entry_session="2026-12-28", picks=[], root=tmp_path)
    with pytest.raises(ValueError):
        L.freeze("r3", "a", cutoff_session="2026-12-24", entry_session="2026-12-28",
                 picks=[{"symbol": f"S{i}"} for i in range(6)], root=tmp_path)
