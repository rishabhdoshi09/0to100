"""Forward delivery collection (18 Dec 2026): correct session only, finality check, write-once, fail closed."""
import json
from datetime import datetime

import pytest

from research.sources import dalalos_delivery_forward as F

HOL = {"2026-12-25", "2026-01-26"}


def _freeze(tmp_path, n=45):
    d = tmp_path / "freezes"; d.mkdir()
    rows = [{"symbol": f"S{i:03d}", "eligible": True, "features": {"turnover_med_20_lacs": 1000 - i}} for i in range(n)]
    rows.append({"symbol": "ILLQ", "eligible": False, "features": {"turnover_med_20_lacs": 99999}})
    (d / "2026-12-17.json").write_text(json.dumps({"rows": rows}))
    return d


class Fake:
    def __init__(self, as_of="2026-12-17", hist_pct=None, null_for=()):
        self.as_of, self.hist_pct, self.null_for, self.calls, self._spent = as_of, hist_pct, set(null_for), [], 0
    def get(self, path, params, worst_case):
        self.calls.append(path); self._spent += worst_case
        if path == "/quotes":
            rows = [{"query": s, "as_of": self.as_of, "quote": {"nse_symbol": s, "deliv_pct": None if s in self.null_for else 40.0}}
                    for s in params["symbols"].split(",")]
            return 200, {"data": rows}, {}
        pct = 40.0 if self.hist_pct is None else self.hist_pct
        return 200, {"data": {"results": [{"trade_date": params["from"], "series": "EQ", "deliv_pct": pct}]}}, {}
    def spent(self):
        return self._spent


NOW = datetime(2026, 12, 18, 8, 0, tzinfo=F.IST)


def test_target_session_respects_close_weekends_holidays_and_missing_years():
    assert F.target_session(NOW, HOL) == "2026-12-17"
    assert F.target_session(datetime(2026, 12, 18, 19, 0, tzinfo=F.IST), HOL) == "2026-12-18"
    assert F.target_session(datetime(2026, 12, 26, 9, 0, tzinfo=F.IST), HOL) == "2026-12-24"   # 25th holiday
    with pytest.raises(RuntimeError, match="fails closed"):
        F.target_session(datetime(2027, 1, 5, 9, 0, tzinfo=F.IST), HOL)


def test_a_published_session_is_accepted_once_and_verified(tmp_path):
    fz = _freeze(tmp_path); c = Fake()
    r = F.collect(c, tmp_path / "root", now=NOW, hol=HOL, freezes=fz)
    assert r["status"] == "ACCEPTED" and r["accepted"] == 45 and r["verify"]["ok"]
    assert c.calls.count("/quotes") == 3 and sum(p.startswith("/security-history") for p in c.calls) == 1
    sel = json.loads((tmp_path / "root/universe/2026Q4.json").read_text())
    assert "ILLQ" not in sel["symbols"] and sel["symbols"][0] == "S000"
    again = F.collect(c, tmp_path / "root", now=NOW, hol=HOL, freezes=fz)
    assert again["status"] == "ALREADY_COLLECTED" and len(c.calls) == 4


def test_an_earlier_as_of_means_not_published_and_nothing_is_stored(tmp_path):
    fz = _freeze(tmp_path); c = Fake(as_of="2026-12-16")
    r = F.collect(c, tmp_path / "root", now=NOW, hol=HOL, freezes=fz)
    assert r["status"] == "NOT_PUBLISHED" and c.calls == ["/quotes"]
    assert not (tmp_path / "root/sessions/2026-12-17.json").exists()


def test_a_finality_mismatch_rejects_the_session(tmp_path):
    fz = _freeze(tmp_path); c = Fake(hist_pct=41.5)
    r = F.collect(c, tmp_path / "root", now=NOW, hol=HOL, freezes=fz)
    assert r["status"] == "FINALITY_UNVERIFIED" and not (tmp_path / "root/sessions/2026-12-17.json").exists()


def test_null_deliveries_are_missing_never_imputed(tmp_path):
    fz = _freeze(tmp_path); c = Fake(null_for={"S003"})
    F.collect(c, tmp_path / "root", now=NOW, hol=HOL, freezes=fz)
    s = json.loads((tmp_path / "root/sessions/2026-12-17.json").read_text())
    assert "S003" not in s["rows"] and "S003" in s["missing"]


def test_the_session_guard_stops_repeated_attempts(tmp_path):
    fz = _freeze(tmp_path)
    root = tmp_path / "root"; root.mkdir()
    (root / "state.json").write_text(json.dumps({"2026-12-17": {"credits": 30, "attempts": 5}}))
    r = F.collect(Fake(), root, now=NOW, hol=HOL, freezes=fz)
    assert r["status"] == "SESSION_GUARD"
