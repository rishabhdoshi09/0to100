"""Spec v5: prospective experimental lanes for the four native-discovery leads.

Pins: the frozen definitions are exactly the discovery primitives; delivery is DATA_UNAVAILABLE on the permitted
Upstox series; registration precedes every outcome; books, avoid sets and the momentum overlay; comparisons
against plain 12-1 momentum, the beta-matched basket and the equal-weight basket at 45.6 bp; decisions only at
the registered checkpoints; the daily report is labelled interim; learning records verdicts only. The input
frames are injected; the live-store path is the collector's own pipeline (as in v4).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.native_discovery import engine as ENG
from research.native_discovery import primitives as PR
from research.prospective import shadow_research as v3
from research.prospective import shadow_research_v4 as v4
from research.prospective import shadow_research_v5 as V
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze, _outcome

N = 40
ISINS = [f"INE{i:03d}A01011" for i in range(N)]
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(V, "code_sha256", lambda: "5" * 64)


def _wide(seed: int = 0, rows: int = 80) -> dict:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-08-01", periods=rows)
    ret = pd.DataFrame(rng.normal(0, 0.02, (rows, N)), index=idx, columns=ISINS)
    ret.iloc[-21:, :8] += rng.uniform(0.03, 0.08, (21, 8)) * (rng.random((21, 8)) < 0.2)   # lottery-like names
    gap = pd.DataFrame(rng.normal(0, 0.005, (rows, N)), index=idx, columns=ISINS)
    return {"ret": ret, "gap_ret": gap, "intraday": ret - gap}


def _sessions(n=700):
    return [str(d.date()) for d in pd.bdate_range("2026-12-15", periods=n)]


# ── the frozen spec ──────────────────────────────────────────────────────────────────────────────

def test_the_lanes_are_exactly_the_discovery_primitives_frozen():
    lanes = V.SPEC["lanes"]
    assert {l["primitive"] for l in lanes.values()} == {"max5_of_21", "overnight_mean_21", "delivery_z_60",
                                                         "reversal_5"}
    for lane in lanes.values():
        assert lane["definition_hash"] == ENG._definition_hash(PR.BY_NAME[lane["primitive"]])
        assert lane["mechanism"] == PR.BY_NAME[lane["primitive"]].mechanism
    assert hashlib.sha256((REPO / "research/native_discovery/primitives.py").read_bytes()).hexdigest() == \
        V.SPEC["primitives_sha256"]
    # directions follow the discovery signs: negative IC -> AVOID with score = -value
    assert {k: (l["direction"], l["role"]) for k, l in lanes.items()} == {
        "N1_max_avoid": (-1, "AVOID"), "N2_overnight_avoid": (-1, "AVOID"),
        "N3_delivery_long": (1, "LONG"), "N4_reversal_long": (1, "LONG")}


def test_v5_is_its_own_ledger_with_no_authority():
    assert len({V.SPEC["schema"], v3.SPEC["schema"], v4.SPEC["schema"]}) == 3
    assert V.SPEC["first_session"] > "2026-12-14"                 # after the freeze date: no outcome can exist
    assert V.SPEC["checkpoints"] == [12, 24, 36, 48] and V.SPEC["look_alpha_two_sided"] == 0.025
    assert V.SPEC["round_trip_cost"] == v3.SPEC["round_trip_cost"] == 0.00456
    assert "never creates a BUY" in V.SPEC["authority"]
    from research.prospective import code_identity as ci
    closure = ci.closure(V.ENTRY)
    assert "research/native_discovery/primitives.py" in closure and "research/prospective/shadow_research_v5.py" in closure
    # the shared research stack's static closure already reaches execution/ and product/ (v4's does too);
    # v5 itself adds only the native-discovery modules it reads, nothing that can act
    added = set(closure) - set(ci.closure(v4.ENTRY))
    assert added == {"research/native_discovery/__init__.py", "research/native_discovery/catalogue.py",
                     "research/native_discovery/learning.py", "research/native_discovery/primitives.py",
                     "research/prospective/shadow_research_v5.py"}
    src = (REPO / "research/prospective/shadow_research_v5.py").read_text()
    assert "execution" not in src.split('"""', 2)[2] and "place_order" not in src


# ── prediction ───────────────────────────────────────────────────────────────────────────────────

def test_run_predicts_books_avoid_sets_overlay_and_delivery_unavailable(tmp_path, monkeypatch):
    wide = _wide()
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: wide)
    c = _collector(tmp_path)
    _freeze(c, "2026-12-15")
    rep = V.run(c, tmp_path / "v5", now=EVENING("2026-12-15"))
    assert rep["written"] == ["2026-12-15"]
    assert rep["statuses"]["2026-12-15"] == {"N1_max_avoid": "PREDICTED", "N2_overnight_avoid": "PREDICTED",
                                             "N3_delivery_long": "DATA_UNAVAILABLE", "N4_reversal_long": "PREDICTED"}
    p = json.loads((tmp_path / "v5" / "predictions" / "2026-12-15.json").read_text())
    max5 = PR.compute("max5_of_21", wide).iloc[-1]
    n1 = p["lanes"]["N1_max_avoid"]
    assert sorted(n1["book"]) == sorted(max5.sort_values().index[:5])          # lowest MAX = best signed score
    assert set(n1["avoided"]) == set(max5.index[max5 >= max5.quantile(0.8)])   # worst quintile of -MAX
    assert not set(n1["overlay_book"]) & set(n1["avoided"]) and len(n1["overlay_book"]) == 5
    assert p["baseline_book_B1"] == sorted(ISINS[-5:])                        # fixture: mom_12_1 = index
    spec = json.loads((tmp_path / "v5" / "SPEC.json").read_text())
    assert spec["spec_sha256"] == V.spec_sha256() and spec["first_prediction"] == "2026-12-15"
    assert V.run(c, tmp_path / "v5", now=EVENING("2026-12-15"))["already"] == ["2026-12-15"]


def test_nothing_before_first_session_and_no_registration_after_an_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: _wide())
    c = _collector(tmp_path)
    _freeze(c, "2026-12-14")
    assert V.run(c, tmp_path / "a", now=EVENING("2026-12-14"))["before_spec"] == ["2026-12-14"]
    _freeze(c, "2026-12-15")
    _outcome(c, "2026-12-15", 1, ["2026-12-16"], {i: 0.0 for i in ISINS})
    with pytest.raises(ValueError, match="registration refused"):
        V.run(c, tmp_path / "b", now=EVENING("2026-12-15"))
    assert not (tmp_path / "b" / "SPEC.json").exists()


def test_thin_coverage_predicts_nothing_never_imputes(tmp_path, monkeypatch):
    wide = _wide()
    for k in wide:
        wide[k].iloc[:, : N - 4] = np.nan
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: wide)
    c = _collector(tmp_path)
    _freeze(c, "2026-12-15")
    st = V.run(c, tmp_path / "v5", now=EVENING("2026-12-15"))["statuses"]["2026-12-15"]
    assert st["N1_max_avoid"] == st["N4_reversal_long"] == "FEATURES_UNAVAILABLE"


# ── evaluation ───────────────────────────────────────────────────────────────────────────────────

def _book_run(tmp_path, monkeypatch, k=6, outcome=None):
    wide = _wide()
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: wide)
    c = _collector(tmp_path)
    ss = _sessions()
    starts = ss[0: 11 * k: 11]
    max5 = PR.compute("max5_of_21", wide).iloc[-1]
    for d in starts:
        _freeze(c, d)
        V.run(c, tmp_path / "v5", now=EVENING(d))
    for d in starts:
        i = ss.index(d)
        ex = outcome(max5) if outcome else {isin: 0.0 for isin in ISINS}
        _outcome(c, d, 10, ss[i + 1:i + 11], ex)
        _outcome(c, d, 1, ss[i + 1:i + 2], ex)
    return c, starts


def test_evaluate_measures_every_comparison_on_non_overlapping_formations(tmp_path, monkeypatch):
    # high-MAX names do badly: the avoid signal carries information
    c, starts = _book_run(tmp_path, monkeypatch, outcome=lambda m: {i: float(-m[i]) for i in ISINS})
    ev = V.evaluate(c, tmp_path / "v5")["lanes"]
    n1 = ev["N1_max_avoid"]
    assert len(n1["formations"]) == len(starts) and n1["status"] == "COLLECTING"
    f = n1["formations"][0]
    assert f["rank_ic"] > 0.9 and f["fills"] == {"filled": 5, "no_entry": 0, "book": 5}
    assert f["book_net"] == pytest.approx(f["book_gross"] - 0.00456)
    assert f["vs_b1_net"] == pytest.approx(f["book_gross"] - f["b1_gross"])
    assert f["equal_weight_net_excess"] == pytest.approx(f["book_gross"] - 0.00456 - f["basket_gross"])
    assert f["exposure_matched_net_excess"] is not None and "overlay" in f
    assert set(n1["curves"]) == {"book", "B1_mom_12_1", "overlay"}
    assert ev["N3_delivery_long"]["formations"] == [] and ev["N3_delivery_long"]["skipped"]["unavailable"] == len(starts)
    assert "overlay" not in ev["N4_reversal_long"]["formations"][0]


def test_overlapping_formations_are_not_scored(tmp_path, monkeypatch):
    wide = _wide()
    monkeypatch.setattr(V, "wide_frames", lambda root, s, isins: wide)
    c = _collector(tmp_path)
    ss = _sessions()
    for d in ss[:3]:                                    # three consecutive sessions: windows overlap
        _freeze(c, d)
        V.run(c, tmp_path / "v5", now=EVENING(d))
    for d in ss[:3]:
        i = ss.index(d)
        _outcome(c, d, 10, ss[i + 1:i + 11], {isin: 0.0 for isin in ISINS})
    n4 = V.evaluate(c, tmp_path / "v5")["lanes"]["N4_reversal_long"]
    assert len(n4["formations"]) == 1 and n4["skipped"]["overlap"] == 2


def _per(values, role="LONG"):
    rows = []
    for v in values:
        r = {"vs_b1_net": v, "rank_ic": v, "incremental_ic": v, "exposure_matched_net_excess": v}
        if role == "AVOID":
            r["overlay"] = {"vs_b1_net": v}
        rows.append(r)
    return rows


def test_status_moves_only_at_registered_checkpoints():
    rng = np.random.default_rng(1)
    assert V.decide("LONG", _per(rng.normal(-0.05, 0.01, 11)))[0] == "COLLECTING"     # bad, but no look yet
    assert V.decide("LONG", _per(rng.normal(-0.05, 0.01, 12)))[0] == "REJECTED_AT_12"
    assert V.decide("LONG", _per(rng.normal(0.05, 0.01, 12)))[0] == "HELD_AT_12"      # no pass before 24
    assert V.decide("LONG", _per(rng.normal(0.05, 0.01, 30)))[0].startswith("PASSED_FOR_OWNER_REVIEW_AT_24")
    assert V.decide("AVOID", _per(rng.normal(0.05, 0.01, 24), "AVOID"))[0].startswith("PASSED")
    noise = _per(rng.normal(0.0, 0.05, 48))
    assert V.decide("LONG", noise[:30])[0] == "HELD_AT_24"
    assert V.decide("LONG", noise)[0] in ("INCONCLUSIVE (closed)",) or V.decide("LONG", noise)[0].startswith("REJECTED")


def test_a_look_uses_only_its_checkpoints_formations():
    # 12 strongly negative formations then 30 positive: REJECTED at 12 stays, later data cannot undo a look
    vals = list(np.full(12, -0.05) + np.linspace(0, 0.001, 12)) + list(np.full(30, 0.1))
    assert V.decide("LONG", _per(vals))[0] == "REJECTED_AT_12"


def test_curve_and_drawdown():
    c = V._curve([0.10, -0.20, 0.05])
    assert c["cumulative_net"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert c["max_drawdown"] == pytest.approx(0.2)
    assert V._curve([])["formations"] == 0


# ── daily report and learning ────────────────────────────────────────────────────────────────────

def test_daily_report_is_operational_and_labelled_interim(tmp_path, monkeypatch):
    assert V.daily_report(tmp_path / "c", tmp_path / "none")["status"] == "NOT_REGISTERED"
    c, starts = _book_run(tmp_path, monkeypatch, k=3)
    monkeypatch.setattr(V, "session_calendar", lambda root: _sessions()[:40])
    rep = V.daily_report(c, tmp_path / "v5", today="2027-01-20")
    assert "not statistical confirmation" in rep["label"] and "No authority" in rep["label"]
    n1 = rep["lanes"]["N1_max_avoid"]
    assert n1["status_registered"] == "COLLECTING"
    t = n1["today"]
    assert [p["symbol"] for p in t["picks"]] and all(p["symbol"].startswith("S") for p in t["picks"])
    assert all("max5_of_21 =" in p["reason"] and p["rank"] <= 5 for p in t["picks"])
    assert t["overlay"]["avoided_count"] == 8 and len(t["overlay"]["book"]) == 5
    assert len(t["benchmark_B1_mom_12_1"]) == 5
    done = n1["completed_formations"]
    assert len(done) == 3 and all(f["scored_in_evaluation"] for f in done)
    assert all(p["fill"] == "FILLED" for f in done for p in f["positions"])
    f0 = done[0]
    assert f0["book_net_rupees"] == pytest.approx(5 * 10000 * (f0["book_net_pct"] / 100), abs=0.05)
    assert {"vs_B1_pct", "vs_basket_pct", "vs_beta_matched_pct", "overlay_vs_B1_pct"} <= set(f0)
    P = n1["portfolio"]
    assert P["scored_formations"] == 3 and P["next_checkpoint"] == 12 and P["capital_per_formation_rupees"] == 50000
    n3 = rep["lanes"]["N3_delivery_long"]
    assert n3["today"]["prediction"] == "DATA_UNAVAILABLE" and "no delivery data" in n3["today"]["reason"]
    md = (tmp_path / "v5" / "reports" / "2027-01-20.md").read_text()
    assert "not statistical confirmation" in md and "N3_delivery_long" in md and "DATA_UNAVAILABLE" in md


def test_learning_records_checkpoint_verdicts_only_and_once(tmp_path, monkeypatch):
    from research import scientific_memory as SM
    calls = []
    monkeypatch.setattr(SM, "record_negative", lambda *a, **k: calls.append(("neg", a[1])))
    monkeypatch.setattr(SM, "record_belief", lambda *a, **k: calls.append(("belief", a[1])))
    ev = {"lanes": {"N1_max_avoid": {"status": "REJECTED_AT_12", "formations": [{}] * 12},
                    "N2_overnight_avoid": {"status": "HELD_AT_12", "formations": [{}] * 14},
                    "N4_reversal_long": {"status": "COLLECTING", "formations": []}}}
    done = V.learn(ev, tmp_path / "disc")
    assert [d["lane"] for d in done] == ["N1_max_avoid"] and calls == [("neg", "prospective:max5_of_21:h10")]
    V.learn(ev, tmp_path / "disc")
    state = json.loads((tmp_path / "disc" / "mechanisms.json").read_text())
    assert len(state["M-VOL-MAX"]["trials"]) == 1 and state["M-VOL-MAX"]["failures"] == 1
    assert not state["M-MS-OVERNIGHT"]["trials"]


# ── end to end on a real (synthetic) Upstox collector store: no injected frames ───────────────

def test_end_to_end_on_the_collector_store_pipeline(tmp_path, monkeypatch):
    from tests import test_prospective_upstox as TU
    monkeypatch.setattr(TU.X, "SEED_DAYS", 125)
    monkeypatch.setattr(TU.c, "HttpSource", lambda *a, **k: (_ for _ in ()).throw(AssertionError("NSE contacted")))
    clock = TU.Clock()
    root, _ = TU.setup(tmp_path, clock)
    TU.run(root, TU.PROSPECTIVE, clock)
    first = str(TU.PROSPECTIVE[0])
    monkeypatch.setitem(V.SPEC, "first_session", first)            # the fixture's sessions predate the real one
    freeze = json.loads((root / "freezes" / f"{first}.json").read_text())
    eligible = [r["isin"] for r in freeze["rows"] if r["eligible"]]
    wide = V.wide_frames(root, first, eligible)
    assert set(wide) == {"ret", "gap_ret", "intraday"} and len(wide["ret"]) >= 30
    assert list(wide["ret"].columns) == eligible and pd.Timestamp(first) == wide["ret"].index[-1]
    # predictions need a clean ledger: outcomes of the fixture's sessions already exist, so registration is
    # refused there (the rule); a session without outcomes yet registers and predicts
    last = str(TU.PROSPECTIVE[-1])
    monkeypatch.setitem(V.SPEC, "first_session", last)
    rep = V.run(root, tmp_path / "v5", store_root=root, now=clock.t)
    assert rep["written"] == [last]
    st = rep["statuses"][last]
    assert st["N3_delivery_long"] == "DATA_UNAVAILABLE"
    assert st["N1_max_avoid"] == st["N2_overnight_avoid"] == st["N4_reversal_long"] == "PREDICTED"


def test_daily_report_on_the_real_store_shows_names_entry_prices_fills_and_marks(tmp_path, monkeypatch):
    """A formation predicted on time (before its outcomes existed), then entered and confirmed: the report
    carries real fixture names, the entry session's open as the simulated entry price, the fill, and a
    corporate-action-aware mark to the latest close."""
    import shutil
    from tests import test_prospective_upstox as TU
    monkeypatch.setattr(TU.X, "SEED_DAYS", 125)
    monkeypatch.setattr(TU.c, "HttpSource", lambda *a, **k: (_ for _ in ()).throw(AssertionError("NSE contacted")))
    clock = TU.Clock()
    root, _ = TU.setup(tmp_path, clock)
    TU.run(root, TU.PROSPECTIVE, clock)
    s = max(p.name for p in (root / "outcomes").iterdir())             # the latest session with a matured h01
    cal = [str(d) for d in TU.X.UpstoxStore(root).sessions()]
    entry, held = cal[cal.index(s) + 1], len([d for d in cal if d > s])
    saved = tmp_path / "saved-outcomes"
    shutil.move(str(root / "outcomes" / s), str(saved))                # as it was when the prediction was made
    monkeypatch.setitem(V.SPEC, "first_session", s)
    assert V.run(root, tmp_path / "v5", store_root=root, now=clock.t)["written"][0] == s
    shutil.move(str(saved), str(root / "outcomes" / s))                # the next sessions then matured h01
    rep = V.daily_report(root, tmp_path / "v5", store_root=root)
    o = rep["lanes"]["N4_reversal_long"]["open_formation"]
    assert o["formed"] == s and o["entry_session"] == entry and o["sessions_held"] == held
    freeze = json.loads((root / "freezes" / f"{s}.json").read_text())
    sym = {r["isin"]: r["symbol"] for r in freeze["rows"]}
    from datetime import date as _d
    bars = TU.X.UpstoxStore(root).bars(_d.fromisoformat(entry)).set_index("isin")
    for p in o["positions"]:
        assert p["symbol"] == sym[p["isin"]] and p["fill"] == "FILLED"
        assert p["simulated_entry_price"] == pytest.approx(float(bars.loc[p["isin"], "open"]))
        assert p["mark_gross_to_date"] is not None
    assert o["unrealised_gross_pct"]["lane"] is not None and o["unrealised_gross_pct"]["eligible_basket"] is not None
    # the fixture seeds ~85 sessions: too little for 12-1 momentum, so the benchmark is reported unavailable,
    # never invented, and such a formation is never scored
    t = rep["lanes"]["N4_reversal_long"]["today"]
    assert t["benchmark_B1_mom_12_1"] == [] and "unavailable" in t["benchmark_note"]
    assert o["unrealised_gross_pct"]["B1_mom_12_1"] is None
    md = (tmp_path / "v5" / "reports" / f"{rep['as_of']}.md").read_text()
    assert o["positions"][0]["symbol"] in md and "Open formation" in md
