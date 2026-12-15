"""The owner's daily brief (research/daily_brief.py): a read-only composition of recorded research outputs.

Pinned here:
- sections 1-5 repeat the v5 ledger's own daily report (picks, trades, refusals, net Rs, benchmarks) and never
  recompute them; a lane with no scored formation is "no result", not Rs 0;
- a missing input is UNAVAILABLE with its reason, never a zero or an older report shown as today's;
- SQLite inputs are opened read-only and never created (negative control: the registry's own helper creates one);
- the overlay's dropped names are resolved on RECORDED outcomes, and an unknown outcome stays UNKNOWN;
- new hypotheses and learning are differences against the last brief whose input was readable, so a one-day
  outage does not relabel old trials as new;
- the brief never writes inside a ledger or state root, and its log line carries no names.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from research import daily_brief as B
from research.native_discovery import catalogue as CAT
from research.native_discovery import fdr as FDR
from research.native_discovery.learning import Learner
from research.prospective import shadow_research_v5 as V
from tests import test_shadow_research_v5 as T

AS_OF = "2027-01-20"


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(V, "code_sha256", lambda: "5" * 64)


def _v5(tmp_path, monkeypatch, k=3):
    """A v5 ledger with k completed formations and its own daily report, as the research supervisor leaves it."""
    c, starts = T._book_run(tmp_path, monkeypatch, k=k, outcome=lambda m: {i: float(-m[i]) for i in T.ISINS})
    monkeypatch.setattr(V, "session_calendar", lambda root: T._sessions()[:40])
    rep = V.daily_report(c, tmp_path / "v5", today=AS_OF)
    return c, starts, rep


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ── sections 1-5: repeated from the v5 report, never recomputed ─────────────────────────────────

def test_sections_repeat_the_v5_report_and_are_labelled_interim(tmp_path, monkeypatch):
    c, starts, rep = _v5(tmp_path, monkeypatch)
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5", collector_root=c)
    assert b["as_of"] == AS_OF and b["inputs"]["v5_report"]["available"]
    assert "Not statistical confirmation" in b["label"] and "No authority" in b["label"]
    S = b["sections"]
    for lid, L in rep["lanes"].items():
        t = L["today"]
        sel = S["selected"]["lanes"][lid]
        assert sel["prediction"] == t["prediction"]
        assert [p["symbol"] for p in sel.get("picks") or []] == [p["symbol"] for p in t.get("picks") or []]
        assert [p["reason"] for p in sel.get("picks") or []] == [p["reason"] for p in t.get("picks") or []]
        P, n = L["portfolio"], S["net_returns"]["lanes"][lid]
        if P["scored_formations"]:
            assert n["realised_net_rupees"] == P["realised_net_rupees"]
            assert n["B1_realised_net_rupees"] == P["B1_realised_net_rupees"]
            assert n["max_drawdown"] == P["curves"]["book"]["max_drawdown"]
            last = L["completed_formations"][-1]
            br = S["benchmark_relative"]["lanes"][lid]
            assert br["mean_vs_B1_pct"] == P["mean_vs_B1_pct"]
            assert br["latest_completed"]["vs_basket_pct"] == last["vs_basket_pct"]
        trades = S["experimental_trades"]["lanes"][lid]["completed_formations"]
        assert [f["formed"] for f in trades] == [f["formed"] for f in L["completed_formations"]]
        assert [f["book_net_rupees"] for f in trades] == [f.get("book_net_rupees") for f in L["completed_formations"]]
    # the delivery lane has no data and no scored formation: no result, never Rs 0
    n3 = S["net_returns"]["lanes"]["N3_delivery_long"]
    assert rep["lanes"]["N3_delivery_long"]["portfolio"]["realised_net_rupees"] == 0.0     # what v5 writes
    assert n3["status"] == "NO_SCORED_FORMATION" and n3["realised_net_rupees"] is None
    lanes_np = {x["lane"]: x for x in S["rejected_and_missed"]["lanes_not_predicting"]}
    assert set(lanes_np) == {"N3_delivery_long"} and lanes_np["N3_delivery_long"]["status"] == "DATA_UNAVAILABLE"
    filt = {x["lane"]: x for x in S["rejected_and_missed"]["filtered_today"]}
    assert set(filt) == {"N1_max_avoid", "N2_overnight_avoid"}
    assert filt["N1_max_avoid"]["dropped_from_momentum"] == [
        {k: d[k] for k in ("symbol", "value", "reason")}
        for d in rep["lanes"]["N1_max_avoid"]["today"]["overlay"]["dropped_from_momentum"]]
    paths = B.write(b, tmp_path / "out", protected=(tmp_path / "v5", c))
    md = Path(paths["markdown"]).read_text()
    assert "Not statistical confirmation" in md and "no scored formation yet" in md
    assert all(f"## {i}." in md for i in range(1, 8))
    assert json.loads(Path(paths["json"]).read_text())["schema"] == B.SCHEMA


def test_the_log_line_carries_no_names_or_prices(tmp_path, monkeypatch):
    c, _, rep = _v5(tmp_path, monkeypatch)
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5", collector_root=c)
    line = B.summary_line(b, B.write(b, tmp_path / "out"))
    symbols = {p["symbol"] for L in rep["lanes"].values() for p in (L.get("today") or {}).get("picks") or []}
    assert symbols and not any(f" {s}" in line or f"{s}," in line for s in symbols)
    assert "selected ok" in line and "new_hypotheses UNAVAILABLE" in line


# ── missing inputs ───────────────────────────────────────────────────────────────────────────────

def test_missing_inputs_are_unavailable_with_reasons_never_zero(tmp_path):
    b = B.compose(out_root=tmp_path / "out", as_of=AS_OF)
    for name, sec in b["sections"].items():
        if name == "learned_and_adapted":
            assert sec["available"] is False
            assert all(not part["available"] and part["reason"] for key, part in sec.items()
                       if isinstance(part, dict) and "available" in part)
            continue
        assert sec == {"available": False, "status": B.UNAVAILABLE, "reason": sec["reason"]} and sec["reason"]
    assert "no v5 ledger root" in b["sections"]["selected"]["reason"]
    md = B.render_markdown(b)
    assert md.count("UNAVAILABLE") >= 6 and "Rs 0" not in md


def test_an_older_v5_report_is_never_shown_as_todays(tmp_path, monkeypatch):
    c, _, rep = _v5(tmp_path, monkeypatch)
    b = B.compose(out_root=tmp_path / "out", as_of="2027-01-21", v5_root=tmp_path / "v5", collector_root=c)
    r = b["sections"]["selected"]["reason"]
    assert not b["sections"]["selected"]["available"]
    assert "no v5 daily report for 2027-01-21" in r and AS_OF in r and "not shown as today's" in r
    assert all(not b["sections"][k]["available"] for k in ("experimental_trades", "net_returns", "benchmark_relative"))


def test_an_unregistered_v5_ledger_or_foreign_report_is_unavailable(tmp_path):
    rdir = tmp_path / "v5" / "reports"
    rdir.mkdir(parents=True)
    (rdir / f"{AS_OF}.json").write_text(json.dumps({"schema": "something/else", "lanes": {}}))
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5")
    assert "unexpected v5 report schema" in b["sections"]["selected"]["reason"]
    (rdir / f"{AS_OF}.json").write_text(json.dumps({"schema": B.V5_REPORT_SCHEMA, "status": "NOT_REGISTERED",
                                                    "note": "no prediction has been made yet"}))
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5")
    assert b["sections"]["net_returns"]["reason"] == "no prediction has been made yet"


# ── read-only inputs ─────────────────────────────────────────────────────────────────────────────

def test_databases_are_read_only_and_never_created(tmp_path, monkeypatch):
    from research import registry
    reg, mem = tmp_path / "state" / "experiments.db", tmp_path / "state" / "scientific_memory.db"
    b = B.compose(out_root=tmp_path / "out", as_of=AS_OF, registry_db=reg, memory_db=mem)
    assert not reg.exists() and not mem.exists() and not (tmp_path / "state").exists()
    assert "not found" in b["sections"]["new_hypotheses"]["reason"]
    # negative control: the registry's own read helper CREATES a missing database, which is why the brief
    # never calls it
    monkeypatch.setattr(registry, "_DB_PATH", str(tmp_path / "control" / "experiments.db"))
    assert registry.list_experiments() == [] and (tmp_path / "control" / "experiments.db").exists()
    # an existing database is not modified (byte-identical, no journal left behind)
    monkeypatch.setattr(registry, "_DB_PATH", str(reg))
    hid = registry.register_hypothesis("Native screen · reversal_5", {"fdr_rejected": {"==": 1}},
                                       {"stage": "DISCOVERY", "programme": "native-screen-v1",
                                        "primitive": "reversal_5", "mechanism": "M-RV-STR"})
    before = _sha(reg)
    listed = sorted(p.name for p in reg.parent.iterdir())
    b = B.compose(out_root=tmp_path / "out", as_of=AS_OF, registry_db=reg)
    assert _sha(reg) == before and sorted(p.name for p in reg.parent.iterdir()) == listed
    assert [t["hypothesis_id"] for t in b["sections"]["new_hypotheses"]["new"]] == [hid]


def test_a_corrupt_database_is_unavailable_not_an_exception(tmp_path):
    bad = tmp_path / "experiments.db"
    bad.write_bytes(b"not a database at all" * 50)
    b = B.compose(out_root=tmp_path / "out", as_of=AS_OF, registry_db=bad)
    sec = b["sections"]["new_hypotheses"]
    assert not sec["available"] and "could not be read" in sec["reason"]


# ── rejected and missed: resolved on recorded outcomes ───────────────────────────────────────────

def test_overlay_exclusions_resolve_on_recorded_outcomes_and_unknown_stays_unknown(tmp_path, monkeypatch):
    c, starts, rep = _v5(tmp_path, monkeypatch)
    first = starts[0]
    pred = json.loads((tmp_path / "v5" / "predictions" / f"{first}.json").read_text())
    m = pred["lanes"]["N2_overnight_avoid"]
    dropped = [i for i in pred["baseline_book_B1"] if i not in m["overlay_book"]]
    added = [i for i in m["overlay_book"] if i not in pred["baseline_book_B1"]]
    assert dropped and added
    hf = c / "outcomes" / first / "h10.json"
    res = json.loads(hf.read_text())
    gross = {r["isin"]: r.get("gross") for r in res["rows"]}
    repl = sum(gross[i] for i in added) / len(added)
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5", collector_root=c)
    RE = b["sections"]["rejected_and_missed"]["resolved_exclusions"]
    assert set(RE["lanes"]) == {"N1_max_avoid", "N2_overnight_avoid"}            # AVOID lanes only
    row = next(r for r in RE["lanes"]["N2_overnight_avoid"]["formations"] if r["formed"] == first)
    assert row["replacement_mean_gross"] == pytest.approx(repl)
    for n in row["dropped"]:
        assert n["gross"] == pytest.approx(gross[n["isin"]])
        assert n["verdict"] == ("DROPPED_NAME_DID_BETTER" if gross[n["isin"]] > repl else "EXCLUSION_HELPED")
    # a dropped name whose outcome is not usable is UNKNOWN, never scored at an imputed value
    for r in res["rows"]:
        if r["isin"] == dropped[0]:
            r.update(status="NO_ENTRY", gross=None)
    hf.write_text(json.dumps(res))
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5", collector_root=c)
    e = b["sections"]["rejected_and_missed"]["resolved_exclusions"]["lanes"]["N2_overnight_avoid"]
    row = next(r for r in e["formations"] if r["formed"] == first)
    assert next(n for n in row["dropped"] if n["isin"] == dropped[0]) == {
        "symbol": row["dropped"][0]["symbol"], "isin": dropped[0], "gross": None, "verdict": "UNKNOWN"}
    assert e["tally"]["UNKNOWN"] >= 1
    # without the collector root the outcomes cannot be read: UNAVAILABLE, the rest of section 3 stays
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5")
    R = b["sections"]["rejected_and_missed"]
    assert R["available"] and not R["resolved_exclusions"]["available"]
    assert "no collector root" in R["resolved_exclusions"]["reason"]


# ── sections 6-7: differences against the last readable brief ────────────────────────────────────

def _trial(registry, learner, lord, primitive, mechanism, p):
    hid = registry.register_hypothesis(f"Native screen · {primitive}", {"fdr_rejected": {"==": 1}},
                                       {"stage": "DISCOVERY", "programme": "native-screen-v1",
                                        "primitive": primitive, "mechanism": mechanism})
    registry.start_discovery(hid)
    rejected, level = lord.test(hid, p)
    registry.record_discovery_result(hid, {"status": "PROMISING" if rejected else "INCONCLUSIVE",
                                           "promotion_eligible": False, "p_two_sided": p, "lord_level": level,
                                           "rank_ic_mean": 0.03, "rank_ic_se": 0.01, "independent_sessions": 120})
    learner.record(mechanism, hid, rejected)
    return hid, rejected


def test_new_hypotheses_and_learning_are_differences_against_the_last_readable_brief(tmp_path, monkeypatch):
    from research import registry
    reg, disc = tmp_path / "state" / "experiments.db", tmp_path / "state" / "discovery"
    monkeypatch.setattr(registry, "_DB_PATH", str(reg))
    pri = CAT.priors(CAT.load())
    learner, lord = Learner(disc / "mechanisms.json", pri), FDR.load(disc / "lord.json")
    h1, _ = _trial(registry, learner, lord, "intraday_mean_21", "M-MS-OVERNIGHT", 0.4)
    learner.save()
    FDR.save(lord, disc / "lord.json")
    out = tmp_path / "out"

    def brief(day, **kw):
        b = B.compose(out_root=out, as_of=day, **kw)
        B.write(b, out, protected=(disc,))
        return b

    d1 = brief("2027-01-04", registry_db=reg, discovery_root=disc)
    H = d1["sections"]["new_hypotheses"]
    assert H["baseline"] and [t["hypothesis_id"] for t in H["new"]] == [h1] and H["total"] == 1
    A = d1["sections"]["learned_and_adapted"]
    assert "first brief" in A["summary"] and A["adaptations"] == []
    assert A["mechanisms"]["tested"] == {"M-MS-OVERNIGHT": A["mechanisms"]["posterior"]["M-MS-OVERNIGHT"]["mean"]}
    assert A["lord"]["tests"] == 1 and A["lord"]["rejections"] == 0
    plan1 = [x["primitive"] for x in A["next_exploration"]["order"]]
    assert "intraday_mean_21" not in plan1 and plan1                               # a completed screen is not re-planned

    # day 2: nothing changed; the brief says so
    d2 = brief("2027-01-05", registry_db=reg, discovery_root=disc)
    assert d2["sections"]["new_hypotheses"]["new"] == [] and not d2["sections"]["new_hypotheses"]["baseline"]
    assert d2["sections"]["learned_and_adapted"]["adaptations"] == []
    assert "no new trial" in d2["sections"]["learned_and_adapted"]["summary"]

    # day 3: the discovery inputs cannot be read
    d3 = brief("2027-01-06")
    assert not d3["sections"]["new_hypotheses"]["available"]

    # meanwhile a new trial is a discovery; day 4 compares with day 2 (the last readable), not with day 3
    h2, rejected = _trial(registry, learner, lord, "overnight_mean_21", "M-MS-OVERNIGHT", 1e-9)
    assert rejected
    learner.save()
    FDR.save(lord, disc / "lord.json")
    d4 = brief("2027-01-07", registry_db=reg, discovery_root=disc)
    H = d4["sections"]["new_hypotheses"]
    assert not H["baseline"] and H["compared_with"] == "2027-01-05"
    assert [t["hypothesis_id"] for t in H["new"]] == [h2] and H["promising_new"] == [h2]
    A = d4["sections"]["learned_and_adapted"]
    ch = A["mechanisms"]["changed_since_previous_brief"]["M-MS-OVERNIGHT"]
    assert ch["mean_now"] > ch["mean_before"] and ch["new_trials"] == {h2: "DISCOVERED"}
    assert any("M-MS-OVERNIGHT: posterior" in a and "DISCOVERED" in a for a in A["adaptations"])
    assert any(a.startswith("LORD++ stream: 1 -> 2 counted tests, 0 -> 1 discoveries") for a in A["adaptations"])
    plan4 = [x["primitive"] for x in A["next_exploration"]["order"]]
    assert plan4 != plan1 and any(a.startswith("next screening order changed") for a in A["adaptations"])
    md = (out / "briefs" / "2027-01-07.md").read_text()
    assert "PROMISING: overnight_mean_21" in md and "posterior" in md


def test_registry_unreadable_falls_back_to_cycle_files_and_says_so(tmp_path):
    disc = tmp_path / "discovery"
    (disc / "cycles").mkdir(parents=True)
    (disc / "cycles" / "cycle_0003.json").write_text(json.dumps({"programme": "native-screen-v1", "trials": [
        {"primitive": "max5_of_21", "mechanism": "M-VOL-MAX", "hypothesis_id": "H-1", "status": "PROMISING",
         "p_two_sided": 1e-5, "lord_level": 3e-3}]}))
    b = B.compose(out_root=tmp_path / "out", as_of=AS_OF, discovery_root=disc)
    H = b["sections"]["new_hypotheses"]
    assert H["available"] and [t["hypothesis_id"] for t in H["new"]] == ["H-1"]
    assert "cycle files" in H["source"] and "search runs are recorded only in the registry" in H["source"]


def test_v5_status_change_and_decay_are_reported_as_adaptations(tmp_path, monkeypatch):
    from research import scientific_memory as SM
    mem = tmp_path / "state" / "scientific_memory.db"
    monkeypatch.setattr(SM, "_DB_PATH", str(mem))
    SM.record_belief("Primitive max5_of_21 ranks returns", "primitive:max5_of_21:h10", status=SM.WATCH,
                     confidence="LOW", drift_status="")
    rdir = tmp_path / "v5" / "reports"
    rdir.mkdir(parents=True)

    def v5_report(day, status):
        (rdir / f"{day}.json").write_text(json.dumps({"schema": B.V5_REPORT_SCHEMA, "as_of": day, "lanes": {
            "N1_max_avoid": {"role": "AVOID", "primitive": "max5_of_21", "status_registered": status,
                             "today": {}, "open_formation": None, "completed_formations": [],
                             "portfolio": {"scored_formations": 0}}}}))
    out = tmp_path / "out"
    v5_report("2027-06-01", "COLLECTING")
    B.write(B.compose(out_root=out, v5_root=tmp_path / "v5", memory_db=mem), out)
    v5_report("2027-06-02", "HELD_AT_12")
    from research.native_discovery import decay as D
    mon = D.DecayMonitor("max", "volatility", expected=-0.04, scale=0.01)
    while not mon.observe(0.0):
        pass
    D.mark_decayed("Primitive max5_of_21 ranks returns", "primitive:max5_of_21:h10", mon)
    b = B.compose(out_root=out, v5_root=tmp_path / "v5", memory_db=mem)
    assert b["as_of"] == "2027-06-02" and b["previous_brief"] == "2027-06-01"
    A = b["sections"]["learned_and_adapted"]
    assert "v5 N1_max_avoid: registered status COLLECTING -> HELD_AT_12 (checkpoint decision)" in A["adaptations"]
    assert any(a == "marked DECAYING: Primitive max5_of_21 ranks returns" for a in A["adaptations"])
    assert [x["drift_status"] for x in A["decaying_beliefs"]["beliefs"]] == ["DECAYING"]


# ── where it writes ──────────────────────────────────────────────────────────────────────────────

def test_the_brief_never_writes_inside_a_ledger_or_state_root(tmp_path, monkeypatch):
    c, _, _ = _v5(tmp_path, monkeypatch)
    b = B.compose(out_root=tmp_path / "out", v5_root=tmp_path / "v5", collector_root=c)
    for bad in (tmp_path / "v5", c, c / "sub"):
        with pytest.raises(ValueError, match="outside the ledger"):
            B.write(b, bad, protected=(tmp_path / "v5", c))
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if "out" not in p.parts)
    B.main(["--out-root", str(tmp_path / "out"), "--v5-root", str(tmp_path / "v5"), "--collector-root", str(c)])
    after = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if "out" not in p.parts)
    assert before == after and (tmp_path / "out" / "briefs" / f"{AS_OF}.md").exists()


def test_a_refusal_is_reported_once_as_new_and_then_counted_as_earlier(tmp_path, monkeypatch):
    c, starts, rep = _v5(tmp_path, monkeypatch)
    # one book name of the first formation had no usable outcome: v5 records it as a refusal
    lane = rep["lanes"]["N4_reversal_long"]
    pos = lane["completed_formations"][0]["positions"][0]
    pos.update(exit_status="NO_ENTRY", refusal="no usable outcome: scored at the formation's worst gross")
    (tmp_path / "v5" / "reports" / f"{AS_OF}.json").write_text(json.dumps(rep))
    out = tmp_path / "out"
    B.write(B.compose(out_root=out, as_of="2027-01-19", v5_root=tmp_path / "v5"), out)    # no report that day
    (tmp_path / "v5" / "reports" / "2027-01-21.json").write_text(json.dumps({**rep, "as_of": "2027-01-21"}))
    first = B.compose(out_root=out, as_of=AS_OF, v5_root=tmp_path / "v5")
    B.write(first, out)
    x, = [r for r in first["sections"]["rejected_and_missed"]["not_filled_or_refused"] if r["symbol"] == pos["symbol"]]
    assert x["new_since_previous_brief"] is None and x["status"] == "NO_ENTRY"          # no readable baseline yet
    assert f"{pos['symbol']} (formed {x['formed']}): NO_ENTRY" in (out / "briefs" / f"{AS_OF}.md").read_text()
    second = B.compose(out_root=out, as_of="2027-01-21", v5_root=tmp_path / "v5")
    y, = [r for r in second["sections"]["rejected_and_missed"]["not_filled_or_refused"] if r["symbol"] == pos["symbol"]]
    assert y["new_since_previous_brief"] is False
    md = B.render_markdown(second)
    assert f"{pos['symbol']} (formed" not in md and "1 earlier refusal(s) already reported" in md
