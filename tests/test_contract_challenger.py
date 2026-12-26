"""PR-2026-12-26-CONTRACT-CHALLENGER: an opt-in learner labelled under PAPER_PRODUCTION_EOD (synthetic bars only).

A. Default service behaviour is unchanged (incumbent contract, 10-session window, settle_plan labels).
B. The challenger waits for contract.required_sessions (11) confirmed sessions; a missing candle is unknown.
C. No-fill statuses are real zeros; unknown statuses are never labels.
D. Population separation: state, cohorts, settle log and forward rows of another contract are refused.
E. The experiment: summary statistics, and determinism of one tiny end-to-end run.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from product import trade_contract as TC
from product.adaptive import features as FX
from product.adaptive import service as SV
from product.adaptive.ranker import AdaptiveRanker, Config

PAPER = TC.PAPER_PRODUCTION_EOD
RULE_ID = TC.RULEBOOK_COUNTERFACTUAL_10D.contract_id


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


def _scan(frames, session):
    recs = []
    for j, (sym, f) in enumerate(sorted(frames.items())):
        px = float(f["close"][f.index <= session].iloc[-1])
        recs.append({"symbol": sym, "price": px, "entry": px * 1.004, "stop": px * 0.95, "target": px * 1.12, "rsi": 55 + j % 20,
                     "avg_vol20": 1e6, "volume_ratio": 1 + (j % 5) / 5, "above_sma50": j % 2 == 0, "above_sma200": j % 3 == 0,
                     "score": 40 + j, "reward_risk": 1.8, "momentum_5d": 1.0, "change_pct": 0.5, "pivot_distance_pct": 1.0 + j / 10,
                     "upside_pct": 11.0, "downside_pct": 6.0, "breakout_conviction": 50, "status": FX.STATUS[j % 3],
                     "verdict": "WATCH", "edge_gated": j % 4 == 0, "signals": [FX.SIGNALS[j % 16], FX.SIGNALS[(j + 5) % 16]]})
    return {"records": recs, "provenance": {"market_session_date": session}, "scanned_at": session + "T12:00:00Z"}


def _bars(rows):
    o, h, l, c = (np.asarray(x, dtype=float) for x in zip(*rows))
    return {"open": o, "high": h, "low": l, "close": c}


def _frozen(base, contract=None):
    frames, days = _frames()
    session = days[300]
    out = SV.Service(base, contract=contract).freeze(_scan(frames, session), history=frames.get)
    assert out["frozen"]
    return frames, days, session


# ------------------------------------------------------------------------------------- A: default unchanged --
def test_default_service_is_the_incumbent_contract(tmp_path):
    s = SV.Service(tmp_path)
    assert s.contract is None and s.horizon == SV.HORIZON == 10 and s.contract_id == SV.label_contract_id() == RULE_ID
    assert s.warm_start is True and s.base == tmp_path
    frames, days, session = _frozen(tmp_path)
    out = SV.Service(tmp_path).settle(history=frames.get, calendar=days[:311])
    assert out["settled"] == 1
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    win = SV.window_sessions(days, session)
    assert snap["window"] == [days[301], days[310]] and snap["contract_id"] == RULE_ID
    for k, sym in enumerate(snap["symbols"]):                          # labels are exactly settle_plan's
        bars, status = SV.bars_window(frames[sym], session, win)
        want = SV.settle_plan(snap["plans"][k], bars, status=status)
        assert snap["statuses"][k] == want["status"]
        assert snap["y"][k] == pytest.approx(round(want["y"], 5))
    row = json.loads((tmp_path / "forward.jsonl").read_text().splitlines()[0])
    assert row["contract_id"] == RULE_ID
    assert json.loads((tmp_path / "state.json").read_text())["contract_id"] == RULE_ID


def test_default_root_is_unchanged_and_contract_roots_are_separate(monkeypatch, tmp_path):
    monkeypatch.setattr(SV, "root", lambda: tmp_path / "logs" / "adaptive")
    assert SV.Service().base == tmp_path / "logs" / "adaptive"
    assert SV.Service(contract=PAPER).base == tmp_path / "logs" / "adaptive_paper_production_eod"


# ------------------------------------------------------------------------------------- B: window length --
def test_challenger_waits_for_exactly_required_sessions(tmp_path):
    assert PAPER.required_sessions == 11
    frames, days, session = _frozen(tmp_path, PAPER)
    svc = SV.Service(tmp_path, contract=PAPER)
    assert svc.horizon == 11
    assert svc.settle(history=frames.get, calendar=days[:311]) == {"settled": 0, "pending": 1}   # 10 sessions: wait
    out = SV.Service(tmp_path, contract=PAPER).settle(history=frames.get, calendar=days[:312])
    assert out["settled"] == 1
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    assert snap["window"] == [days[301], days[311]] and snap["contract_id"] == PAPER.contract_id
    for k, sym in enumerate(snap["symbols"]):
        f = frames[sym].iloc[301:312]
        o = TC.settle(PAPER, snap["plans"][k], {c: f[c].to_numpy() for c in ("open", "high", "low", "close")})
        assert o.is_label and snap["y"][k] == pytest.approx(round(o.y, 5))
    assert set(snap["statuses"]) <= set(SV.LABELLED) and SV.VALID_FILL in snap["statuses"]
    row = json.loads((tmp_path / "forward.jsonl").read_text().splitlines()[0])
    assert row["contract_id"] == PAPER.contract_id and row["window"] == [days[301], days[311]]
    assert SV.Service(tmp_path, contract=PAPER).load().ranker.cfg.horizon == 11


def test_a_missing_candle_in_the_challenger_window_is_unknown(tmp_path):
    frames, days, session = _frozen(tmp_path, PAPER)
    for sym in ("S03", "S11"):
        frames[sym] = frames[sym].drop(index=pd.Timestamp(days[311]))  # the eleventh session only
    SV.Service(tmp_path, contract=PAPER).settle(history=frames.get, calendar=days[:312])
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    assert snap["statuses"][3] == snap["statuses"][11] == SV.MISSING_DATA and snap["y"][3] is None and snap["y"][11] is None
    win = SV.window_sessions(days, session, 11)
    assert win == days[301:312] and SV.bars_window(frames["S03"], session, win)[1] == SV.MISSING_DATA


# ------------------------------------------------------------------------------------- C: no-fill vs unknown --
QUIET = (98.0, 99.0, 97.0, 98.5)
PLAN = (100.0, 95.0, 110.0)


def test_no_fill_statuses_are_real_zero_labels():
    nt = SV.settle_contract(PAPER, PLAN, _bars([QUIET] * 11), status="COMPLETE")
    assert nt == {"filled": False, "y": 0.0, "bars": 11, "status": SV.VALID_NO_FILL, "contract_status": TC.NOT_TRIGGERED}
    late = SV.settle_contract(PAPER, PLAN, _bars([QUIET] + [(99.0, 101.0, 98.5, 100.5)] * 10), status="COMPLETE")
    assert late["status"] == SV.VALID_NO_FILL and late["y"] == 0.0 and late["contract_status"] == TC.EXPIRED
    gap = SV.settle_contract(PAPER, PLAN, _bars([(103.0, 104.0, 102.0, 103.5)] + [QUIET] * 10), status="COMPLETE")
    assert gap["status"] == SV.VALID_NO_FILL and gap["y"] == 0.0 and gap["contract_status"] == TC.GAPPED_PAST_MAX_ENTRY
    tgt = SV.settle_contract(PAPER, PLAN, _bars([(111.0, 112.0, 110.5, 111.5)] + [QUIET] * 10), status="COMPLETE")
    assert tgt["contract_status"] == TC.GAPPED_PAST_MAX_ENTRY and tgt["y"] == 0.0     # above the 0.1% band first
    fill = SV.settle_contract(PAPER, PLAN, _bars([(99.0, 100.5, 98.0, 99.0)] + [(99.0, 100.0, 98.0, 99.5)] * 10), status="COMPLETE")
    assert fill["status"] == SV.VALID_FILL and fill["filled"] and math.isfinite(fill["y"]) and fill["contract_status"] == TC.TIME


def test_unknown_statuses_are_never_labels():
    for st in (SV.MISSING_DATA, SV.INCOMPLETE_HORIZON, SV.INVALID_DATA):
        out = SV.settle_contract(PAPER, PLAN, None, status=st)
        assert out["status"] == st and math.isnan(out["y"]) and not out["filled"]
    short = SV.settle_contract(PAPER, PLAN, _bars([QUIET] * 10))                       # ten bars for an 11-session contract
    assert short["status"] == SV.MISSING_DATA and math.isnan(short["y"])
    bad = SV.settle_contract(PAPER, (100.0, 105.0, 110.0), _bars([QUIET] * 11), status="COMPLETE")
    assert bad["status"] == SV.INVALID_DATA and math.isnan(bad["y"]) and bad["contract_status"] == TC.INVALID_PLAN
    nan_bar = _bars([QUIET] * 10 + [(np.nan,) * 4])
    assert math.isnan(SV.settle_contract(PAPER, PLAN, nan_bar)["y"])


# ------------------------------------------------------------------------------------- D: population separation --
def test_state_of_another_contract_is_refused(tmp_path):
    inc, ch = tmp_path / "inc", tmp_path / "ch"
    SV.Service(inc).load().save()
    SV.Service(ch, contract=PAPER).load().save()
    with pytest.raises(SV.ContractMismatch):
        SV.Service(inc, contract=PAPER).load()
    with pytest.raises(SV.ContractMismatch):
        SV.Service(ch).load()
    other = PAPER.derive(max_entry_pct=0.5)                             # any changed rule is another population
    with pytest.raises(SV.ContractMismatch):
        SV.Service(ch, contract=other).load()
    SV.Service(ch, contract=PAPER).load()                               # its own state loads


def test_backup_state_of_another_contract_is_refused(tmp_path):
    SV.Service(tmp_path).load().save()
    (tmp_path / "state.json").rename(tmp_path / "state.bak.json")
    (tmp_path / "state.json").write_text('{"ranker": {"features": [')     # torn current file -> backup is consulted
    with pytest.raises(SV.ContractMismatch):
        SV.Service(tmp_path, contract=PAPER).load()


def test_untagged_legacy_state_belongs_to_the_incumbent(tmp_path):
    SV.Service(tmp_path).load().save()
    raw = json.loads((tmp_path / "state.json").read_text())
    raw.pop("contract_id")
    (tmp_path / "state.json").write_text(json.dumps(raw))
    assert SV.Service(tmp_path).load().ranker is not None
    with pytest.raises(SV.ContractMismatch):
        SV.Service(tmp_path, contract=PAPER).load()


def test_challenger_never_warm_starts_from_the_incumbent_seed(tmp_path, monkeypatch):
    r = AdaptiveRanker(list(FX.LIVE_FEATURES), Config())
    r.cohorts = 77
    seed = tmp_path / "seed_state.json"
    seed.write_text(json.dumps({"ranker": r.to_state(), "cohorts_learned": 77, "window": ["a", "b"]}, default=SV._plain))
    monkeypatch.setattr(SV, "SEED", seed)
    inc = SV.Service(tmp_path / "inc").load()
    assert inc.meta["warm_start"]["cohorts_learned"] == 77 and inc.ranker.cohorts == 77
    cold = SV.Service(tmp_path / "cold", warm_start=False).load()
    assert cold.meta["warm_start"] is None and cold.ranker.cohorts == 0
    ch = SV.Service(tmp_path / "ch", contract=PAPER).load()
    assert ch.meta["warm_start"] is None and ch.ranker.cohorts == 0 and "warm_start_refused" in ch.meta
    assert SV.Service(tmp_path / "ch2", contract=PAPER, warm_start=True).warm_start is False


def test_a_cohort_of_another_contract_is_refused_and_teaches_nothing(tmp_path):
    frames, days, session = _frozen(tmp_path)                           # frozen by the incumbent
    svc = SV.Service(tmp_path, contract=PAPER)
    out = svc.settle(history=frames.get, calendar=days[:320])
    assert out["settled"] == 0 and out["refused"] == [{"session": session, "contract_id": RULE_ID,
                                                        "reason": "FOREIGN_CONTRACT_COHORT"}]
    snap = json.loads((tmp_path / "cohorts" / f"{session}.json").read_text())
    assert snap["settled"] is False and not (tmp_path / "forward.jsonl").exists()
    # an untagged (legacy) cohort is the incumbent's: the incumbent settles it, the challenger refuses it
    snap.pop("contract_id")
    (tmp_path / "cohorts" / f"{session}.json").write_text(json.dumps(snap))
    assert SV.Service(tmp_path, contract=PAPER).settle(history=frames.get, calendar=days[:320])["refused"][0]["contract_id"] is None
    assert SV.Service(tmp_path).settle(history=frames.get, calendar=days[:320])["settled"] == 1


def test_a_settle_log_row_of_another_contract_is_refused(tmp_path):
    frames, days, session = _frozen(tmp_path / "ch", PAPER)
    svc = SV.Service(tmp_path / "ch", contract=PAPER).load()
    svc.meta.setdefault("settle_log", {})[session] = {"session": session, "settled_on": days[311], "contract_id": RULE_ID,
                                                     "arms": {}, "admissible": True}
    svc.save()
    before = SV.Service(tmp_path / "ch", contract=PAPER).load().ranker.cohorts
    out = SV.Service(tmp_path / "ch", contract=PAPER).settle(history=frames.get, calendar=days[:312])
    assert out["settled"] == 0 and not out["recovered"]
    assert out["refused"][0]["reason"] == "FOREIGN_CONTRACT_SETTLE_LOG"
    assert not (tmp_path / "ch" / "forward.jsonl").exists()
    assert SV.Service(tmp_path / "ch", contract=PAPER).load().ranker.cohorts == before


def test_forward_rows_of_another_contract_are_refused(tmp_path):
    row = {"session": "2025-01-02", "arms": {"adaptive": 0.1, "benchmark": 0.0}}
    path = tmp_path / "forward.jsonl"
    SV._append(path, {**row, "contract_id": RULE_ID})
    assert SV.Service(tmp_path).forward()["sessions_settled"] == 1
    out = SV.Service(tmp_path, contract=PAPER).forward()
    assert out["available"] is False and out["error"] == "FOREIGN_CONTRACT_ROW"
    assert SV.Service(tmp_path, contract=PAPER).lead_status().get("error") in (None, "FOREIGN_CONTRACT_ROW")
    SV._append(path, {**row, "session": "2025-01-03", "contract_id": PAPER.contract_id})   # now a mixed ledger
    assert SV.Service(tmp_path).forward()["error"] == "FOREIGN_CONTRACT_ROW"
    legacy = tmp_path / "legacy"
    SV._append(legacy / "forward.jsonl", row)                            # untagged: the incumbent's
    assert SV.Service(legacy).forward()["sessions_settled"] == 1
    assert SV.Service(legacy, contract=PAPER).forward()["error"] == "FOREIGN_CONTRACT_ROW"
    assert SV._forward_sessions(path)[1] is None                         # the unscoped reader (idempotency) is unchanged


# ------------------------------------------------------------------------------------- E: the experiment --
def _rows(delta, metric_shift=0.0):
    out = []
    for s in range(4100, 4110):
        for j, sc in enumerate(("bull", "random_walk", "sudden_reversal", "bear", "gaps")):
            base = 0.05 + 0.01 * ((s + j) % 3 - 1)
            inc = {"lane_r_per_slot": base, "ic_vs_truth": 0.1, "fill_rate": 0.4, "mean_r_per_fill": 0.1,
                   "max_drawdown_pct": 2.0, "post_reversal_lane_r": 0.0, "mean_influence": 0.5}
            ch = dict(inc, lane_r_per_slot=base + delta + 0.002 * ((s * 7 + j) % 5 - 2),
                      max_drawdown_pct=2.0 + metric_shift + 0.01 * ((s + j) % 3 - 1))
            out.append({"scenario": sc, "seed": s, "benchmark_identical": True,
                        "arms": {"incumbent": inc, "challenger": ch, "benchmark": inc}})
    return out


def test_summary_verdicts_and_secondary_family():
    from research.synth_lab.contract_challenger import summarise
    up = summarise(_rows(0.05))
    assert up["primary"]["verdict"] == "CHALLENGER_IMPROVES" and up["recommend_forward_shadow"] is True
    assert summarise(_rows(-0.05))["primary"]["verdict"] == "CHALLENGER_HARMS"
    assert summarise(_rows(0.0))["primary"]["verdict"].startswith("NO_DETECTABLE_DIFFERENCE")
    assert summarise(_rows(0.0)[:5])["status"] == "INSUFFICIENT"
    harm = summarise(_rows(0.05, metric_shift=1.0))                      # better P&L but a significant drawdown harm
    assert harm["secondary"]["max_drawdown_pct"]["holm_harm"] is True and harm["recommend_forward_shadow"] is False
    assert harm["secondary"]["calibration"]["status"] == "NOT_APPLICABLE"
    assert harm["secondary"]["adaptation_after_sudden_reversal"]["scenarios"] == "sudden_reversal"


def test_sign_flip_and_holm():
    from research.synth_lab.contract_challenger import holm, sign_flip_p
    assert sign_flip_p([1.0] * 10) == pytest.approx(2 / 1024)
    assert sign_flip_p([1.0, -1.0] * 5) == pytest.approx(1.0)
    assert holm({"a": 0.01, "b": 0.04, "c": 0.5}) == pytest.approx({"a": 0.03, "b": 0.08, "c": 0.5})


def test_registered_seeds_are_new():
    from research.synth_lab import adaptive_diagnostics as AD
    from research.synth_lab import adaptive_vs_frozen as AVF
    from research.synth_lab.contract_challenger import SEEDS
    assert SEEDS == tuple(range(4100, 4110))
    assert not set(SEEDS) & (set(AVF.SEEDS) | set(AD.SEEDS) | set(range(130)) | {3001})


def test_one_tiny_run_is_deterministic_and_paired():
    from data import egress_guard
    egress_guard.install()
    from research.synth_lab.contract_challenger import run_pair
    a = run_pair("bull", 7, sessions=13, names=30)
    b = run_pair("bull", 7, sessions=13, names=30)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    assert a["benchmark_identical"] is True and a["frozen"] >= 1
    assert a["label_contracts"] == {"incumbent": RULE_ID, "challenger": PAPER.contract_id}
    ch, inc = a["arms"]["challenger"]["own_label_forward"], a["arms"]["incumbent"]["own_label_forward"]
    assert inc["sessions_settled"] == ch["sessions_settled"] + 1        # the challenger waits one session longer
    assert a["arms"]["incumbent"]["unknown"] == a["arms"]["challenger"]["unknown"] == 0
