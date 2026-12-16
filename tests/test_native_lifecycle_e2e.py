"""The whole unattended research lifecycle, end to end, with nothing chosen by hand (16 Dec):
interruption -> restart (disclosed resume) -> rejection -> confirmation -> forward lane -> forward evaluation by the
REAL auto ledger on admissible formations (chained on-time freezes, receipted on-time predictions, verified windows)
-> deterioration -> decay of the confirmed belief -> cross-family replacement investigated first -> restart repeats
nothing. Synthetic FIXTURE panel and collector, isolated stores, network-free."""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.native_discovery import catalogue as CAT
from research.native_discovery import lifecycle as LC
from research.native_discovery import lifecycle_demo as DEMO
from research.native_discovery import primitives as PR
from research.native_discovery.learning import Learner
from research.prospective import shadow_research_auto as A
from research.prospective import shadow_research_v5 as V
from tests.test_prospective_shadow_upstox import _collector, _outcome, _session

IST = timezone(timedelta(hours=5, minutes=30))
T0 = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    return tmp_path


def _freeze_committed(c, session: str, committed: datetime, n: int = 40):
    """A collector freeze as committed (commit time inside the hashed bytes), chained and published on time."""
    rows = [{"isin": f"INE{i:03d}A01011", "symbol": f"S{i}", "eligible": True, "reasons": [], "features": {}}
            for i in range(n)]
    body = json.dumps({"session": session, "rows": rows, "committed_at": committed.isoformat()})
    (c / "freezes" / f"{session}.json").write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    with open(c / "chain.jsonl", "a") as fh:
        fh.write(json.dumps({"kind": "FREEZE", "session": session, "sha256": sha}) + "\n")
    (c / "receipts" / "publish").mkdir(parents=True, exist_ok=True)
    (c / "receipts" / "publish" / f"{session}.json").write_text(json.dumps({"freeze_sha256": sha, "on_time": True}))


def test_the_unattended_lifecycle_end_to_end(stores, monkeypatch):
    panel = DEMO.synthetic_panel(stores / "fixture")
    root = stores / "life"

    # 1-2. discovery and confirmation; the first confirmation is cut by a simulated power loss
    from research.factor_eval import evaluate_factor
    cut = {"n": 0}

    def power_cut_once(*a, **k):
        if cut["n"] == 0:
            cut["n"] += 1
            raise KeyboardInterrupt("power loss during the look (simulated)")
        return evaluate_factor(*a, **k)
    t, kinds = T0, []
    for _ in range(20):
        try:
            r = LC.step(root, panel, now=t, budget=1, n_boot=40, existing_forward={}, ingest_ledger=False,
                        _evaluate=power_cut_once)
            kinds.append((r.get("heavy") or {}).get("kind"))
        except KeyboardInterrupt:
            kinds.append("INTERRUPTED")                           # the process died; the next step is a restart
        t += timedelta(hours=1)
        if kinds[-1] == "IDLE":
            break
    acts = LC.actions(root)
    assert "INTERRUPTED" in kinds and any(a["kind"] == "RESUMED" for a in acts)
    res = {a["preregistration"]: a for a in acts if a["kind"] == "CONFIRMATION_RESULT"}
    by = {pid.split("-")[3]: a for pid, a in res.items()}
    assert by["reversal_5"]["confirmed"] is True and by["intraday_mean_21"]["confirmed"] is False
    resumed = [c for c in LC.confirmations() if (c["result"] or {}).get("attempt") == 2]
    assert len(resumed) == 1 and "interrupted before any statistic" in resumed[0]["result"]["interruption"]
    lane_file = next((root / "forward" / "lanes").glob("*.json"))
    lane = json.loads(lane_file.read_text())
    assert lane["primitive"] == "reversal_5" and lane["sign"] == 1

    # 3. forward evaluation by the real auto ledger, on freezes committed AFTER the lane's registration
    c = _collector(stores)
    out = stores / "auto"
    out.mkdir()
    (out / "LANES.json").write_text(json.dumps({"lanes_dir": str(root / "forward" / "lanes"),
                                                "observations_dir": str(root / "forward" / "observations")}))
    sessions = [str(d.date()) for d in pd.bdate_range("2027-01-04", periods=40)]
    for s in sessions:
        _session(c, s)
    isins = [f"INE{i:03d}A01011" for i in range(40)]
    rng = np.random.default_rng(5)

    def wide_for(root_, session, eligible):
        idx = pd.bdate_range(end=session, periods=30)
        ret = pd.DataFrame(rng.normal(0, 0.02, (30, len(eligible))), index=idx, columns=eligible)
        return {"ret": ret, "gap_ret": ret * 0.3, "intraday": ret * 0.7}
    monkeypatch.setattr(V, "wide_frames", wide_for)
    formed = []
    for k in (0, 11, 22):
        s = sessions[k]
        committed = datetime.combine(date.fromisoformat(s), datetime.min.time(), IST) + timedelta(hours=19)
        _freeze_committed(c, s, committed)
        rep = A.run(c, out, now=committed + timedelta(minutes=5))
        assert rep["written"] == [s]
        pred = json.loads((out / "predictions" / f"{s}.json").read_text())
        score = {r["isin"]: r["score"] for r in pred["lanes"][lane["lane_id"]]["rows"]}
        # the effect has reversed: the higher the signed score, the WORSE the executable 10-session outcome
        _outcome(c, s, 10, sessions[k + 1:k + 11], {i: -0.01 * score[i] for i in isins})
        formed.append(s)
    obs = A.observe(c, out)
    assert obs["lanes_observed"] == {lane["lane_id"]: 3}
    ics = [json.loads(x)["rank_ic"] for x in
           (root / "forward" / "observations" / f"{lane['lane_id']}.jsonl").read_text().splitlines()]
    assert len(ics) == 3 and all(ic < -0.9 for ic in ics)

    # 4. deterioration -> the CONFIRMED belief decays; a replacement from another family is nominated
    r = LC.step(root, panel, heavy=False, now=t + timedelta(days=30), existing_forward={}, ingest_ledger=False)
    dec = [a for a in r["decay"] if a["kind"] == "DECAYED"]
    assert len(dec) == 1 and dec[0]["lane_id"] == lane["lane_id"] and dec[0]["lane_kind"] == "auto"
    b = SM.get_belief(SM.belief_id(lane["belief"]["statement"], lane["belief"]["signal"]))
    assert b["drift_status"] == "DECAYING" and b["hypothesis_id"] == lane["confirmed_by"]
    nom = json.loads((root / "nominations" / f"{lane['lane_id']}.json").read_text())
    pri = CAT.priors(CAT.load())
    assert pri[nom["mechanism"]]["family"] != pri["M-RV-STR"]["family"]

    # 5. the next heavy step investigates the replacement FIRST (whatever the evidence then says)
    L = Learner(root / "mechanisms.json", pri)
    assert LC.candidates(LC.Paths(root), L)[0]["name"] == nom["nominee"]
    n_before = len(LC.actions(root))
    LC.step(root, panel, now=t + timedelta(days=31), n_boot=40, existing_forward={}, ingest_ledger=False)
    inv = [a for a in LC.actions(root)[n_before:] if a["kind"] == "REPLACEMENT_INVESTIGATED"]
    assert len(inv) == 1 and inv[0]["idea"] == nom["nominee"] and inv[0]["lane_id"] == lane["lane_id"]
    assert LC.actions(root)[n_before:].index(inv[0]) == 0           # before anything else the step did

    # 6. restart safety: nothing decays twice, nothing is re-confirmed, no lane is duplicated
    LC.step(root, panel, heavy=False, now=t + timedelta(days=32), existing_forward={}, ingest_ledger=False)
    acts = LC.actions(root)
    assert sum(a["kind"] == "DECAYED" for a in acts) == 1
    assert len({a["preregistration"] for a in acts if a["kind"] == "CONFIRMATION_RESULT"}) == \
        sum(a["kind"] == "CONFIRMATION_RESULT" for a in acts)
    assert len(list((root / "forward" / "lanes").glob("*.json"))) == 1
