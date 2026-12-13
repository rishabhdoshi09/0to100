"""Research candidates: registered before data, never imputed, features as observed, full honest tracking."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from research.prospective import shadow_research as R
from research.sources import upstox_fundamentals as F
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze, _outcome

IST = timezone(timedelta(hours=5, minutes=30))


def _ratios(intel, isin, pe, roce, at):
    st = F.SnapshotStore(intel / "fundamentals")
    st.put(F.series_id(isin, "key-ratios", {}), isin, "key-ratios", {},
           [{"name": "P/E", "company_value": str(pe)}, {"name": "ROCE", "company_value": f"{roce}%"}], {}, at)


def test_price_candidate_predicts_and_fundamental_candidates_wait_for_their_data(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    rep = R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    st = rep["statuses"]["2026-12-01"]
    assert st["R2_residual_momentum"] == "PREDICTED"
    assert all(st[k] == "FEATURES_UNAVAILABLE" for k in st if k != "R2_residual_momentum")
    p = json.loads((tmp_path / "ledger" / "predictions" / "2026-12-01.json").read_text())
    assert len(p["models"]["R2_residual_momentum"]["book"]) == R.SPEC["top_k"] and p["spec_sha256"] == R.spec_sha256()
    assert R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))["already"] == ["2026-12-01"]


def test_ratios_observed_after_the_freeze_are_invisible(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    intel = tmp_path / "intel"
    early, late = EVENING("2026-11-30"), EVENING("2026-12-02")
    for i in range(40):
        _ratios(intel, f"INE{i:03d}A01011", 10 + i, 5 + i, late)          # all observed AFTER the freeze
    p = R.predict(json.loads((c / "freezes" / "2026-12-01.json").read_text()), "x", now=EVENING("2026-12-01"),
                  as_of=EVENING("2026-12-01"), intel_root=intel, outcomes_present=[])
    assert p["models"]["R1_value_profitability"]["status"] == "FEATURES_UNAVAILABLE"
    for i in range(40):
        _ratios(intel, f"INE{i:03d}A01011", 10 + i, 5 + i, early)
    p = R.predict(json.loads((c / "freezes" / "2026-12-01.json").read_text()), "x", now=EVENING("2026-12-01"),
                  as_of=EVENING("2026-12-01"), intel_root=intel, outcomes_present=[])
    assert p["models"]["R1_value_profitability"]["status"] == "PREDICTED"


def _history(c, ledger, weeks, sign):
    from datetime import date
    s = date(2026, 12, 1)
    sessions = [s + timedelta(days=61 * k) for k in range(weeks)]       # non-overlapping 60-session windows
    for d in sessions:
        _freeze(c, str(d))
    for d in sessions:
        R.run(c, ledger, now=EVENING(str(d)))
    for d in sessions:
        window = [str(d + timedelta(days=j)) for j in range(1, 61)]
        _outcome(c, str(d), 60, window, {f"INE{i:03d}A01011": sign * (i - 20) / 1000 for i in range(40)})
    return sessions


def test_candidates_are_rejected_or_advanced_by_their_registered_rules(tmp_path):
    c = _collector(tmp_path)
    _history(c, tmp_path / "ledger", 8, sign=-1)         # top residual-momentum names do worst every time
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert ev["status"] == "REJECTED" and len(ev["formations"]) >= R.SPEC["candidates"]["R2_residual_momentum"][
        "reject"]["min_formations"]
    assert all(k in R.evaluate(c, tmp_path / "ledger")["candidates"] for k in R.SPEC["candidates"])


def test_rehearsal_roots_are_never_evidence(tmp_path):
    c = _collector(tmp_path)
    cfg = json.loads((c / "CONFIG.json").read_text())
    cfg["ephemeral_test"] = True
    (c / "CONFIG.json").write_text(json.dumps(cfg))
    _history(c, tmp_path / "ledger", 6, sign=1)
    ev = R.evaluate(c, tmp_path / "ledger")
    assert ev["rehearsal"] and ev["candidates"]["R2_residual_momentum"]["formations"] == []



# ------------------------------------------------ independent review (research branch) regressions
def test_every_decision_constant_is_inside_the_spec_hash(monkeypatch):
    h = R.spec_sha256()
    for k, v in (("top_k", 3), ("round_trip_cost", 0.0), ("min_coverage", 0.0)):
        monkeypatch.setitem(R.SPEC, k, v)
        assert R.spec_sha256() != h


def test_raw_momentum_beating_the_candidate_blocks_advancement(tmp_path):
    c = _collector(tmp_path)
    _history(c, tmp_path / "ledger", 14, sign=1)          # raw mom_12_1 (B1) is the best possible ranking
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert not ev["status"].startswith("ADVANCEMENT") and ev["vs_baseline"]["baseline"] == "B1_mom_12_1"


def test_a_withheld_basket_is_skipped_not_a_crash(tmp_path):
    c = _collector(tmp_path)
    _history(c, tmp_path / "ledger", 1, sign=1)
    of = c / "outcomes" / "2026-12-01" / "h60.json"
    res = json.loads(of.read_text())
    res["basket_gross"] = None
    for r in res["rows"]:
        r["excess"] = None
    of.write_text(json.dumps(res))
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert ev["skipped"]["no_basket"] == 1 and ev["formations"] == []


def test_book_names_without_an_outcome_take_the_worst_result_not_dropped():
    g, missing = R._book_gross(["A", "B", "C"], {"A": 0.05, "B": 0.03, "Z": -0.2}, worst=-0.2)
    assert missing == 1 and g == pytest.approx((0.05 + 0.03 - 0.2) / 3)


def test_ledger_refuses_code_changes_after_registration(tmp_path, monkeypatch):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    monkeypatch.setattr(R, "code_sha256", lambda: "0" * 64)
    with pytest.raises(ValueError, match="registered spec and code"):
        R.evaluate(c, tmp_path / "ledger")


def test_cli_runs_the_ledger_and_reports(tmp_path, capsys):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    assert R.main(["run", "--collector-root", str(c), "--out-root", str(tmp_path / "ledger")]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == ["2026-12-01"]
    assert R.main(["evaluate", "--collector-root", str(c), "--out-root", str(tmp_path / "ledger")]) == 0
    assert "candidates" in json.loads(capsys.readouterr().out)


# ------------------------------------------------ spec v3: cross-sectional information (rank IC)
def _ic_history(c, ledger, n, sign):
    """Outcomes equal to +/- the candidate's own predicted rank: IC = +/-1 in every formation."""
    from datetime import date
    s = date(2026, 12, 1)
    sessions = [s + timedelta(days=61 * k) for k in range(n)]
    for d in sessions:
        _freeze(c, str(d))
        R.run(c, ledger, now=EVENING(str(d)))
    for d in sessions:
        pred = json.loads((ledger / "predictions" / f"{d}.json").read_text())
        ranks = {r["isin"]: r["rank"] for r in pred["models"]["R2_residual_momentum"]["rows"]}
        window = [str(d + timedelta(days=j)) for j in range(1, 61)]
        _outcome(c, str(d), 60, window, {i: sign * (rk - 0.5) / 10 for i, rk in ranks.items()})
    return sessions


def test_rank_ic_is_reported_per_formation_and_gives_information_evidence(tmp_path):
    c = _collector(tmp_path)
    _ic_history(c, tmp_path / "ledger", 12, sign=1)
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert all(f["rank_ic"] == pytest.approx(1.0) for f in ev["formations"])
    assert ev["rank_ic"]["ci_lower"] > 0 and ev["information_evidence"] == "SUPPORTED"


def test_wrong_signed_information_is_rejected_by_its_ic(tmp_path):
    c = _collector(tmp_path)
    _ic_history(c, tmp_path / "ledger", 6, sign=-1)
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert ev["rank_ic"]["ci_upper"] < 0 and ev["status"] == "REJECTED"


def test_advancement_needs_information_as_well_as_economics(monkeypatch):
    assert "rank IC" in R.SPEC["advance_rule"] and "rank IC" in R.SPEC["reject_rule"]
    assert R.SPEC["schema"].endswith("/3")



# ------------------------------------------------ code identity covers every first-party dependency
def test_code_identity_covers_the_modules_that_compute_features_and_verdicts():
    closure = set(R.code_closure())
    for rel in ("research/prospective/shadow_research.py", "research/prospective/shadow.py",
                "research/learning/features.py", "research/sources/upstox_fundamentals.py", "research/harness.py"):
        assert rel in closure
    assert not any(c.startswith(("numpy", "pandas")) for c in closure)


def test_code_identity_changes_when_any_dependency_changes(tmp_path):
    import shutil
    for rel in R.code_closure():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(R._REPO / rel, dst)
    before = R.code_sha256(tmp_path)
    assert before == R.code_sha256()                        # identity depends on content, not location
    f = tmp_path / "research/learning/features.py"
    f.write_text(f.read_text() + "\n# a later edit\n")
    assert R.code_sha256(tmp_path) != before


def test_registration_records_the_closure_and_refuses_a_changed_dependency(tmp_path, monkeypatch):
    c = _collector(tmp_path)
    R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    reg = json.loads((tmp_path / "ledger" / "SPEC.json").read_text())
    assert "research/learning/features.py" in reg["code_closure"] and reg["code_sha256"] == R.code_sha256()
    monkeypatch.setattr(R, "code_sha256", lambda root=None: "f" * 64)
    with pytest.raises(ValueError, match="different spec or code"):
        R.run(c, tmp_path / "ledger", now=EVENING("2026-12-02"))



def test_code_identity_covers_every_module_actually_loaded():
    """Review 1 Dec: parent-package __init__ files escaped the static closure. Checked against what a fresh
    interpreter really loads after importing the ledger and every module it imports lazily."""
    import subprocess
    import sys
    code = ("import json, sys, pathlib\n"
            "import research.prospective.shadow_research as R\n"
            "import research.sources.upstox_fundamentals, research.learning.features, research.harness\n"
            "root = R._REPO\n"
            "files = sorted({str(pathlib.Path(m.__file__).resolve().relative_to(root)) for m in list(sys.modules.values())\n"
            "    if getattr(m, '__file__', None) and pathlib.Path(m.__file__).resolve().is_relative_to(root)})\n"
            "print(json.dumps(files))\n")
    # The ledger's own imports, as the research supervisor runs it (research/prospective/ops_supervisor.py
    # _clean_env: PYTHONPATH = the frozen checkout only). This test process may have installed the egress
    # guard (importing `data` does, 13 Dec 2026), which exports its start-up hook (data/_egress_site) to
    # children on PYTHONPATH; that hook is environment, not something the ledger imports.
    import os
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "QT_EGRESS_GUARD"}}
    out = subprocess.run([sys.executable, "-c", code], cwd=R._REPO, capture_output=True, text=True, check=True,
                         env=env)
    loaded = set(json.loads(out.stdout.strip().splitlines()[-1]))
    assert loaded and loaded <= set(R.code_closure()), sorted(loaded - set(R.code_closure()))


def test_relative_imports_and_parent_packages_are_followed(tmp_path):
    pkg = tmp_path / "research" / "prospective"
    pkg.mkdir(parents=True)
    (tmp_path / "research" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "shadow_research.py").write_text("from .helper import f\nfrom ..other import g\n")
    (pkg / "helper.py").write_text("")
    (tmp_path / "research" / "other.py").write_text("")
    assert set(R.code_closure(tmp_path)) == {"research/__init__.py", "research/prospective/__init__.py",
                                              "research/prospective/shadow_research.py",
                                              "research/prospective/helper.py", "research/other.py"}
    # the per-file parse cache must never hide an edit: a new import shows up at once
    (pkg / "helper.py").write_text("import research.late\n")
    (tmp_path / "research" / "late.py").write_text("")
    assert "research/late.py" in R.code_closure(tmp_path)


def test_registration_records_the_environment(tmp_path):
    c = _collector(tmp_path)
    R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    env = json.loads((tmp_path / "ledger" / "SPEC.json").read_text())["environment"]
    assert env["python"] and env["numpy"] and env["pandas"]
