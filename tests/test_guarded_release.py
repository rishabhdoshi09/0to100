import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from data.credit_ledger import SharedLedger
from scripts.prepare_dalalos import pilot, plan, requests_for, validate
from research.replay import diagnosis


def test_matched_turnover_and_hac():
    dates = pd.bdate_range("2024-01-01", periods=40)
    rows = pd.DataFrame(dict(date=dates, symbol=[str(i) for i in range(40)], bs_filled=[1, 0] * 20,
                             bs_fill=100., bs_exit=101., bs_capital=100000., bs_y=.014, bs_exit_off=1))
    # Duplicate fills blocked by the name cap cannot change matched gross or costs.
    pf = diagnosis.portfolio(pd.concat([rows, rows.assign(bs_exit=200., bs_y=1.)]))
    assert pf["trades"] == 20 and pf["skipped_by_caps"]["trades"] == 20
    ex = pf["execution"]
    years = (dates[-1] - dates[0]).days / 365.25
    assert ex["sessions"] == 40
    assert ex["two_way_turnover_rupees_per_year"] * years == pytest.approx(4020000.)
    assert ex["gross_rupees_per_year"] * years == pytest.approx(20000.)
    assert ex["execution_drag_rupees_per_year"] * years == pytest.approx(-6000.)
    assert pf["rupees_per_year"] * years == pytest.approx(14000.)
    lo, hi = ex["annual_net_95pct_hac"]
    assert lo < pf["rupees_per_year"] < hi


BATCH = requests_for("RELIANCE", "2025-10-01", "2025-10-31", 7)


def test_no_purchase_without_ledger_or_key(tmp_path):
    assert {x["action"] for x in plan(SharedLedger(tmp_path, "cloud"), BATCH, 1)} == {"BLOCKED"}
    for key in (None, "test"):
        with pytest.raises(ValueError):
            pilot(tmp_path, BATCH, 1, key)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        requests_for("RELIANCE", "2025-10-01", "2025-11-01", 7)


def imported(tmp_path, spent):
    mac = SharedLedger(tmp_path / "mac", "mac")
    path = mac.root / "dalalos-history" / "requests.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), path="/other", credits=spent)))
    mac.export(tmp_path / "exchange.tar.gz")
    cloud = SharedLedger(tmp_path / "cloud", "cloud")
    cloud.import_export(tmp_path / "exchange.tar.gz")
    return cloud


@pytest.mark.parametrize("spent,maximum", [(16498, 1), (1, 2000)])
def test_batch_reserve(tmp_path, spent, maximum):
    assert [r["action"] for r in plan(imported(tmp_path, spent), BATCH, maximum)] == ["BUY", "BUY", "REFUSED_BUDGET"]


def test_crash_preserves_unresolved_debit(tmp_path, monkeypatch):
    cloud = imported(tmp_path, 1)
    def offline(*args, **kw):
        raise TimeoutError()
    monkeypatch.setattr("research.sources.dalalos_client.Client.get", offline)
    with pytest.raises(TimeoutError):
        pilot(cloud.root, BATCH, 1, "test")
    with pytest.raises(ValueError, match="prior request"):
        pilot(cloud.root, BATCH, 1, "test")


def test_dataset_gates():
    d = dict(trade_date="2025-10-02", series="EQ", volume=100, deliv_pct=40, deliv_qty=40)
    cash = dict(trade_date=d["trade_date"], fii_buy=10, fii_sell=4, fii_net=6, dii_buy=2, dii_sell=3, dii_net=-1)
    parts = [dict(trade_date="2026-12-10", client_type=k, oi=dict(fut_idx_long=4, fut_idx_short=4))
             for k in ("CLIENT", "PRO", "FII", "DII")]
    for (kind, _, params), good, bad in zip(BATCH, [[d], [cash], parts],
                                            [[dict(d, deliv_qty=80)], [dict(cash, dii_net=1)], parts[:-1]]):
        assert validate(kind, params, {"data": {"results": good}}) == len(good)
        for rows in (bad, good + good, []):
            with pytest.raises(ValueError):
                validate(kind, params, {"data": rows})


def test_frozen_predictions_compare_without_refitting():
    from tests.test_alpha_discovery_release import _replay_frame
    from scripts.reconcile_cached_replay import compare
    frame = _replay_frame(days=40, n=10)
    frame["bs_fill"] = 100.
    frame["bs_exit"] = 100. * (1 + frame.bs_r / 16.)
    frame["mom_12_1"] = frame.desk_score
    scores = frame[["date", "symbol"]].assign(score_ridge=frame.desk_score)
    report = compare(frame, scores)
    assert report["ridge_minus_momentum"]["mean"] == pytest.approx(0.)
    for name in ("ridge", "production", "momentum"):
        arm = report[name]
        assert arm["gross_r_per_slot"]["mean"] + arm["execution_drag_r_per_slot"]["mean"] == pytest.approx(arm["net_r_per_slot"]["mean"])
    diag = diagnosis.run(frame=frame)
    assert diag["waterfall"]["total_r_per_slot"] + sum(diag["slot_to_trade_bridge_r"].values()) == pytest.approx(diag["portfolio"]["r_per_trade"])
    with pytest.raises(ValueError):
        compare(frame, scores.iloc[::-1])
    with pytest.raises(ValueError):
        compare(frame, scores.assign(date=pd.Timestamp("2025-11-01")))


def test_private_handoff_refuses_missing_or_altered_originals(tmp_path):
    import hashlib
    import zipfile
    from scripts.pack_alpha_evidence import REQUIRED, pack
    repo, out = tmp_path / "private", tmp_path / "transfer.zip"
    with pytest.raises(ValueError, match="Missing originals"):
        pack(repo, out)
    for n in REQUIRED:
        f = repo / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{"fixture":true}')
        if n.endswith("lead_ALR-L1.json"):
            lead = f
    row = {"id": "ALR-L1", "lane": "SHADOW"}
    lead.write_text(json.dumps(dict(row, sha256="changed")))
    with pytest.raises(ValueError, match="integrity"):
        pack(repo, out)
    assert not out.exists()
    lead.write_text(json.dumps(dict(row, sha256=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest())))
    (repo / ".env").write_text("excluded")
    pack(repo, out)
    with zipfile.ZipFile(out) as z:
        assert set(z.namelist()) == set(REQUIRED) | {"sha256.json"}
    with pytest.raises(FileExistsError):
        pack(repo, out)
