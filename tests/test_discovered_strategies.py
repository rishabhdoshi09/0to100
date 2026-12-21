"""Registered leads feed the NEW_STRATEGY exploration bucket only through the desk's own cards and plans."""
from __future__ import annotations

import gzip
import json

from product import discovered_strategies as DS


def _setup(tmp_path, *, status="PREDICTED", direction="LONG"):
    preds = tmp_path / "predictions"
    preds.mkdir(parents=True)
    for day, book in (("2026-12-18", ["INE000A"]), ("2026-12-21", ["INE111B", "INE222C"]), ("2026-12-22", ["INE333D"])):
        (preds / f"{day}.json").write_text(json.dumps({"freeze_session": day, "spec_sha256": "s",
                                                       "lanes": {"M1": {"status": status, "book": book}}}))
    isin = tmp_path / "NSE.json.gz"
    isin.write_bytes(gzip.compress(json.dumps([
        {"segment": "NSE_EQ", "isin": i, "trading_symbol": s} for i, s in
        (("INE000A", "OLD"), ("INE111B", "ALPHA"), ("INE222C", "BETA"), ("INE333D", "FUTURE"))]).encode()))
    return {"sources": [{"id": "V6-M1", "predictions": str(preds), "lane": "M1", "direction": direction, "isin_map": str(isin)}]}


def test_only_the_formation_from_the_previous_close_is_used(tmp_path):
    DS._ISIN_CACHE.clear()
    cfg = _setup(tmp_path)
    leads = DS.load_leads("2026-12-22", config=cfg, previous_session="2026-12-21")
    assert sorted(leads) == ["ALPHA", "BETA"] and leads["ALPHA"]["formation"] == "2026-12-21"   # never FUTURE (formed later)
    assert DS.load_leads("2026-12-22", config=cfg, previous_session="2026-12-19") == {}           # stale formation refused


def test_avoid_lanes_unpredicted_lanes_and_broken_config_yield_nothing(tmp_path, monkeypatch):
    DS._ISIN_CACHE.clear()
    assert DS.load_leads("2026-12-22", config=_setup(tmp_path / "a", direction="AVOID")) == {}
    DS._ISIN_CACHE.clear()
    assert DS.load_leads("2026-12-22", config=_setup(tmp_path / "b", status="FEATURES_UNAVAILABLE")) == {}
    assert DS.load_leads("2026-12-22", config={"sources": [{"direction": "LONG"}]}) == {}
    monkeypatch.delenv("QT_DISCOVERED_LEADS_FILE", raising=False)
    assert DS.load_leads("2026-12-22") == {}


def test_tagging_keeps_the_desk_plan(tmp_path):
    DS._ISIN_CACHE.clear()
    leads = DS.load_leads("2026-12-22", config=_setup(tmp_path))
    cards = [{"symbol": "ALPHA", "entry": 100.0, "stop": 95.0, "target": 112.0}, {"symbol": "OTHER", "entry": 50.0}]
    assert DS.tag_cards(cards, leads) == 1
    assert cards[0]["discovered_strategy"] == "V6-M1" and cards[0]["entry"] == 100.0 and "discovered_strategy" not in cards[1]
