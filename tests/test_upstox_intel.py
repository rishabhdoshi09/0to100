"""News and depth logs: as observed, deduplicated, bounded, outside any checkout. Synthetic values only."""
from __future__ import annotations

import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from data import upstox_client as U
from research.sources import upstox_intel as I

IST = timezone(timedelta(hours=5, minutes=30))
T = datetime(2026, 12, 7, 15, 5, tzinfo=IST)


class Fake:
    def __init__(self, news=None, quotes=None):
        self._news, self._quotes, self.calls = news or {}, quotes or {}, []

    def news(self, keys, page_number=1, page_size=100):
        self.calls.append(("news", tuple(keys), page_number))
        return U.Response({k: self._news.get(k, []) for k in keys}, {"source_id": "upstox_api"})

    def quotes(self, keys, kind="quotes", interval=None):
        self.calls.append(("quotes", len(keys)))
        return U.Response({k.replace("|", ":"): {"instrument_token": k, **self._quotes} for k in keys}, {})


def _art(link, ms):
    return {"heading": "h", "summary": "s", "article_link": link, "published_time": ms}


def test_news_records_first_sighting_links_and_a_never_early_event_clock(tmp_path):
    pub = int(datetime(2026, 12, 7, 9, 0, tzinfo=IST).timestamp() * 1000)
    fake = Fake(news={"NSE_EQ|A": [_art("u1", pub)], "NSE_EQ|B": [_art("u1", pub), _art("u2", pub + 1)]})
    rep = I.news_run(tmp_path / "n", fake, ["NSE_EQ|A", "NSE_EQ|B"], now=T)
    assert rep["new_articles"] == 2 and rep["new_links"] == 1 and rep["requested"] == 1
    again = I.news_run(tmp_path / "n", fake, ["NSE_EQ|A", "NSE_EQ|B"], now=T + timedelta(hours=1))
    assert again["new_articles"] == 0 and again["new_links"] == 0
    arts = [r for r in I._Store(tmp_path / "n", "articles.jsonl").lines() if r["kind"] == "ARTICLE"]
    assert all(r["event_clock"] == T.isoformat() for r in arts)              # seen later than published
    future = int((T + timedelta(hours=2)).timestamp() * 1000)
    assert I.event_clock(future, T) > T.isoformat()                          # publication later than sighting


def test_news_is_capped_per_day(tmp_path):
    keys = [f"NSE_EQ|K{i}" for i in range(30 * 200)]
    fake = Fake()
    rep = I.news_run(tmp_path / "n", fake, keys, now=T, budget=1000)
    assert rep["requested"] == I.NEWS_MAX_PER_DAY == len(fake.calls)
    assert I.news_run(tmp_path / "n", fake, keys, now=T, budget=1000)["requested"] == 0


def test_depth_once_per_session_inside_the_window_and_features(tmp_path):
    q = {"last_price": 100.0, "lower_circuit_limit": 80.0, "upper_circuit_limit": 120.0,
         "depth": {"buy": [{"price": 99.9, "quantity": 300}], "sell": [{"price": 100.1, "quantity": 100}]}}
    fake = Fake(quotes=q)
    keys = [f"NSE_EQ|K{i}" for i in range(1200)]
    assert I.depth_run(tmp_path / "d", fake, keys, now=T.replace(hour=11))["skipped"] == "NOT_DUE"
    rep = I.depth_run(tmp_path / "d", fake, keys, now=T)
    assert rep["requested"] == 3 and rep["returned"] == 1200
    assert I.depth_run(tmp_path / "d", fake, keys, now=T + timedelta(minutes=5))["skipped"] == "NOT_DUE"
    f = I.depth_features(q)
    assert f["spread_bp"] == pytest.approx(20.0) and f["imbalance_5"] == pytest.approx(0.5)
    assert f["circuit_proximity"] == pytest.approx(0.2)


def test_validation_is_independent_bounded_and_honest():
    pub = int((datetime.now(timezone.utc) - timedelta(days=1)).timestamp() * 1000)
    ok = I.validate("news", Fake(news={"NSE_EQ|A": [_art("u", pub)]}), sample_isins=["A"])
    assert ok["pass"] and ok["requests"] == 1
    stale = I.validate("news", Fake(news={"NSE_EQ|A": [_art("u", pub - 30 * 86400000)]}), sample_isins=["A"])
    assert not stale["pass"]
    no_depth = I.validate("depth", Fake(quotes={"prev_close_price": 1.0}), sample_isins=["A"])
    assert not no_depth["pass"] and no_depth["checks"]["depth_present"] is False


def test_stores_refuse_a_checkout(tmp_path):
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(ValueError, match="checkout"):
        I.news_run(repo / "n", Fake(), ["NSE_EQ|A"], now=T)


def test_f07_checkout_guard_checks_the_path_written(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    try:
        I.news_run("~/provider", Fake(), ["NSE_EQ|A"], now=T)
    except ValueError:
        pass
    assert not (repo / "~" / "provider" / "raw").exists()
