from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from data import corporate_actions_resilient as CAR


def _event(symbol="ABC", ex_date="2026-01-15", factor=2.0, kind="bonus", source="nse_csv"):
    return {
        "symbol": symbol,
        "ex_date": ex_date,
        "record_date": ex_date,
        "factor": factor,
        "type": kind,
        "subject": "fixture",
        "source": source,
        "source_url": "fixture://source",
        "source_tier": 1,
        "fetched_at": "2026-08-28T09:00:00+05:30",
        "verification": "official_single_source",
        "provenance": [{"source": source, "source_url": "fixture://source", "fetched_at": "x"}],
    }


def test_share_count_parser_handles_bonus_split_and_consolidation():
    assert CAR.parse_share_count_action("Bonus 1:1") == ("bonus", 2.0)
    assert CAR.parse_share_count_action(
        "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
    ) == ("split", 5.0)
    assert CAR.parse_share_count_action(
        "Consolidation of equity shares from Rs 1 per share to Rs 10 per share"
    ) == ("consolidation", 0.1)
    assert CAR.parse_share_count_action("Dividend - Rs 10 Per Share") is None


def test_csv_fallback_can_complete_all_required_windows(tmp_path):
    events = tmp_path / "ca_events.json"
    coverage = tmp_path / "ca_coverage.json"
    calls = {"json": 0, "csv": 0}

    def json_fail(start, end):
        calls["json"] += 1
        raise RuntimeError("403")

    def csv_ok(start, end):
        calls["csv"] += 1
        # A valid official window may contain zero share-count events.
        return [_event(ex_date=start.isoformat())] if calls["csv"] == 1 else []

    result = CAR.refresh_events_resilient(
        years=1,
        today=date(2026, 8, 28),
        events_path=events,
        coverage_path=coverage,
        nse_json_fetcher=json_fail,
        nse_csv_fetcher=csv_ok,
        bse_fetcher=lambda *_: (_ for _ in ()).throw(AssertionError("BSE should not be needed")),
        sleep_fn=lambda _s: None,
        budget_s=30,
    )

    assert calls["json"] >= 2
    assert calls["csv"] >= 2
    assert result["coverage_complete"] is True
    assert result["n_events"] == 1
    stored = json.loads(events.read_text())
    assert stored[0]["factor"] == 2.0


def test_one_failed_window_does_not_abort_later_windows(tmp_path):
    events = tmp_path / "ca_events.json"
    coverage = tmp_path / "ca_coverage.json"
    seen = []
    first_start = {"value": None}

    def _is_first(start):
        if first_start["value"] is None:
            first_start["value"] = start
        return start == first_start["value"]

    def json_fetch(start, end):
        seen.append((start, end))
        if _is_first(start):
            raise RuntimeError("first window unavailable")
        return []

    def csv_fetch(start, end):
        if _is_first(start):
            raise RuntimeError("csv also unavailable")
        return []

    def bse_fetch(start, end):
        if _is_first(start):
            raise RuntimeError("bse also unavailable")
        return []

    result = CAR.refresh_events_resilient(
        years=1,
        today=date(2026, 8, 28),
        events_path=events,
        coverage_path=coverage,
        nse_json_fetcher=json_fetch,
        nse_csv_fetcher=csv_fetch,
        bse_fetcher=bse_fetch,
        sleep_fn=lambda _s: None,
        budget_s=30,
    )

    assert len({start for start, _end in seen}) > 1, "historical walk must continue after an individual window fails"
    assert result["coverage_complete"] is False
    raw = json.loads(coverage.read_text())
    assert any(not row["success"] for row in raw["windows"].values())
    assert any(row["success"] for row in raw["windows"].values())


def test_conflicting_official_factors_fail_closed():
    existing = [_event(factor=2.0, source="nse_api")]
    incoming = [_event(factor=3.0, source="bse_api")]
    merged, conflicts = CAR.merge_verified_events(existing, incoming)
    assert merged == []
    assert conflicts and conflicts[0]["factors"] == [2.0, 3.0]


def test_duplicate_official_sources_merge_provenance_without_double_adjustment():
    existing = [_event(factor=2.0, source="nse_api")]
    incoming = [_event(factor=2.0, source="bse_api")]
    merged, conflicts = CAR.merge_verified_events(existing, incoming)
    assert not conflicts
    assert len(merged) == 1
    assert merged[0]["factor"] == 2.0
    assert merged[0]["verification"] == "official_cross_verified"
    assert {p["source"] for p in merged[0]["provenance"]} == {"nse_api", "bse_api"}


def test_nonempty_ledger_does_not_claim_complete_coverage(tmp_path):
    events = tmp_path / "ca_events.json"
    coverage = tmp_path / "ca_coverage.json"
    events.write_text(json.dumps([_event()]))
    status = CAR.coverage_status(
        years=1,
        today=date(2026, 8, 28),
        events_path=events,
        coverage_path=coverage,
    )
    assert status["available"] is True
    assert status["coverage_complete"] is False
    assert status["missing_windows"]


# ── QT-12: coverage is bound to the exact events it vouches for ──────────────

def _refresh(tmp_path, *, crash_on_events=False, monkeypatch=None):
    events = tmp_path / "ca_events.json"
    coverage = tmp_path / "ca_coverage.json"
    if crash_on_events:
        real = CAR._atomic_json

        def flaky(path, payload):
            if Path(path) == events:
                raise OSError("power cut before the events write")
            return real(path, payload)

        monkeypatch.setattr(CAR, "_atomic_json", flaky)
    CAR.refresh_events_resilient(
        years=1, today=date(2026, 8, 28), events_path=events, coverage_path=coverage,
        nse_json_fetcher=lambda s, e: [_event(ex_date=s.isoformat())],
        nse_csv_fetcher=lambda s, e: [], bse_fetcher=lambda s, e: [], sleep_fn=lambda _s: None, budget_s=30)
    return events, coverage


def test_a_completed_refresh_binds_coverage_to_its_events(tmp_path):
    events, coverage = _refresh(tmp_path)
    cov = json.loads(coverage.read_text())
    assert cov["events_sha256"] == CAR.events_digest(events)
    assert CAR.coverage_binding(cov, events) == "BOUND"
    assert CAR.coverage_status(years=1, events_path=events, coverage_path=coverage,
                               today=date(2026, 8, 28))["events_binding"] == "BOUND"


def test_an_interrupted_refresh_never_vouches_for_older_events(tmp_path, monkeypatch):
    events, coverage = tmp_path / "ca_events.json", tmp_path / "ca_coverage.json"
    events.write_text(json.dumps([]))                         # an older events generation
    with pytest.raises(OSError):
        _refresh(tmp_path, crash_on_events=True, monkeypatch=monkeypatch)
    # Commit protocol (overnight review E-05): a window is recorded only after its
    # events are durable, so a crash on the events write records no window at all.
    cov = json.loads(coverage.read_text()) if coverage.exists() else {}
    assert CAR.trusted_windows(cov, events) == {}
    assert not CAR.coverage_status(years=1, events_path=events, coverage_path=coverage,
                                   today=date(2026, 8, 28))["coverage_complete"]


def test_a_changed_events_file_is_a_mismatch(tmp_path):
    events, coverage = _refresh(tmp_path)
    events.write_text(events.read_text().replace("2.0", "3.0"))
    assert CAR.coverage_binding(json.loads(coverage.read_text()), events) == "MISMATCH"


def test_the_pit_loader_trusts_only_bound_coverage(tmp_path, monkeypatch):
    import pickle
    from research import edge_diagnosis as ED

    logs = tmp_path / "logs"
    (logs / "bhav").mkdir(parents=True)
    (logs / "bhav" / "store_cache.pkl").write_bytes(pickle.dumps({"store": {}}))
    events, coverage = logs / "ca_events.json", logs / "ca_coverage.json"
    events.write_text(json.dumps([_event()]))
    windows = {"windows": {"w": {"success": True, "covered_from": "2025-01-01", "covered_to": "2026-11-19"}}}
    coverage.write_text(json.dumps(windows))                  # legacy: no digest
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path))
    assert ED.load_copy(tmp_path)["coverage"] == {}
    assert ED.load_copy(tmp_path, accept_unbound_coverage=True)["coverage_binding"] == "UNBOUND"
    coverage.write_text(json.dumps({**windows, "events_sha256": "f" * 64}))
    assert ED.load_copy(tmp_path, accept_unbound_coverage=True)["coverage"] == {}   # MISMATCH: never
    coverage.write_text(json.dumps({**windows, "events_sha256": CAR.events_digest(events)}))
    assert ED.load_copy(tmp_path)["coverage"] == {}         # bound, but before the commit protocol (E-05)
    committed = {"windows": {"w": {**windows["windows"]["w"], "events_committed": True}}}
    coverage.write_text(json.dumps({**committed, "commit_protocol": CAR.COMMIT_PROTOCOL,
                                    "events_sha256": CAR.events_digest(events)}))
    loaded = ED.load_copy(tmp_path)
    assert loaded["coverage_binding"] == "BOUND" and ED.coverage_span(loaded["coverage"])[0] == "2025-01-01"


def test_non_equity_bonus_ratios_are_never_share_count_factors():
    # Verbatim official subjects: these transfer value but leave the ordinary
    # share count unchanged; reading them as factors halves (or divides by 22)
    # every pre-ex price.
    for subject in ("Scheme Of Arrangement - Bonus Debentures 1:1", "Sch Of Agmt- Bonus Deb1:1",
                    "Bonus Preference Shares 21:1", "Bonus 1 Dvr : 10 Eq Share", "Bonus 1:1 on NCRPS"):
        assert CAR.parse_share_count_action(subject) is None, subject
    assert CAR.parse_share_count_action("Bonus- 1:2") == ("bonus", 1.5)
    assert CAR.parse_share_count_action("Bonus Issue 1 : 1") == ("bonus", 2.0)


@pytest.mark.parametrize(("subject", "factor"), [
    ("Bonus 1:2 on Equity Shares (Preference Shares Excluded)", 1.5),
    ("Sub-Division of Equity Shares From Rs 10 To Rs 2 (Face Value of Preference Shares Unchanged)", 5.0),
])
def test_equity_action_survives_preference_share_qualification(subject, factor):
    # QT-07: the non-equity guard must not drop an ordinary action that names another class
    rows = CAR._rows_from_nse_payload([{"symbol": "AAA", "series": "EQ", "exDate": "03-May-2023",
                                        "subject": subject}], source="nse_api")
    assert [row["factor"] for row in rows] == [factor]
    assert CAR.parse_share_count_action("Bonus 1:1 In Debentures") is None
