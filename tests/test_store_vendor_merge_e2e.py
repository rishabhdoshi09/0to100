"""Review R4-m2 (25 Dec 2026): end-to-end store path for the per-store vendor merge record.

provisional merge -> finalisation (store holds the provisional sha: UNCONFIRMED) -> re-merge (VENDOR_FINAL) ->
official archive arrives over held vendor rows (UNCONFIRMED until re-merged) -> official rows replace them (OFFICIAL).
Synthetic values and a fake vendor client only; no network, no production runtime."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dual_stage_eod import IST, NEXT, PREV, S, FakeUpstox, _official  # noqa: E402

from data import eod_failover as EF  # noqa: E402


def test_vendor_merge_record_through_finalisation_and_official_supersession(tmp_path, monkeypatch):
    from data import bhavcopy_store as BS
    from product.adaptive.service import _confirmed_vendor_level
    logs = tmp_path
    _official(logs, PREV)
    monkeypatch.setattr(BS, "_BHAV_DIR", logs / "bhav")
    monkeypatch.setattr(BS, "_save_pkl", lambda: None)
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    up = FakeUpstox()
    BS.reset_in_memory_store()
    try:
        EF.acquire(logs, S, client=up)                                     # evening: provisional
        BS._incremental_append([PREV, S])
        prov_sha = BS.vendor_merged_sha(S)
        assert prov_sha and prov_sha == EF._csv_sha(EF.vendor_day_file(logs, S))
        level = _confirmed_vendor_level(logs, store=BS)
        assert level(S) not in ("VENDOR_FINAL", "OFFICIAL")              # provisional never confirms

        up.live_day = NEXT                                                 # morning: finalised file replaces it
        EF.finalize_session(logs, S, NEXT, client=up, now=datetime(2025, 3, 5, 9, 25, tzinfo=IST))
        assert EF.session_level(logs, S) == "VENDOR_FINAL"
        assert _confirmed_vendor_level(logs, store=BS)(S) == "UNCONFIRMED"   # store still holds provisional rows
        assert S in BS._vendor_candidates([S])[1]                          # flagged for re-merge
        BS._incremental_append([S])
        assert BS.vendor_merged_sha(S) == EF._csv_sha(EF.vendor_day_file(logs, S)) != prov_sha
        assert _confirmed_vendor_level(logs, store=BS)(S) == "VENDOR_FINAL"
        assert BS._store["S010"].loc[str(S), "close"] == pytest.approx(110.0)

        _official(logs, S, close=lambda i: 100.25 + i)                    # official archive arrives later
        assert _confirmed_vendor_level(logs, store=BS)(S) == "UNCONFIRMED"   # official on disk, vendor rows held
        assert S.isoformat() in BS._VENDOR_MERGED                          # build_store's `superseded` predicate
        BS._incremental_append([S])
        assert BS.vendor_merged_sha(S) is None
        assert _confirmed_vendor_level(logs, store=BS)(S) == "OFFICIAL"
        assert BS._store["S010"].loc[str(S), "close"] == pytest.approx(110.25)
        assert BS._store_sessions == 2                                     # replaced in place, never a new session
    finally:
        BS.reset_in_memory_store()
