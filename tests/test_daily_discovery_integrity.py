"""Daily discovery research integrity (25 Dec 2026): label horizon/fold boundary and inference on duplicated rows.

Reproduced defects (synthetic data only):
  1. labels were positional: exactly ten bars gave NaN (an eleventh row was required), a missing candle stretched the
     window into the next session, and a decision near the end of a fold read bars past the fold's cutoff;
  2. ``effect`` on duplicated rows returned t ~ 5e15 and p = 0 (duplicate inflation, zero session-level variance).
Every test here fails on the pre-fix code and passes on the fix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research import daily_discovery as DD

SESS = [str(d.date()) for d in pd.bdate_range("2024-01-01", "2024-07-31")]
PLAN = {"entry": 100.5, "stop": 95.0, "target": 110.0}


def _frame(days, sym, base=100.0):
    return pd.DataFrame({"date": pd.to_datetime(days), "open": base, "high": base + 1.0, "low": base - 1.0,
                         "close": base, "volume": 1e5, "deliv_per": 40.0, "symbol": sym})


def _write_inputs(tmp: Path, symbols: dict, decisions: list[str]) -> tuple[Path, Path]:
    """One frame file per exchange session (each holds the whole synthetic history), one candidates line per decision."""
    frames = tmp / "frames"
    frames.mkdir()
    full = pd.concat(list(symbols.values()), ignore_index=True)
    for s in SESS:
        full.to_parquet(frames / f"{s}.parquet", index=False)
    cand = tmp / "candidates.jsonl"
    cand.write_text("".join(json.dumps({"session": s, "top20": [
        dict(PLAN, rank=i + 1, symbol=sym, state="RESEARCH ONLY", ca_in_window=False)
        for i, sym in enumerate(symbols)]}) + "\n" for s in decisions), encoding="utf-8")
    return frames, cand


def _y(table, session, sym):
    row = table[(table["session"] == session) & (table["symbol"] == sym)]
    assert len(row) == 1
    return row.iloc[0]


# ------------------------------------------------------------------------------------------- 1. horizon/boundary --
def test_exactly_ten_sessions_settle_a_label():
    ten = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=pd.bdate_range("2025-01-01", periods=10))
    assert np.isfinite(DD.buy_stop_outcome(ten, 100.5, 95.0, 110.0))       # old code: NaN (needed an 11th row)


def test_label_ending_after_the_fold_cutoff_is_excluded_and_label_end_is_stored(tmp_path):
    frames, cand = _write_inputs(tmp_path, {"SYNA": _frame(SESS, "SYNA")}, ["2024-06-14", "2024-06-17"])
    t = DD.build_table(frames, cand)
    inside = _y(t, "2024-06-14", "SYNA")                                     # window 17 Jun .. 28 Jun
    assert np.isfinite(inside["y"]) and inside["label_end"] == "2024-06-28"
    edge = _y(t, "2024-06-17", "SYNA")                                       # window 18 Jun .. 1 Jul > 30 Jun cutoff
    assert np.isnan(edge["y"]) and edge["label_end"] == "2024-07-01" and edge["label_status"] == "BEYOND_FOLD"


def test_bars_after_the_label_window_never_change_the_label(tmp_path):
    base = _frame(SESS, "SYNA")
    (tmp_path / "a").mkdir()
    a, cand = _write_inputs(tmp_path / "a", {"SYNA": base}, ["2024-06-14"])
    poisoned = base.copy()
    after = poisoned["date"] > pd.Timestamp("2024-06-28")                    # the 11th session onwards
    poisoned.loc[after, ["open", "high", "low", "close"]] = np.nan
    (tmp_path / "b").mkdir()
    b, cand_b = _write_inputs(tmp_path / "b", {"SYNA": poisoned}, ["2024-06-14"])
    ya, yb = _y(DD.build_table(a, cand), "2024-06-14", "SYNA")["y"], _y(DD.build_table(b, cand_b), "2024-06-14", "SYNA")["y"]
    assert np.isfinite(ya) and ya == yb                                       # old code: NaN once the 11th bar is gone


def test_a_missing_candle_is_unknown_never_stretched_and_a_duplicate_session_is_invalid(tmp_path):
    missing = _frame([d for d in SESS if d != "2024-06-05"], "SYNB")
    dup = pd.concat([_frame(SESS, "SYNC"), _frame(["2024-06-05"], "SYNC", base=100.2)], ignore_index=True)
    frames, cand = _write_inputs(tmp_path, {"SYNA": _frame(SESS, "SYNA"), "SYNB": missing, "SYNC": dup}, ["2024-06-03"])
    t = DD.build_table(frames, cand)
    assert np.isfinite(_y(t, "2024-06-03", "SYNA")["y"])
    b, c = _y(t, "2024-06-03", "SYNB"), _y(t, "2024-06-03", "SYNC")
    assert np.isnan(b["y"]) and b["label_status"] == "MISSING_DATA"         # old code: read 18 Jun instead
    assert np.isnan(c["y"]) and c["label_status"] == "INVALID_DATA"


def test_effect_excludes_labels_whose_window_ends_beyond_the_cutoff():
    rows = []
    for k, s in enumerate(SESS[:60]):
        for j in range(3):
            rows.append({"session": s, "symbol": f"S{j}", "rank_bucket": str(j),
                         "y": float(np.sin(k * 1.7 + j)), "label_end": s})
    t = pd.DataFrame(rows)
    hi = SESS[59]
    late = t["session"] >= SESS[50]
    t.loc[late, "label_end"] = SESS[min(len(SESS) - 1, 70)]                   # these windows end after ``hi``
    t2 = t.copy()
    t2.loc[late & (t2["rank_bucket"] == "0"), "y"] += 5.0                     # change only beyond-cutoff labels
    a, b = DD.effect(t, [("rank_bucket", "0")], None, hi), DD.effect(t2, [("rank_bucket", "0")], None, hi)
    assert a == b and a["sessions"] == 50


# ------------------------------------------------------------------------------------------------ 2. statistics --
def _probe(k="2024-06-28"):
    prior = pd.bdate_range(end=k, periods=70)
    return pd.DataFrame([dict(session=str(s.date()), symbol=f"S{j}", y=-.1 if j == 0 else -.3, rank_bucket=str(j),
                              label_end=str(s.date())) for s in prior for j in range(3)])


def test_duplicated_zero_variance_rows_are_insufficient_not_p_zero():
    df = _probe()
    r = DD.effect(pd.concat([df, df]), [("rank_bucket", "0")], None, "2024-06-28")
    assert r is not None and r["p"] is None and r["status"] == "INSUFFICIENT"   # old code: t ~ 5e15, p = 0


def test_duplicates_do_not_change_inference():
    rng = np.random.default_rng(7)
    df = _probe()
    df["y"] = rng.normal(0, 1, len(df))
    one = DD.effect(df, [("rank_bucket", "0")], None, "2024-06-28")
    two = DD.effect(pd.concat([df, df, df.iloc[:20]]), [("rank_bucket", "0")], None, "2024-06-28")
    assert one["p"] is not None and one == two                                # old code: decisions tripled


def test_conflicting_duplicate_decisions_are_dropped_not_averaged():
    rng = np.random.default_rng(8)
    df = _probe()
    df["y"] = rng.normal(0, 1, len(df))
    clash = df.iloc[:6].copy()
    clash["y"] += 3.0                                                         # same (session, symbol), another label
    r = DD.effect(pd.concat([df, clash]), [("rank_bucket", "0")], None, "2024-06-28")
    clean = DD.effect(df.iloc[6:], [("rank_bucket", "0")], None, "2024-06-28")
    assert r == clean


def test_too_few_sessions_is_reported_as_insufficient():
    df = _probe()
    df = df[df["session"] >= df["session"].unique()[-10]]
    r = DD.effect(pd.concat([df] * 10), [("rank_bucket", "0")], None, "2024-06-28")
    assert r is not None and r["p"] is None and r["status"] == "INSUFFICIENT"    # old code: None (no record)


# ----------------------------------------------------------------------------------- ledger, cache, boundaries --
def test_legacy_trials_are_kept_untouched_and_counted_in_bh(tmp_path):
    legacy = tmp_path / "trials.jsonl"
    text = "".join(json.dumps({"fingerprint": f"old{i}", "conditions": [["x_t", "LOW"]], "p": 0.5}) + "\n" for i in range(3))
    legacy.write_text(text, encoding="utf-8")
    t = _probe()
    t["y"] = np.random.default_rng(1).normal(0, 1, len(t))
    out = DD.daily_run(tmp_path, t, budget=5)
    assert legacy.read_text(encoding="utf-8") == text                         # old code appended to it
    assert out["legacy_trials_counted"] == 3 and out["method"] == DD.METHOD
    assert json.loads((tmp_path / "leads.json").read_text())["schema"] == "daily-discovery-leads/1"


def test_a_stale_cached_table_from_the_old_label_method_is_rebuilt(tmp_path):
    frames, cand = _write_inputs(tmp_path, {"SYNA": _frame(SESS, "SYNA")}, ["2024-06-14"])
    state = tmp_path / "state"
    state.mkdir()
    pd.DataFrame({"session": ["2024-06-14"], "symbol": ["SYNA"], "y": [9.9]}).to_parquet(state / "table.parquet")
    st = cand.stat()
    (state / "table.key").write_text(f"{st.st_size}:{st.st_mtime_ns}")       # the pre-fix cache key format
    DD.main(["--state", str(state), "--frames", str(frames), "--candidates", str(cand), "--budget", "1"])
    t = pd.read_parquet(state / "table.parquet")
    assert "label_end" in t and 9.9 not in set(t["y"])


def test_product_does_not_import_research():
    src = (Path(__file__).resolve().parents[1] / "product" / "discovered_strategies.py").read_text(encoding="utf-8")
    assert "from research" not in src and "import research" not in src
