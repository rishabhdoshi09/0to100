"""Data inventory and the data sufficiency matrix.

    PYTHONPATH=. python -m data.sufficiency [--write]

For every dataset the research needs: what is held, what is missing, which hypotheses depend on it, where it can
lawfully be obtained, what it is expected to be worth, and whether acquiring it is worthwhile. The inventory is
read from the stores' own manifests; nothing is fetched here.

A dataset RELEASES the research that waits on it only when it is both held and has passed its validation gate
(``gate_passed``). research.allocator reads ``ready()`` on every run, so the release needs no manual step.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

HELD, PARTIAL, MISSING, UNAVAILABLE, QUARANTINED = "HELD", "PARTIAL", "MISSING", "UNAVAILABLE", "QUARANTINED"
SNAPSHOT = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12" / "data_sufficiency.json"
DALALOS_GATE = "needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits"

# dataset -> (what it is, hypotheses that need it, lawful source, expected research value, worth acquiring, why)
CATALOGUE: dict[str, dict] = {
    "daily_prices": {"what": "Daily adjusted OHLCV, NSE equities", "needs": ["every price-volume mechanism", "the historical replay"],
                     "source": "Upstox history (free); official bhavcopy archive going forward", "value": "HIGH", "worth": "HELD",
                     "why": "The base of every study."},
    "index_sector_history": {"what": "Daily history of NSE broad, sector and strategy indices", "needs": ["sector rotation", "relative strength", "market regime"],
                             "source": "Upstox history (free)", "value": "MEDIUM", "worth": "HELD", "why": "Used for sector strength and regime labels."},
    "india_vix": {"what": "India VIX daily", "needs": ["volatility-conditioned entries", "index F&O context"], "source": "Upstox history (free)",
                  "value": "MEDIUM", "worth": "HELD", "why": "Conditioning variable; alone it found nothing."},
    "intraday_bars": {"what": "30-minute bars, Nifty, Bank Nifty and 150 liquid F&O names", "needs": ["opening range", "gap behaviour", "VWAP", "intraday momentum"],
                      "source": "Upstox history (free); storage capped at 15 GB", "value": "LOW-MEDIUM", "worth": "EXTEND ONLY ON EVIDENCE",
                      "why": "The first intraday programme found no candidate after costs; finer bars are fetched only if a mechanism asks for them."},
    "delisted_names": {"what": "Price history of names no longer listed", "needs": ["an unbiased replay", "momentum and breakout studies"],
                       "source": "DalalOS; the official archive held on the Mac", "value": "HIGH", "worth": "YES",
                       "why": "Upstox serves 12 of 1,724 suspended or delisted names, so every backtest here is survivorship-limited."},
    "delivery_volume": {"what": "Daily delivery quantity and share", "needs": ["delivery and price-volume divergence", "accumulation", "lane V5-N3", "institutional participation"],
                        "source": "DalalOS history; official bhavcopy going forward", "value": "HIGH", "worth": "YES",
                        "why": "An untested, economically distinct family; the replay scanner ran without it."},
    "corporate_actions": {"what": "Splits, bonuses, dividends with ex-dates", "needs": ["clean returns", "event reactions"],
                          "source": "Upstox adjusted series (held); DalalOS file failed its gate", "value": "MEDIUM", "worth": "NO (current source)",
                          "why": "The adjusted series plus a 45% jump mask is used; the DalalOS corporate-action dataset failed validation."},
    "fno_open_interest": {"what": "Futures and options open interest by contract, participant-wise positioning", "needs": ["derivatives positioning", "index F&O direction"],
                          "source": "DalalOS; Zerodha session going forward", "value": "MEDIUM-HIGH", "worth": "YES",
                          "why": "No derivatives-positioning hypothesis can be tested without history."},
    "institutional_flows": {"what": "FII and DII daily net flows", "needs": ["institutional participation", "breadth and liquidity shocks"],
                            "source": "DalalOS", "value": "MEDIUM", "worth": "YES, AFTER DELIVERY AND DELISTED", "why": "Market-level series: few independent observations."},
    "bulk_block_deals": {"what": "Bulk and block deals", "needs": ["event reactions", "institutional participation"], "source": "DalalOS",
                         "value": "MEDIUM", "worth": "YES, AFTER DELIVERY AND DELISTED", "why": "Sparse events; needs delisted names to be unbiased."},
    "announcements_results": {"what": "Result dates and corporate announcements with timestamps", "needs": ["event reactions", "post-earnings drift"],
                              "source": "none validated (DalalOS results clocks failed their gate)", "value": "HIGH", "worth": "NOT YET",
                              "why": "Timestamps must be trustworthy to the session; the only source held failed validation."},
    "crude_usdinr": {"what": "Crude oil and USDINR daily", "needs": ["macro context factors"], "source": "Upstox (MCX and currency contracts, active series only)",
                     "value": "LOW", "worth": "NO", "why": "The recorded factor-usefulness report found no incremental use for context factors."},
    "bid_ask_depth": {"what": "Historical bid, ask and depth", "needs": ["execution realism", "intraday entries"], "source": "no permitted historical source; Zerodha session going forward",
                      "value": "MEDIUM", "worth": "FORWARD ONLY", "why": "Collected only while a Zerodha session is live."},
    "option_chains_iv": {"what": "Historical option chains with IV and Greeks", "needs": ["index options selection", "volatility risk premium"],
                         "source": "no permitted historical source; Zerodha session going forward", "value": "MEDIUM", "worth": "FORWARD ONLY",
                         "why": "Collected only while a Zerodha session is live."},
    "fundamentals": {"what": "Point-in-time fundamentals", "needs": ["quality and value factors"], "source": "DalalOS file failed its gate",
                     "value": "MEDIUM", "worth": "NO (current source)", "why": "Not survivorship-complete; failed validation."},
    "global_markets": {"what": "Global index and rates series", "needs": ["overnight lead-lag"], "source": "no permitted source registered",
                       "value": "LOW-MEDIUM", "worth": "NOT YET", "why": "No source with established permission."},
}
PAID = ("delisted_names", "delivery_volume", "fno_open_interest", "institutional_flows", "bulk_block_deals")


def _manifest(root: Path) -> dict:
    """Counts and date span of the OK chunks in an Upstox store manifest (the store's own record, no body is opened)."""
    path = root / "manifest.jsonl"
    out = {"present": path.exists(), "ok": 0, "instruments": 0, "first": None, "last": None, "intervals": []}
    if not path.exists():
        return out
    keys, intervals = set(), set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("n"):
                continue
            out["ok"] += 1
            keys.add(r.get("instrument_key"))
            intervals.add(str(r.get("interval")))
            f, l = str(r.get("first") or "")[:10], str(r.get("last") or "")[:10]
            out["first"] = min(x for x in (out["first"], f) if x) if f else out["first"]
            out["last"] = max(x for x in (out["last"], l) if x) if l else out["last"]
    out["instruments"], out["intervals"] = len(keys), sorted(intervals)
    try:
        out["bytes"] = sum(p.stat().st_size for p in (root / "raw").rglob("*") if p.is_file())
    except OSError:
        out["bytes"] = None
    return out


def inventory() -> dict:
    """Everything held on this machine, by store."""
    roots = {"daily_prices": os.environ.get("QT_UPSTOX_EQUITY_ROOT") or "/root/qt_upstox",
             "index_sector_history": os.environ.get("QT_UPSTOX_CONTEXT_ROOT") or "/root/qt_upstox_ctx",
             "intraday_bars": os.environ.get("QT_UPSTOX_INTRADAY_ROOT") or "/root/qt_upstox_intraday"}
    inv = {k: dict(_manifest(Path(v)), root=v) for k, v in roots.items()}
    try:
        from data.credit_ledger import SharedLedger
        inv["dalalos_ledger"] = SharedLedger().status()
    except Exception as exc:
        inv["dalalos_ledger"] = {"error": type(exc).__name__}
    try:
        from data import bhavcopy_store as bs
        days = bs._dates_on_disk()
        inv["official_bhavcopy_archive"] = {"sessions": len(days), "first": str(days[0]) if days else None, "last": str(days[-1]) if days else None}
    except Exception as exc:
        inv["official_bhavcopy_archive"] = {"error": type(exc).__name__}
    return inv


def gates_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "research" / "data_gates.json"


def gate_passed(dataset: str) -> bool:
    try:
        return bool(json.loads(gates_path().read_text(encoding="utf-8")).get(dataset, {}).get("passed"))
    except (OSError, ValueError):
        return False


def record_gate(dataset: str, passed: bool, checks: dict) -> None:
    """Called by an acquisition job after it validates what arrived. A dataset that fails stays quarantined."""
    path = gates_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data[dataset] = {"passed": bool(passed), "checks": checks, "at": datetime.now(timezone.utc).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(data, indent=1))


def matrix(inv: dict | None = None) -> list[dict]:
    inv = inv if inv is not None else inventory()
    rows = []
    for key, c in CATALOGUE.items():
        held = inv.get(key) or {}
        if key in ("daily_prices", "index_sector_history", "intraday_bars"):
            state = HELD if held.get("ok") else MISSING
            if key == "intraday_bars" and held.get("ok"):
                state = PARTIAL
            cover = f"{held.get('instruments', 0)} instruments, {held.get('first')} to {held.get('last')}" if held.get("ok") else "nothing on this machine"
        elif key == "india_vix":
            ctx = inv.get("index_sector_history") or {}
            state, cover = (HELD, f"inside the index store, {ctx.get('first')} to {ctx.get('last')}") if ctx.get("ok") else (MISSING, "nothing on this machine")
        elif key == "delisted_names":
            state, cover = PARTIAL, "12 of 1,724 suspended or delisted names served by Upstox"
        elif key == "corporate_actions":
            state, cover = PARTIAL, "adjusted prices held; event file quarantined"
        elif key in ("announcements_results", "fundamentals"):
            state, cover = QUARANTINED, "source failed its validation gate"
        elif key in ("bid_ask_depth", "option_chains_iv", "global_markets"):
            state, cover = UNAVAILABLE, "no permitted historical source"
        else:
            state, cover = (HELD, "arrived and validated") if gate_passed(key) else (MISSING, "not held")
        ok = state == HELD or (state == PARTIAL and key in ("intraday_bars", "corporate_actions")) or gate_passed(key)
        rows.append({"dataset": key, "what": c["what"], "state": state, "coverage": cover, "needed_by": c["needs"], "lawful_source": c["source"],
                     "expected_value": c["value"], "worth_acquiring": c["worth"], "why": c["why"], "releases_research": bool(ok),
                     "blocked_on": DALALOS_GATE if key in PAID and not ok else ""})
    return rows


def ready(dataset: str, rows: list[dict] | None = None) -> bool:
    """True when research that needs this dataset may run."""
    for r in rows if rows is not None else matrix():
        if r["dataset"] == dataset:
            return bool(r["releases_research"])
    return False


def report() -> dict:
    inv = inventory()
    rows = matrix(inv)
    return {"schema": "data-sufficiency/1", "built_utc": datetime.now(timezone.utc).isoformat(), "inventory": inv, "matrix": rows,
            "counts": {s: sum(1 for r in rows if r["state"] == s) for s in (HELD, PARTIAL, MISSING, QUARANTINED, UNAVAILABLE)},
            "acquisition_order": [r["dataset"] for r in rows if r["dataset"] in PAID and not r["releases_research"]],
            "rule": "A dataset releases the research waiting on it only when it is held and has passed its validation gate."}


def desk_view() -> dict:
    """The recorded matrix, with gate results refreshed. Cheap: it reads two small files."""
    try:
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "text": "No data sufficiency matrix recorded yet (python -m data.sufficiency --write)."}
    rows = []
    for r in snap.get("matrix") or []:
        if r["dataset"] in PAID and gate_passed(r["dataset"]):
            r = dict(r, state=HELD, coverage="arrived and validated", releases_research=True, blocked_on="")
        rows.append(r)
    return {"available": True, "recorded_utc": snap.get("built_utc"), "matrix": rows,
            "counts": {s: sum(1 for r in rows if r["state"] == s) for s in (HELD, PARTIAL, MISSING, QUARANTINED, UNAVAILABLE)},
            "acquisition_order": [r["dataset"] for r in rows if r["dataset"] in PAID and not r["releases_research"]], "rule": snap.get("rule")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rep = report()
    if a.write:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"counts": rep["counts"], "acquisition_order": rep["acquisition_order"],
                      "inventory": {k: {a: v.get(a) for a in ("ok", "instruments", "first", "last", "bytes", "sessions")} for k, v in rep["inventory"].items()
                                    if isinstance(v, dict)}}, indent=1, default=str))
