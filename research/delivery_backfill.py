"""One-time DalalOS delivery backfill for PR-2026-12-18-DELIV60-LEGACY (owner authorization, 18 Dec 2026).

Phases, in order (no phase reads an outcome):
1. ``universe``: every symbol point-in-time eligible (``primitives.eligible`` at the robustness floor) on ANY
   decision session of the window, from the legacy panel's own prices and turnover. Later-delisted names are in
   it by construction. A name never eligible can never enter the test, so it is not downloaded.
2. ``download``: one ``/security-history`` request per symbol over the registered window (all series), through
   ``research.sources.dalalos_client`` with a LIFETIME cap; by ISIN when the symbol returns no EQ row.
   Resumable: a symbol with a stored parse is never requested again.
3. ``validate``: data-quality gates D1-D7 against the held panel (identity, coverage, delivery availability,
   internal consistency, range, corporate-action dates, symbol changes). No forward return is computed.
4. ``build_panel``: a copy of the legacy panel whose bars carry the vendor's ``deliv_qty``/``deliv_pct`` for
   matched (date, symbol, EQ) rows; everything else stays null (never imputed).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_FROM, WINDOW_TO = "2016-12-19", "2019-07-31"       # vendor history starts 2016-12-19 (10-year plan clip)
DECISIONS_FROM, DECISIONS_TO = "2017-03-01", "2019-07-31"
FIELDS = "trade_date,series,close,volume,deliv_qty,deliv_pct"
WORST_CASE_CREDITS = 4                                      # <= 2.6 years of rows: charged 3 in the 18 Dec probes

GATES = {   # frozen thresholds (fraction of rows unless stated)
    "D1_coverage": 0.99,             # matched EQ rows / panel EQ rows of universe symbols in the window
    "D2_identity": 0.995,            # matched rows with |close diff| <= 0.011 and equal volume
    "D3_delivery_available": 0.99,   # non-null deliv_pct among matched EQ rows outside market-wide gap sessions
    "D3_max_gap_sessions": 10,       # sessions where < 50% of matched rows carry delivery (count, not fraction)
    "D4_consistency": 0.995,         # |deliv_pct - 100*deliv_qty/volume| <= 0.02 where volume > 0
    "D4_qty_le_volume": 0.999,
    "D5_range": 1.0,                 # 0 <= deliv_pct <= 100
    "D6_ca_date_identity": 0.99,     # D2 on split/bonus ex-dates of the window
    "D7_symbol_change_coverage": 0.95,  # share of multi-ISIN symbols whose own coverage >= 0.98
}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ 1. universe --
def universe(panel_dir, *, min_turnover_lacs: float = 25.0) -> dict:
    from research.native_discovery import panel_io
    from research.native_discovery import primitives as PR
    _returns, wide = panel_io.load_panel_light(panel_dir, DECISIONS_TO, "reversal_5")
    e = PR.eligible(wide, min_turnover_lacs=min_turnover_lacs)
    e = e[(e["date"] >= DECISIONS_FROM) & (e["date"] <= DECISIONS_TO)]
    symbols = sorted(map(str, e["symbol"].unique()))
    b = pd.read_parquet(Path(panel_dir) / "bars.parquet", columns=["date", "symbol", "isin"])
    b = b[(b["date"] >= WINDOW_FROM) & (b["date"] <= WINDOW_TO) & b["symbol"].isin(symbols)]
    last_isin = b.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].last().to_dict()
    return {"symbols": symbols, "sha256": _sha(symbols), "min_turnover_lacs": min_turnover_lacs,
            "last_isin": {s: str(last_isin.get(s) or "") for s in symbols}}


# ------------------------------------------------------------------ 2. download --
def _eq_rows(js) -> list:
    d = js.get("data", js) if isinstance(js, dict) else {}
    return [r for r in (d.get("results") or []) if isinstance(r, dict)]


def download(client, uni: dict, out_dir, *, _sleep=None) -> dict:
    out = Path(out_dir) / "rows"
    out.mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    for sym in uni["symbols"]:
        target = out / f"{sym}.json"
        if target.exists():
            done += 1
            continue
        rows, used = [], None
        for key in (sym, uni["last_isin"].get(sym) or None):
            if not key:
                continue
            params = {"from": WINDOW_FROM, "to": WINDOW_TO, "fields": FIELDS, "limit": 2500}
            got, cursor, pages = [], None, 0
            while True:
                p = dict(params, **({"cursor": cursor} if cursor else {}))
                status, js, _row = client.get(f"/security-history/{key}", p, worst_case=WORST_CASE_CREDITS)
                pages += 1
                got += _eq_rows(js)
                d = js.get("data", js) if isinstance(js, dict) else {}
                cursor = d.get("next_cursor") if isinstance(d, dict) else None
                if status != 200 or not (isinstance(d, dict) and d.get("has_more")) or not cursor or pages >= 5:
                    break
            if any(r.get("series") == "EQ" for r in got):
                rows, used = got, key
                break
        if used is None:
            failed.append(sym)
        target.write_text(json.dumps({"symbol": sym, "queried_as": used, "rows": rows}))
        done += 1
    return {"done": done, "no_eq_rows": failed, "spent": client.spent()}


def load_rows(out_dir) -> pd.DataFrame:
    frames = []
    for f in sorted((Path(out_dir) / "rows").glob("*.json")):
        d = json.loads(f.read_text())
        if d["rows"]:
            df = pd.DataFrame(d["rows"])
            df["symbol"] = d["symbol"]
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["date", "symbol", "series", "close", "volume", "deliv_qty", "deliv_pct"])
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"trade_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df


# ------------------------------------------------------------------ 3. validate --
def validate(panel_dir, vendor: pd.DataFrame, uni: dict) -> dict:
    syms = set(uni["symbols"])
    b = pd.read_parquet(Path(panel_dir) / "bars.parquet", columns=["date", "symbol", "series", "close", "volume", "isin"])
    b["date"] = pd.to_datetime(b["date"])
    b = b[(b["date"] >= WINDOW_FROM) & (b["date"] <= WINDOW_TO) & b["symbol"].isin(syms) & (b["series"] == "EQ")]
    v = vendor[vendor["series"] == "EQ"].drop_duplicates(["date", "symbol"])
    m = b.merge(v[["date", "symbol", "close", "volume", "deliv_qty", "deliv_pct"]], on=["date", "symbol"],
                how="left", suffixes=("", "_v"))
    matched = m["close_v"].notna()
    mm = m[matched]
    ident = (np.abs(mm["close"] - mm["close_v"]) <= 0.011) & (mm["volume"].astype(float) == mm["volume_v"].astype(float))
    share = mm.groupby("date")["deliv_pct"].apply(lambda s: s.notna().mean())
    gap_sessions = sorted(str(d.date()) for d, s in share.items() if s < 0.5)
    out_gap = mm[~mm["date"].isin(pd.to_datetime(gap_sessions))]
    vol = mm["volume_v"].astype(float)
    pos = mm[vol > 0]
    calc = 100.0 * pos["deliv_qty"] / pos["volume_v"].astype(float)
    have = pos["deliv_pct"].notna() & pos["deliv_qty"].notna()
    cons = (np.abs(pos.loc[have, "deliv_pct"] - calc[have]) <= 0.02)
    qty_ok = (pos.loc[have, "deliv_qty"] <= pos.loc[have, "volume_v"].astype(float))
    pct = mm["deliv_pct"].dropna()
    # corporate-action ex-dates of the window
    try:
        f = pd.read_parquet(Path(panel_dir) / "actions_factors.parquet")
        dcol = next(c for c in f.columns if "date" in c.lower())
        f[dcol] = pd.to_datetime(f[dcol])
        ca = f[(f[dcol] >= WINDOW_FROM) & (f[dcol] <= WINDOW_TO) & f["symbol"].isin(syms)][[dcol, "symbol"]]
        ca = ca.rename(columns={dcol: "date"})
        mca = mm.merge(ca, on=["date", "symbol"])
        ca_ident = float(((np.abs(mca["close"] - mca["close_v"]) <= 0.011) &
                          (mca["volume"].astype(float) == mca["volume_v"].astype(float))).mean()) if len(mca) else None
        ca_n = int(len(mca))
    except Exception as exc:                                    # no factor table: reported, gate not applicable
        ca_ident, ca_n = None, f"unavailable: {type(exc).__name__}"
    multi = b.groupby("symbol")["isin"].nunique()
    multi = multi[multi > 1].index
    cov_by_sym = m.groupby("symbol")["close_v"].apply(lambda s: s.notna().mean())
    multi_ok = float((cov_by_sym.reindex(multi) >= 0.98).mean()) if len(multi) else 1.0
    r = {
        "panel_eq_rows": int(len(m)), "matched_rows": int(matched.sum()),
        "D1_coverage": float(matched.mean()) if len(m) else 0.0,
        "D2_identity": float(ident.mean()) if len(mm) else 0.0,
        "D3_delivery_available": float(out_gap["deliv_pct"].notna().mean()) if len(out_gap) else 0.0,
        "D3_gap_sessions": gap_sessions,
        "D4_consistency": float(cons.mean()) if len(cons) else 0.0,
        "D4_qty_le_volume": float(qty_ok.mean()) if len(qty_ok) else 0.0,
        "D5_range": float(((pct >= 0) & (pct <= 100)).mean()) if len(pct) else 0.0,
        "D6_ca_date_identity": ca_ident, "D6_ca_rows": ca_n,
        "D7_symbol_change_coverage": multi_ok, "D7_multi_isin_symbols": int(len(multi)),
        "symbols_without_rows": sorted(syms - set(vendor["symbol"].unique())) if len(vendor) else sorted(syms),
    }
    checks = {
        "D1_coverage": r["D1_coverage"] >= GATES["D1_coverage"],
        "D2_identity": r["D2_identity"] >= GATES["D2_identity"],
        "D3_delivery_available": r["D3_delivery_available"] >= GATES["D3_delivery_available"],
        "D3_max_gap_sessions": len(gap_sessions) <= GATES["D3_max_gap_sessions"],
        "D4_consistency": r["D4_consistency"] >= GATES["D4_consistency"],
        "D4_qty_le_volume": r["D4_qty_le_volume"] >= GATES["D4_qty_le_volume"],
        "D5_range": r["D5_range"] >= GATES["D5_range"],
        # not applicable (and reported) when the window has no split/bonus ex-date or no factor table
        "D6_ca_date_identity": (not isinstance(ca_n, int)) or ca_n == 0 or
                               (ca_ident is not None and ca_ident >= GATES["D6_ca_date_identity"]),
        "D7_symbol_change_coverage": multi_ok >= GATES["D7_symbol_change_coverage"],
    }
    r["checks"] = checks
    r["verdict"] = "PASS" if all(checks.values()) else "BLOCKED"
    return r


# ------------------------------------------------------------------ 4. panel --
def build_panel(panel_dir, vendor: pd.DataFrame, out_dir, *, dq: dict) -> dict:
    if dq.get("verdict") != "PASS":
        raise RuntimeError("data quality is not PASS: no panel is built and no look may run")
    src, dst = Path(panel_dir), Path(out_dir)
    dst.mkdir(parents=True, exist_ok=False)
    for f in src.glob("*.parquet"):
        if f.name != "bars.parquet":
            shutil.copy2(f, dst / f.name)
    bars = pd.read_parquet(src / "bars.parquet")
    bars["_d"] = pd.to_datetime(bars["date"])
    v = vendor[(vendor["series"] == "EQ")].drop_duplicates(["date", "symbol"])[["date", "symbol", "deliv_qty", "deliv_pct"]]
    v = v.rename(columns={"date": "_d"}).assign(series="EQ")
    bars = bars.drop(columns=["deliv_qty", "deliv_pct"]).merge(v, on=["_d", "symbol", "series"], how="left")
    bars = bars.drop(columns=["_d"])
    bars.to_parquet(dst / "bars.parquet", index=False)
    manifest = {"parent": str(src), "vendor_rows": int(len(v)), "window": [WINDOW_FROM, WINDOW_TO],
                "content_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dst.glob("*.parquet"))},
                "dq_verdict": dq["verdict"], "note": "deliv_* from DalalOS security-history (private research use); "
                "null where the vendor has no EQ row or no delivery; never imputed"}
    (dst / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest
