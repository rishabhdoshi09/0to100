"""Quarterly-results events with exchange dissemination clocks.

Sources: NSE ``corporates-financial-results`` (through the December 2024
quarter) and ``integrated-filing-results`` (SEBI Integrated Filing, from the
March 2025 quarter).  Both carry the exchange's own broadcast timestamp.

Point-in-time rule.  An XBRL results filing can LAG the company's first PDF
announcement (by minutes, sometimes days) but can never PRECEDE it, so the
earliest broadcast stamp per (ISIN, quarter-end) is a conservative public-by
time.  Lag only blurs the reaction window; it cannot leak future information.

Day 0 is the first session in which the information can trade:
* broadcast before 09:15 IST on a session day  -> that session (full day);
* 09:15 <= broadcast < 15:30 on a session day  -> that session (partial day);
* at/after 15:30, or on a non-session day      -> the next session.
The release bucket is kept so studies can treat partial days explicitly.
"""
from __future__ import annotations

import json
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

OPEN = time(9, 15)
CLOSE = time(15, 30)


def load_legacy(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        payload = json.loads(Path(p).read_bytes())
        for r in payload if isinstance(payload, list) else []:
            rows.append({"symbol": str(r.get("symbol") or "").strip().upper(), "isin": str(r.get("isin") or "").strip(),
                         "quarter_end": r.get("toDate"), "broadcast": r.get("broadCastDate"),
                         "consolidated": r.get("consolidated"), "audited": r.get("audited"),
                         "source": "corporates-financial-results", "seq": str(r.get("seqNumber") or "")})
    df = pd.DataFrame(rows)
    if len(df):
        df["quarter_end"] = pd.to_datetime(df["quarter_end"], format="%d-%b-%Y", errors="coerce")
        df["broadcast"] = pd.to_datetime(df["broadcast"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
    return df


def load_integrated(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        payload = json.loads(Path(p).read_bytes())
        for r in (payload.get("data") or []) if isinstance(payload, dict) else []:
            if r.get("type") != "Integrated Filing- Financials":
                continue
            rows.append({"symbol": str(r.get("symbol") or "").strip().upper(), "isin": None,
                         "quarter_end": r.get("qe_Date"), "broadcast": r.get("broadcast_Date"),
                         "consolidated": r.get("consolidated"), "audited": r.get("audited"),
                         "source": "integrated-filing-results", "seq": str(r.get("seq_Id") or "")})
    df = pd.DataFrame(rows)
    if len(df):
        df["quarter_end"] = pd.to_datetime(df["quarter_end"].str.title(), format="%d-%b-%Y", errors="coerce")
        df["broadcast"] = pd.to_datetime(df["broadcast"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
    return df


def first_releases(filings: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """One event per issuer-quarter at its EARLIEST broadcast.

    Issuers are keyed by ISIN where the filing has one; integrated filings
    carry only a symbol, so their ISIN is taken from the dated identity as of
    the broadcast date.  Rows without a parseable clock or quarter are dropped
    and counted by the caller.
    """
    f = filings.dropna(subset=["broadcast", "quarter_end"]).copy()
    ident = identity.assign(as_of=identity["as_of"].astype("datetime64[ns]")).sort_values("as_of")
    f = f.reset_index(drop=True)
    need = f["isin"].isna() | (f["isin"] == "")
    if need.any():
        # merge_asof returns a fresh index: carry the row id explicitly so each
        # resolved ISIN lands on the filing it was resolved for.
        g = f.loc[need, ["symbol", "broadcast"]].assign(_row=np.flatnonzero(need.to_numpy()))
        g = g.assign(broadcast=g["broadcast"].astype("datetime64[ns]")).sort_values("broadcast")
        g = pd.merge_asof(g, ident.rename(columns={"isin": "isin_id"})[["as_of", "symbol", "isin_id"]],
                          left_on="broadcast", right_on="as_of", by="symbol", direction="backward")
        f.loc[g["_row"].to_numpy(), "isin"] = g["isin_id"].to_numpy()
    f = f.dropna(subset=["isin"])
    f = f[f["isin"].astype(str).str.startswith("INE")]
    f = f.sort_values("broadcast", kind="mergesort")
    ev = f.groupby(["isin", "quarter_end"], as_index=False).first()
    ev["n_filings"] = f.groupby(["isin", "quarter_end"]).size().to_numpy()
    return ev.sort_values("broadcast").reset_index(drop=True)


def assign_day0(events: pd.DataFrame, sessions) -> pd.DataFrame:
    """Map each broadcast clock to the first session where it can trade."""
    sess = np.array(sorted(pd.to_datetime(list(sessions)).normalize().unique()), dtype="datetime64[ns]")
    is_session = set(pd.DatetimeIndex(sess))
    out = events.copy()
    day = out["broadcast"].dt.normalize()
    t = out["broadcast"].dt.time
    on_session = day.isin(is_session)
    bucket = np.where(~on_session, "NON_SESSION_DAY",
                      np.where(t < OPEN, "PRE_OPEN", np.where(t < CLOSE, "MARKET_HOURS", "AFTER_CLOSE")))
    same_day = on_session & (t < CLOSE)
    # first session >= day (same day) or > day (next session)
    idx_same = np.searchsorted(sess, day.to_numpy(dtype="datetime64[ns]"), side="left")
    idx_next = np.searchsorted(sess, day.to_numpy(dtype="datetime64[ns]"), side="right")
    idx = np.where(same_day, idx_same, idx_next)
    valid = idx < len(sess)
    out["day0"] = pd.NaT
    out.loc[valid, "day0"] = sess[idx[valid]]
    out["release_bucket"] = bucket
    return out


def map_symbol(events: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """The ticker that traded the ISIN at day 0 (filings report today's ticker)."""
    ident = identity.assign(as_of=identity["as_of"].astype("datetime64[ns]")).sort_values("as_of")
    e = events.dropna(subset=["day0"]).copy()
    e["day0"] = e["day0"].astype("datetime64[ns]")
    e = e.sort_values("day0")
    back = pd.merge_asof(e, ident.rename(columns={"symbol": "sym_id"}), left_on="day0", right_on="as_of",
                         by="isin", direction="backward")
    fwd = pd.merge_asof(e, ident.rename(columns={"symbol": "sym_fwd"}), left_on="day0", right_on="as_of",
                        by="isin", direction="forward", tolerance=pd.Timedelta(days=100))
    e["trading_symbol"] = back["sym_id"].to_numpy()
    e["trading_symbol"] = e["trading_symbol"].fillna(pd.Series(fwd["sym_fwd"].to_numpy(), index=e.index))
    e["trading_symbol"] = e["trading_symbol"].fillna(e["symbol"])
    return e.reset_index(drop=True)
