"""SEBI PIT insider disclosures: taxonomy, public-information timing, purchase events.

Source: NSE ``corporates-pit`` (SEBI Prohibition of Insider Trading disclosures).
Each row has three different dates that must not be confused:

* ``acqfromDt``/``acqtoDt`` — when the transaction happened (private);
* ``intimDt``             — when the insider told the company (private);
* ``date``                — when the EXCHANGE disseminated it (public, minute precision).

Only the dissemination time is information available to the market, so every
decision uses it.  A row disseminated before its own transaction end is a data
error and is excluded, not repaired.

Taxonomy (from the actual acquisition-mode vocabulary of 142,700 rows):
OPEN_MARKET_PURCHASE is the only class treated as an informed purchase signal.
Compensation (ESOP), gifts/off-market transfers, promoter restructuring
(inter-se transfers, schemes, preferential allotment, conversions, rights,
bonus) and pledge activity are separate classes and never enter the signal.
"""
from __future__ import annotations

import json
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

OPEN = time(9, 15)
INSIDERS = ("Promoters", "Promoter Group", "Director", "Key Managerial Personnel")

_MODE_CLASS = {
    "Market Purchase": "OPEN_MARKET_PURCHASE",
    "Market Sale": "OPEN_MARKET_SALE",
    "ESOP": "COMPENSATION",
    "Gift": "GIFT_TRANSFER",
    "Off Market": "GIFT_TRANSFER",
    "Inter-se-Transfer": "PROMOTER_RESTRUCTURING",
    "Scheme of Amalgamation/Merger/Demerger/Arrangement": "PROMOTER_RESTRUCTURING",
    "Preferential Offer": "PROMOTER_RESTRUCTURING",
    "Conversion of security": "PROMOTER_RESTRUCTURING",
    "Public Right": "PROMOTER_RESTRUCTURING",
    "Bonus": "PROMOTER_RESTRUCTURING",
    "Pledge Creation": "PLEDGE",
    "Revokation of Pledge": "PLEDGE",
    "Invocation of pledge": "PLEDGE",
}


def classify(mode: str, txn: str) -> str:
    cls = _MODE_CLASS.get(str(mode or "").strip(), "OTHER_OR_UNSPECIFIED")
    txn = str(txn or "").strip()
    # A "Market Purchase" must also be a Buy; anything else is inconsistent and not a signal.
    if cls == "OPEN_MARKET_PURCHASE" and txn != "Buy":
        return "INCONSISTENT"
    if cls == "OPEN_MARKET_SALE" and txn != "Sell":
        return "INCONSISTENT"
    return cls


def load_pit(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        payload = json.loads(Path(p).read_bytes())
        rows += payload.get("data") or [] if isinstance(payload, dict) else []
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df = df.loc[~df.astype(str).duplicated()].copy()          # exact duplicate disclosures only
    df["disseminated"] = pd.to_datetime(df["date"], format="%d-%b-%Y %H:%M", errors="coerce")
    df["txn_end"] = pd.to_datetime(df["acqtoDt"], format="%d-%b-%Y", errors="coerce")
    df["intimated"] = pd.to_datetime(df["intimDt"], format="%d-%b-%Y", errors="coerce")
    df["value"] = pd.to_numeric(df["secVal"], errors="coerce")
    df["qty"] = pd.to_numeric(df["secAcq"], errors="coerce")
    df["klass"] = [classify(m, t) for m, t in zip(df["acqMode"], df["tdpTransactionType"])]
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["timing_error"] = df["disseminated"].notna() & df["txn_end"].notna() & (
        df["disseminated"].dt.normalize() < df["txn_end"])
    return df


def entry_session(disseminated: pd.Series, sessions) -> pd.Series:
    """First session whose 09:15 open is after the public dissemination time."""
    sess = np.array(sorted(pd.to_datetime(list(sessions)).normalize().unique()), dtype="datetime64[ns]")
    day = disseminated.dt.normalize().to_numpy(dtype="datetime64[ns]")
    before_open = (disseminated.dt.time < OPEN).to_numpy()
    same = np.searchsorted(sess, day, side="left")
    is_session = (same < len(sess)) & (sess[np.minimum(same, len(sess) - 1)] == day)
    idx = np.where(is_session & before_open, same, np.searchsorted(sess, day, side="right"))
    out = pd.Series(pd.NaT, index=disseminated.index, dtype="datetime64[ns]")
    ok = idx < len(sess)
    out[ok] = sess[idx[ok]]
    return out


def purchase_events(df: pd.DataFrame, sessions, *, insiders=INSIDERS, min_value: float = 1_000_000.0) -> pd.DataFrame:
    """One event per (symbol, entry session): insider open-market purchases of equity shares.

    Filters (all decision-time information): insider category, OPEN_MARKET_PURCHASE,
    equity shares, value >= ``min_value`` rupees per disclosure, no timing error.
    Multiple filers disseminated before the same entry open aggregate into one event.
    """
    sel = df[(df["klass"] == "OPEN_MARKET_PURCHASE") & df["personCategory"].isin(insiders)
             & (df["secType"] == "Equity Shares") & ~df["timing_error"] & df["disseminated"].notna()
             & (df["value"] >= min_value)].copy()
    sel["entry"] = entry_session(sel["disseminated"], sessions)
    sel = sel.dropna(subset=["entry"])
    sel["lag_days"] = (sel["disseminated"].dt.normalize() - sel["txn_end"]).dt.days
    ev = sel.groupby(["symbol", "entry"], as_index=False).agg(
        first_disseminated=("disseminated", "min"), last_disseminated=("disseminated", "max"),
        value=("value", "sum"), filers=("acqName", "nunique"), disclosures=("did", "count"),
        max_lag_days=("lag_days", "max"),
        categories=("personCategory", lambda s: ",".join(sorted(set(s)))))
    return ev.sort_values(["entry", "symbol"]).reset_index(drop=True)
