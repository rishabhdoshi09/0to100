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
import re
from datetime import datetime, time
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
    return _frame_from_rows(rows)


def _frame_from_rows(rows: list[dict]) -> pd.DataFrame:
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
    original = ~df["is_revision"].fillna(False).astype(bool) if "is_revision" in df else True
    sel = df[(df["klass"] == "OPEN_MARKET_PURCHASE") & df["personCategory"].isin(insiders)
             & (df["secType"] == "Equity Shares") & ~df["timing_error"] & df["disseminated"].notna()
             & (df["value"] >= min_value) & original].copy()      # a Revision never creates an event (QT-02)
    sel["entry"] = entry_session(sel["disseminated"], sessions)
    sel = sel.dropna(subset=["entry"])
    sel["lag_days"] = (sel["disseminated"].dt.normalize() - sel["txn_end"]).dt.days
    ev = sel.groupby(["symbol", "entry"], as_index=False).agg(
        first_disseminated=("disseminated", "min"), last_disseminated=("disseminated", "max"),
        value=("value", "sum"), filers=("acqName", "nunique"), disclosures=("did", "count"),
        max_lag_days=("lag_days", "max"),
        categories=("personCategory", lambda s: ",".join(sorted(set(s)))))
    return ev.sort_values(["entry", "symbol"]).reset_index(drop=True)


# ------------------------------------------------- successor feed (from 3 May 2026) ---
# NSE's ``corporates-pit`` returned no rows after 2 May 2026.  Regulation 7(2)/(3)
# disclosures continue in ``corporates-pit-gg``: a listing (appId, dissemination
# time ``exchdisstime``, ``typeOfSubmission`` Original/Revision, ``prevAppId``) whose
# transactions live in one small XBRL file per filing (``xmlFileName``): a filing-level
# ``MainI`` context plus one ``DisclosureN`` context per person.  The vocabulary
# differs from the old feed; it is mapped here to the old one, so the frozen
# taxonomy and event rules apply unchanged.  Unknown values never become insiders.
GG_CATEGORY = {
    "Promoter": "Promoters", "Promoter Group": "Promoter Group",
    "Promoter and Director": "Promoters",          # a promoter: never "director/KMP only"
    "Director": "Director", "KMP": "Key Managerial Personnel",
    "Key Managerial Personnel": "Key Managerial Personnel",
    "Designated Person": "Employees/Designated Employees", "Employee": "Employees/Designated Employees",
    "Directors Immediate Relative": "Immediate relative", "Promoter Immediate Relative": "Immediate relative",
    "Immediate Relative": "Immediate relative",
    "Connected Person": "Other", "Trust": "Other", "Other": "Other",
}
GG_MODE = {"Pledge Release": "Revokation of Pledge", "Pledge Invocation": "Invocation of pledge"}
GG_INSTRUMENT = {"Equity": "Equity Shares"}


def _gg_facts(xml: bytes) -> dict[str, dict]:
    """Facts by context, read STRUCTURALLY (QT-03): only real elements carrying a
    ``contextRef`` count; comments, processing instructions and text that merely
    looks like a tag are ignored.  A document that does not parse yields nothing."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return {}
    ctx: dict[str, dict] = {}
    for el in root.iter():
        c = el.attrib.get("contextRef")
        if c is None or not isinstance(el.tag, str):
            continue
        name = el.tag.rsplit("}", 1)[-1].split(":")[-1]
        ctx.setdefault(c, {})[name] = (el.text or "").strip()
    return ctx


def _gg_date(iso: str | None) -> str | None:
    try:
        return datetime.strptime(str(iso).strip()[:10], "%Y-%m-%d").strftime("%d-%b-%Y")
    except ValueError:
        return None


def _ctx_number(context_id: str) -> int:
    digits = re.sub(r"\D", "", context_id)
    return int(digits) if digits else 0


def parse_pit_gg_xml(xml: bytes, listing_row: dict) -> list[dict]:
    """Transactions of one successor-feed filing, in the old feed's row schema.

    ``date`` (public time) comes from the LISTING's ``exchdisstime`` truncated to
    the minute: truncation can only make the modelled entry later, never earlier.
    Each row keeps ``did`` = ``gg:<appId>:<n>``, the raw category/mode and the
    revision linkage, so the mapping stays auditable.
    """
    ctx = _gg_facts(xml)
    main = ctx.get("MainI", {})
    try:
        public = datetime.strptime(str(listing_row.get("exchdisstime")).strip(), "%d-%b-%Y %H:%M:%S")
        public_s = public.strftime("%d-%b-%Y %H:%M")
    except ValueError:
        public_s = None
    rows = []
    for c in sorted((k for k in ctx if k.startswith("Disclosure")), key=_ctx_number):
        f = ctx[c]
        raw_cat = f.get("CategoryOfPerson", "")
        raw_mode = f.get("ModeOfAcquisitionOrDisposal", "")
        rows.append({
            "symbol": main.get("Symbol") or listing_row.get("symbol"),
            "isin": main.get("ISINCode"),
            "date": public_s,
            "acqfromDt": _gg_date(f.get("DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyFromDate")),
            "acqtoDt": _gg_date(f.get("DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfSharesSpecifyToDate")),
            "intimDt": _gg_date(f.get("DateOfIntimationToCompany")),
            "personCategory": GG_CATEGORY.get(raw_cat, f"UNMAPPED:{raw_cat}"),
            "acqMode": GG_MODE.get(raw_mode, raw_mode),
            "tdpTransactionType": f.get("SecuritiesAcquiredOrDisposedTransactionType"),
            "secType": GG_INSTRUMENT.get(f.get("TypeOfInstrument", ""), f.get("TypeOfInstrument")),
            "secVal": f.get("SecuritiesAcquiredOrDisposedValueOfSecurity"),
            "secAcq": f.get("SecuritiesAcquiredOrDisposedNumberOfSecurity"),
            "befAcqSharesPer": f.get("SecuritiesHeldPriorToAcquisitionOrDisposalPercentageOfShareholding"),
            "afterAcqSharesPer": f.get("SecuritiesHeldPostAcquistionOrDisposalPercentageOfShareholding"),
            "acqName": f.get("NameOfThePerson"),
            "did": f"gg:{listing_row.get('appId')}:{_ctx_number(c)}",
            "regulation": listing_row.get("regulation"),
            "submission": listing_row.get("typeOfSubmission"),
            "prevAppId": listing_row.get("prevAppId"),
            "raw_category": raw_cat, "raw_mode": raw_mode, "source": "corporates-pit-gg",
        })
    return rows


def load_pit_gg(listing_rows: list[dict], xml_by_app_id: dict) -> pd.DataFrame:
    """Frame (same columns as ``load_pit``) from successor listings and their XML files.

    Revisions are kept but flagged: the frozen event rules use each transaction's
    FIRST public dissemination, so a Revision never creates a new event.
    """
    rows = []
    for row in listing_rows:
        xml = xml_by_app_id.get(str(row.get("appId")))
        if xml:
            rows += parse_pit_gg_xml(xml, row)
    df = _frame_from_rows(rows)
    if len(df):
        df["is_revision"] = df["submission"].fillna("").str.lower().eq("revision")
    return df
