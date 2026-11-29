"""Survivorship-aware, content-dated, total-return panel of NSE ordinary equities.

Why this exists
---------------
Every prior study used a 383-name cohort chosen from a *later* (2024-2025) scope,
starting September 2021 because the share-count ledger was fetched with a
five-year window.  That cohort is survivorship-selected and gives ~50 monthly
periods, which the project's own power analyses show cannot detect the effects
being tested.  The official archives already on disk cover October 2019 onward
for *every* traded symbol, and the official corporate-action table reaches the
same dates.  This module turns those sources into one auditable panel.

Sources (all official NSE, nothing scraped from third parties)
--------------------------------------------------------------
* ``sec_bhavdata_full`` daily archives: OHLC, volume, turnover, delivery.
  Dated by their CONTENT (``DATE1``), never by filename: the store contains
  holiday replays where NSE re-served the previous session under a new name.
* ``corporates-corporateActions`` raw rows: share-count factors (bonus, split,
  consolidation), cash dividends, and events whose economic value this table
  cannot establish (demerger, rights, capital reduction, schemes).  The latter
  WITHHOLD the ex-date return instead of guessing it.
* Month-end CM bhavcopies: dated symbol -> ISIN identity.  ``INE`` ISINs are the
  ordinary-equity candidates; ``INF`` (funds/ETFs) and others are excluded.

Guarantees
----------
* Nothing on or after ``RESERVE_BOUNDARY`` is ever loaded (hard error).
* Replays collapse to one session; two different payloads for one content date
  raise instead of picking one.
* Session adjacency is proven by the archive itself: NSE's ``PREV_CLOSE`` must
  equal the prior archive's close for (nearly) every continuing symbol.  A pair
  that fails marks a missing session and every return spanning it is withheld.
* ``PREV_CLOSE`` in both official formats is UNADJUSTED on ex-dates (verified on
  ADANIPOWER 2025-09-22, 1:5 split: PREV_CLOSE 709.40, open 148.20), so share
  factors come only from the action table.
* No price, dividend, or proceeds value is invented.  Unknown means withheld.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

RESERVE_BOUNDARY = date(2025, 11, 1)
ORDINARY_SERIES = ("EQ", "BE", "BZ")
# A pair of consecutive archives is adjacent when at least this share of the
# symbols present in both report the earlier archive's close as PREV_CLOSE.
ADJACENCY_MIN_SHARE = 0.97
ADJACENCY_MIN_CONTINUING = 200
# PREV_CLOSE is published to 2 decimals; allow half a paisa of rounding.
PRICE_TOL = 0.0051
# Moves beyond these bounds with no explaining action are withheld as suspect
# (a missed share-count action would look exactly like this).
SUSPECT_UP = np.log(1.6)
SUSPECT_DOWN = np.log(1 / 1.6)
# Individually adjudicated genuine moves that would otherwise be withheld as
# suspect.  Each needs a public, dated cause; withholding them would silently
# remove real losses from any strategy that held the name.
GENUINE_MOVES = {
    ("YESBANK", date(2020, 3, 6)): "RBI placed Yes Bank under moratorium after hours on 2020-03-05 "
                                    "(RBI press release 2019-2020/2051); open -9.9%, close -56% on 9x volume.",
}

_ARCHIVE_COLUMNS = ["SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
                    "CLOSE_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER"]
_RENAME = {"SYMBOL": "symbol", "SERIES": "series", "PREV_CLOSE": "prev_close", "OPEN_PRICE": "open",
           "HIGH_PRICE": "high", "LOW_PRICE": "low", "CLOSE_PRICE": "close", "TTL_TRD_QNTY": "volume",
           "TURNOVER_LACS": "turnover_lacs", "NO_OF_TRADES": "trades", "DELIV_QTY": "deliv_qty",
           "DELIV_PER": "deliv_pct"}


class PanelIntegrityError(ValueError):
    """An official source contradicts itself; the panel refuses to choose."""


@dataclass(frozen=True)
class ArchiveSession:
    session: date
    path: Path
    sha256: str
    replays: tuple[str, ...]  # other filenames that carried byte-identical content


def _guard_reserve(end: date) -> None:
    if end >= RESERVE_BOUNDARY:
        raise PanelIntegrityError(f"Reserved period begins {RESERVE_BOUNDARY}; refusing end={end}")


def _content_date(raw: bytes) -> date:
    text = raw.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = [c.strip() for c in next(reader)]
    i = header.index("DATE1")
    seen = {row[i].strip() for row in reader if len(row) > i}
    if len(seen) != 1:
        raise PanelIntegrityError(f"Archive carries {len(seen)} content dates")
    return datetime.strptime(seen.pop(), "%d-%b-%Y").date()


def index_archives(directory, *, start: date, end: date, reserve_guard: bool = True) -> list[ArchiveSession]:
    """Content-date every ``*.csv`` archive; collapse replays; refuse conflicts.

    Non-UTF-8 files (e.g. a ZIP saved with a .csv name) are reported by the
    caller via :func:`unreadable_archives` and never silently decoded.
    ``reserve_guard=False`` exists only for the prospective collector, which
    reads recent bars to compute TRAILING features at freeze time and never
    evaluates an outcome before its own start session.
    """
    if reserve_guard:
        _guard_reserve(end)
    by_day: dict[date, list[tuple[str, str, Path]]] = {}
    for path in sorted(Path(directory).glob("*.csv")):
        raw = path.read_bytes()
        try:
            day = _content_date(raw)
        except (UnicodeDecodeError, ValueError, StopIteration):
            continue
        if not start <= day <= end:
            continue
        by_day.setdefault(day, []).append((hashlib.sha256(raw).hexdigest(), path.name, path))
    out = []
    for day in sorted(by_day):
        rows = sorted(by_day[day], key=lambda r: r[1])
        digests = {r[0] for r in rows}
        if len(digests) != 1:
            raise PanelIntegrityError(f"{day}: {len(digests)} different payloads claim this session")
        # Prefer the file whose name matches its content; otherwise the first.
        stem = day.strftime("%d%m%Y")
        primary = next((r for r in rows if r[1].startswith(stem)), rows[0])
        out.append(ArchiveSession(day, primary[2], primary[0],
                                  tuple(r[1] for r in rows if r[1] != primary[1])))
    return out


def unreadable_archives(directory) -> list[str]:
    bad = []
    for path in sorted(Path(directory).glob("*.csv")):
        try:
            _content_date(path.read_bytes())
        except (UnicodeDecodeError, ValueError, StopIteration):
            bad.append(path.name)
    return bad


def read_archive(path) -> pd.DataFrame:
    frame = pd.read_csv(path, skipinitialspace=True, dtype=str)
    frame.columns = [c.strip() for c in frame.columns]
    frame = frame[_ARCHIVE_COLUMNS].copy()
    for col in ("SYMBOL", "SERIES"):
        frame[col] = frame[col].str.strip()
    frame = frame[frame["SERIES"].isin(ORDINARY_SERIES)]
    for col in _ARCHIVE_COLUMNS[3:]:
        frame[col] = pd.to_numeric(frame[col].str.strip(), errors="coerce")
    return frame.drop(columns=["DATE1"]).rename(columns=_RENAME)


def load_panel(sessions: list[ArchiveSession]) -> pd.DataFrame:
    if not sessions:
        raise PanelIntegrityError("No archive sessions")
    _guard_reserve(sessions[-1].session)
    frames = []
    for item in sessions:
        frame = read_archive(item.path)
        if frame["symbol"].duplicated().any():
            raise PanelIntegrityError(f"{item.session}: one symbol in two ordinary series")
        frame.insert(0, "date", pd.Timestamp(item.session))
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)


def verify_adjacency(panel: pd.DataFrame) -> pd.DataFrame:
    """Prove each archive pair is consecutive using NSE's own PREV_CLOSE chain."""
    dates = np.array(sorted(panel["date"].unique()))
    wide_close = panel.pivot(index="date", columns="symbol", values="close")
    wide_prev = panel.pivot(index="date", columns="symbol", values="prev_close")
    rows = []
    for k in range(1, len(dates)):
        prior, cur = wide_close.loc[dates[k - 1]], wide_prev.loc[dates[k]]
        both = prior.notna() & cur.notna()
        n = int(both.sum())
        match = int(((prior[both] - cur[both]).abs() <= PRICE_TOL).sum())
        share = match / n if n else 0.0
        rows.append({"date": dates[k], "prior": dates[k - 1], "continuing": n, "matching": match,
                     "share": share,
                     "adjacent": n >= ADJACENCY_MIN_CONTINUING and share >= ADJACENCY_MIN_SHARE})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- actions ---
_DIV_AMOUNT = re.compile(r"dividend[^/]*?r[se]\.?\s*-?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_DIV_WORD = re.compile(r"\bdividend\b", re.I)
_UNRESOLVED = re.compile(r"demerg|right|capital reduction|reduction of capital|arrangement|arangement|amalgam"
                         r"|merger|return of capital", re.I)
# A bonus OF a non-equity instrument (debentures, preference/DVR shares, NCDs)
# transfers value without changing the ordinary share count.  Bound to the
# instrument the bonus names, so "Bonus 1:2 on Equity Shares (Preference Shares
# Excluded)" stays an ordinary bonus (QT-07).
_NON_EQUITY_BONUS = re.compile(
    r"bonus\W*(?:\w+\W+){0,4}?(?:debentures?|deb\b|deb\d|preference|pref\b|dvr|ncrps|ncd\b)"
    r"|(?:debentures?|preference\s+shares?|\bdvrs?\b)\s*(?:in\s+the\s+ratio\s+of\s*)?\d+\s*:\s*\d+", re.I)

# Older NSE subjects (2010-2017) abbreviate: "Fv Splt Frm Rs 10 To Re 1",
# "Face Value Split Rs.10/- To Re.1/-" (no "from"), "Bon 1:1", "Bonus - 1:2",
# "Bonus Issue 1 : 1", "Bonus Shares In The Ratio Of 1:1".  The canonical parser
# misses them, and a 1:2 bonus (-33%) is below the suspect-move threshold, so a
# miss silently becomes a phantom return.
_LEGACY_WORDS = ((re.compile(r"\bfv\b", re.I), "face value"), (re.compile(r"\bsplt\b", re.I), "split"),
                 (re.compile(r"\bfrm\b", re.I), "from"), (re.compile(r"\bbon\b", re.I), "bonus"),
                 (re.compile(r"\bface value spl\b", re.I), "face value split"))
_LEGACY_BONUS = re.compile(r"\bbonus\b(?:\s+(?:issue|shares?))?(?:\s+in\s+the\s+ratio\s+of)?\s*-?\s*"
                           r"(\d+)\s*:\s*(\d+)\b", re.I)
_LEGACY_FACE = re.compile(r"r[se]\.?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/-)?\s*(?:per\s+share)?\s*to\s*"
                          r"r[se]\.?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_SPLIT_WORD = re.compile(r"split|sub-?\s?division|consolidat", re.I)
_CLAUSE = re.compile(r"/(?!-)|;|\+|&|\band\b", re.I)      # "Rs.10/-" is rupee notation, not a clause break


def _split_clause_face(norm: str):
    """Face-value operands read only inside the clause that names the split (QT-06)."""
    for clause in _CLAUSE.split(norm):
        if _SPLIT_WORD.search(clause):
            m = _LEGACY_FACE.search(clause)
            if m:
                return m
    return None


def parse_share_count_subject(subject: str):
    """(kind, factor) for an unambiguous ordinary-share count event, else None.

    Order matters (QT-04): the whole subject is classified FIRST.  Rights,
    restructurings (schemes, mergers, any capital reduction) and bonuses of
    non-equity instruments are never factors.  A subject carrying both a bonus
    ratio and a split face-value change gets their product (``"bonus+split"``)
    when each is stated exactly once, else ``("compound", None)`` and is
    withheld: never half-applied.  Only a single ordinary-share event then
    reaches the canonical product parser, whose result is kept exactly; the
    legacy spellings are read only where it returns None.
    """
    from data.corporate_actions import parse_action_subject

    text = re.sub(r"\s+", " ", str(subject or "")).strip()
    if not text:
        return None
    low = text.lower()
    if "right" in low or _UNRESOLVED.search(text) or _NON_EQUITY_BONUS.search(text):
        return None
    norm = text
    for pattern, repl in _LEGACY_WORDS:
        norm = pattern.sub(repl, norm)
    bonuses = _LEGACY_BONUS.findall(norm) if "bonus" in norm.lower() else []
    bonus = _LEGACY_BONUS.search(norm) if bonuses else None
    face = _split_clause_face(norm)
    if bonus and face:
        # A bonus AND a face-value change on one ex-date multiply the share count
        # by both (checked against 30 official 2010-2018 cases: the composite
        # matches the observed price ratio, while the canonical parser applied
        # only the bonus).  Anything not stated exactly once stays withheld.
        faces = [m for clause in _CLAUSE.split(norm) if _SPLIT_WORD.search(clause)
                 for m in _LEGACY_FACE.findall(clause)]
        issued, held = int(bonus.group(1)), int(bonus.group(2))
        old_fv, new_fv = float(face.group(1)), float(face.group(2))
        if len(bonuses) != 1 or len(faces) != 1 or min(issued, held, old_fv, new_fv) <= 0 or old_fv == new_fv:
            return "compound", None
        return "bonus+split", (1.0 + issued / held) * (old_fv / new_fv)
    parsed = parse_action_subject(text)
    if parsed is not None:
        return parsed
    if bonus:
        issued, held = int(bonus.group(1)), int(bonus.group(2))
        if issued <= 0 or held <= 0:
            return None
        return "bonus", 1.0 + issued / held
    if face:
        old_fv, new_fv = float(face.group(1)), float(face.group(2))
        if old_fv <= 0 or new_fv <= 0 or old_fv == new_fv:
            return None
        return ("consolidation" if new_fv > old_fv else "split"), old_fv / new_fv
    return None


def _collapse_events(rows: list[dict], terms: str, unresolved: list[dict]) -> list[dict]:
    """One event per security, ex-date and kind (QT-05).

    The same action reworded across overlapping payloads ("Bonus 1:2" and
    "Bonus Issue 1 : 2"; "Dividend - Rs 6" and "Interim Dividend - Rs 6") must
    count once, never compound.  Identical terms collapse; the same kind with
    DIFFERENT terms on one ex-date is a conflict and is withheld as unresolved.
    Distinct kinds on one ex-date (a split and a bonus together) stay separate.
    Different dividend amounts on one ex-date (interim + final) stay separate.
    """
    out, groups = [], {}
    for r in rows:
        groups.setdefault((r["symbol"], r["isin"], r["ex_date"], r.get("kind", "dividend")), []).append(r)
    for key, items in groups.items():
        values = {round(float(it[terms]), 9) for it in items}
        if terms == "factor" and len(values) > 1:
            for it in items:
                unresolved.append({"symbol": it["symbol"], "ex_date": it["ex_date"], "kind": "conflicting_terms",
                                   "isin": it["isin"], "subject": it["subject"]})
            continue
        kept = {}
        for it in items:
            kept.setdefault(round(float(it[terms]), 9), it)
        out.extend(kept.values())
    return out


def parse_corporate_actions(raw_rows: list[dict]) -> dict[str, pd.DataFrame]:
    """Split official CA rows into factors, dividends and value-unknown events.

    Share counts come from ``parse_share_count_subject``: the production parser
    first, then the legacy spellings.  A dividend subject whose amount cannot
    be read is UNRESOLVED (its ex-date price drop is real but unquantified),
    never zero.
    """
    factors, dividends, unresolved = [], [], []
    seen = set()
    for raw in raw_rows:
        if str(raw.get("series") or "").upper() not in ORDINARY_SERIES:
            continue
        subject = re.sub(r"\s+", " ", str(raw.get("subject") or "")).strip()
        symbol = str(raw.get("symbol") or "").strip().upper()
        try:
            ex = datetime.strptime(str(raw.get("exDate")).strip(), "%d-%b-%Y").date()
        except ValueError:
            continue
        key = (symbol, ex, subject)
        if not symbol or key in seen:      # windows overlap by design; drop exact repeats
            continue
        seen.add(key)
        isin = str(raw.get("isin") or "").strip()
        parsed = parse_share_count_subject(subject)
        if parsed is not None and parsed[0] == "compound":
            unresolved.append({"symbol": symbol, "ex_date": ex, "kind": "compound_share_count",
                               "isin": isin, "subject": subject})
        elif parsed is not None:
            kind, factor = parsed
            factors.append({"symbol": symbol, "ex_date": ex, "factor": float(factor), "kind": kind,
                            "isin": isin, "subject": subject})
        if _DIV_WORD.search(subject) and "interest" not in subject.lower():
            amounts = [float(a) for a in _DIV_AMOUNT.findall(subject)]
            if amounts and all(np.isfinite(amounts)):
                dividends.append({"symbol": symbol, "ex_date": ex, "amount": float(sum(amounts)),
                                  "isin": isin, "subject": subject})
            else:
                unresolved.append({"symbol": symbol, "ex_date": ex, "kind": "dividend_amount_unknown",
                                   "isin": isin, "subject": subject})
        if parsed is None and (_UNRESOLVED.search(subject) or _NON_EQUITY_BONUS.search(subject)):
            # value transfers (bonus debentures/NCRPS/preference, schemes, rights) are withheld,
            # never "OK", even when the same subject also announces a dividend
            unresolved.append({"symbol": symbol, "ex_date": ex, "kind": "value_unknown",
                               "isin": isin, "subject": subject})
    factors = _collapse_events(factors, "factor", unresolved)
    dividends = _collapse_events(dividends, "amount", unresolved)
    cols = {"factors": ["symbol", "ex_date", "factor", "kind", "isin", "subject"],
            "dividends": ["symbol", "ex_date", "amount", "isin", "subject"],
            "unresolved": ["symbol", "ex_date", "kind", "isin", "subject"]}
    out = {}
    for name, data in (("factors", factors), ("dividends", dividends), ("unresolved", unresolved)):
        frame = pd.DataFrame(data, columns=cols[name])
        frame["ex_date"] = pd.to_datetime(frame["ex_date"])
        out[name] = frame
    return out


def resolve_action_symbols(actions: dict[str, pd.DataFrame], identity: pd.DataFrame,
                           *, forward_days: int = 100) -> dict[str, pd.DataFrame]:
    """Map each action to the symbol that traded its ISIN on the ex-date.

    NSE's corporate-action table reports the company's CURRENT ticker, so a
    renamed company's historical actions (ESSELPACK->EPL, LTI->LTIM->LTM) would
    otherwise attach to a symbol that did not exist yet.  Resolution uses the
    latest month-end identity at or before the ex-date.  When the action's ISIN
    first appears after it (a split issues a new ISIN), a later identity within
    ``forward_days`` is accepted ONLY with issuer continuity: that ticker must
    already have carried an ISIN of the same issuer (first 7 characters) at or
    before the ex-date.  The reported ticker is kept only under the same
    continuity test.  Anything else is marked ``mapping=UNMAPPED`` and never
    applied, so a later identity cannot re-attribute a historical action.
    """
    ident = identity.assign(as_of=identity["as_of"].astype("datetime64[ns]"),
                            isin=identity["isin"].fillna("").astype(str), symbol=identity["symbol"].astype(str))
    if ident.duplicated(["as_of", "isin"]).any():
        raise PanelIntegrityError("One ISIN maps to two symbols on one identity date")
    ident = ident.sort_values("as_of")
    out = {}
    for name, frame in actions.items():
        f = frame.reset_index(drop=True)
        f = f.assign(ex_date=f["ex_date"].astype("datetime64[ns]"), isin=f["isin"].fillna("").astype(str),
                     _row=np.arange(len(f)))
        f = f.sort_values("ex_date")
        back = pd.merge_asof(f, ident.rename(columns={"symbol": "_hist"}), left_on="ex_date",
                             right_on="as_of", by="isin", direction="backward")
        fwd = pd.merge_asof(f, ident.rename(columns={"symbol": "_hist"}), left_on="ex_date",
                            right_on="as_of", by="isin", direction="forward",
                            tolerance=pd.Timedelta(days=forward_days))
        back_sym = back.set_index("_row")["_hist"]
        fwd_sym = fwd.set_index("_row")["_hist"]
        f = f.set_index("_row").sort_index()
        f["reported_symbol"] = f["symbol"]
        issuer = f["isin"].str[:7]
        # issuer the forward / reported ticker carried at or before the ex-date
        prior_isin = _prior_isin(ident, pd.DataFrame({"symbol": fwd_sym.reindex(f.index), "ex_date": f["ex_date"]}))
        prior_rep = _prior_isin(ident, pd.DataFrame({"symbol": f["symbol"], "ex_date": f["ex_date"]}))
        b = back_sym.reindex(f.index)
        fw_ok = fwd_sym.reindex(f.index).notna() & (prior_isin.str[:7] == issuer)
        rep_ok = prior_rep.str[:7] == issuer
        f["mapping"] = np.where(b.notna(), "BACKWARD", np.where(fw_ok, "FORWARD_SAME_ISSUER",
                                np.where(rep_ok, "REPORTED_SAME_ISSUER", "UNMAPPED")))
        f["symbol"] = np.where(b.notna(), b, np.where(fw_ok, fwd_sym.reindex(f.index), f["symbol"]))
        out[name] = f.reset_index(drop=True)
    return out


def _prior_isin(ident: pd.DataFrame, query: pd.DataFrame) -> pd.Series:
    """ISIN each ticker carried at the latest identity date at or before ``ex_date``."""
    q = query.assign(_i=np.arange(len(query)), ex_date=query["ex_date"].astype("datetime64[ns]"))
    q = q.dropna(subset=["symbol"])
    q = q.assign(symbol=q["symbol"].astype(str)).sort_values("ex_date")
    right = ident[["as_of", "symbol", "isin"]].assign(symbol=ident["symbol"].astype(str))
    m = pd.merge_asof(q, right, left_on="ex_date", right_on="as_of", by="symbol", direction="backward")
    out = pd.Series("", index=np.arange(len(query)), dtype=object)
    out.loc[m["_i"].to_numpy()] = m["isin"].fillna("").to_numpy()
    out.index = query.index
    return out.astype(str)


# --------------------------------------------------------------- identity ---
def read_identity(cm_zip_paths) -> pd.DataFrame:
    """Month-end symbol -> ISIN rows from official CM bhavcopy ZIPs (legacy or UDiFF)."""
    rows = []
    for path in sorted(cm_zip_paths):
        with zipfile.ZipFile(path) as archive:
            (name,) = archive.namelist()
            text = archive.read(name).decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        for rec in reader:
            rec = {k.strip(): (v or "").strip() for k, v in rec.items() if k}
            if "TckrSymb" in rec:          # UDiFF (July 2024 onward)
                symbol, series, isin, stamp = rec["TckrSymb"], rec["SctySrs"], rec["ISIN"], rec["TradDt"]
                day = datetime.strptime(stamp, "%Y-%m-%d").date()
            else:                           # legacy cm bhavcopy
                symbol, series, isin, stamp = rec["SYMBOL"], rec["SERIES"], rec["ISIN"], rec["TIMESTAMP"]
                day = datetime.strptime(stamp, "%d-%b-%Y").date()
            if series in ORDINARY_SERIES:
                rows.append({"as_of": pd.Timestamp(day), "symbol": symbol, "isin": isin})
    frame = pd.DataFrame(rows, columns=["as_of", "symbol", "isin"]).drop_duplicates()
    if frame.duplicated(["as_of", "symbol"]).any():
        raise PanelIntegrityError("A symbol maps to two ISINs on one identity date")
    return frame.sort_values(["as_of", "symbol"]).reset_index(drop=True)


def attach_identity(panel: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time ISIN: the latest month-end identity at or before each row.

    Rows before a symbol's first observed identity get ``isin=None`` (unknown),
    which research treats as ineligible rather than guessing.
    """
    # Memory-lean: merge only the keys (one copy of the panel, not four); the
    # result is byte-identical to merging the full frame (checked on 2018).
    keys = pd.DataFrame({"date": panel["date"].astype("datetime64[ns]").to_numpy(),
                         "symbol": panel["symbol"].to_numpy(), "_row": np.arange(len(panel))})
    keys = keys.sort_values("date", kind="mergesort")
    right = identity[["as_of", "symbol", "isin"]].rename(columns={"as_of": "date_id"})
    right = right.assign(date_id=right["date_id"].astype("datetime64[ns]")).sort_values("date_id")
    merged = pd.merge_asof(keys, right, left_on="date", right_on="date_id", by="symbol", direction="backward")
    isin = pd.Series(merged["isin"].to_numpy(), index=merged["_row"].to_numpy()).sort_index()
    del keys, right, merged
    out = panel.assign(date=panel["date"].astype("datetime64[ns]"))
    out["isin"] = isin.to_numpy()
    out["ordinary"] = out["isin"].fillna("").str.startswith("INE")
    return out.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------- returns ---
STATUS_OK = "OK"


def daily_returns(panel: pd.DataFrame, actions: dict[str, pd.DataFrame],
                  adjacency: pd.DataFrame) -> pd.DataFrame:
    """Total-return series per symbol-session with an explicit status per row.

    ``ret``      close(t-1) -> close(t), share factor and cash dividend included.
    ``gap_ret``  close(t-1) -> open(t), same treatment (dividend credited at ex open).
    ``intraday`` open(t) -> close(t), no action can occur inside a session.
    Rows whose status is not OK have NaN for ``ret`` and ``gap_ret``.
    """
    p = panel[["date", "symbol", "prev_close", "open", "close"]].copy()
    dates = np.array(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(dates)), index=dates)
    p["di"] = p["date"].map(pos).to_numpy()
    grp = p.groupby("symbol", sort=False)
    p["last_close"] = grp["close"].shift(1)
    p["last_di"] = grp["di"].shift(1)

    # An action whose ex-date has no bar for the symbol (suspension, no trades)
    # belongs to the span return that covers it: the symbol's next traded row.
    keys = p[["symbol", "date"]].assign(apply_date=p["date"].astype("datetime64[ns]"),
                                        symbol=p["symbol"].astype(str)).sort_values("apply_date")

    def _applied(frame):
        if "mapping" in frame.columns:
            frame = frame[frame["mapping"] != "UNMAPPED"]
        a = frame.assign(ex_date=frame["ex_date"].astype("datetime64[ns]"),
                         symbol=frame["symbol"].astype(str)).sort_values("ex_date")
        m = pd.merge_asof(a, keys[["symbol", "apply_date"]], left_on="ex_date", right_on="apply_date",
                          by="symbol", direction="forward")
        return m.dropna(subset=["apply_date"])

    fac = _applied(actions["factors"]).groupby(["symbol", "apply_date"])["factor"].prod().rename("factor")
    div = _applied(actions["dividends"]).groupby(["symbol", "apply_date"])["amount"].sum().rename("dividend")
    unres = _applied(actions["unresolved"]).groupby(["symbol", "apply_date"]).size().rename("n_unresolved")
    key = pd.MultiIndex.from_arrays([p["symbol"], p["date"].astype("datetime64[ns]")])
    p["factor"] = fac.reindex(key).to_numpy()
    p["dividend"] = div.reindex(key).to_numpy()
    p["unresolved"] = unres.reindex(key).fillna(0).to_numpy() > 0
    p["factor"] = p["factor"].fillna(1.0)
    p["dividend"] = p["dividend"].fillna(0.0)

    span = p["di"] - p["last_di"]
    # A span crossing any non-adjacent pair is unverifiable.
    bad_pair = np.zeros(len(dates), dtype=int)
    if len(adjacency):
        for d in adjacency.loc[~adjacency["adjacent"], "date"]:
            bad_pair[int(pos[d])] = 1
    cum_bad = np.cumsum(bad_pair)
    last_idx = p["last_di"].fillna(-1).astype(int).to_numpy()
    cur_idx = p["di"].to_numpy()
    crossed = np.where(last_idx >= 0, cum_bad[cur_idx] - cum_bad[np.maximum(last_idx, 0)], 0) > 0

    gross = p["close"] * p["factor"] + p["dividend"]
    gap_gross = p["open"] * p["factor"] + p["dividend"]
    p["ret"] = gross / p["last_close"] - 1.0
    p["gap_ret"] = gap_gross / p["last_close"] - 1.0
    p["intraday"] = p["close"] / p["open"] - 1.0
    p["span"] = span

    status = np.full(len(p), STATUS_OK, dtype=object)
    first = p["last_close"].isna().to_numpy()
    status[first] = "FIRST_OBSERVATION"
    status[~first & crossed] = "NONADJACENT_SESSION"
    mismatch = (~first & ~crossed & ((p["prev_close"] - p["last_close"]).abs() > PRICE_TOL)).to_numpy()
    status[mismatch & (status == STATUS_OK)] = "PREV_CLOSE_MISMATCH"
    # A share-count action and a cash dividend on one ex-date leave the
    # dividend's share basis ambiguous; withhold rather than pick one.
    combined = (p["factor"].to_numpy() != 1.0) & (p["dividend"].to_numpy() != 0.0)
    status[(p["unresolved"].to_numpy() | combined) & (status == STATUS_OK)] = "UNRESOLVED_ACTION"
    logr = np.log1p(p["ret"].to_numpy(dtype=float))
    no_action = (p["factor"].to_numpy() == 1.0) & (p["dividend"].to_numpy() == 0.0)
    suspect = no_action & ((logr > SUSPECT_UP) | (logr < SUSPECT_DOWN))
    if GENUINE_MOVES:
        adjudicated = pd.MultiIndex.from_tuples([(sym, pd.Timestamp(d)) for sym, d in GENUINE_MOVES])
        suspect &= ~pd.MultiIndex.from_arrays([p["symbol"], p["date"]]).isin(adjudicated)
    status[suspect & (status == STATUS_OK)] = "SUSPECT_UNEXPLAINED_MOVE"
    bad_price = ~((p["close"] > 0) & (p["open"] > 0)).to_numpy()
    status[bad_price & (status == STATUS_OK)] = "INVALID_PRICE"
    p["status"] = status
    withheld = p["status"] != STATUS_OK
    p.loc[withheld, ["ret", "gap_ret"]] = np.nan
    p.loc[~((p["close"] > 0) & (p["open"] > 0)), "intraday"] = np.nan
    return p[["date", "symbol", "ret", "gap_ret", "intraday", "factor", "dividend", "span", "status"]]


def panel_digest(sessions: list[ArchiveSession], action_payload_digests: list[str],
                 identity_digests: list[str], supplement_digests: list[str] | None = None) -> str:
    """One identity for every input byte the panel was built from (supplements included)."""
    h = hashlib.sha256()
    for d in sorted(supplement_digests or []):
        h.update(f"supplement:{d}\n".encode())
    for s in sessions:
        h.update(f"{s.session}:{s.sha256}\n".encode())
    for d in sorted(action_payload_digests):
        h.update(f"ca:{d}\n".encode())
    for d in sorted(identity_digests):
        h.update(f"id:{d}\n".encode())
    h.update(f"reserve:{RESERVE_BOUNDARY}\n".encode())
    return h.hexdigest()


def builder_digest() -> str:
    """SHA-256 of the source that turns inputs into a panel: this module, the CLI
    that selects inputs and merges identity (QT-08), and the shared parser."""
    from pathlib import Path as _P
    import data.corporate_actions as _ca

    h = hashlib.sha256()
    for path in (_P(__file__), _P(__file__).with_name("__main__.py"), _P(_ca.__file__)):
        h.update(path.name.encode() + b"\n" + path.read_bytes())
    return h.hexdigest()


# ------------------------------------------------- legacy CM bhavcopy era ---
def _read_cm_rows(path) -> tuple[date, pd.DataFrame]:
    """Content date and ordinary-series rows of an official CM bhavcopy ZIP (legacy or UDiFF)."""
    with zipfile.ZipFile(path) as archive:
        (name,) = archive.namelist()
        frame = pd.read_csv(io.BytesIO(archive.read(name)), dtype=str)
    frame.columns = [c.strip() for c in frame.columns]
    if "TckrSymb" in frame.columns:               # UDiFF
        m = {"TckrSymb": "symbol", "SctySrs": "series", "PrvsClsgPric": "prev_close", "OpnPric": "open",
             "HghPric": "high", "LwPric": "low", "ClsPric": "close", "TtlTradgVol": "volume",
             "TtlTrfVal": "value", "TtlNbOfTxsExctd": "trades", "ISIN": "isin", "TradDt": "stamp"}
        fmt = "%Y-%m-%d"
    else:                                          # legacy
        m = {"SYMBOL": "symbol", "SERIES": "series", "PREVCLOSE": "prev_close", "OPEN": "open", "HIGH": "high",
             "LOW": "low", "CLOSE": "close", "TOTTRDQTY": "volume", "TOTTRDVAL": "value",
             "TOTALTRADES": "trades", "ISIN": "isin", "TIMESTAMP": "stamp"}
        fmt = "%d-%b-%Y"
    frame = frame[[c for c in m if c in frame.columns]].rename(columns=m)
    for col in ("symbol", "series", "stamp"):
        frame[col] = frame[col].str.strip()
    stamps = set(frame["stamp"].dropna())
    if len(stamps) != 1:
        raise PanelIntegrityError(f"{Path(path).name}: {len(stamps)} content dates")
    day = datetime.strptime(stamps.pop().title(), fmt).date()
    frame = frame[frame["series"].isin(ORDINARY_SERIES)].copy()
    for col in ("prev_close", "open", "high", "low", "close", "volume", "value", "trades"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce") if col in frame.columns else np.nan
    frame["turnover_lacs"] = frame["value"] / 1e5
    frame["deliv_qty"] = np.nan
    frame["deliv_pct"] = np.nan
    if "isin" not in frame.columns:
        frame["isin"] = None
    keep = ["symbol", "series", "prev_close", "open", "high", "low", "close", "volume", "turnover_lacs", "trades",
            "deliv_qty", "deliv_pct", "isin"]
    return day, frame[keep]


def index_cm_archives(directory, *, start: date, end: date) -> list[ArchiveSession]:
    """Content-date official CM ZIPs; byte-identical replays collapse; conflicting payloads raise."""
    _guard_reserve(end)
    by_day: dict[date, list] = {}
    for path in sorted(Path(directory).glob("*.zip")):
        raw = path.read_bytes()
        try:
            day, _ = _read_cm_rows(path)
        except (zipfile.BadZipFile, ValueError, KeyError):
            continue
        if start <= day <= end:
            by_day.setdefault(day, []).append((hashlib.sha256(raw).hexdigest(), path.name, path))
    out = []
    for day in sorted(by_day):
        rows = sorted(by_day[day], key=lambda r: r[1])
        if len({r[0] for r in rows}) != 1:
            raise PanelIntegrityError(f"{day}: different CM payloads claim this session")
        out.append(ArchiveSession(day, rows[0][2], rows[0][0], tuple(r[1] for r in rows[1:])))
    return out


def load_cm_panel(sessions: list[ArchiveSession]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel rows (sec schema, no delivery) and SAME-DAY identity from CM archives."""
    frames, ident = [], []
    for item in sessions:
        day, frame = _read_cm_rows(item.path)
        if frame["symbol"].duplicated().any():
            raise PanelIntegrityError(f"{day}: one symbol in two ordinary series")
        frame.insert(0, "date", pd.Timestamp(day))
        frames.append(frame.drop(columns=["isin"]))
        ident.append(frame[["date", "symbol", "isin"]].dropna(subset=["isin"]).rename(columns={"date": "as_of"}))
    panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"], kind="mergesort")
    identity = pd.concat(ident, ignore_index=True) if ident else pd.DataFrame(columns=["as_of", "symbol", "isin"])
    return panel.reset_index(drop=True), identity.reset_index(drop=True)


def supplement_from_cm(panel: pd.DataFrame, cm_paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recover symbol-days that NSE's sec_bhavdata_full omitted but its CM bhavcopy carries.

    A candidate row (ordinary series, symbol absent from the panel that day) is
    admitted only when BOTH chains corroborate it: its PREV_CLOSE equals the
    symbol's previous panel close, and the symbol's next panel PREV_CLOSE equals
    its close.  Admitted rows have no delivery data and are tagged
    ``source=CM_SUPPLEMENT``.  The input archives are never modified.
    """
    days = sorted(panel["date"].unique())
    present = set(zip(panel["symbol"], panel["date"]))
    by_sym = {s: g for s, g in panel[["symbol", "date", "close", "prev_close"]].groupby("symbol", sort=False)}
    admitted, report = [], []
    for path in cm_paths:
        day, frame = _read_cm_rows(path)
        ts = pd.Timestamp(day)
        if ts not in set(days):
            report.append({"file": Path(path).name, "date": str(day), "status": "DATE_NOT_IN_PANEL"})
            continue
        n_ok = n_rej = 0
        for r in frame.itertuples(index=False):
            if (r.symbol, ts) in present or r.symbol not in by_sym:
                continue
            g = by_sym[r.symbol]
            before, after = g[g["date"] < ts], g[g["date"] > ts]
            ok = (len(before) and len(after)
                  and abs(before["close"].iloc[-1] - r.prev_close) <= PRICE_TOL
                  and abs(after["prev_close"].iloc[0] - r.close) <= PRICE_TOL)
            if ok:
                admitted.append({"date": ts, **{k: getattr(r, k) for k in frame.columns if k != "isin"}})
                n_ok += 1
            else:
                n_rej += 1
        report.append({"file": Path(path).name, "date": str(day), "admitted": n_ok, "rejected": n_rej})
    if not admitted:
        return panel.assign(source="SEC"), pd.DataFrame(report)
    add = pd.DataFrame(admitted).assign(source="CM_SUPPLEMENT")
    out = pd.concat([panel.assign(source="SEC"), add], ignore_index=True)
    return out.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True), pd.DataFrame(report)
