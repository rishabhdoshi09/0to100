"""Point-in-time financial facts from ORIGINAL exchange filings, for research.

A thin layer over the shared parser ``product.pit_xbrl.parse_xbrl``. It is not a
second parser: every number comes from that parser. This module adds what a
point-in-time study needs on top of it:

* a public clock from the exchange listing (dissemination time, to the second),
  never the board-meeting date or the period label;
* revision lineage: Integrated Filing rows carry ``type_Sub``; legacy rows have
  no flag, so the first disseminated row for a (symbol, period, basis) key is the
  original and every later row is a revision;
* consistency checks between the listing and the instance (period end, basis);
* accounting-identity checks on the parsed facts.

A first release that fails a check is EXCLUDED. It is never repaired from a
later revision, because the revision was not public at the original's clock.
Missing facts stay missing; nothing is derived or filled. Units are the
parser's: INR crore for amounts, INR per share for EPS.

Built from the 30 Nov 2026 pilot on 878 held official filings
(docs/research/xbrl_parser_pilot_2026-11-30.md).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, Mapping, Sequence

from product.pit_xbrl import PARSER_VERSION, parse_xbrl

SCHEMA = "research.pit_facts/1"
# Identity tolerance on parsed (crore, 4 dp) facts: 0.5% or Rs 1 lakh.
REL_TOL, ABS_TOL_CR = 0.005, 0.01

OK = "OK"
EXCLUDED = "EXCLUDED"


def _stamp(text: Any) -> datetime | None:
    raw = str(text or "").strip()
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%B-%Y %H:%M:%S"):
        try:
            return datetime.strptime(raw.title() if "%b" in fmt else raw, fmt)
        except ValueError:
            continue
    return None


def _day(text: Any) -> date | None:
    raw = str(text or "").strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.title() if "%b" in fmt else raw, fmt).date()
        except ValueError:
            continue
    return None


def _basis(text: Any) -> str:
    t = str(text or "").strip().lower()
    if t.startswith("consol"):
        return "Consolidated"
    if t.startswith("stand") or t.startswith("non-consol"):
        return "Standalone"
    return ""


@dataclass(frozen=True)
class ListingRow:
    """One exchange listing row, normalised. ``public_time`` is the clock."""
    symbol: str
    isin: str
    period_start: date | None
    period_end: date | None
    basis: str
    public_time: datetime | None
    public_time_source: str
    seq: str
    xbrl_url: str
    fmt: str
    flagged_revision: bool | None  # None: the source has no flag (legacy)
    audited: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def key(self) -> tuple:
        return (self.symbol, self.period_end, self.basis)


def legacy_listing_row(r: Mapping[str, Any]) -> ListingRow:
    """``corporates-financial-results`` row (2018-2025 XBRL era).

    Clock: ``exchdisstime`` (exchange dissemination). If it is absent the row
    has no verified clock and the later of broadcast and filing time is kept,
    flagged, so a study can exclude it.
    """
    dis = _stamp(r.get("exchdisstime"))
    if dis is not None:
        clock, src = dis, "exchdisstime"
    else:
        cands = [t for t in (_stamp(r.get("broadCastDate")), _stamp(r.get("filingDate"))) if t]
        clock, src = (max(cands), "max(broadCastDate,filingDate)") if cands else (None, "")
    url = str(r.get("xbrl") or "")
    return ListingRow(
        symbol=str(r.get("symbol") or "").upper(), isin=str(r.get("isin") or ""),
        period_start=_day(r.get("fromDate")), period_end=_day(r.get("toDate")),
        basis=_basis(r.get("consolidated")), public_time=clock, public_time_source=src,
        seq=str(r.get("seqNumber") or ""), xbrl_url="" if url.endswith("/-") else url, fmt="legacy",
        flagged_revision=None, audited=str(r.get("audited") or ""), raw=dict(r))


def integrated_listing_row(r: Mapping[str, Any]) -> ListingRow:
    """``integrated-filing-results`` row (2025+).

    Clock: ``broadcast_Date`` for originals. Revisions carry no broadcast date
    (771 of 9,211 rows, Apr-Oct 2025); their clock is ``revised_Date``.
    """
    sub = str(r.get("type_Sub") or "").strip().lower()
    flagged = (sub not in ("", "original")) or bool(r.get("revised_Date"))
    clock, src = _stamp(r.get("broadcast_Date")), "broadcast_Date"
    if clock is None and flagged:
        clock, src = _stamp(r.get("revised_Date")), "revised_Date"
    return ListingRow(
        symbol=str(r.get("symbol") or "").upper(), isin="",
        period_start=None, period_end=_day(r.get("qe_Date")),
        basis=_basis(r.get("consolidated")), public_time=clock,
        public_time_source=src if clock else "",
        seq=str(r.get("seq_Id") or ""), xbrl_url=str(r.get("xbrl") or ""), fmt="integrated",
        flagged_revision=flagged, audited=str(r.get("audited") or ""), raw=dict(r))


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL_CR, REL_TOL * max(abs(a), abs(b)))


def identity_checks(facts: Mapping[str, float], source_tags: Mapping[str, str] | None = None) -> dict[str, bool]:
    """Accounting identities testable from the parsed facts (only when every term is present).

    Banks (banking taxonomy: InterestEarned, no RevenueFromOperations) use
    income = interest earned + other income. NBFCs file the Ind-AS layout
    (revenue from operations includes interest), so they take the general rule.
    """
    f = facts
    bank = (source_tags or {}).get("revenue") == "InterestEarned"   # parser fell back: no RevenueFromOperations
    out: dict[str, bool] = {}

    def has(*k):
        return all(x in f for x in k)

    if bank and has("total_income", "interest_earned", "other_income"):
        out["income=interest+other"] = _close(f["total_income"], f["interest_earned"] + f["other_income"])
    elif has("total_income", "revenue", "other_income"):
        out["income=revenue+other"] = _close(f["total_income"], f["revenue"] + f["other_income"])
    if has("pbt", "pbt_before_exceptional", "exceptional_items"):
        out["pbt=pre_exceptional+exceptional"] = _close(f["pbt"], f["pbt_before_exceptional"] + f["exceptional_items"])
    if has("tax", "current_tax", "deferred_tax"):
        out["tax=current+deferred"] = _close(f["tax"], f["current_tax"] + f["deferred_tax"])
    if has("pat_continuing", "pbt", "tax"):
        out["continuing=pbt-tax"] = _close(f["pat_continuing"], f["pbt"] - f["tax"])
    if not bank and has("pbt_before_exceptional", "total_income", "total_expenses"):
        out["pre_exceptional=income-expenses"] = _close(f["pbt_before_exceptional"], f["total_income"] - f["total_expenses"])
    return out


def _months(start: date | None, end: date | None) -> int | None:
    if not start or not end:
        return None
    days = (end - start).days + 1
    for m, lo, hi in ((3, 88, 93), (6, 180, 184), (9, 271, 276), (12, 364, 367)):
        if lo <= days <= hi:
            return m
    return None


def filing_record(row: ListingRow, xml_bytes: bytes) -> dict[str, Any]:
    """Parse one original instance against its listing row. Never raises on bad data."""
    sha = hashlib.sha256(xml_bytes).hexdigest()
    p = parse_xbrl(xml_bytes.decode("utf-8", "ignore"))
    reasons: list[str] = []
    ps, pe = _day(p.get("period_start")), _day(p.get("period_end"))
    months = _months(ps, pe)
    if not p.get("ok"):
        reasons.append("PARSE_FAILED")
    if p.get("current_context") != "OneD":
        reasons.append("NO_ONED_CONTEXT")
    if row.public_time is None:
        reasons.append("NO_PUBLIC_CLOCK")
    elif row.public_time_source != "exchdisstime" and row.fmt == "legacy":
        reasons.append("CLOCK_NOT_DISSEMINATION")
    if row.period_end and pe and row.period_end != pe:
        reasons.append("PERIOD_END_MISMATCH")
    basis = _basis(p.get("nature"))
    if row.basis and basis and row.basis != basis:
        reasons.append("BASIS_MISMATCH")
    if months is None:
        reasons.append("PERIOD_LENGTH_UNRECOGNISED")
    facts = dict(p.get("facts") or {})
    checks = identity_checks(facts, p.get("source_tags"))
    if any(v is False for v in checks.values()):
        reasons.append("IDENTITY_FAILED")
    eps, pat = facts.get("basic_eps"), facts.get("pat")
    flags = []
    if eps == 0.0 and pat not in (None, 0.0) and abs(pat) >= 0.1:
        flags.append("EPS_ZERO_WITH_PROFIT")   # a missing EPS written as 0 (pilot: EIMCOELECO)
        facts.pop("basic_eps", None)
        facts.pop("diluted_eps", None)
    # Lineage (the grouping key) comes from the EXCHANGE LISTING, so an original
    # whose XML is unparseable or mislabelled keeps its place and still blocks
    # its later revisions (review QT-C5-02). Parsed values are kept separately
    # for validation.
    return {
        "schema": SCHEMA, "parser_version": PARSER_VERSION, "xml_sha256": sha,
        "symbol": row.symbol, "isin": row.isin, "seq": row.seq, "format": row.fmt, "xbrl_url": row.xbrl_url,
        "basis": row.basis or basis, "period_start": ps, "period_end": row.period_end or pe, "months": months,
        "parsed_basis": basis, "parsed_period_end": pe,
        "ytd_start": _day(p.get("ytd_start")), "ytd_end": _day(p.get("ytd_end")),
        "fiscal_year_start": _day(p.get("fiscal_year_start")),
        "public_time": row.public_time, "public_time_source": row.public_time_source,
        "flagged_revision": row.flagged_revision, "audited": row.audited or p.get("audited") or "",
        "revision_remark": str((row.raw or {}).get("revision_Remark") or ""),
        "facts": facts, "ytd_facts": dict(p.get("ytd_facts") or {}), "source_tags": dict(p.get("source_tags") or {}),
        "unreadable_fields": list(p.get("unreadable_fields") or []),
        "identity_checks": checks, "flags": flags,
        "status": OK if not reasons else EXCLUDED, "reasons": reasons,
    }


def first_release_table(records: Iterable[Mapping[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """One entry per (symbol, period_end, basis): the ORIGINAL release and its later versions.

    The original is the earliest-disseminated record that is not flagged as a
    revision. Byte-identical re-files are duplicates, not versions. If the
    original is EXCLUDED, the key is EXCLUDED: a later revision never stands in
    for it. Two different originals at the same clock make the key AMBIGUOUS.
    """
    by: dict[tuple, list[Mapping[str, Any]]] = {}
    unordered: set[tuple] = set()
    for r in records:
        if r.get("period_end") is None:
            continue
        key = (r["symbol"], r["period_end"], r["basis"])
        if r.get("public_time") is None:
            unordered.add(key)          # a member of this lineage cannot be ordered: withhold the key
            continue
        by.setdefault(key, []).append(r)
    out: dict[tuple, dict[str, Any]] = {}
    for key in unordered - set(by):
        out[key] = {"status": "UNORDERED_LINEAGE", "original": None, "versions": []}
    for key, rs in by.items():
        if key in unordered:
            out[key] = {"status": "UNORDERED_LINEAGE", "original": None, "versions": rs}
            continue
        rs = sorted(rs, key=lambda x: (x["public_time"], x["seq"]))
        originals = [x for x in rs if x.get("flagged_revision") is not True]
        if not originals:
            out[key] = {"status": "NO_ORIGINAL", "original": None, "versions": rs}
            continue
        first = originals[0]
        same_clock = [x for x in originals if x["public_time"] == first["public_time"]
                      and x["xml_sha256"] != first["xml_sha256"]]
        later = [x for x in rs if x is not first and x["xml_sha256"] != first["xml_sha256"]]
        status = "AMBIGUOUS" if same_clock else first["status"]
        out[key] = {"status": status, "original": first, "versions": later,
                    "n_refiles_identical": sum(1 for x in rs if x is not first and x["xml_sha256"] == first["xml_sha256"])}
    return out


def known_at(table: Mapping[tuple, Mapping[str, Any]], symbol: str, basis: str, t: datetime,
             months: int = 3) -> list[dict[str, Any]]:
    """Original releases of ``symbol``/``basis`` with ``months``-long periods public strictly before ``t``, oldest first."""
    rows = []
    for (sym, pe, b), entry in table.items():
        o = entry.get("original")
        if sym != symbol or b != basis or entry.get("status") != OK or o is None:
            continue
        if o["months"] == months and o["public_time"] < t:
            rows.append(o)
    return sorted(rows, key=lambda x: x["period_end"])


def _quarter_index(d: date) -> int:
    return d.year * 4 + (d.month - 1) // 3


def seasonal_history(rows: Sequence[Mapping[str, Any]], field_name: str) -> list[tuple[int, float | None]]:
    """(calendar-quarter index, value) for every quarter from the first row to the last.

    A quarter with no original release, or a release without the fact, is
    None. Nothing is filled or derived.
    """
    if not rows:
        return []
    got: dict[int, float | None] = {}
    for r in rows:
        v = (r.get("facts") or {}).get(field_name)
        got[_quarter_index(r["period_end"])] = float(v) if isinstance(v, (int, float)) else None
    lo, hi = min(got), max(got)
    return [(q, got.get(q)) for q in range(lo, hi + 1)]


def ytd_continuity(previous: Mapping[str, Any], current: Mapping[str, Any],
                   fields: Sequence[str] = ("revenue", "pbt", "pat")) -> dict[str, bool] | None:
    """Cross-filing check: previous filing's year-to-date + this quarter == this filing's year-to-date.

    Both filings must be public before the current one's clock (point in time).
    Returns None when the check cannot be made (no YTD, Q1, different fiscal
    year, or the previous filing is not the immediately preceding quarter).
    The pilot found 32 of 371 testable filings failing, almost all at the
    audited Q4 (for example COALINDIA consolidated Mar-2026: 9M revenue
    100,953 + Q4 46,490 cr vs a full-year FourD of 168,400 cr); a failure means
    the filer's quarter and year-to-date disagree and either may be wrong.
    """
    cur_ytd = current.get("ytd_facts") or {}
    ps = current.get("period_start")
    if not cur_ytd or ps is None or previous.get("public_time") is None or current.get("public_time") is None:
        return None
    if previous["public_time"] >= current["public_time"]:
        return None
    if (previous.get("symbol"), previous.get("basis")) != (current.get("symbol"), current.get("basis")):
        return None
    if previous.get("status") != OK or previous.get("flagged_revision") is True:
        return None
    prev_end = previous.get("period_end")
    if prev_end is None or (ps - prev_end).days != 1:
        return None
    # The year-to-date spans must be POSITIVELY established and compatible:
    # an unknown fiscal year is never "the same" fiscal year (review QT-C5-08).
    ys, ye = current.get("ytd_start"), current.get("ytd_end")
    if ys is None or ye != current.get("period_end") or ys >= ps:
        return None
    if previous.get("ytd_facts") and previous.get("ytd_start") == ys and previous.get("ytd_end") == prev_end:
        base = previous["ytd_facts"]
    elif previous.get("period_start") == ys:
        base = previous.get("facts") or {}
    else:
        return None
    cur = current.get("facts") or {}
    out = {k: _close(base[k] + cur[k], cur_ytd[k]) for k in fields if k in base and k in cur and k in cur_ytd}
    return out or None


def earnings_measure(record: Mapping[str, Any]) -> tuple[float | None, str]:
    """H-SUE-01's pre-registered earnings measure E, with the rule that produced it.

    * profit before exceptional items and tax when the filing reports it;
    * banks (banking taxonomy, no such line): PBT;
    * otherwise PBT only when the filing reports NO exceptional-item line, so
      that a pre-exceptional figure is never silently replaced by a
      post-exceptional one. A line that is PRESENT but unreadable (blank, nil
      or unparseable) is not "no line": the fallback is withheld (review
      QT-08). A record without ``unreadable_fields`` (built before the field
      existed) cannot prove absence either, so it is withheld too.

    Returns (None, reason) when E cannot be formed; never a filled value.
    """
    f = record.get("facts") or {}
    tags = record.get("source_tags") or {}
    unreadable = record.get("unreadable_fields")
    if isinstance(f.get("pbt_before_exceptional"), (int, float)):
        return float(f["pbt_before_exceptional"]), "PBT_BEFORE_EXCEPTIONAL"
    if tags.get("revenue") == "InterestEarned" and isinstance(f.get("pbt"), (int, float)):
        return float(f["pbt"]), "BANK_PBT"
    if "exceptional_items" not in f and isinstance(f.get("pbt"), (int, float)):
        if unreadable is None:
            return None, "PRESENCE_NOT_RECORDED"
        if "exceptional_items" in unreadable:
            return None, "EXCEPTIONAL_LINE_UNREADABLE"
        return float(f["pbt"]), "PBT_NO_EXCEPTIONAL_LINE"
    return None, "NO_PRE_EXCEPTIONAL_MEASURE"


def quality_grade(record: Mapping[str, Any], continuity: Mapping[str, bool] | None = None) -> dict[str, Any]:
    """A fixed, transparent quality grade per filing (A best .. D unusable).

    D: the filing is EXCLUDED (any gate failed).
    C: passed the gates, but fewer than 2 accounting identities were testable, or
       the clock is not exchange dissemination.
    B: passed with >= 2 identities, but cross-filing continuity failed or could
       not be tested.
    A: passed with >= 2 identities and continuity held.
    Flags (for example EPS_ZERO_WITH_PROFIT) are carried, not scored.
    """
    checks = record.get("identity_checks") or {}
    tested = len(checks)
    src = record.get("public_time_source") or ""
    dissemination = src in ("exchdisstime", "broadcast_Date", "revised_Date")
    if record.get("status") != OK:
        grade = "D"
    elif tested < 2 or not dissemination:
        grade = "C"
    elif not continuity or not all(continuity.values()):
        grade = "B"
    else:
        grade = "A"
    return {"grade": grade, "identities_tested": tested, "identities_passed": sum(bool(v) for v in checks.values()),
            "continuity": dict(continuity) if continuity else None, "clock_source": src,
            "flags": list(record.get("flags") or []), "reasons": list(record.get("reasons") or [])}
