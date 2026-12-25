"""Universe-wide current fundamentals: collector, per-company store and coverage report (25 Dec 2026).

What it does
------------
For each active NSE equity (``universe_history.json`` rows with no delisting, mapped to an ISIN through the Upstox
instrument master) it fetches the Upstox fundamentals that the Analytics Token serves, normalises them into one
record per field and writes one JSON file per company. A coverage report then says, per field, how much of the
universe is covered, how much of it is dated and how stale it is.

Honesty rules (each tested in tests/test_fundamentals_collector.py)
-------------------------------------------------------------------
* **Every field record carries** its source and endpoint, ``retrieved_at`` (UTC), the reporting period, the units
  exactly as the provider states them (Upstox ``units_in``: crore), the statement type, the revision (``None`` =
  the provider gives none), the publication date (``None`` and ``dated: false`` = UNDATED) and the company identity
  (ISIN + symbol).
* **Evidence class.** ``CURRENT`` = a live snapshot of the provider's current (possibly restated) values.
  ``PIT_ELIGIBLE`` only when the publication date comes from an INDEPENDENT first-publication clock
  (``INDEPENDENT_CLOCKS``). No source used here has one: Upstox is CURRENT_REVISED_UNDATED
  (``data.upstox_client.fundamentals_provenance``); a vendor's own announcement date (Upstox corporate actions)
  makes a record *dated* but not PIT-eligible; DalalOS history is backfilled (first available >= Sep 2026).
* **Refused sources are never fetched.** Fields that need one (announcements text, orders, guidance, auditor
  qualifications) are reported as UNAVAILABLE with the source and its permission status read from
  ``data.source_permissions`` at report time.
* **Bounded.** The Upstox limiter runs at ``UPSTOX_SHARE`` (40%) of each standard window; a run has a request
  budget; a 429, an auth failure or a run of transport errors stops the run. DalalOS (pledge only) uses its own
  purpose ledger with a lifetime credit cap.
* **Incremental and resumable.** Each (company, variant) keeps its ``retrieved_at``; only stale or failed variants
  are fetched. The company file is the checkpoint, written atomically after each company (``core.atomic_io``).
* **Private.** The store refuses any path inside a Git checkout (the repository is public).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data import egress_guard  # noqa: F401  (importing ``data`` installs the process-wide source guard)
from core.atomic_io import atomic_write_bytes, atomic_write_json, atomic_write_text

DEFAULT_ROOT = Path("/Volumes/QuantTermStorage/QuantTermResearch/fundamentals")
DEFAULT_UNIVERSE = Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/universe_history.json")
DEFAULT_BHAV_DIR = Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/bhav")
DALALOS_LEDGER = Path("/Users/apple/QuantTermResearch/dalalos-fundamentals-20261225")
DALALOS_LIFETIME_CAP = 300
UPSTOX_SHARE = 0.4                       # of 50/s, 500/min, 2,000/30 min: other jobs share the token
EQ_TYPES = frozenset({"EQ", "BE", "BZ"})
CURRENT, PIT_ELIGIBLE = "CURRENT", "PIT_ELIGIBLE"
INDEPENDENT_CLOCKS: frozenset[str] = frozenset()   # e.g. a verified exchange filing clock; none is wired today
STOP_CODES = frozenset({"RATE_LIMITED", "HTTP_401", "HTTP_403", "UDAPI100050"})
TERMINAL = {"UDAPI100011": "NOT_SERVED", "UDAPI100060": "NOT_FOUND", "HTTP_404": "NOT_FOUND"}

# (variant id, kind, params, cadence days)
VARIANTS: tuple[tuple[str, str, dict, int], ...] = (
    ("is_q", "income-statement", {"time_period": "quarterly"}, 7),
    ("is_y", "income-statement", {"time_period": "yearly", "fs": "true"}, 30),
    ("bs", "balance-sheet", {"fs": "true"}, 30),
    ("cf", "cash-flow", {}, 30),
    ("ratios", "key-ratios", {}, 7),
    ("holdings", "share-holdings", {}, 7),
    ("ca", "corporate-actions", {}, 7),
)
TERMINAL_RECHECK_DAYS = 90
# Measured 25 Dec 2026: a consolidated statement can come back with empty histories while the standalone one is
# served (19 of 50 pilot names), and the full_statement lines (EPS) of a *quarterly* request are ANNUAL periods.
STATEMENT_VARIANTS = frozenset({"is_q", "is_y", "bs", "cf"})

# Probed 25 Dec 2026 (one request each, RELIANCE): not served to the Analytics Token without further parameters.
NOT_SERVED_KINDS = {
    "competitors": "HTTP 400 UDAPI100011 on probe; sector comparison is taken from key-ratios sector_value instead",
    "company-profile": "HTTP 404 UDAPI100060 on probe",
}

# field -> (group, units hint for the report)
FIELDS: dict[str, str] = {
    "revenue_q": "quarterly", "operating_profit_q": "quarterly", "net_profit_q": "quarterly",
    "eps_basic_q": "quarterly", "eps_diluted_q": "quarterly", "operating_margin_q": "quarterly",
    "net_margin_q": "quarterly",
    "eps_basic_y": "annual", "eps_diluted_y": "annual", "operating_margin_y": "annual", "net_margin_y": "annual",
    "revenue_y": "annual", "operating_profit_y": "annual", "net_profit_y": "annual",
    "operating_cash_flow_y": "annual", "investing_cash_flow_y": "annual", "financing_cash_flow_y": "annual",
    "total_assets": "balance_sheet", "total_liabilities": "balance_sheet", "current_liabilities": "balance_sheet",
    "non_current_liabilities": "balance_sheet", "equity_capital": "balance_sheet",
    "pe": "ratios", "pb": "ratios", "roe": "ratios", "roce": "ratios", "roa": "ratios", "quick_ratio": "ratios",
    "ev_ebitda": "ratios",
    "sector_pe": "sector_comparison", "sector_pb": "sector_comparison", "sector_roe": "sector_comparison",
    "sector_roce": "sector_comparison", "sector_roa": "sector_comparison", "sector_ev_ebitda": "sector_comparison",
    "promoter_pct": "ownership", "fii_pct": "ownership", "dii_pct": "ownership", "mutual_fund_pct": "ownership",
    "retail_pct": "ownership", "promoter_pledge_pct": "ownership",
    "corporate_actions": "corporate_actions",
}
_RATIO_NAMES = {"P/E": "pe", "P/B": "pb", "ROE": "roe", "ROCE": "roce", "ROA": "roa", "Quick Ratio": "quick_ratio",
                "EV/EBITDA": "ev_ebitda"}
_PCT_RATIOS = frozenset({"roe", "roce", "roa"})
_HOLDING_NAMES = {"promoters": "promoter_pct", "fii": "fii_pct", "mutual_funds": "mutual_fund_pct",
                  "retail_and_other": "retail_pct"}

# Wanted data with no permitted automated source today: (field, needed source ids, why).
UNAVAILABLE = (
    ("announcements_text", ("nse_web", "bse_web"),
     "Reg-30 announcement bodies/attachments live on the exchange websites. NSE RSS (nse_rss, /content/RSS/) is "
     "invited for automation but carries clocks + headlines only, and no collector is built for it in this task."),
    ("order_wins", ("nse_web", "bse_web"), "order announcements are exchange filings / attachments"),
    ("management_guidance", ("nse_web", "bse_web"),
     "investor presentations and call transcripts: exchange filings or company investor-relations sites "
     "(unregistered hosts: refused by default)"),
    ("auditor_qualifications", ("nse_web", "bse_web"),
     "auditor reports are inside results / annual-report PDFs on the exchange sites"),
    ("debt_borrowings", ("upstox_api",),
     "Upstox balance-sheet lines carry no borrowings line (only non-current / current liabilities); not derived"),
    ("first_release_values", ("nse_web",),
     "no permitted source has as-first-published values with a publication clock (docs/research/"
     "f1_data_routes_2026-11-30.md, H-SUE-01)"),
)


# ---------------------------------------------------------------- helpers
def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def period_end(label: Any) -> str | None:
    """'Mar 2026' -> '2026-03-31'; anything else -> None (never guessed)."""
    try:
        d = datetime.strptime(str(label).strip(), "%b %Y")
    except (TypeError, ValueError):
        return None
    return d.replace(day=monthrange(d.year, d.month)[1]).date().isoformat()


def num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        s = str(value).strip().replace(",", "").rstrip("%")
        return float(s) if s and s.lower() not in ("-", "na", "n/a", "none", "null") else None
    except (TypeError, ValueError):
        return None


def evidence_class(publication_date: str | None, clock_source: str | None) -> str:
    """PIT_ELIGIBLE only with a publication date from an independent first-publication clock."""
    return PIT_ELIGIBLE if publication_date and clock_source in INDEPENDENT_CLOCKS else CURRENT


def _latest(history: Any) -> tuple[str | None, Any]:
    """(period label, value) of the latest period in a [{period, value}] list, by parsed period end."""
    best = None
    for h in history or []:
        if isinstance(h, dict) and period_end(h.get("period")):
            if best is None or period_end(h["period"]) > period_end(best["period"]):
                best = h
    return (best["period"], best.get("value")) if best else (None, None)


def _cadence(history: Any) -> str | None:
    """'_q' or '_y' from the spacing of the period labels themselves (never from what was requested)."""
    ends = sorted({period_end(h.get("period")) for h in history or [] if isinstance(h, dict)} - {None}, reverse=True)
    if len(ends) < 2:
        return None
    gap = (datetime.fromisoformat(ends[0]) - datetime.fromisoformat(ends[1])).days
    return "_q" if 80 <= gap <= 100 else "_y" if 350 <= gap <= 380 else None


def _rec(value, *, period, units, prov: Mapping, identity: Mapping, statement_type=None, publication_date=None,
         clock_source=None, derived_from=None, extra=None) -> dict:
    out = {"value": value, "period": period, "period_end": period_end(period) if period else None,
           "units": units, "statement_type": statement_type,
           "source_id": prov.get("source_id"), "endpoint": prov.get("endpoint"), "params": prov.get("params") or {},
           "retrieved_at": prov.get("completed_at") or prov.get("fetched_at"), "body_sha256": prov.get("body_sha256"),
           "revision": None, "publication_date": publication_date, "dated": bool(publication_date),
           "evidence_class": evidence_class(publication_date, clock_source),
           "isin": identity.get("isin"), "symbol": identity.get("symbol")}
    if derived_from:
        out["derived_from"] = list(derived_from)
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------- normalisation
def normalise(variant: str, data: Any, prov: Mapping, identity: Mapping) -> dict[str, dict]:
    """{field: record} for one response. Unknown shapes give {} (never a fabricated value)."""
    out: dict[str, dict] = {}
    if variant in ("is_q", "is_y") and isinstance(data, dict):
        units, st = data.get("units_in"), data.get("type")
        asked = "_q" if variant == "is_q" else "_y"
        for item in data.get("income_statement") or []:
            if isinstance(item, dict) and item.get("category") in ("revenue", "operating_profit", "net_profit"):
                p, v = _latest(item.get("history"))
                suffix = _cadence(item.get("history")) or asked
                if p is not None and num(v) is not None:
                    out[item["category"] + suffix] = _rec(num(v), period=p, units=units, prov=prov,
                                                          identity=identity, statement_type=st)
        for item in data.get("full_statement") or []:
            name = str((item or {}).get("particular") or "").strip().lower()
            key = {"eps - basic": "eps_basic", "eps - diluted": "eps_diluted"}.get(name)
            if key:
                p, v = _latest(item.get("history"))
                suffix = _cadence(item.get("history"))           # quarterly requests carry ANNUAL fs lines
                if suffix is None and p is not None and variant == "is_y":
                    suffix = "_y"
                if p is not None and num(v) is not None and suffix:
                    out[key + suffix] = _rec(num(v), period=p, units="INR per share", prov=prov, identity=identity,
                                             statement_type=st)
        for suffix in ("_q", "_y"):
            rev = out.get("revenue" + suffix)
            for src, dst in (("operating_profit", "operating_margin"), ("net_profit", "net_margin")):
                r = out.get(src + suffix)
                if rev and r and rev["period"] == r["period"] and rev["value"]:
                    out[dst + suffix] = _rec(round(100.0 * r["value"] / rev["value"], 4), period=r["period"],
                                             units="%", prov=prov, identity=identity, statement_type=st,
                                             derived_from=(src + suffix, "revenue" + suffix))
    elif variant == "cf" and isinstance(data, dict):
        for item in data.get("cash_flow") or []:
            cat = (item or {}).get("category")
            if cat in ("operating", "investing", "financing"):
                p, v = _latest(item.get("history"))
                if p is not None and num(v) is not None:
                    out[f"{cat}_cash_flow_y"] = _rec(num(v), period=p, units=data.get("units_in"), prov=prov,
                                                     identity=identity, statement_type=data.get("type"))
    elif variant == "bs" and isinstance(data, dict):
        units, st = data.get("units_in"), data.get("type")
        p, row = None, None
        for h in data.get("history") or []:
            if isinstance(h, dict) and period_end(h.get("period")) and (p is None or period_end(h["period"]) >
                                                                          period_end(p)):
                p, row = h["period"], h
        if row:
            for src, dst in (("total_asset", "total_assets"), ("total_liability", "total_liabilities")):
                if num(row.get(src)) is not None:
                    out[dst] = _rec(num(row[src]), period=p, units=units, prov=prov, identity=identity,
                                    statement_type=st)
        for item in data.get("full_statement") or []:
            name = str((item or {}).get("particular") or "").strip().lower()
            key = {"current liabilities": "current_liabilities", "non-current liabilities": "non_current_liabilities",
                   "equity capital": "equity_capital"}.get(name)
            if key:
                lp, v = _latest(item.get("history"))
                if lp is not None and num(v) is not None:
                    out[key] = _rec(num(v), period=lp, units=units, prov=prov, identity=identity, statement_type=st)
    elif variant == "ratios" and isinstance(data, list):
        for item in data:
            key = _RATIO_NAMES.get(str((item or {}).get("name") or "").strip())
            if not key:
                continue
            units = "%" if key in _PCT_RATIOS else "ratio"
            if num(item.get("company_value")) is not None:
                out[key] = _rec(num(item["company_value"]), period=None, units=units, prov=prov, identity=identity,
                                extra={"period_note": "current, as of retrieval (provider gives no period)"})
            if key != "quick_ratio" and num(item.get("sector_value")) is not None:
                out["sector_" + key] = _rec(num(item["sector_value"]), period=None, units=units, prov=prov,
                                            identity=identity,
                                            extra={"period_note": "current sector aggregate as defined by the "
                                                                  "provider (sector membership not disclosed)"})
    elif variant == "holdings" and isinstance(data, list):
        dii_parts, dii_period = [], None
        for item in data:
            cat = str((item or {}).get("category") or "")
            p, v = _latest(item.get("history"))
            if p is None or num(v) is None:
                continue
            if cat in _HOLDING_NAMES:
                out[_HOLDING_NAMES[cat]] = _rec(num(v), period=p, units="% of shares", prov=prov, identity=identity)
            if cat in ("other_dii", "mutual_funds"):
                dii_parts.append((p, num(v)))
        if len(dii_parts) == 2 and dii_parts[0][0] == dii_parts[1][0]:
            dii_period = dii_parts[0][0]
            out["dii_pct"] = _rec(round(dii_parts[0][1] + dii_parts[1][1], 4), period=dii_period,
                                  units="% of shares", prov=prov, identity=identity,
                                  derived_from=("other_dii", "mutual_funds"))
    elif variant == "ca" and isinstance(data, list):
        from data.upstox_client import corporate_actions_to_events
        events, issues = corporate_actions_to_events(data)
        latest = events[-1] if events else None
        out["corporate_actions"] = _rec(len(events), period=None, units="count of events", prov=prov,
                                        identity=identity,
                                        publication_date=(latest or {}).get("announced"),
                                        clock_source="upstox_vendor_announcement_date",
                                        extra={"latest_ex_date": (latest or {}).get("ex_date"),
                                               "events": events, "parse_issues": issues,
                                               "period_note": "events listed by the provider; no history window "
                                                              "stated"})
    return {k: v for k, v in out.items() if k in FIELDS}


def normalise_pledge(js: Mapping, identity: Mapping, endpoint: str, retrieved_at: str, sha: str) -> dict[str, dict]:
    data = (js or {}).get("data") or {}
    periods = [p for p in data.get("periods") or [] if isinstance(p, dict) and p.get("period_end")]
    if not periods:
        return {}
    last = max(periods, key=lambda p: str(p["period_end"]))
    if num(last.get("pledged_pct")) is None:
        return {}
    prov = {"source_id": "dalalos_api", "endpoint": endpoint, "completed_at": retrieved_at, "body_sha256": sha}
    pe_iso = str(last["period_end"])[:10]
    rec = _rec(num(last["pledged_pct"]), period=None, units="% of promoter holding", prov=prov, identity=identity,
               extra={"period_note": "quarter end from the provider; no filing timestamp in this route; history "
                                     "backfilled (not point-in-time)"})
    rec["period"], rec["period_end"] = pe_iso, pe_iso
    return {"promoter_pledge_pct": rec}


# ---------------------------------------------------------------- store
class Store:
    def __init__(self, root: str | Path):
        from research.sources.upstox_history import inside_checkout
        root = Path(root).expanduser().resolve()
        if inside_checkout(root):
            raise ValueError("vendor values never go inside a Git checkout (the repository is public)")
        self.root = root
        self.companies = root / "companies"

    def path(self, isin: str) -> Path:
        return self.companies / f"{isin}.json"

    def load(self, isin: str) -> dict | None:
        try:
            return json.loads(self.path(isin).read_text())
        except (OSError, ValueError):
            return None

    def save(self, rec: dict) -> None:
        atomic_write_json(self.path(rec["isin"]), rec, indent=None, sort_keys=True)

    def put_raw(self, payload: Any) -> str:
        body = json.dumps(payload, sort_keys=True, default=str).encode()
        sha = hashlib.sha256(body).hexdigest()
        p = self.root / "raw" / f"{sha}.json.gz"
        if not p.exists():
            atomic_write_bytes(p, gzip.compress(body, mtime=0), fsync=False)
        return sha

    def iter_companies(self) -> Iterable[dict]:
        if not self.companies.exists():
            return
        for p in sorted(self.companies.glob("*.json")):
            try:
                yield json.loads(p.read_text())
            except (OSError, ValueError):
                continue

    def log_run(self, rep: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "runs.jsonl", "a") as fh:
            fh.write(json.dumps(rep, sort_keys=True, default=str) + "\n")


def due_variants(rec: dict | None, now: datetime) -> list[tuple[str, str, dict]]:
    out = []
    kinds = (rec or {}).get("variants") or {}
    for vid, kind, params, days in VARIANTS:
        v = kinds.get(vid)
        if v and v.get("retrieved_at"):
            age = now - datetime.fromisoformat(v["retrieved_at"])
            status = v.get("status")
            retry_standalone = (status == "EMPTY" and vid in STATEMENT_VARIANTS and not v.get("standalone_tried"))
            if status in ("OK", "EMPTY") and age < timedelta(days=days) and not retry_standalone:
                continue
            if status in ("NOT_SERVED", "NOT_FOUND") and age < timedelta(days=TERMINAL_RECHECK_DAYS):
                continue
        out.append((vid, kind, params))
    return out


# ---------------------------------------------------------------- universe
def liquidity(bhav_dir: Path, sessions: int = 20) -> dict[str, float]:
    """Median daily turnover (Rs lakh) per symbol over the latest ``sessions`` local bhavcopy files (read-only)."""
    files = []
    for p in Path(bhav_dir).glob("*.csv"):
        try:
            files.append((datetime.strptime(p.stem, "%d%m%Y"), p))
        except ValueError:
            continue
    vals: dict[str, list[float]] = {}
    for _, p in sorted(files)[-sessions:]:
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh, skipinitialspace=True):
                if (row.get("SERIES") or "").strip() in EQ_TYPES:
                    t = num(row.get("TURNOVER_LACS"))
                    if t is not None:
                        vals.setdefault(row["SYMBOL"].strip(), []).append(t)
    return {s: statistics.median(v) for s, v in vals.items()}


def build_universe(history_rows: Sequence[Mapping], instruments: Sequence[Mapping], turnover: Mapping[str, float],
                   as_of: str) -> dict:
    active = sorted({r["symbol"] for r in history_rows if r.get("symbol") and not r.get("delisted")
                     and str(r.get("listed") or "") <= as_of})
    by_sym = {}
    for r in instruments:
        if r.get("segment") == "NSE_EQ" and r.get("instrument_type") in EQ_TYPES and r.get("isin"):
            by_sym.setdefault(r["trading_symbol"], r)
    members, unmatched = [], []
    for s in active:
        r = by_sym.get(s)
        if r is None:
            unmatched.append(s)
            continue
        members.append({"symbol": s, "isin": r["isin"], "instrument_key": r.get("instrument_key"),
                        "instrument_type": r.get("instrument_type"), "turnover_lakh_median": turnover.get(s)})
    ranked = sorted([m for m in members if m["turnover_lakh_median"] is not None],
                    key=lambda m: m["turnover_lakh_median"])
    for i, m in enumerate(ranked):
        m["liquidity_decile"] = 1 + (10 * i) // len(ranked)          # 10 = most liquid
    return {"as_of": as_of, "active": len(active), "members": members, "unmatched": unmatched}


def pilot_sample(members: Sequence[Mapping], per_decile: int = 5) -> list[dict]:
    out = []
    for d in range(1, 11):
        group = sorted((m for m in members if m.get("liquidity_decile") == d), key=lambda m: m["turnover_lakh_median"])
        if not group:
            continue
        step = len(group) / per_decile
        out.extend(group[min(len(group) - 1, int(step * k + step / 2))] for k in range(per_decile))
    return out


def ordered(members: Sequence[Mapping]) -> list[dict]:
    """Most liquid first; names without turnover last."""
    return sorted(members, key=lambda m: (-(m.get("turnover_lakh_median") or -1), m["symbol"]))


# ---------------------------------------------------------------- collection
def collect(store: Store, client, members: Sequence[Mapping], *, budget: int, now: datetime | None = None,
            max_transport_errors: int = 5, pledge=None) -> dict:
    """One bounded pass over ``members`` in order. ``pledge``: optional callable(member) -> {field: record}."""
    from data import upstox_client as U
    rep = {"started_at": utcnow().isoformat(), "budget": budget, "requests": 0, "companies_touched": 0,
           "status": {}, "stopped": None, "pledge_calls": 0}
    transport = 0
    for m in members:
        if rep["requests"] >= budget or rep["stopped"]:
            break
        rec = store.load(m["isin"]) or {"isin": m["isin"], "symbol": m["symbol"], "variants": {}, "fields": {}}
        rec.update(symbol=m["symbol"], instrument_key=m.get("instrument_key"),
                   liquidity_decile=m.get("liquidity_decile"), turnover_lakh_median=m.get("turnover_lakh_median"))
        identity = {"isin": m["isin"], "symbol": m["symbol"]}
        todo = due_variants(rec, now or utcnow())
        changed = False
        for vid, kind, params in todo:
            prior = rec["variants"].get(vid) or {}
            tries = [dict(params)]
            if vid in STATEMENT_VARIANTS:
                standalone = dict(params, type="standalone")
                tries = [standalone, dict(params)] if prior.get("statement_type_used") == "standalone" else \
                    [dict(params), standalone]
            outcome = None                     # the first try that gave fields
            last, made = None, []
            for p in tries:
                if rep["requests"] >= budget or rep["stopped"]:
                    break
                rep["requests"] += 1
                made.append(p.get("type", "default"))
                t = (now or utcnow()).isoformat()
                try:
                    r = client.fundamentals(m["isin"], kind, **p)
                except U.UpstoxRefused as exc:
                    rep["stopped"] = f"refused: {type(exc).__name__}"
                    break
                except U.UpstoxError as exc:
                    code = exc.code or "ERROR"
                    rep["status"][f"{vid}:{code}"] = rep["status"].get(f"{vid}:{code}", 0) + 1
                    transport = transport + 1 if code == "TRANSPORT" else 0
                    if code in STOP_CODES or transport >= max_transport_errors:
                        rep["stopped"] = code
                    if last is None:
                        last = ("ERR", p, code, exc.status, t)
                    break                              # fall back to standalone only on an EMPTY answer
                transport = 0
                prov = dict(r.provenance or {})
                sha = store.put_raw({"provenance": prov, "data": r.data})
                empty = r.data in (None, [], {}) or (isinstance(r.data, dict) and not any(r.data.values()))
                fields = {} if empty else normalise(vid, r.data, prov, identity)
                last = ("OK", p, sha, prov, fields, t)
                if fields:
                    outcome = last
                    break
            if last is None:
                break                                             # budget or stop before any request
            got = outcome or last
            if got[0] == "ERR":
                _, p, code, http, t = got
                rec["variants"][vid] = {"kind": kind, "params": p, "retrieved_at": t,
                                        "status": TERMINAL.get(code, "ERROR"), "code": code, "http_status": http}
            else:
                _, p, sha, prov, fields, t = got
                for k in [k for k, v in rec["fields"].items() if v.get("variant") == vid]:
                    del rec["fields"][k]                          # replaced as a set: no stale leftovers
                for k, v in fields.items():
                    v["variant"] = vid
                    rec["fields"][k] = v
                status = "OK" if fields else "EMPTY"
                rec["variants"][vid] = {"kind": kind, "params": p, "status": status, "raw_sha256": sha,
                                        "retrieved_at": prov.get("completed_at") or t, "n_fields": len(fields),
                                        "pit_status": "CURRENT_REVISED_UNDATED",
                                        "statement_type_used": p.get("type", "default"),
                                        "standalone_tried": "standalone" in made}
                rep["status"][f"{vid}:{status}"] = rep["status"].get(f"{vid}:{status}", 0) + 1
            changed = True
            if rep["stopped"]:
                break
        if pledge is not None and not rep["stopped"]:
            pv = rec["variants"].get("pledge")
            fresh = pv and pv.get("retrieved_at") and (now or utcnow()) - datetime.fromisoformat(
                pv["retrieved_at"]) < timedelta(days=30)
            if not fresh:
                try:
                    got = pledge(m)
                except Exception as exc:                              # credit cap or transport: stop pledges only
                    rep["pledge_stopped"] = type(exc).__name__
                    pledge = None
                    got = None
                if got is not None:
                    rep["pledge_calls"] += 1
                    status, fields = got
                    rec["variants"]["pledge"] = {"kind": "dalalos pledge-trend", "status": status,
                                                 "retrieved_at": utcnow().isoformat()}
                    rec["fields"].pop("promoter_pledge_pct", None)
                    for k, v in fields.items():
                        v["variant"] = "pledge"
                        rec["fields"][k] = v
                    changed = True
        if changed:
            rec["updated_at"] = utcnow().isoformat()
            store.save(rec)
            rep["companies_touched"] += 1
    rep["finished_at"] = utcnow().isoformat()
    return rep


def renormalise(store: Store) -> dict:
    """Recompute every field from the stored raw responses (no request): used after a normaliser fix."""
    n = changed = 0
    for rec in store.iter_companies():
        n += 1
        identity = {"isin": rec["isin"], "symbol": rec.get("symbol")}
        before = json.dumps(rec, sort_keys=True)
        for vid, v in (rec.get("variants") or {}).items():
            if not v.get("raw_sha256"):
                continue
            raw = json.loads(gzip.decompress((store.root / "raw" / f"{v['raw_sha256']}.json.gz").read_bytes()))
            data = raw.get("data")
            empty = data in (None, [], {}) or (isinstance(data, dict) and not any(data.values()))
            fields = {} if empty else normalise(vid, data, raw.get("provenance") or {}, identity)
            for k in [k for k, f in rec["fields"].items() if f.get("variant") == vid]:
                del rec["fields"][k]
            for k, f in fields.items():
                f["variant"] = vid
                rec["fields"][k] = f
            v.update(status="OK" if fields else "EMPTY", n_fields=len(fields))
        if json.dumps(rec, sort_keys=True) != before:
            store.save(rec)
            changed += 1
    return {"companies": n, "rewritten": changed}


def dalalos_pledge_fetcher(ledger_dir: Path = DALALOS_LEDGER, cap: int = DALALOS_LIFETIME_CAP):
    """Callable(member) -> (status, fields) using the credit-accounted DalalOS client (lifetime cap)."""
    from urllib.parse import quote
    from data import source_permissions as SP
    from research.sources import dalalos_client as D
    client = D.Client(ledger_dir, cap=cap, cap_period="lifetime")

    def fetch(m):
        path = f"/stocks/{quote(m['symbol'], safe='')}/pledge-trend"
        SP.require(D.BASE + path)
        status, js, row = client.get(path, {"limit": 4}, worst_case=2)
        if status != 200:
            return f"HTTP_{status}", {}
        f = normalise_pledge(js, {"isin": m["isin"], "symbol": m["symbol"]}, "dalalos:" + path, row["at"],
                             row["sha256"])
        return ("OK" if f else "EMPTY"), f
    return fetch


# ---------------------------------------------------------------- coverage
def coverage(store: Store, universe: Mapping, now: datetime | None = None) -> dict:
    """Per field: % of the eligible universe covered, % of covered that is dated, median staleness. Streams."""
    now = now or utcnow()
    eligible = {m["isin"]: m for m in universe.get("members") or []}
    n = len(eligible)
    acc = {f: {"covered": 0, "dated": 0, "pit": 0, "period_age": [], "retrieval_age": []} for f in FIELDS}
    attempted, by_decile, variant_status = 0, {}, {}
    for rec in store.iter_companies():
        if rec.get("isin") not in eligible:
            continue
        attempted += 1
        d = str(rec.get("liquidity_decile") or "none")
        bd = by_decile.setdefault(d, {"attempted": 0, "with_any_field": 0})
        bd["attempted"] += 1
        bd["with_any_field"] += bool(rec.get("fields"))
        for vid, v in (rec.get("variants") or {}).items():
            key = f"{vid}:{v.get('status')}"
            variant_status[key] = variant_status.get(key, 0) + 1
        for f, r in (rec.get("fields") or {}).items():
            if f not in acc or r.get("value") is None:
                continue
            a = acc[f]
            a["covered"] += 1
            a["dated"] += bool(r.get("dated"))
            a["pit"] += r.get("evidence_class") == PIT_ELIGIBLE
            if r.get("period_end"):
                a["period_age"].append((now.date() - datetime.fromisoformat(r["period_end"]).date()).days)
            if r.get("retrieved_at"):
                a["retrieval_age"].append((now - datetime.fromisoformat(r["retrieved_at"])).total_seconds() / 86400)
    fields = {}
    for f, a in acc.items():
        c = a["covered"]
        fields[f] = {"group": FIELDS[f], "covered": c, "pct_universe": round(100 * c / n, 2) if n else 0.0,
                     "pct_of_attempted": round(100 * c / attempted, 2) if attempted else 0.0,
                     "pct_dated": round(100 * a["dated"] / c, 2) if c else None,
                     "pct_pit_eligible": round(100 * a["pit"] / c, 2) if c else None,
                     "median_period_age_days": statistics.median(a["period_age"]) if a["period_age"] else None,
                     "median_retrieval_age_days": round(statistics.median(a["retrieval_age"]), 2)
                     if a["retrieval_age"] else None}
    from data import source_permissions as SP
    status = {p.source_id: p.status for p in SP.SOURCES}
    unavailable = [{"field": f, "needs": [{"source": s, "status": status.get(s, "UNREGISTERED")} for s in srcs],
                    "reason": why} for f, srcs, why in UNAVAILABLE]
    return {"generated_at": now.isoformat(), "universe_as_of": universe.get("as_of"),
            "active_symbols": universe.get("active"), "eligible_with_isin": n,
            "unmatched_symbols": len(universe.get("unmatched") or []), "attempted_companies": attempted,
            "by_liquidity_decile": dict(sorted(by_decile.items())), "variant_status": dict(sorted(
                variant_status.items())), "fields": fields, "not_served_kinds": NOT_SERVED_KINDS,
            "unavailable": unavailable,
            "evidence_note": "Upstox fundamentals are CURRENT_REVISED_UNDATED: period labels only, no publication "
                             "date, values may be restated. Nothing here is PIT_ELIGIBLE (no independent "
                             "first-publication clock). 'dated' = the provider states a publication/announcement "
                             "date (Upstox corporate actions only)."}


def coverage_markdown(cov: Mapping, runs: Sequence[Mapping] = ()) -> str:
    L = ["# Fundamentals coverage (current, authorised sources only)", "",
         f"Generated {cov['generated_at']} (UTC). Universe as of {cov['universe_as_of']}: "
         f"{cov['active_symbols']} active symbols, {cov['eligible_with_isin']} matched to an ISIN "
         f"({cov['unmatched_symbols']} unmatched), {cov['attempted_companies']} attempted.", "",
         cov["evidence_note"], "",
         "Denominator of `% universe` = the eligible universe (active NSE EQ/BE/BZ names with an ISIN). "
         "`period age` = report date minus the reporting-period end; `retrieval age` = days since fetched.", "",
         "| Field | Group | Covered | % universe | % of attempted | % dated | % PIT-eligible | Median period age (d) "
         "| Median retrieval age (d) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f, r in cov["fields"].items():
        L.append(f"| {f} | {r['group']} | {r['covered']} | {r['pct_universe']} | {r['pct_of_attempted']} | "
                 f"{r['pct_dated'] if r['pct_dated'] is not None else '-'} | "
                 f"{r['pct_pit_eligible'] if r['pct_pit_eligible'] is not None else '-'} | "
                 f"{r['median_period_age_days'] if r['median_period_age_days'] is not None else '-'} | "
                 f"{r['median_retrieval_age_days'] if r['median_retrieval_age_days'] is not None else '-'} |")
    L += ["", "## Attempted companies by liquidity decile (10 = most liquid)", "",
          "| Decile | Attempted | With any field |", "|---|---:|---:|"]
    L += [f"| {d} | {v['attempted']} | {v['with_any_field']} |" for d, v in cov["by_liquidity_decile"].items()]
    L += ["", "## Request outcomes per variant", "", "| Variant:status | Companies |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in cov["variant_status"].items()]
    L += ["", "## Not served by the provider", ""]
    L += [f"- `{k}`: {v}" for k, v in cov["not_served_kinds"].items()]
    L += ["", "## UNAVAILABLE (no permitted automated source)", ""]
    for u in cov["unavailable"]:
        needs = ", ".join(f"{n['source']} ({n['status']})" for n in u["needs"])
        L.append(f"- **{u['field']}** — needs {needs}. {u['reason']}")
    if runs:
        L += ["", "## Runs", "", "| Started (UTC) | Requests | Companies | Pledge calls | Stopped |",
              "|---|---:|---:|---:|---|"]
        L += [f"| {r.get('started_at')} | {r.get('requests')} | {r.get('companies_touched')} | "
              f"{r.get('pledge_calls', 0)} | {r.get('stopped') or '-'} |" for r in runs]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI
def _universe(store: Store, client, args) -> dict:
    p = store.root / "universe.json"
    try:
        u = json.loads(p.read_text())
        if utcnow() - datetime.fromisoformat(u["built_at"]) < timedelta(days=7):
            return u
    except (OSError, ValueError, KeyError):
        pass
    rows = json.loads(Path(args.universe).read_text())
    instruments, _prov = client.instrument_file(
        "NSE.json.gz", keep=lambda r: r.get("segment") == "NSE_EQ" and r.get("instrument_type") in EQ_TYPES)
    u = build_universe(rows, instruments, liquidity(Path(args.bhav_dir)), utcnow().date().isoformat())
    u["built_at"] = utcnow().isoformat()
    atomic_write_json(p, u, indent=None)
    return u


def main(argv=None) -> int:
    from data import upstox_client as U
    ap = argparse.ArgumentParser(prog="python -m research.sources.fundamentals_collector")
    ap.add_argument("cmd", choices=("collect", "report", "renormalise"))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--universe", default=str(DEFAULT_UNIVERSE))
    ap.add_argument("--bhav-dir", default=str(DEFAULT_BHAV_DIR))
    ap.add_argument("--pilot", action="store_true", help="5 names per liquidity decile (50)")
    ap.add_argument("--budget", type=int, default=400, help="Upstox requests this run")
    ap.add_argument("--pledge", action="store_true", help="DalalOS pledge for the selected names (credit-capped)")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)
    store = Store(a.root)
    client = U.UpstoxClient(limiter=U.RateLimiter(share=UPSTOX_SHARE))
    if a.cmd == "renormalise":
        print(json.dumps(renormalise(store)))
        return 0
    universe = _universe(store, client, a)
    if a.cmd == "collect":
        members = pilot_sample(universe["members"]) if a.pilot else ordered(universe["members"])
        client.wire_cap = a.budget + 5
        rep = collect(store, client, members, budget=a.budget, pledge=dalalos_pledge_fetcher() if a.pledge else None)
        rep.update(pilot=a.pilot, selected=len(members))
        store.log_run(rep)
        print(json.dumps({k: rep[k] for k in ("requests", "companies_touched", "stopped", "pledge_calls")}))
        return 0 if not rep["stopped"] or rep["stopped"] == "RATE_LIMITED" else 2
    cov = coverage(store, universe)
    runs = []
    if (store.root / "runs.jsonl").exists():
        runs = [json.loads(x) for x in (store.root / "runs.jsonl").read_text().splitlines() if x.strip()]
    if a.out_json:
        atomic_write_json(a.out_json, cov, indent=1)
    if a.out_md:
        atomic_write_text(a.out_md, coverage_markdown(cov, runs))
    print(json.dumps({"attempted": cov["attempted_companies"], "eligible": cov["eligible_with_isin"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
