"""Feature architecture: one registry with point-in-time availability, and as-observed feature builders.

Every feature declares:
- its family;
- its source (and that source's permission);
- WHEN it is knowable;
- its cross-sectional transform.

A feature without a registry entry cannot enter a model. A family whose source
is not permitted cannot enter a model either.

**Availability classes:**
- ``FREEZE``: computed by the collector from bars dated at or before the
  freeze session, frozen before the next open.
- ``AS_OBSERVED``: a provider value with no publication date (fundamentals).
  It is usable only from the moment QuantTerm first OBSERVED it, never from
  the period it describes.
- ``EVENT_CLOCK``: dated items (news). The clock is the later of the
  provider's time and QuantTerm's first sighting.
- ``SNAPSHOT``: intraday snapshots (depth). They are usable from their
  observation time.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

FREEZE, AS_OBSERVED, EVENT_CLOCK, SNAPSHOT = "FREEZE", "AS_OBSERVED", "EVENT_CLOCK", "SNAPSHOT"

# ── information states (P1; audit addendum 3) ────────────────────────────────────────────────
# A value is a NUMBER only when OBSERVED. Every other state is "not a number": never imputed as
# neutral (no centre rank, no 0.0). A REQUIRED feature in any other state refuses the row; an
# OPTIONAL one keeps the row with an explicit `<feature>__known` indicator, and no fixed penalty:
# a fitted model learns from the indicator what (if anything) the absence means. The states differ
# only in what is recorded (age, conflict, publication clock), never in the number used.
OBSERVED = "OBSERVED"                    # measured as of the decision time
UNKNOWN = "UNKNOWN"                      # not available from any permitted source
STALE = "STALE"                          # available but older than the feature's freshness limit
UNRELIABLE = "UNRELIABLE"                # sources contradict, or the value fails validation
NOT_YET_AVAILABLE = "NOT_YET_AVAILABLE"  # not published by the decision time; never back-filled
STATES = (OBSERVED, UNKNOWN, STALE, UNRELIABLE, NOT_YET_AVAILABLE)
KNOWN_SUFFIX = "__known"


class MissingRequired(ValueError):
    """Every eligible row was refused because a REQUIRED feature was not OBSERVED."""

_PRICE = ("ret_1", "ret_5", "ret_20", "ret_60", "mom_12_1", "dist_52wh", "vol_20", "vol_60", "max_ret_20",
          "turnover_med_20_lacs", "turnover_ratio_5_20", "gap_ret_0", "intraday_0", "amihud_20", "beta_60")
REGISTRY: dict[str, dict] = {f: {"family": "price", "source": "upstox_api", "availability": FREEZE,
                                 "transform": "cs_rank"} for f in _PRICE}
REGISTRY.update({
    "rev_qoq": {"family": "fundamentals", "source": "upstox_api", "availability": AS_OBSERVED,
                "transform": "cs_rank", "definition": "latest observed quarter revenue / previous quarter - 1"},
    "results_seen_5d": {"family": "fundamentals", "source": "upstox_api", "availability": AS_OBSERVED,
                        "transform": "raw", "definition": "a new quarter first observed within 5 calendar days"},
    "promoter_change": {"family": "fundamentals", "source": "upstox_api", "availability": AS_OBSERVED,
                        "transform": "cs_rank", "definition": "promoter % latest minus previous observed quarter"},
    "news_count_5d": {"family": "news", "source": "upstox_api", "availability": EVENT_CLOCK, "transform": "cs_rank",
                      "definition": "articles whose event clock is in (T - 5 days, T]"},
    "spread_bp": {"family": "depth", "source": "upstox_api", "availability": SNAPSHOT, "transform": "cs_rank",
                  "definition": "best ask - best bid, bp of mid, latest snapshot at or before T"},
    "imbalance_5": {"family": "depth", "source": "upstox_api", "availability": SNAPSHOT, "transform": "cs_rank",
                    "definition": "(bid qty - ask qty) / total, top 5 levels"},
})


def permitted(feature: str) -> bool:
    from data.source_permissions import SOURCES, ALLOWED_STATUSES
    src = REGISTRY[feature]["source"]
    return any(p.source_id == src and p.status in ALLOWED_STATUSES for p in SOURCES)


def require(features: Iterable[str]) -> list[str]:
    """The features a model may use: registered and from a permitted source, else an error.
    `<feature>__known` (the information-state indicator) is allowed when its feature is."""
    out = []
    for f in features:
        base = f[:-len(KNOWN_SUFFIX)] if f.endswith(KNOWN_SUFFIX) else f
        if base != f:
            require([base])
            out.append(f)
            continue
        if f not in REGISTRY:
            raise KeyError(f"feature {f} is not registered (no availability rule, no use)")
        if not permitted(f):
            raise PermissionError(f"feature {f}: source {REGISTRY[f]['source']} is not permitted")
        out.append(f)
    return out


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional ranks in [-0.5, 0.5] among OBSERVED values only. A missing value stays
    missing (NaN): it is not placed at the centre, which would claim an average reading."""
    r = df.rank(pct=True, method="average") - 0.5
    n = df.notna().sum()
    return r.loc[:, n > 1] if len(df) else r


def value_state(value, *, state: str | None = None, age_days: float | None = None,
                max_age_days: float | None = None) -> str:
    """The information state of one value. An explicit producer state wins (a value present under
    UNRELIABLE or NOT_YET_AVAILABLE is still not usable); OBSERVED needs a finite number; an
    OBSERVED value older than the feature's freshness limit is STALE."""
    finite = isinstance(value, (int, float, np.floating, np.integer)) and np.isfinite(float(value))
    if state is not None and state not in STATES:
        raise ValueError(f"unknown information state {state!r}")
    s = state or (OBSERVED if finite else UNKNOWN)
    if s == OBSERVED and not finite:
        s = UNKNOWN
    if s == OBSERVED and max_age_days is not None and age_days is not None and age_days > max_age_days:
        s = STALE
    return s


def matrix(rows: list[dict], features: Iterable[str], *, id_field: str = "isin",
           required: Iterable[str] = (), indicators: bool = True) -> pd.DataFrame:
    """Model inputs from a freeze's eligible rows: registered features, transformed per the registry.

    Each row may carry ``feature_states`` ({feature: state}) and ``feature_age_days``; without them
    a finite value is OBSERVED and anything else UNKNOWN. Only OBSERVED values become numbers.
    - REQUIRED feature not OBSERVED ⇒ the row is refused (``attrs["refused"]``: id → [(f, state)]).
    - OPTIONAL feature not OBSERVED ⇒ NaN, and ``<f>__known`` = 0 (1 when observed).
    ``attrs`` also holds the state table (``states``), STALE ages / UNRELIABLE notes
    (``notes``) and the per-feature ``missingness`` report."""
    feats = require(features)
    req = set(required)
    if not req <= set(feats):
        raise KeyError(f"required features not in the feature list: {sorted(req - set(feats))}")
    values, states, notes, refused = {}, {}, {}, {}
    for r in rows:
        if not r.get("eligible"):
            continue
        rid = r[id_field]
        vals = r.get("features") or {}
        given = r.get("feature_states") or {}
        ages = r.get("feature_age_days") or {}
        row_v, row_s = {}, {}
        for f in feats:
            st = value_state(vals.get(f), state=given.get(f), age_days=ages.get(f),
                             max_age_days=REGISTRY[f].get("max_age_days"))
            row_s[f] = st
            row_v[f] = float(vals[f]) if st == OBSERVED else np.nan
            if st == STALE:
                notes.setdefault(rid, {})[f] = f"stale: age {ages.get(f)}d > {REGISTRY[f].get('max_age_days')}d"
            elif st == UNRELIABLE:
                notes.setdefault(rid, {})[f] = str((r.get("feature_notes") or {}).get(f, "unreliable"))
        bad = [(f, row_s[f]) for f in feats if f in req and row_s[f] != OBSERVED]
        if bad:
            refused[rid] = bad
            continue
        values[rid], states[rid] = row_v, row_s
    raw = pd.DataFrame.from_dict(values, orient="index").reindex(columns=feats)
    state_df = pd.DataFrame.from_dict(states, orient="index").reindex(columns=feats)
    ranked = cs_rank(raw).reindex(columns=feats)          # a column with ≤1 observation stays NaN
    for f in feats:
        if REGISTRY[f]["transform"] == "raw":
            ranked[f] = raw[f]
    if indicators:
        for f in feats:
            if f not in req:
                ranked[f + KNOWN_SUFFIX] = (state_df[f] == OBSERVED).astype(float)
    if values == {} and refused:
        raise MissingRequired(f"all {len(refused)} eligible rows lack a required feature")
    ranked.attrs.update({"states": state_df, "refused": refused, "notes": notes,
                         "missingness": missingness(state_df)})
    return ranked


def missingness(states: pd.DataFrame, cohorts=None) -> dict:
    """Per feature: count of each information state and the share not OBSERVED. With `cohorts`
    (row id → cohort label, or a Series), the same per cohort."""
    def one(df: pd.DataFrame) -> dict:
        out = {}
        for f in df.columns:
            counts = {s: int((df[f] == s).sum()) for s in STATES}
            n = int(df[f].notna().sum())
            out[f] = dict(counts, n=n, missing_rate=round(1 - counts[OBSERVED] / n, 6) if n else None)
        return out
    report = {"overall": one(states)}
    if cohorts is not None:
        lab = pd.Series(cohorts).reindex(states.index)
        report["by_cohort"] = {str(c): one(states[lab == c]) for c in sorted(lab.dropna().unique())}
    return report


# --------------------------------------------------------------- as observed --
def fundamental_features(store_root: str | Path, isins: Iterable[str], as_of: datetime) -> pd.DataFrame:
    """Features from fundamentals snapshots OBSERVED at or before ``as_of`` only.

    A value observed later is invisible: the snapshot index is filtered by
    ``observed_at <= as_of`` before anything is read (look-ahead is impossible)."""
    from research.sources.upstox_fundamentals import SnapshotStore, period_values
    st = SnapshotStore(store_root)
    obs = [r for r in st.observations() if datetime.fromisoformat(r["observed_at"]) <= as_of]
    latest: dict[tuple, dict] = {}
    first_seen: dict[tuple, datetime] = {}
    seen_series: set[tuple] = set()
    known_periods: dict[tuple, set] = {}
    for r in sorted(obs, key=lambda x: x["observed_at"]):
        sid = (r["isin"], r["kind"], json.dumps(r["params"], sort_keys=True))
        latest[sid] = r
        for p in r["periods"]:
            # A period is "newly seen" only when an EARLIER snapshot of the same series lacked it. The first
            # snapshot of a series shows what was already public, never a new event (cold start, review).
            if sid in seen_series and p not in known_periods.get(sid, set()):
                first_seen.setdefault((r["isin"], r["kind"], p), datetime.fromisoformat(r["observed_at"]))
        known_periods.setdefault(sid, set()).update(r["periods"])
        seen_series.add(sid)
    out, states = {}, {}
    later = {r["isin"] for r in st.observations() if datetime.fromisoformat(r["observed_at"]) > as_of}
    for isin in isins:
        # not observed at all by as_of: NOT_YET_AVAILABLE if the store saw it later, else UNKNOWN.
        # Both are "not a number"; the label is for reporting only (never a model input).
        absent = NOT_YET_AVAILABLE if isin in later else UNKNOWN
        f = {"rev_qoq": np.nan, "results_seen_5d": np.nan, "promoter_change": np.nan}
        s = {"rev_qoq": absent, "results_seen_5d": absent, "promoter_change": absent}
        q = latest.get((isin, "income-statement", json.dumps({"fs": "true", "time_period": "quarterly"},
                                                              sort_keys=True)))
        if q:
            f["results_seen_5d"], s["results_seen_5d"] = 0.0, OBSERVED      # the series WAS observed
            s["rev_qoq"] = UNKNOWN
            pv = period_values(json.loads(gzip.decompress((Path(store_root) / "raw" / f"{q['raw_sha256']}.json.gz")
                                                          .read_bytes()))["data"])
            periods = sorted(pv, key=_period_key)
            if len(periods) >= 2:
                a, b = pv[periods[-1]].get("revenue"), pv[periods[-2]].get("revenue")
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b:
                    f["rev_qoq"], s["rev_qoq"] = a / b - 1, OBSERVED
                elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    s["rev_qoq"] = UNRELIABLE                                  # zero base: invalid
            if periods:
                seen = first_seen.get((isin, "income-statement", periods[-1]))
                f["results_seen_5d"] = float(seen is not None and as_of - seen <= timedelta(days=5))
        sh = latest.get((isin, "share-holdings", json.dumps({}, sort_keys=True)))
        if sh:
            s["promoter_change"] = UNKNOWN
            pv = period_values(json.loads(gzip.decompress((Path(store_root) / "raw" / f"{sh['raw_sha256']}.json.gz")
                                                          .read_bytes()))["data"])
            periods = sorted(pv, key=_period_key)
            if len(periods) >= 2:
                a, b = pv[periods[-1]].get("promoters"), pv[periods[-2]].get("promoters")
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    f["promoter_change"], s["promoter_change"] = a - b, OBSERVED
        out[isin] = f
        states[isin] = s
    df = pd.DataFrame(out).T
    df.attrs["states"] = pd.DataFrame(states).T
    return df


_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                       "Dec"), 1)}


def _period_key(label: str) -> tuple:
    try:
        m, y = label.split()
        return int(y), _MONTHS[m[:3]]
    except (ValueError, KeyError):
        return (0, 0)
