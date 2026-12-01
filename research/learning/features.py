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
    """The features a model may use: registered and from a permitted source, else an error."""
    out = []
    for f in features:
        if f not in REGISTRY:
            raise KeyError(f"feature {f} is not registered (no availability rule, no use)")
        if not permitted(f):
            raise PermissionError(f"feature {f}: source {REGISTRY[f]['source']} is not permitted")
        out.append(f)
    return out


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional ranks in [-0.5, 0.5]; missing values sit at the centre (no information)."""
    r = df.rank(pct=True, method="average") - 0.5
    n = df.notna().sum()
    r = r.where(df.notna(), 0.0)
    return r.loc[:, n > 1] if len(df) else r


def matrix(rows: list[dict], features: Iterable[str], *, id_field: str = "isin") -> pd.DataFrame:
    """Model inputs from a freeze's eligible rows: registered features, transformed per the registry."""
    feats = require(features)
    raw = pd.DataFrame({r[id_field]: r["features"] for r in rows if r.get("eligible")}).T
    raw = raw.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    ranked = cs_rank(raw).reindex(columns=feats, fill_value=0.0)
    for f in feats:
        if REGISTRY[f]["transform"] == "raw":
            ranked[f] = raw[f].fillna(0.0)
    return ranked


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
    out = {}
    for isin in isins:
        f = {"rev_qoq": np.nan, "results_seen_5d": 0.0, "promoter_change": np.nan}
        q = latest.get((isin, "income-statement", json.dumps({"fs": "true", "time_period": "quarterly"},
                                                              sort_keys=True)))
        if q:
            pv = period_values(json.loads(gzip.decompress((Path(store_root) / "raw" / f"{q['raw_sha256']}.json.gz")
                                                          .read_bytes()))["data"])
            periods = sorted(pv, key=_period_key)
            if len(periods) >= 2:
                a, b = pv[periods[-1]].get("revenue"), pv[periods[-2]].get("revenue")
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b:
                    f["rev_qoq"] = a / b - 1
            if periods:
                seen = first_seen.get((isin, "income-statement", periods[-1]))
                f["results_seen_5d"] = float(seen is not None and as_of - seen <= timedelta(days=5))
        sh = latest.get((isin, "share-holdings", json.dumps({}, sort_keys=True)))
        if sh:
            pv = period_values(json.loads(gzip.decompress((Path(store_root) / "raw" / f"{sh['raw_sha256']}.json.gz")
                                                          .read_bytes()))["data"])
            periods = sorted(pv, key=_period_key)
            if len(periods) >= 2:
                a, b = pv[periods[-1]].get("promoters"), pv[periods[-2]].get("promoters")
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    f["promoter_change"] = a - b
        out[isin] = f
    return pd.DataFrame(out).T


_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                       "Dec"), 1)}


def _period_key(label: str) -> tuple:
    try:
        m, y = label.split()
        return int(y), _MONTHS[m[:3]]
    except (ValueError, KeyError):
        return (0, 0)
