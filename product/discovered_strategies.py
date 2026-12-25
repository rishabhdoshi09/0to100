"""Registered discovered strategies -> exploration candidates (22 Dec 2026).

The exploration lane's NEW_STRATEGY bucket takes names a REGISTERED research lead picked. A lead never invents a plan:
a pick is used only when the same symbol is on today's desk with the desk's own entry/stop/target, and the card is
then tagged ``discovered_strategy = <lead id>`` so the trade, its outcome and its learning stay attributed to the lead.

Sources come from a JSON file named by QT_DISCOVERED_LEADS_FILE (none configured = no leads, the bucket's capacity is
reassigned):

    {"sources": [{"id": "V6-M1", "predictions": "/…/shadow-research-v6/predictions",
                  "lane": "M1_nse_momentum_score_long", "direction": "LONG", "isin_map": "/…/NSE.json.gz"}]}

A source of type "conditions" (the research daily-discovery leads.json) carries validated SELECT conditions instead of a
book: a desk card is tagged when it meets every condition, computed point in time from its own price history and from
today's candidate pool (terciles within the pool, market trend/volatility of the pool). A condition the desk cannot
compute (an unknown attribute) means the lead is not applied: it fails closed.

A prediction file formed after the close of session P (``freeze_session``) is used for the first session after P only
(point in time: never a later formation, never a stale one). Only LONG lanes whose status is PREDICTED count. Any
error fails closed to no leads.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Mapping

_ISIN_CACHE: dict[str, dict[str, str]] = {}


def _isin_map(path: str) -> dict[str, str]:
    if path in _ISIN_CACHE:
        return _ISIN_CACHE[path]
    raw = Path(path).read_bytes()
    rows = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    out = {str(r["isin"]).upper(): str(r.get("trading_symbol") or "").upper() for r in rows
           if isinstance(r, Mapping) and r.get("segment") == "NSE_EQ" and r.get("isin") and r.get("trading_symbol")}
    _ISIN_CACHE[path] = out
    return out


def _latest_before(directory: Path, session: str) -> dict[str, Any] | None:
    best = None
    for p in directory.glob("*.json"):
        if p.stem < session and (best is None or p.stem > best.stem):
            best = p
    if best is None:
        return None
    data = json.loads(best.read_text(encoding="utf-8"))
    return data if str(data.get("freeze_session") or best.stem) < session else None


def load_leads(session: str, *, config: Mapping[str, Any] | None = None, previous_session: str | None = None) -> dict[str, dict]:
    """symbol -> lead for today's session; {} when nothing is configured or anything fails."""
    try:
        if config is None:
            path = os.environ.get("QT_DISCOVERED_LEADS_FILE", "").strip()
            if not path:
                return {}
            config = json.loads(Path(path).read_text(encoding="utf-8"))
        out: dict[str, dict] = {}
        for src in config.get("sources") or []:
            if src.get("type") == "conditions" or str(src.get("direction") or "").upper() != "LONG":
                continue
            pred = _latest_before(Path(src["predictions"]), session)
            if not pred or (previous_session and str(pred.get("freeze_session")) != previous_session):
                continue                                         # only the formation made at the previous close
            lane = (pred.get("lanes") or {}).get(src["lane"]) or {}
            if lane.get("status") != "PREDICTED":
                continue
            isin = _isin_map(src["isin_map"])
            for rank, code in enumerate(lane.get("book") or []):
                sym = isin.get(str(code).upper())
                if sym and sym not in out:
                    out[sym] = {"lead_id": str(src["id"]), "lane": src["lane"], "formation": pred.get("freeze_session"),
                                "rank": rank, "spec_sha256": pred.get("spec_sha256")}
        return out
    except Exception:
        return {}


def tag_cards(cards: list[dict], leads: Mapping[str, Mapping[str, Any]]) -> int:
    """Tag desk cards picked by a lead (the desk's plan is kept). Returns how many were tagged."""
    n = 0
    for card in cards:
        lead = leads.get(str(card.get("symbol") or "").upper())
        if lead and not card.get("discovered_strategy"):
            card["discovered_strategy"] = lead["lead_id"]
            card["discovered_strategy_detail"] = dict(lead)
            n += 1
    return n


_PRICE_ATTRS = ("mom20", "mom120", "dist52", "atrp", "volr", "clv", "gap", "contraction", "deliv", "risk_frac")


def tag_condition_cards(cards: list[dict], leads: list[dict], history, *, session: str, pool_size: int = 20) -> int:
    """Tag cards that satisfy a validated SELECT lead's conditions. ``history(symbol)`` returns bars (index = dates).

    Point in time: only bars dated <= ``session`` are used. Terciles are taken within the scored pool, as in discovery.
    Returns how many cards were tagged."""
    import numpy as np
    import pandas as pd
    from product.discovery_features import candidate_features
    select = [l for l in leads if str(l.get("direction")) == "SELECT" and l.get("conditions")]
    if not select or not cards:
        return 0

    def _score(c):
        try:
            return float(c.get("score") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    # Discovery measured terciles inside the desk's top-20 pool: match inside the 20 highest-scored cards only.
    full = cards
    cards = sorted(cards, key=_score, reverse=True)[:pool_size]
    feats = []
    for card in cards:
        try:
            frame = history(str(card.get("symbol") or ""))
        except Exception:
            frame = None
        row = {k: float("nan") for k in _PRICE_ATTRS}
        if frame is not None and len(frame):
            f = frame[[str(ix)[:10] <= session for ix in frame.index]]
            if len(f) and str(f.index[-1])[:10] == session:
                row.update(candidate_features(f))
        try:
            e, s = float(card.get("entry")), float(card.get("stop"))
            row["risk_frac"] = (e - s) / e if e > 0 else float("nan")
        except (TypeError, ValueError):
            pass
        feats.append(row)
    df = pd.DataFrame(feats)
    attrs: dict[str, list[str]] = {}
    for k in _PRICE_ATTRS:
        pct = df[k].rank(pct=True)
        attrs[f"{k}_t"] = list(np.where(pct.isna(), "", np.where(pct <= 1 / 3, "LOW", np.where(pct <= 2 / 3, "MID", "HIGH"))))
    pool_mom = float(np.nanmedian(df["mom20"])) if df["mom20"].notna().any() else float("nan")
    market = {"market_trend": "UP" if pool_mom > 0 else "DOWN" if pool_mom == pool_mom else ""}
    tagged = 0
    for lead in select:
        conds = [tuple(c) for c in lead["conditions"]]
        if any(col not in attrs and col not in market for col, _ in conds):
            continue                                            # an attribute the desk cannot compute: fail closed
        for i, card in enumerate(cards):
            if card.get("discovered_strategy"):
                continue
            ok = all((attrs[col][i] if col in attrs else market[col]) == val for col, val in conds)
            if ok:
                card["discovered_strategy"] = str(lead["id"])
                card["discovered_strategy_detail"] = {"lead_id": lead["id"], "conditions": lead["conditions"],
                                                      "validation": lead.get("validation")}
                tagged += 1
    return tagged


def load_condition_leads(config: Mapping[str, Any] | None = None) -> list[dict]:
    """Validated leads from every source of type "conditions"; [] on any failure."""
    try:
        if config is None:
            path = os.environ.get("QT_DISCOVERED_LEADS_FILE", "").strip()
            if not path:
                return []
            config = json.loads(Path(path).read_text(encoding="utf-8"))
        out = []
        for src in config.get("sources") or []:
            if src.get("type") == "conditions":
                out += list((json.loads(Path(src["leads"]).read_text(encoding="utf-8")) or {}).get("leads") or [])
        return out
    except Exception:
        return []
