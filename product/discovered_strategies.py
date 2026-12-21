"""Registered discovered strategies -> exploration candidates (22 Dec 2026).

The exploration lane's NEW_STRATEGY bucket takes names a REGISTERED research lead picked. A lead never invents a plan:
a pick is used only when the same symbol is on today's desk with the desk's own entry/stop/target, and the card is
then tagged ``discovered_strategy = <lead id>`` so the trade, its outcome and its learning stay attributed to the lead.

Sources come from a JSON file named by QT_DISCOVERED_LEADS_FILE (none configured = no leads, the bucket's capacity is
reassigned):

    {"sources": [{"id": "V6-M1", "predictions": "/…/shadow-research-v6/predictions",
                  "lane": "M1_nse_momentum_score_long", "direction": "LONG", "isin_map": "/…/NSE.json.gz"}]}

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
            if str(src.get("direction") or "").upper() != "LONG":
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
