"""Where the desk's top five loses money: one decomposition on admissible history (22 Dec 2026, directive phase 4).

Descriptive, not a policy test (exit policies were already tested and FAILED; this measures WHERE the result comes from).
Units: the desk's exploration top five per session (the PRECLOSE study's strict point-in-time candidates, 2022-01-03 to
2025-10-31, corporate-action adjusted, before the Nov 2025 holdout). Each slot follows the desk's buy-stop and the
production rulebook (stop first, target, ten sessions; a gap through the stop exits at the open), 0.32% costs, and the
desk's sizing (1% risk, 10% name cap) expressed as R of the risk budget.

Reported per slot and per filled trade: fill rate (idle slots), entry premium paid by the buy-stop, gross result split by
exit type, loss beyond the planned stop from gaps, profit given back (best close-to-date vs exit), costs, and the same
for ranks 6-20 (is the top five better than the rest of the pool?). Session-clustered standard errors.
Evidence class: HISTORICAL SIMULATION · discovery evidence only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HORIZON, RISK_PCT, NAME_CAP_PCT, COST_PCT = 10, 1.0, 10.0, 0.32


def trade(fwd: pd.DataFrame, entry: float, stop: float, target: float) -> dict[str, Any] | None:
    if not (0 < stop < entry < target) or len(fwd) < HORIZON + 1:
        return None
    o, h, l, c = (fwd[k].to_numpy(dtype=float)[: HORIZON + 1] for k in ("open", "high", "low", "close"))
    if not np.isfinite(np.r_[o, h, l, c]).all():
        return None
    if h[0] < entry:
        return {"filled": False}
    fill = max(o[0], entry)
    risk = fill - stop
    if risk <= 0:
        return None
    reason, exit_px, k_exit = "TIME", c[HORIZON - 1], HORIZON - 1
    for k in range(HORIZON):
        if k > 0 and o[k] <= stop:
            reason, exit_px, k_exit = "GAP_STOP", o[k], k; break
        if l[k] <= stop:
            reason, exit_px, k_exit = "STOP", stop, k; break
        if h[k] >= target:
            reason, exit_px, k_exit = "TARGET", (o[k] if k > 0 and o[k] >= target else target), k; break
    per = min(1.0 / risk, (NAME_CAP_PCT / RISK_PCT) / fill)
    gross = per * (exit_px - fill)
    cost = per * fill * COST_PCT / 100.0
    best_close = float(np.max(c[: k_exit + 1]))
    return {"filled": True, "reason": reason, "gross": gross, "cost": cost, "net": gross - cost,
            "beyond_stop": per * min(0.0, exit_px - stop) if reason == "GAP_STOP" else 0.0,
            "given_back": per * max(0.0, best_close - exit_px), "premium_pct": None, "risk_used": per * risk,
            "cap_bound": (NAME_CAP_PCT / RISK_PCT) / fill < 1.0 / risk}


def _clustered(by_day: dict[str, list[float]]) -> dict[str, Any]:
    days = [float(np.mean(v)) for v in by_day.values() if v]
    if len(days) < 3:
        return {"mean": None, "se": None, "sessions": len(days)}
    m = float(np.mean(days))
    se = float(np.std(days, ddof=1) / math.sqrt(len(days)))
    return {"mean": round(m, 4), "se": round(se, 4), "t": round(m / se, 2) if se > 0 else None, "sessions": len(days)}


def run(frames_dir: str | Path, candidates_path: str | Path) -> dict[str, Any]:
    slots: dict[str, dict[str, list]] = {"top5": {}, "rank6_20": {}}
    trades: dict[str, list[dict]] = {"top5": [], "rank6_20": []}
    for line in Path(candidates_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        s = rec["session"]
        fp = Path(frames_dir) / f"{s}.parquet"
        if not fp.exists():
            continue
        fr = pd.read_parquet(fp)
        fr["date"] = pd.to_datetime(fr["date"])
        for c in rec.get("top20") or []:
            if c.get("ca_in_window"):
                continue
            g = fr[fr["symbol"] == c.get("symbol")].sort_values("date")
            hist, fwd = g[g["date"] <= pd.Timestamp(s)], g[g["date"] > pd.Timestamp(s)]
            if hist.empty or str(hist["date"].iloc[-1].date()) != s:
                continue
            try:
                t = trade(fwd, float(c["entry"]), float(c["stop"]), float(c["target"]))
            except (TypeError, ValueError, KeyError):
                t = None
            if t is None:
                continue
            grp = "top5" if int(c.get("rank") or 99) <= 5 else "rank6_20"
            slots[grp].setdefault(s, []).append(t["net"] if t["filled"] else 0.0)
            if t["filled"]:
                t["premium_pct"] = (max(float(fwd["open"].iloc[0]), float(c["entry"])) / float(hist["close"].iloc[-1]) - 1) * 100
                t["session"] = s
                trades[grp].append(t)
    out: dict[str, Any] = {"evidence": "HISTORICAL SIMULATION · desk sizing (1% risk, 10% name cap) · discovery evidence only"}
    for grp in ("top5", "rank6_20"):
        tr = pd.DataFrame(trades[grp])
        n_slots = sum(len(v) for v in slots[grp].values())
        by_reason = {}
        for reason, g in tr.groupby("reason"):
            by_reason[reason] = {"share_of_fills": round(len(g) / len(tr), 4), "mean_net_r": round(float(g["net"].mean()), 4),
                                 "contribution_r_per_fill": round(float(g["net"].sum() / len(tr)), 4)}
        out[grp] = {
            "slot_net_r": _clustered(slots[grp]), "slots": n_slots, "fills": int(len(tr)),
            "fill_rate": round(len(tr) / n_slots, 4) if n_slots else None,
            "per_fill": {"gross_r": round(float(tr["gross"].mean()), 4), "cost_r": round(float(tr["cost"].mean()), 4),
                         "net_r": round(float(tr["net"].mean()), 4), "win_rate": round(float((tr["net"] > 0).mean()), 4),
                         "entry_premium_pct": round(float(tr["premium_pct"].mean()), 3),
                         "gap_loss_beyond_stop_r": round(float(tr["beyond_stop"].mean()), 4),
                         "profit_given_back_r": round(float(tr["given_back"].mean()), 4),
                         "mean_risk_used_of_budget": round(float(tr["risk_used"].mean()), 4),
                         "name_cap_binding_share": round(float(tr["cap_bound"].mean()), 4)},
            "by_exit": by_reason}
    a, b = out["top5"]["slot_net_r"], out["rank6_20"]["slot_net_r"]
    out["ranking"] = {"top5_minus_rank6_20_slot_r": round(a["mean"] - b["mean"], 4) if a["mean"] is not None and b["mean"] is not None else None,
                      "note": "same pool, same rules: does the desk's ordering put better trades first?"}
    return out
