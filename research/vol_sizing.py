"""Volatility-targeted position sizing (shadow research, cloud cycle 2). It can only shrink a position.

Volatility targeting (Moreira and Muir 2017; Barroso and Santa-Clara 2015) sizes each position so that
its expected volatility contribution is constant: a calm stock gets more shares, a wild one fewer. This
helper computes that size, then applies every house cap. The result can never exceed any of these:

* 1% of capital at risk on the trade: ``qty * (entry - stop) <= risk_cap * capital``;
* 10% of capital in one name: ``qty * entry <= concentration_cap * capital``;
* 5% total open risk across the account, including what is already open;
* the production sizer's own quantity (``risk.position_sizer.size_position``).

Each cap is the stricter of the house constant above and the configured setting, so a looser ``.env``
cannot widen it. Missing or unusable volatility returns 0 shares with a reason: it fails closed and never
falls back to a guess.

Research only. Nothing calls this from the ticket, the paper autopilot or the broker. The CLI reports how
often, and in which direction, vol targeting would change production sizes on walk-forward detections.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

HOUSE_RISK_PER_TRADE = 0.01
HOUSE_CONCENTRATION = 0.10
HOUSE_TOTAL_OPEN_RISK = 0.05
VOL_WINDOW = 60
MIN_VOL_OBS = 40
POSITION_VOL_TARGET = 0.04      # annualised volatility of one position, as a fraction of capital
TRADING_DAYS = 252


def _settings_caps() -> tuple[float, float]:
    try:
        from config import settings
        return float(settings.risk_per_trade_pct), float(settings.max_position_size_pct)
    except Exception:
        return HOUSE_RISK_PER_TRADE, HOUSE_CONCENTRATION


def realised_vol(close: pd.Series, *, window: int = VOL_WINDOW, min_obs: int = MIN_VOL_OBS) -> float | None:
    """Annualised close-to-close volatility of the last ``window`` returns; None if too few finite ones."""
    c = pd.to_numeric(close, errors="coerce").astype(float)
    r = np.log(c.where(c > 0)).diff().iloc[-window:].dropna()
    if len(r) < min_obs:
        return None
    v = float(r.std(ddof=1)) * math.sqrt(TRADING_DAYS)
    return v if math.isfinite(v) and v > 0 else None


def vol_target_qty(entry: float, stop: float, capital: float, annual_vol: float | None, *,
                   open_risk_rupees: float = 0.0, position_vol_target: float = POSITION_VOL_TARGET) -> dict[str, Any]:
    """Shares for one long trade. Returns {"qty", "binding", "reason", "components"}."""
    from risk.position_sizer import size_position

    def zero(reason: str, comps: dict | None = None) -> dict[str, Any]:
        return {"qty": 0, "binding": None, "reason": reason, "components": comps or {}}

    try:
        entry, stop, capital = float(entry), float(stop), float(capital)
        open_risk = float(open_risk_rupees)
    except (TypeError, ValueError):
        return zero("INVALID_INPUT")
    if not all(math.isfinite(x) for x in (entry, stop, capital, open_risk)):
        return zero("INVALID_INPUT")
    risk = entry - stop
    if entry <= 0 or stop <= 0 or risk <= 0 or capital <= 0 or open_risk < 0:
        return zero("INVALID_TRADE_PLAN")
    if annual_vol is None or not math.isfinite(float(annual_vol)) or float(annual_vol) <= 0:
        return zero("VOL_UNAVAILABLE")
    if not (math.isfinite(position_vol_target) and position_vol_target > 0):
        return zero("INVALID_INPUT")
    cfg_risk, cfg_conc = _settings_caps()
    risk_cap = min(HOUSE_RISK_PER_TRADE, cfg_risk if cfg_risk > 0 else HOUSE_RISK_PER_TRADE)
    conc_cap = min(HOUSE_CONCENTRATION, cfg_conc if cfg_conc > 0 else HOUSE_CONCENTRATION)
    room = HOUSE_TOTAL_OPEN_RISK * capital - open_risk
    comps = {
        "vol_target": math.floor(capital * position_vol_target / float(annual_vol) / entry),
        "risk_per_trade": math.floor(risk_cap * capital / risk),
        "concentration": math.floor(conc_cap * capital / entry),
        "total_open_risk": max(0, math.floor(room / risk)) if room > 0 else 0,
        "production_sizer": int(size_position(entry, stop, capital=capital, risk_pct=risk_cap)["qty"]),
    }
    binding = min(comps, key=lambda k: (comps[k], k != "vol_target"))
    qty = max(0, int(comps[binding]))
    # Re-verify with exact arithmetic: the floors above already guarantee it; this makes it impossible to drift.
    while qty > 0 and (qty * risk > risk_cap * capital + 1e-9 or qty * entry > conc_cap * capital + 1e-9
                       or open_risk + qty * risk > HOUSE_TOTAL_OPEN_RISK * capital + 1e-9):
        qty -= 1
    return {"qty": qty, "binding": binding, "reason": "" if qty else "CAP_LEAVES_NO_SHARE", "components": comps}


def compare_on_detections(detections: Iterable[Any], frames: Mapping[str, pd.DataFrame], capital: float) -> dict[str, Any]:
    """How vol targeting would change the production 1%-rule size on each detection (no open book assumed)."""
    from risk.position_sizer import size_position
    rows = []
    for d in detections:
        df = frames.get(d.symbol)
        if df is None:
            continue
        hist = df[pd.DatetimeIndex(df.index).strftime("%Y-%m-%d") <= d.decision]   # point in time
        vol = realised_vol(hist["close"]) if len(hist) else None
        base = int(size_position(d.entry, d.stop, capital=capital, risk_pct=HOUSE_RISK_PER_TRADE)["qty"])
        vt = vol_target_qty(d.entry, d.stop, capital, vol)
        rows.append({"base": base, "vt": vt["qty"], "binding": vt["binding"], "reason": vt["reason"], "vol": vol})
    sized = [r for r in rows if r["base"] > 0 and r["vt"] > 0]
    ratio = [r["vt"] / r["base"] for r in sized]
    bind = pd.Series([r["binding"] for r in rows if r["binding"]]).value_counts().to_dict()
    return {"detections": len(rows), "vol_unavailable": sum(r["reason"] == "VOL_UNAVAILABLE" for r in rows),
            "both_sized": len(sized), "binding_constraint_counts": {str(k): int(v) for k, v in bind.items()},
            "size_ratio_vt_over_production": ({"median": float(np.median(ratio)), "p10": float(np.quantile(ratio, 0.1)),
                                                "p90": float(np.quantile(ratio, 0.9)),
                                                "share_smaller": float(np.mean(np.asarray(ratio) < 1))} if ratio else None),
            "capital": capital, "position_vol_target": POSITION_VOL_TARGET, "vol_window": VOL_WINDOW}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="SSD copy of the production store (never the live runtime)")
    src.add_argument("--fixture", action="store_true", help="synthetic labelled fixture (pipeline check only)")
    ap.add_argument("--capital", type=float, default=10_000_000.0)
    ap.add_argument("--symbols", type=int, default=800)
    ap.add_argument("--accept-unbound-coverage", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.fixture:
        from research._fixtures import synthetic_detections, synthetic_frames
        frames = synthetic_frames()
        dets, label = synthetic_detections(frames), "FIXTURE (synthetic, not market data)"
    else:
        from research import edge_diagnosis as ED
        from research.entry_timing import detections_from_events
        copy = ED.load_copy(a.root, accept_unbound_coverage=a.accept_unbound_coverage)
        frames = copy["frames"]
        if any(str(getattr(df, "attrs", {}).get("provenance", "")).startswith("FIXTURE") for df in frames.values()):
            raise SystemExit("refusing FIXTURE frames without --fixture")
        dets = detections_from_events(ED.collect(frames, symbols=a.symbols)["events"])
        label = f"production store copy ({a.root})"
    rep = {"data_label": label, **compare_on_detections(dets, frames, a.capital)}
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(a.out)
    print(json.dumps({k: rep[k] for k in ("data_label", "detections", "both_sized", "binding_constraint_counts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
