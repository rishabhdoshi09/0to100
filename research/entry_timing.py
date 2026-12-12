"""Entry-timing comparison (shadow research, cloud cycle 2): buy-stop at the trigger vs the next session's open.

The trade autopsy (research/trade_autopsy.py) attributes part of the setups' loss to the buy-stop fill: a
trade fills only after the price has already risen. This module measures that directly, for the SAME
detections and the SAME stop, target and exit rules:

* ``BUY_STOP``  : the production entry. ``core.evaluation_spec.simulate_trade(entry=trigger, ...)``.
* ``NEXT_OPEN`` : a market order at the next session's open. It is expressed through the SAME rulebook by
  passing the next session's open as the trigger: a buy-stop at the bar's own open fills at that open on
  that bar, with every later rule (gap-aware stop and target, breakeven trail, horizon, FLAT mark) unchanged.
  If the open is already at or below the stop the setup was invalidated before entry: NO_FILL.

Nothing here forks the rulebook (invariant 8): only the entry price passed to ``simulate_trade`` differs.

Outputs per detection: net R on the risk actually taken (fill minus stop) and net return on capital
(exit / fill - 1 - round-trip cost). R denominators differ between the arms, so the capital return is
the primary paired comparison; R is reported alongside. Inference is overlap-aware
(``research.overlap_inference``), clustered by decision session.

Research only. It never reaches the BUY gate, a paper book or a broker.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from core.costs import cost_in_r, round_trip_cost_pct
from core.evaluation_spec import HORIZON_SESSIONS, simulate_trade

BUY_STOP = "BUY_STOP"
NEXT_OPEN = "NEXT_OPEN"
FIXTURE_LABEL = "FIXTURE (synthetic, not market data)"


@dataclass(frozen=True)
class Detection:
    symbol: str
    decision: str          # YYYY-MM-DD of the decision session (the signal bar)
    entry: float           # production buy-stop trigger
    stop: float
    target: float
    be_pct: float | None = None


@dataclass(frozen=True)
class ArmResult:
    outcome: str
    filled: bool
    fill: float
    exit: float
    net_r: float | None
    net_ret: float | None


def _arm(entry: float, d: Detection, path: tuple, cost_pct: float) -> ArmResult:
    opens, highs, lows, closes = path
    res = simulate_trade(entry, d.stop, d.target, highs, lows, closes, opens=opens, be_pct=d.be_pct)
    if not res.filled:
        return ArmResult(res.outcome, False, 0.0, 0.0, None, None)
    risk_frac = (res.fill_price - d.stop) / res.fill_price
    net_r = res.r - cost_in_r(risk_frac)
    net_ret = res.exit_price / res.fill_price - 1.0 - cost_pct / 100.0
    return ArmResult(res.outcome, True, res.fill_price, res.exit_price, net_r, net_ret)


def compare_one(d: Detection, path: tuple | None) -> dict[str, Any] | None:
    """Both arms for one detection. ``path`` = (opens, highs, lows, closes) of the bars after the decision."""
    if path is None:
        return None
    opens = path[0]
    if opens is None or len(opens) == 0 or not math.isfinite(float(opens[0])) or float(opens[0]) <= 0:
        return None            # no tradable next open: the comparison is undefined, never invented
    cost_pct = round_trip_cost_pct()
    a = _arm(d.entry, d, path, cost_pct)
    b = _arm(float(opens[0]), d, path, cost_pct)
    return {"symbol": d.symbol, "decision": d.decision, BUY_STOP: asdict(a), NEXT_OPEN: asdict(b)}


def _infer(pairs: list[tuple[int, float]], horizon: int) -> dict[str, Any]:
    from research.overlap_inference import cells_from_pairs, overlap_robust_test
    if not pairs:
        return {"n": 0, "status": "EMPTY"}
    res = overlap_robust_test(cells_from_pairs(pairs), horizon)
    out = {k: res.get(k) for k in ("n", "independent_sessions", "mean", "se", "ci95", "lower_95_one_sided", "status")}
    for k in ("mean", "se", "lower_95_one_sided"):
        if out.get(k) is not None:
            out[k] = round(float(out[k]), 6)
    if out.get("ci95"):
        out["ci95"] = [round(float(x), 6) for x in out["ci95"]]
    return out


def summarise(rows: Iterable[Mapping[str, Any]], ordinal: Mapping[str, int], *,
              horizon: int = HORIZON_SESSIONS) -> dict[str, Any]:
    """Paired and per-arm statistics, clustered by decision session."""
    rows = [r for r in rows if r and r["decision"] in ordinal]
    both = [r for r in rows if r[BUY_STOP]["filled"] and r[NEXT_OPEN]["filled"]]
    only_open = [r for r in rows if r[NEXT_OPEN]["filled"] and not r[BUY_STOP]["filled"]]
    only_stop = [r for r in rows if r[BUY_STOP]["filled"] and not r[NEXT_OPEN]["filled"]]

    def pairs(src, f):
        return [(ordinal[r["decision"]], v) for r in src for v in [f(r)] if v is not None and math.isfinite(v)]

    def per_detection(arm):     # a detection that never fills earns 0 on capital (no trade, no cost)
        return pairs(rows, lambda r: r[arm]["net_ret"] if r[arm]["filled"] else 0.0)

    return {
        "detections": len(rows),
        "fill_rate": {BUY_STOP: (sum(r[BUY_STOP]["filled"] for r in rows) / len(rows)) if rows else None,
                      NEXT_OPEN: (sum(r[NEXT_OPEN]["filled"] for r in rows) / len(rows)) if rows else None},
        "both_filled": len(both), "next_open_only": len(only_open), "buy_stop_only": len(only_stop),
        "paired_diff_net_ret_next_open_minus_buy_stop": _infer(
            pairs(both, lambda r: r[NEXT_OPEN]["net_ret"] - r[BUY_STOP]["net_ret"]), horizon),
        "paired_diff_net_r_next_open_minus_buy_stop": _infer(
            pairs(both, lambda r: r[NEXT_OPEN]["net_r"] - r[BUY_STOP]["net_r"]), horizon),
        "net_ret_per_detection": {BUY_STOP: _infer(per_detection(BUY_STOP), horizon),
                                  NEXT_OPEN: _infer(per_detection(NEXT_OPEN), horizon)},
        "net_ret_next_open_on_detections_buy_stop_never_filled": _infer(
            pairs(only_open, lambda r: r[NEXT_OPEN]["net_ret"]), horizon),
        "net_r_filled": {BUY_STOP: _infer(pairs(rows, lambda r: r[BUY_STOP]["net_r"]), horizon),
                         NEXT_OPEN: _infer(pairs(rows, lambda r: r[NEXT_OPEN]["net_r"]), horizon)},
        "rulebook": "core.evaluation_spec.simulate_trade (entry parameter only)",
        "cost_round_trip_pct": round_trip_cost_pct(),
    }


def path_after(frame, decision: str, horizon: int = HORIZON_SESSIONS) -> tuple | None:
    """(opens, highs, lows, closes) of the ``horizon`` sessions after ``decision``; None if incomplete."""
    import numpy as np
    import pandas as pd
    if frame is None or "open" not in frame:
        return None
    days = pd.DatetimeIndex(frame.index).strftime("%Y-%m-%d")
    pos = int(np.searchsorted(days, decision, side="right"))
    if pos == 0 or days[pos - 1] != decision or pos + horizon > len(frame):
        return None
    w = frame.iloc[pos:pos + horizon]
    return (w["open"].to_numpy(float), w["high"].to_numpy(float), w["low"].to_numpy(float),
            w["close"].to_numpy(float))


def run(detections: Sequence[Detection], frames: Mapping[str, Any], *, label: str,
        horizon: int = HORIZON_SESSIONS) -> dict[str, Any]:
    import pandas as pd
    rows = [compare_one(d, path_after(frames.get(d.symbol), d.decision, horizon)) for d in detections]
    dates = sorted({x for df in frames.values() for x in pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")})
    ordinal = {x: i for i, x in enumerate(dates)}
    return {"data_label": label, "summary": summarise([r for r in rows if r], ordinal, horizon=horizon),
            "skipped_no_path": sum(r is None for r in rows)}


def detections_from_events(events: Iterable[Mapping[str, Any]]) -> list[Detection]:
    """Production walk-forward detections (research.edge_diagnosis.collect) that carry their levels."""
    out = []
    for e in events:
        if e.get("fate") not in ("FILLED", "NO_FILL") or e.get("entry") is None:
            continue
        out.append(Detection(str(e["symbol"]), str(e["decision"]), float(e["entry"]), float(e["stop"]),
                             float(e["target"]), e.get("be_pct")))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="SSD copy of the production store (never the live runtime)")
    src.add_argument("--fixture", action="store_true", help="synthetic labelled fixture (pipeline check only)")
    ap.add_argument("--symbols", type=int, default=800)
    ap.add_argument("--accept-unbound-coverage", action="store_true")
    ap.add_argument("--holdout-start", default=None, help="drop decisions on/after this date (default: the "
                    "research.loss_attribution holdout)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.fixture:
        from research._fixtures import synthetic_frames, synthetic_detections
        frames = synthetic_frames()
        rep = run(synthetic_detections(frames), frames, label=FIXTURE_LABEL)
    else:
        from research import edge_diagnosis as ED
        from research.loss_attribution import HOLDOUT_START
        copy = ED.load_copy(a.root, accept_unbound_coverage=a.accept_unbound_coverage)
        frames = copy["frames"]
        if any(str(getattr(df, "attrs", {}).get("provenance", "")).startswith("FIXTURE") for df in frames.values()):
            raise SystemExit("refusing FIXTURE frames without --fixture")
        events = ED.collect(frames, symbols=a.symbols)["events"]
        cut = a.holdout_start or HOLDOUT_START
        dets = [d for d in detections_from_events(events) if d.decision < cut]
        rep = run(dets, frames, label=f"production store copy ({a.root}); decisions before {cut}")
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(a.out)
    s = rep["summary"]
    print(json.dumps({"data_label": rep["data_label"], "detections": s["detections"], "fill_rate": s["fill_rate"],
                      "paired_diff_net_ret": s["paired_diff_net_ret_next_open_minus_buy_stop"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
