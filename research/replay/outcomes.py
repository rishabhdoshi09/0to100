"""Historical replay, stage 2: settle every scanner candidate with the ONE production rulebook, on real bars.

    PYTHONPATH=. python -m research.replay.outcomes [--workers 8]

For each record of each replayed scan (research.replay.scan_history) three entry arms are settled with
core.evaluation_spec.simulate_trade (buy-stop fill rules, stop before target, gap-aware exits, 2% breakeven
move, 10-session horizon) and costed with core.costs:

  BUY_STOP  the production entry: a buy-stop at the plan's trigger, from the next session.
  NEXT_OPEN a market order at the next session's open (same stop and target).
  CLOSE_T   bought at the close of the signal session itself (same stop and target): the earliest price at
            which the evening's information could have been acted on. It needs a scan before the close.

Also recorded per candidate: how far the fill was above the signal close, the run-up before detection, how
many sessions in a row the name had already qualified, the best and worst excursion after the fill, and the
plain 10-session open-to-open return. HISTORICAL SIMULATION: never paper-forward evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 10


def scans_dir() -> Path:
    from research.replay.scan_history import out_dir
    return out_dir()


def out_dir() -> Path:
    return scans_dir().parent / "outcomes"


RISK_BUDGET = 50_000.0          # exploration risk a trade: 0.5% of Rs 1 crore
NAME_CAP = 1_000_000.0          # 10% of capital in one name


def _arm(prefix: str, res, stop: float, cost_pct: float) -> dict:
    """R on the risk actually taken, and eff_r: rupee result over the risk budget with the desk's sizing rule
    (quantity = risk budget / stop distance, capped at 10% of capital), so a fill close to the stop cannot explode."""
    if not res.filled:
        return {f"{prefix}_outcome": "NO_FILL", f"{prefix}_r": np.nan, f"{prefix}_net_r": np.nan, f"{prefix}_eff_r": np.nan,
                f"{prefix}_fill": np.nan, f"{prefix}_exit": np.nan, f"{prefix}_fill_off": -1, f"{prefix}_exit_off": -1,
                f"{prefix}_ret": np.nan, f"{prefix}_capital": np.nan}
    risk = (res.fill_price - stop) / res.fill_price
    cost_r = cost_pct / 100.0 / risk if risk > 0 else 0.0
    qty = min(RISK_BUDGET / (res.fill_price - stop), NAME_CAP / res.fill_price)
    pnl = qty * (res.exit_price - res.fill_price) - qty * res.fill_price * cost_pct / 100.0
    return {f"{prefix}_outcome": res.outcome, f"{prefix}_r": res.r, f"{prefix}_net_r": res.r - cost_r, f"{prefix}_eff_r": pnl / RISK_BUDGET,
            f"{prefix}_fill": res.fill_price, f"{prefix}_exit": res.exit_price, f"{prefix}_fill_off": res.entry_offset,
            f"{prefix}_exit_off": res.exit_offset, f"{prefix}_ret": res.exit_price / res.fill_price - 1 - cost_pct / 100.0,
            f"{prefix}_capital": qty * res.fill_price}


def _settle_months(months: list[str]) -> list[str]:
    from core.costs import round_trip_cost_pct
    from core.evaluation_spec import simulate_trade
    from research.alpha_lab import panel as P

    F = P.load()
    sym = P.symbols()["symbol"]
    cols = list(F["close"].columns)
    by_name: dict[str, list[int]] = {}
    for j, k in enumerate(cols):
        by_name.setdefault(str(sym.get(k) or k).upper(), []).append(j)
    O, H, L, C = (F[f].to_numpy(dtype=float) for f in ("open", "high", "low", "close"))
    idx = F["close"].index
    pos = {d: i for i, d in enumerate(idx)}
    cost = round_trip_cost_pct("CNC")
    prev_seen: dict[str, tuple[int, int]] = {}                        # symbol -> (last session index, streak)
    done = []
    for month in sorted(months):
        src = scans_dir() / f"{month}.parquet"
        df = pd.read_parquet(src).sort_values(["date", "symbol"])
        rows = []
        for r in df.itertuples(index=False):
            i = pos.get(pd.Timestamp(r.date))
            js = [j for j in by_name.get(r.symbol, []) if i is not None and math.isfinite(C[i, j])]
            if i is None or not js:
                continue
            j = js[-1]
            last, streak = prev_seen.get(r.symbol, (-9, 0))
            streak = streak + 1 if last == i - 1 else 1 if last != i else streak
            prev_seen[r.symbol] = (i, streak)
            row = {"date": r.date, "symbol": r.symbol, "signal_age": streak, "close_t": C[i, j],
                   "run_up_5": C[i, j] / C[i - 5, j] - 1 if i >= 5 and math.isfinite(C[i - 5, j]) else np.nan,
                   "run_up_20": C[i, j] / C[i - 20, j] - 1 if i >= 20 and math.isfinite(C[i - 20, j]) else np.nan}
            a, b = i + 1, i + 1 + HORIZON
            entry, stop, target = (float(x) if x is not None and x == x else np.nan for x in (r.entry, r.stop, r.target))
            plan = bool(math.isfinite(entry) and math.isfinite(stop) and math.isfinite(target) and stop < entry < target)
            row["plan"] = plan
            row["complete_window"] = b <= len(idx)
            if b + 1 <= len(idx) and math.isfinite(O[a, j]) and math.isfinite(O[min(b, len(idx) - 1), j]):
                row["fwd10"] = O[b, j] / O[a, j] - 1 if b < len(idx) else np.nan
            else:
                row["fwd10"] = np.nan
            row["gap_next"] = O[a, j] / C[i, j] - 1 if a < len(idx) and math.isfinite(O[a, j]) else np.nan
            if plan and b <= len(idx):
                hs, ls, cs, os_ = H[a:b, j], L[a:b, j], C[a:b, j], O[a:b, j]
                # 22 Dec 2026: a NaN bar inside the window (suspension, missing archive) makes the outcome UNKNOWN; the
                # dataset turns such rows into NaN labels instead of an unfilled 0R.
                row["window_complete_bars"] = bool(np.isfinite(hs).all() and np.isfinite(ls).all()
                                                   and np.isfinite(cs).all() and np.isfinite(os_).all())
                bs = simulate_trade(entry, stop, target, hs, ls, cs, opens=os_)
                row.update(_arm("bs", bs, stop, cost))
                o1 = os_[0] if len(os_) and math.isfinite(os_[0]) else np.nan
                if math.isfinite(o1) and stop < o1 < target:
                    row.update(_arm("no", simulate_trade(o1, stop, target, hs, ls, cs, opens=os_), stop, cost))
                else:
                    row.update(_arm("no", simulate_trade(0, 0, 0, [], [], []), stop, cost))
                c0 = C[i, j]
                if stop < c0 < target:
                    pre = np.concatenate([[c0], hs]), np.concatenate([[c0], ls]), np.concatenate([[c0], cs]), np.concatenate([[c0], os_])
                    row.update(_arm("cl", simulate_trade(c0, stop, target, pre[0], pre[1], pre[2], opens=pre[3]), stop, cost))
                else:
                    row.update(_arm("cl", simulate_trade(0, 0, 0, [], [], []), stop, cost))
                if bs.filled:
                    risk = bs.fill_price - stop
                    f0 = bs.entry_offset
                    row["mfe_r"] = (np.nanmax(hs[f0:]) - bs.fill_price) / risk
                    row["mae_r"] = (np.nanmin(ls[f0:]) - bs.fill_price) / risk
                    row["fill_vs_close"] = bs.fill_price / C[i, j] - 1
                    row["hold_to_horizon_r"] = (cs[-1] - bs.fill_price) / risk if math.isfinite(cs[-1]) else np.nan
            rows.append(row)
        out = pd.DataFrame(rows)
        target_path = out_dir() / f"{month}.parquet"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        import io
        from core.atomic_io import atomic_write_bytes
        buf = io.BytesIO()
        out.to_parquet(buf, index=False)
        atomic_write_bytes(target_path, buf.getvalue())
        done.append(month)
    return done


def load(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Scan records joined with their settled outcomes, in date order."""
    parts = []
    for p in sorted(scans_dir().glob("*.parquet")):
        o = out_dir() / p.name
        if not o.exists():
            continue
        m = p.stem
        if (start and m < start[:7]) or (end and m > end[:7]):
            continue
        parts.append(pd.read_parquet(p).merge(pd.read_parquet(o), on=["date", "symbol"], how="inner"))
    df = pd.concat(parts, ignore_index=True)
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    months = sorted(p.stem for p in scans_dir().glob("*.parquet"))
    # The streak of consecutive qualifying sessions crosses month ends, so each worker takes a contiguous run of months.
    size = max(1, math.ceil(len(months) / a.workers))
    parts = [months[i:i + size] for i in range(0, len(months), size)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        done = [m for part in ex.map(_settle_months, parts) for m in part]
    print(json.dumps({"months": len(done), "first": done[0] if done else None, "last": done[-1] if done else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
