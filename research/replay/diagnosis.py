"""Economic diagnosis: where the production exploration lane loses money, on the historical replay.

    PYTHONPATH=. python -m research.replay.diagnosis

The lane measured is what the desk does today: each session the top five exploration candidates by the fixed
rule, a buy-stop at the trigger, the plan's stop and target with the breakeven move, a 10-session limit,
0.5% of capital risked a trade (at most 10% of capital in a name), delivery costs.

A waterfall changes ONE thing per step on the same sessions, in R per signal slot (a signal that never fills
earns 0R), so the steps add up to the lane's result with nothing left over:

  market      what the liquid universe earned, bought at the next open and held 10 sessions
  signal      the scanner's candidates instead of the universe (same simple hold)
  ranking     the desk's top five instead of all candidates (same simple hold)
  exits       the plan's stop, target and breakeven instead of the simple hold (next-open entry)
  entry       the buy-stop trigger instead of the next open
  costs       taxes, fees and slippage
  sizing      the 10%-of-capital cap on quantity

Rupees a year = R x Rs 50,000 x the number of trades a year the account can actually hold (measured by the
portfolio replay, not assumed). What the waterfall cannot attribute is listed as unexplained, not assigned.
HISTORICAL SIMULATION on a survivorship-limited panel: a diagnosis, not evidence of an edge.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.replay import dataset as DS
from research.replay.outcomes import RISK_BUDGET

START = "2018-01-01"
MIN_RISK = 0.005


def _mean_t(daily: pd.Series) -> dict:
    x = daily.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return {"mean": float(x.mean()) if n else 0.0, "t": 0.0, "days": n}
    xc = x - x.mean()
    lag = 10
    var = float(xc @ xc) / n + 2 * sum((1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / n for k in range(1, lag + 1))
    se = math.sqrt(max(var, 1e-12) / n)
    return {"mean": float(x.mean()), "t": float(x.mean() / se), "days": n}


def waterfall(df: pd.DataFrame, top: pd.DataFrame) -> dict:
    """Each step as a daily series (mean over the day's slots), then averaged over days."""
    risk_med = float(df["risk_frac"].median())
    by = lambda frame, col: frame.groupby("date")[col].mean()  # noqa: E731
    hold_r = lambda frame: frame.assign(v=frame["fwd10"] / frame["risk_frac"].clip(lower=MIN_RISK))  # noqa: E731
    steps = {
        "0_universe_hold": df.groupby("date")["universe_fwd10"].first() / risk_med,
        "1_candidates_hold": by(hold_r(df), "v"),
        "2_top_five_hold": by(hold_r(top), "v"),
        "3_top_five_next_open_plan_exits": by(top.assign(v=np.where(top["risk_ok_no"], top["no_r"].fillna(0.0), 0.0)), "v"),
        "4_top_five_buy_stop_plan_exits": by(top.assign(v=top["bs_r"].fillna(0.0)), "v"),
        "5_after_costs": by(top.assign(v=top["bs_net_r"].fillna(0.0)), "v"),
        "6_after_sizing_cap": by(top.assign(v=top["bs_y"]), "v"),
    }
    days = steps["6_after_sizing_cap"].index
    levels = {k: _mean_t(v.reindex(days)) for k, v in steps.items()}
    names = [("market", None, "0_universe_hold"), ("signal", "0_universe_hold", "1_candidates_hold"),
             ("ranking", "1_candidates_hold", "2_top_five_hold"), ("exits", "2_top_five_hold", "3_top_five_next_open_plan_exits"),
             ("entry_trigger", "3_top_five_next_open_plan_exits", "4_top_five_buy_stop_plan_exits"),
             ("costs", "4_top_five_buy_stop_plan_exits", "5_after_costs"), ("sizing_cap", "5_after_costs", "6_after_sizing_cap")]
    effects = {}
    for name, a, b in names:
        diff = steps[b].reindex(days) - (steps[a].reindex(days) if a else 0.0)
        effects[name] = _mean_t(diff)
    return {"levels_r_per_slot": levels, "effects_r_per_slot": effects, "total_r_per_slot": levels["6_after_sizing_cap"]["mean"],
            "median_planned_risk_pct": round(risk_med * 100, 2)}


def entry_timing(df: pd.DataFrame, top: pd.DataFrame) -> dict:
    """Is the entry late? Same candidates, same stop, target and exits; only the entry differs."""
    out = {}
    for label, frame in (("all_candidates", df), ("top_five", top)):
        arms = {}
        for arm, name in (("bs", "buy_stop_at_trigger"), ("no", "next_open"), ("cl", "signal_day_close")):
            ok = frame["risk_frac_" + arm] >= MIN_RISK if arm != "bs" else pd.Series(True, index=frame.index)
            y = frame[f"{arm}_y"].where(ok, 0.0)
            daily = y.groupby(frame["date"]).mean()
            filled = frame[f"{arm}_filled"].where(ok, 0.0)
            arms[name] = dict(_mean_t(daily), fill_rate=float(filled.mean()),
                              r_when_filled=float(frame.loc[ok & (frame[f"{arm}_filled"] > 0), f"{arm}_eff_r"].mean()))
        d1 = (frame["no_y"].where(frame["risk_frac_no"] >= MIN_RISK, 0.0) - frame["bs_y"]).groupby(frame["date"]).mean()
        d2 = (frame["cl_y"].where(frame["risk_frac_cl"] >= MIN_RISK, 0.0) - frame["bs_y"]).groupby(frame["date"]).mean()
        arms["next_open_minus_buy_stop"] = _mean_t(d1)
        arms["signal_close_minus_buy_stop"] = _mean_t(d2)
        out[label] = arms
    f = df[df["bs_filled"] > 0]
    out["trigger_premium"] = {"mean_fill_above_signal_close_pct": float(f["fill_vs_close"].mean() * 100),
                              "median_pct": float(f["fill_vs_close"].median() * 100),
                              "mean_gap_next_open_pct": float(df["gap_next"].mean() * 100)}
    age = pd.cut(df["signal_age"], [0, 1, 3, 9, 10_000], labels=["first day", "2-3 days", "4-9 days", "10+ days"])
    out["by_signal_age"] = {str(k): {"signals": int(len(g)), "r_per_signal": float(g["bs_y"].mean()), "fill_rate": float(g["bs_filled"].mean()),
                                     "next_open_r": float(g["no_y"].where(g["risk_frac_no"] >= MIN_RISK, 0.0).mean())}
                            for k, g in df.groupby(age, observed=True)}
    q = df.groupby("date")["run_up_5"].rank(pct=True)
    out["by_run_up_before_detection"] = {name: {"mean_run_up_5d_pct": float(g["run_up_5"].mean() * 100), "r_per_signal": float(g["bs_y"].mean()),
                                                "hold_10_sessions_pct": float(g["fwd10"].mean() * 100)}
                                         for name, g in (("least extended third", df[q <= 1 / 3]), ("middle third", df[(q > 1 / 3) & (q <= 2 / 3)]),
                                                         ("most extended third", df[q > 2 / 3]))}
    return out


def exits(top: pd.DataFrame) -> dict:
    f = top[top["bs_filled"] > 0]
    oc = f["bs_outcome"].value_counts(normalize=True).to_dict()
    return {"filled_trades": int(len(f)), "outcome_share": {k: round(float(v), 4) for k, v in oc.items()},
            "plan_exits_r": float(f["bs_r"].mean()), "hold_to_time_limit_r": float(f["hold_to_horizon_r"].mean()),
            "plan_minus_hold_r": float((f["bs_r"] - f["hold_to_horizon_r"]).mean()),
            "best_excursion_r": float(f["mfe_r"].mean()), "worst_excursion_r": float(f["mae_r"].mean()),
            "share_reaching_1r_then_not_winning": float(((f["mfe_r"] >= 1.0) & (f["bs_r"] < 1.0)).mean()),
            "scratched_at_breakeven_share": float((f["bs_outcome"] == "SCRATCH").mean()),
            "mean_holding_sessions": float((f["bs_exit_off"] - f["bs_fill_off"] + 1).mean())}


def by_regime(top: pd.DataFrame) -> dict:
    out = {}
    for k, g in top.groupby("regime"):
        out[k] = dict(_mean_t(g.groupby("date")["bs_y"].mean()), slots=int(len(g)), universe_hold_pct=float(g["universe_fwd10"].mean() * 100))
    weak = top[top["breadth"] < 0.4]
    out["breadth_below_40pct"] = dict(_mean_t(weak.groupby("date")["bs_y"].mean()), slots=int(len(weak)))
    return out


def portfolio(top: pd.DataFrame, *, max_open_risk_slots: int = 10, per_day: int = 5) -> dict:
    """The lane on the Rs 1 crore account: at most 10 open positions (5% open risk at 0.5% each), no second
    position in a name, at most `per_day` entries. Returns trades a year, rupees a year and what the caps skipped."""
    open_until: dict[str, pd.Timestamp] = {}
    executions = []
    taken, skipped, why = [], [], {"name_already_open": [], "book_full": []}
    sessions = sorted(top["date"].unique())
    pos = {d: i for i, d in enumerate(sessions)}
    for day, g in top.groupby("date", sort=True):
        i = pos[day]
        open_until = {s: e for s, e in open_until.items() if e > i}
        n = 0
        for r in g.itertuples(index=False):
            if r.bs_filled <= 0:
                continue
            if r.symbol in open_until or len(open_until) >= max_open_risk_slots or n >= per_day:
                skipped.append(r.bs_y)
                why["name_already_open" if r.symbol in open_until else "book_full"].append(r.bs_y)
                continue
            open_until[r.symbol] = i + int(r.bs_exit_off) + 1
            taken.append((day, r.bs_y, r.bs_capital))
            # Evaluate only executed names, carrying the actual position cap.
            gross = r.bs_capital * (r.bs_exit / r.bs_fill - 1) if hasattr(r, "bs_exit") else None
            executions.append((gross, r.bs_capital * (1 + r.bs_exit / r.bs_fill) if gross is not None else None))
            n += 1
    if not taken:
        return {"trades": 0}
    t = pd.DataFrame(taken, columns=["date", "r", "capital"])
    years = (pd.Timestamp(sessions[-1]) - pd.Timestamp(sessions[0])).days / 365.25
    daily = t.groupby("date")["r"].sum().reindex(sessions, fill_value=0.0) * RISK_BUDGET
    # Cluster overlapping trades by signal date. Zero-trade sessions count.
    # Interval is for a historical annualised mean, not a future P&L forecast.
    lag = min(10, len(daily) - 1)
    x = (daily - daily.mean()).to_numpy()
    var_sum = x @ x + 2 * sum((1 - k / (lag + 1)) * (x[k:] @ x[:-k]) for k in range(1, lag + 1))
    annual = float(daily.sum() / years)
    half = 1.96 * math.sqrt(max(float(var_sum), 0)) / years
    executed = {"sessions": len(daily), "hac_lag": lag,
                "annual_net_95pct_hac": [annual - half, annual + half] if len(daily) >= 30 else None,
                "buys_rupees_per_year": float(t.capital.sum() / years)}
    if all(g is not None and math.isfinite(g) and math.isfinite(v) for g, v in executions):
        gross = sum(g for g, _ in executions) / years
        executed.update(gross_rupees_per_year=gross, execution_drag_rupees_per_year=annual - gross,
                        two_way_turnover_rupees_per_year=sum(v for _, v in executions) / years)
    curve = daily.cumsum()
    dd = float((curve.cummax().clip(lower=0) - curve).max())
    wins, losses = t.loc[t["r"] > 0, "r"].sum(), -t.loc[t["r"] < 0, "r"].sum()
    return {"execution": executed, "trades": int(len(t)), "years": round(years, 2), "trades_per_year": float(len(t) / years), "r_per_trade": float(t["r"].mean()),
            "rupees_per_year": float(t["r"].sum() * RISK_BUDGET / years), "max_drawdown_rupees": dd,
            "profit_factor": float(wins / losses) if losses > 0 else None, "win_rate": float((t["r"] > 0).mean()),
            "mean_capital_per_trade": float(t["capital"].mean()),
            "skipped_by_caps": {"trades": len(skipped), "r_per_trade": float(np.mean(skipped)) if skipped else None,
                                **{k: {"trades": len(v), "r_per_trade": float(np.mean(v)) if v else None} for k, v in why.items()}},
            "capacity_selection_r_per_trade": float(t["r"].mean() - np.mean(list(t["r"]) + skipped)),
            "by_year": {str(y): {"trades": int(len(g)), "rupees": float(g["r"].sum() * RISK_BUDGET)} for y, g in t.groupby(t["date"].dt.year)}}


def prepare(start: str = START, *, frame=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = DS.build() if frame is None else frame
    df = df[df["date"] >= pd.Timestamp(start)].copy()
    df["risk_frac_no"] = (df["no_fill"] - df["stop"]) / df["no_fill"]
    df["risk_frac_cl"] = (df["cl_fill"] - df["stop"]) / df["cl_fill"]
    df["risk_ok_no"] = df["risk_frac_no"] >= MIN_RISK
    top = pd.concat([DS.production_top(g) for _, g in df.groupby("date", sort=True)], ignore_index=True)
    return df, top


def run(out: str | Path | None = None, *, frame=None) -> dict:
    df, top = prepare() if frame is None else prepare(frame=frame)
    wf = waterfall(df, top)
    pf = portfolio(top)
    per_year = pf.get("trades_per_year", 0.0)
    rupees = {k: round(v["mean"] * RISK_BUDGET * per_year) for k, v in wf["effects_r_per_slot"].items()}
    # Bridge the fixed slot waterfall to actual fills without pretending that
    # the per-slot effects explain the conditional result on executed trades.
    fill_rate = float(top["bs_filled"].mean())
    filled = top.loc[top.bs_filled > 0, "bs_y"]
    slot = wf["total_r_per_slot"]
    bridge = {}
    if len(filled) and pf.get("trades"):
        levels = [slot, float(top.bs_y.mean()), float(filled.mean()), pf["r_per_trade"]]
        bridge = dict(zip(("day_to_slot_weight", "condition_on_fill", "capacity_selection"),
                          [float(v) for v in np.diff(levels)]))
        if not math.isclose(slot + sum(bridge.values()), pf["r_per_trade"], abs_tol=1e-10):
            raise ValueError("slot-to-trade bridge did not reconcile")
    rep = {"schema": "economic-diagnosis/1", "evidence_class": "HISTORICAL SIMULATION · survivorship-limited panel · NOT EVIDENCE OF AN EDGE",
           "run_utc": datetime.now(timezone.utc).isoformat(), "window": [str(df["date"].min())[:10], str(df["date"].max())[:10]],
           "sessions": int(df["date"].nunique()), "candidates": int(len(df)), "top_five_slots": int(len(top)),
           "slot_to_trade_bridge_r": bridge, "top_five_fill_rate": fill_rate, "waterfall": wf,
           "rupees_per_year_by_cause": dict(rupees, note=f"R per slot x Rs {RISK_BUDGET:,.0f} x {per_year:.0f} trades a year (portfolio replay)"),
           "portfolio": pf, "entry_timing": entry_timing(df, top), "exits": exits(top), "by_regime": by_regime(top),
           "ranking_information": {"desk_score_rank_ic": float(df.groupby("date").apply(
               lambda g: g["desk_score"].rank().corr(g["bs_y"].rank()) if len(g) > 20 else np.nan).mean()),
               "scanner_score_rank_ic": float(df.groupby("date").apply(
                   lambda g: g["score"].rank().corr(g["bs_y"].rank()) if len(g) > 20 else np.nan).mean())},
           "unexplained": "The waterfall measures slots. Weighting, fills and capacity change the executed result. What it cannot say is how much of the weak "
                          "signal and ranking steps is information the system does not hold (delivery, derivatives positioning, "
                          "events): that share is unknown until those datasets pass their gates. See the prediction report for "
                          "how much better a model ranks the same candidates with the data held."}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    r = run(out=str(DS.cache_path().parent / "economic_diagnosis.json"))
    print(json.dumps({k: r[k] for k in ("window", "sessions", "candidates", "top_five_fill_rate", "waterfall", "rupees_per_year_by_cause")}, indent=1)[:5000])
