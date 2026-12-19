"""Integrated historical replay: the whole loop on real admissible history, learning in date order.

    PYTHONPATH=. python -m research.replay.integrated

Every session, in order: the replayed scanner's eligible candidates are ranked three ways on identical inputs,
and each cohort's settled outcomes (production rulebook, costs, desk sizing) reach the learners only when its
10-session window has ended, exactly as in live use.

  benchmark  the fixed production ordering (learning OFF)
  adaptive   product.adaptive.ranker.AdaptiveRanker: champion learner blended with the benchmark by the governor
  governed   the adaptive order, minus candidates whose every setup the strategy monitor has suspended, and no
             entries at all while the lane itself is suspended (those sessions are tracked in shadow)

The learner warms up on the sessions before the measured window (admissible history, never the reserved
holdout). A second pass injects failures into the same history: a process crash and restart from the saved
state, a storage outage with recovery from a stale checkpoint, a data-integrity failure, missing features, and
outcomes that arrive late.
HISTORICAL SIMULATION on a survivorship-limited panel: a demonstration of the pipeline, not evidence of an edge.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from product.adaptive.monitor import StrategyMonitor
from product.adaptive.ranker import AdaptiveRanker, Config
from research.replay import dataset as DS
from research.replay import diagnosis as D

MEASURE_FROM = "2018-01-01"
HORIZON = 10
TOP = 5
LANE = "EXPLORATION_LANE"
FAULTS = {"2019-03-11": "process_crash", "2020-03-23": "data_integrity_failure", "2021-06-14": "missing_features",
          "2022-09-05": "outcomes_delayed_15_sessions", "2023-11-06": "storage_outage_3_sessions"}
FEATURES = tuple(f for f in DS.FEATURES if f != "desk_eligible")


def _new_events(journal: list, last) -> list:
    out = []
    for e in reversed(journal):
        if e is last:
            break
        out.append(e)
    return out[::-1]


def run_pass(df: pd.DataFrame, X: np.ndarray, bench: np.ndarray, *, faults: bool, log=None) -> dict:
    dates = df["date"].to_numpy()
    sessions = np.unique(dates)
    start = np.searchsorted(dates, sessions, side="left")
    stop = np.searchsorted(dates, sessions, side="right")
    y_all = df["bs_y"].to_numpy(dtype=float)
    regime = df["regime"].to_numpy()
    sig = np.column_stack([df[f"sig_{s}"].to_numpy() > 0 for s in DS.SIGNALS])
    ranker = AdaptiveRanker(list(FEATURES), Config(horizon=HORIZON))
    monitor = StrategyMonitor()
    picks = {"benchmark": [], "adaptive": [], "governed": []}
    states, influences, events, fault_log = [], [], [], []
    last_r = last_m = None
    fed = 0                                        # sessions whose outcomes have been delivered
    hold_until = -1
    checkpoint, outage_until, lost = None, -1, []
    lane_res: list[float] = []                     # the lane's own result per decision session (settled later, like any outcome)
    fault_by_index = {int(np.searchsorted(sessions, np.datetime64(d))): f for d, f in FAULTS.items()} if faults else {}
    outage_starts = {i for i, f in fault_by_index.items() if f == "storage_outage_3_sessions"}

    def decide(t: int, ctx: dict | None = None, Xt=None):
        a, b = start[t], stop[t]
        return ranker.decide(str(sessions[t])[:10], [], X[a:b] if Xt is None else Xt, bench[a:b], regime=str(regime[a]), context=ctx)

    def deliver(t: int) -> None:
        """Every cohort whose 10-session window has ended by session t, oldest first."""
        nonlocal fed
        now = str(sessions[t])[:10]
        while fed <= t - (HORIZON + 1):
            fa, fb = start[fed], stop[fed]
            ranker.feedback(str(sessions[fed])[:10], y_all[fa:fb], now=now)
            res = {s: (float(y_all[fa:fb][sig[fa:fb, j]].mean()), int(sig[fa:fb, j].sum())) for j, s in enumerate(DS.SIGNALS) if sig[fa:fb, j].any()}
            res[LANE] = (lane_res[fed], TOP)
            monitor.feedback(res, now=now)
            fed += 1

    for t in range(len(sessions)):
        now = str(sessions[t])[:10]
        a, b = start[t], stop[t]
        fault = fault_by_index.get(t)
        if faults and t == outage_until and checkpoint is not None:
            before = len(ranker.pending)
            ranker = AdaptiveRanker.from_state(json.loads(checkpoint[0]))
            monitor = StrategyMonitor.from_state(json.loads(checkpoint[1]))
            fed = checkpoint[2]
            for m in lost:                                           # catch-up from the scan snapshots and the price store,
                deliver(m)                                           # which the outage did not touch: outcomes are re-delivered
                decide(m)                                            # and the missed sessions re-decided, in date order
            last_r = ranker.journal[-1] if ranker.journal else None
            last_m = monitor.journal[-1] if monitor.journal else None
            fault_log.append({"session": now, "fault": "storage_outage_3_sessions", "handled": "restored from the last good checkpoint and replayed the missed sessions",
                              "sessions_replayed": len(lost), "pending_cohorts_before": before, "pending_cohorts_after": len(ranker.pending),
                              "cohorts_learned": ranker.cohorts})
        if fault == "outcomes_delayed_15_sessions":
            hold_until = t + 15
            fault_log.append({"session": now, "fault": fault, "handled": "feedback withheld, then delivered in date order"})
        if t > hold_until:
            deliver(t)
        ctx, Xt = {}, None
        if fault == "process_crash":
            twin = ranker
            ranker = AdaptiveRanker.from_state(json.loads(json.dumps(ranker.to_state())))
            monitor = StrategyMonitor.from_state(json.loads(json.dumps(monitor.to_state())))
            same = bool(np.array_equal(twin.decide(now, [], X[a:b], bench[a:b], regime=str(regime[a]))["order"][:TOP],
                                       AdaptiveRanker.from_state(json.loads(json.dumps(ranker.to_state()))).decide(
                                           now, [], X[a:b], bench[a:b], regime=str(regime[a]))["order"][:TOP]))
            last_r = ranker.journal[-1] if ranker.journal else None
            last_m = monitor.journal[-1] if monitor.journal else None
            fault_log.append({"session": now, "fault": fault, "handled": "state reloaded from disk format",
                              "same_top_five_as_uninterrupted": same, "cohorts_learned_kept": ranker.cohorts, "pending_cohorts_kept": len(ranker.pending)})
        if fault == "storage_outage_3_sessions":
            outage_until = t + 3
            lost = []
        if fault == "data_integrity_failure":
            ctx = {"data_integrity_failed": True}
        if fault == "missing_features":
            Xt = X[a:b].astype(float).copy()
            Xt[np.random.default_rng(5).random(Xt.shape) < 0.4] = np.nan
        out = decide(t, ctx, Xt)
        order = np.asarray(out["order"])
        if fault in ("data_integrity_failure", "missing_features"):
            fault_log.append({"session": now, "fault": fault, "handled": f"state {out['state']}, learner influence {out['influence']:.1f}: the benchmark ranking has control"})
        b_order = np.argsort(-bench[a:b], kind="mergesort")[:TOP]
        picks["benchmark"].append(a + b_order)
        picks["adaptive"].append(a + order[:TOP])
        if monitor.weight(LANE) == 0.0:
            gov = np.array([], dtype=int)
        else:
            keep = [i for i in order[:60] if not monitor.blocked([s for j, s in enumerate(DS.SIGNALS) if sig[a + i, j]])][:TOP]
            gov = a + np.asarray(keep, dtype=int)
        picks["governed"].append(gov)
        lane_res.append(float(y_all[a + order[:TOP]].sum() / TOP))  # always tracked, in shadow while the lane is suspended
        states.append(out["state"])
        influences.append(out["influence"])
        for e in _new_events(ranker.journal, last_r):
            events.append({"source": "learner", **{k: v for k, v in e.items() if k != "evidence"}})
        for e in _new_events(monitor.journal, last_m):
            events.append({"source": "strategy", **e})
        last_r = ranker.journal[-1] if ranker.journal else last_r
        last_m = monitor.journal[-1] if monitor.journal else last_m
        if faults:
            if t < outage_until:
                lost.append(t)
            elif t + 1 in outage_starts:                             # the state is saved every session; only the save before an outage is ever read back
                checkpoint = (json.dumps(ranker.to_state()), json.dumps(monitor.to_state()), fed)
        if log and t % 250 == 0:
            log(json.dumps({"session": now, "state": out["state"], "champion": out["champion"], "events": len(events)}))
    return {"sessions": sessions, "picks": picks, "states": states, "influence": influences, "events": events, "faults": fault_log,
            "ranker": ranker.summary(250), "monitor": monitor.summary()}


def measure(df: pd.DataFrame, res: dict) -> dict:
    sessions = res["sessions"]
    m0 = int(np.searchsorted(sessions, np.datetime64(MEASURE_FROM)))
    y = df["bs_y"].to_numpy(dtype=float)
    days = pd.DatetimeIndex(sessions[m0:])
    reg = df.groupby("date")["regime"].first().reindex(days).to_numpy()
    daily = {arm: pd.Series([float(y[p].sum() / TOP) for p in ps[m0:]], index=days) for arm, ps in res["picks"].items()}
    out = {"arms": {}}
    for arm, s in daily.items():
        rows = np.concatenate([p for p in res["picks"][arm][m0:]]) if any(len(p) for p in res["picks"][arm][m0:]) else np.array([], dtype=int)
        t = df.iloc[rows][["date", "symbol", "bs_filled", "bs_y", "bs_exit_off", "bs_capital"]]
        pf = D.portfolio(t) if len(t) else {"trades": 0}
        out["arms"][arm] = dict(D._mean_t(s), slots_used=int(len(rows)), sessions_without_entries=int(sum(len(p) == 0 for p in res["picks"][arm][m0:])),
                                by_year={int(k): float(v) for k, v in s.groupby(days.year).mean().items()},
                                by_regime={str(k): dict(D._mean_t(s[reg == k])) for k in sorted(set(reg))},
                                portfolio={k: pf.get(k) for k in ("trades", "trades_per_year", "r_per_trade", "rupees_per_year", "max_drawdown_rupees",
                                                                  "profit_factor", "win_rate")})
    for a, b in (("adaptive", "benchmark"), ("governed", "benchmark"), ("governed", "adaptive")):
        d = daily[a] - daily[b]
        yrs = d.groupby(days.year).mean()
        out[f"{a}_minus_{b}"] = dict(D._mean_t(d), years_ahead=int((yrs > 0).sum()), years=int(len(yrs)),
                                     by_regime={str(k): dict(D._mean_t(d[reg == k])) for k in sorted(set(reg))})
    st = pd.Series(res["states"][m0:])
    out["governor_state_share"] = {k: round(float(v), 4) for k, v in st.value_counts(normalize=True).items()}
    out["mean_learner_influence"] = float(np.mean(res["influence"][m0:]))
    ev = [e for e in res["events"] if e["session"] >= MEASURE_FROM]
    out["event_counts"] = {}
    for e in ev:
        k = f"{e['source']}:{e['action']}"
        out["event_counts"][k] = out["event_counts"].get(k, 0) + 1
    out["events_first_30"] = ev[:30]
    out["events_last_30"] = ev[-30:]
    out["monthly_cumulative_r"] = {arm: {str(k)[:7]: round(float(v), 3) for k, v in (s.cumsum() * TOP).groupby(days.to_period("M")).last().items()}
                                   for arm, s in daily.items()}
    out["learner_summary"] = {k: res["ranker"][k] for k in ("state", "champion", "cohorts_learned", "ic", "top_five_r", "breaks")}
    out["strategies_at_end"] = res["monitor"]["strategies"]
    out["strategy_counts_at_end"] = res["monitor"]["counts"]
    return out


def run(out: str | Path | None = None, log=print) -> dict:
    t0 = time.time()
    df = DS.build()
    df = df[df["desk_eligible"] > 0].sort_values(["date", "symbol"]).reset_index(drop=True)
    X = DS.rank_features(df, FEATURES)
    ready = (df["edge_gated"].astype(bool) | df["verdict"].isin(["BUY", "STRONG BUY"])).to_numpy(dtype=float)
    bench = ready * 1000.0 + df["desk_score"].to_numpy(dtype=float)
    clean = run_pass(df, X, bench, faults=False, log=log)
    faulty = run_pass(df, X, bench, faults=True)
    rep = {"schema": "integrated-replay/1", "evidence_class": "HISTORICAL SIMULATION · survivorship-limited panel · NOT EVIDENCE OF AN EDGE",
           "run_utc": datetime.now(timezone.utc).isoformat(), "window": [MEASURE_FROM, str(df["date"].max())[:10]],
           "warm_up_from": str(df["date"].min())[:10], "sessions_measured": int((np.unique(df["date"].to_numpy()) >= np.datetime64(MEASURE_FROM)).sum()),
           "feedback_delay_sessions": HORIZON + 1, "features": len(FEATURES),
           "clean": measure(df, clean), "with_injected_failures": dict(measure(df, faulty), faults=faulty["faults"]),
           "seconds": round(time.time() - t0, 1)}
    c, f = rep["clean"]["arms"], rep["with_injected_failures"]["arms"]
    rep["failure_cost_r_per_slot"] = {arm: f[arm]["mean"] - c[arm]["mean"] for arm in c}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    r = run(out=str(DS.cache_path().parent / "integrated_replay.json"))
    for name in ("clean", "with_injected_failures"):
        m = r[name]
        print(name, {a: (round(v["mean"], 4), round(v["t"], 2), v["portfolio"].get("rupees_per_year")) for a, v in m["arms"].items()})
        print("  adaptive-benchmark", {k: round(v, 4) if isinstance(v, float) else v for k, v in m["adaptive_minus_benchmark"].items() if k != "by_regime"})
        print("  governed-benchmark", {k: round(v, 4) if isinstance(v, float) else v for k, v in m["governed_minus_benchmark"].items() if k != "by_regime"})
        print("  states", m["governor_state_share"], "events", m["event_counts"])
    print(json.dumps(r["with_injected_failures"]["faults"], indent=1)[:2500])
    sys.exit(0)
