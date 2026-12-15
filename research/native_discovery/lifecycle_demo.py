"""Controlled demonstration of the autonomous research lifecycle on a SYNTHETIC panel (label: FIXTURE).

Nothing here is market evidence. The panel plants two effects whose truth is known in advance:
- a short-term REVERSAL (mechanism M-RV-STR) present in the development AND the validation period;
- an OVERNIGHT-gap effect (M-MS-OVERNIGHT) present in the development period ONLY (it "decays" before
  validation, the way many published anomalies do).
The demonstration then calls lifecycle.step() repeatedly, exactly as the research supervisor's worker does, and
records what QuantTerm decided at each step. No developer and no LLM chooses a step. Expected, if the lifecycle
works: both effects are discovered under LORD++, the reversal is confirmed and the overnight effect is not, the
confirmation posteriors move accordingly, a forward lane is registered for the confirmed finding only, and the
next research choice ranks the remaining overnight-family primitive below where it stood before learning.
All stores are isolated in the output directory.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_panel(out: Path, *, n: int = 60, start: str = "2023-01-02", end: str = "2025-10-31",
                    seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    T = len(days)
    dev = np.array([d <= pd.Timestamp("2024-10-31") for d in days])
    tilt = rng.normal(0, 1, size=n)                       # per-name overnight tilt, redrawn each quarter
    r = np.zeros((T, n))
    gap = np.zeros((T, n))
    for t in range(T):
        if t and days[t].quarter != days[t - 1].quarter:
            tilt = rng.normal(0, 1, size=n)
        past = r[max(0, t - 5):t].sum(axis=0) if t else 0
        gap[t] = 0.004 * tilt + rng.normal(0, 0.004, size=n)   # overnight leg; the intraday leg offsets it
        drift = -0.0025 * tilt if dev[t] else 0.0           # the overnight effect exists in development only
        r[t] = -0.9 * past / 5 + drift + rng.normal(0, 0.018, size=n)   # no persistent tilt in total returns
    intra = (1 + r) / (1 + gap) - 1
    syms = [f"FX{i:03d}" for i in range(n)]
    rows_r, rows_b = [], []
    for j, s in enumerate(syms):
        for t, d in enumerate(days):
            rows_r.append({"date": d, "symbol": s, "ret": r[t, j] if t else np.nan,
                           "gap_ret": gap[t, j] if t else np.nan, "intraday": intra[t, j],
                           "status": "OK" if t else "FIRST_OBSERVATION"})
            rows_b.append({"date": d, "symbol": s, "volume": float(rng.lognormal(10, 0.3)), "turnover_lacs": 500.0,
                           "deliv_pct": float(rng.uniform(20, 60)), "ordinary": True})
    pdir = out / "panel-FIXTURE"
    pdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_r).to_parquet(pdir / "returns.parquet")
    pd.DataFrame(rows_b).to_parquet(pdir / "bars.parquet")
    (pdir / "integrity.json").write_text(json.dumps({"first": start, "last": end, "reserve_boundary": "2025-11-01",
                                                     "content_sha256": {"returns.parquet": "FIXTURE"},
                                                     "label": "FIXTURE: synthetic, not market data"}))
    return pdir


def _ordering(root: Path) -> list[dict]:
    from research.native_discovery import catalogue as CAT
    from research.native_discovery import primitives as PR
    from research.native_discovery.learning import Learner
    pri = CAT.priors(CAT.load())
    L = Learner(root / "mechanisms.json", pri)
    rows = []
    for p in PR.PRIMITIVES:
        st = L.state.get(p.mechanism)
        if st is None or pri[p.mechanism]["class"] != "SEARCHABLE":
            continue
        rows.append({"primitive": p.name, "mechanism": p.mechanism, "p_screen": round(st.mean, 4),
                     "p_confirm": round(st.confirm_mean, 4), "expected_yield": round(st.mean * st.confirm_mean, 4)})
    return sorted(rows, key=lambda x: (-x["expected_yield"], x["primitive"]))


def run(out, *, steps: int = 14, n_boot: int = 50) -> dict:
    from research import registry as REG
    from research import scientific_memory as SM
    from research.native_discovery import lifecycle as LC
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    REG._DB_PATH = str(out / "experiments.db")             # isolated stores: the demo never touches real ones
    SM._DB_PATH = str(out / "scientific_memory.db")
    panel = synthetic_panel(out)
    root = out / "lifecycle"
    clock = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)
    report = {"label": "FIXTURE: synthetic panel, controlled demonstration, not market evidence",
              "planted": {"reversal_5 (M-RV-STR)": "development AND validation",
                          "overnight_mean_21 (M-MS-OVERNIGHT)": "development only"},
              "ordering_before": None, "steps": []}
    for i in range(steps):
        if i == 0:
            report["ordering_before"] = _ordering(root)
        res = LC.step(root, panel, now=clock, budget=1, n_boot=n_boot, existing_forward={},
                      ingest_ledger=False)               # FIXTURE: the real results ledger is about real data
        h = res.get("heavy") or {}
        report["steps"].append({"step": i + 1, "heavy": h.get("kind"), "detail": {k: h.get(k) for k in (
            "planned", "trials", "primitive", "preregistration", "alpha", "confirmed", "rank_ic_mean",
            "one_sided_p", "lord_level", "code", "note") if h.get(k) is not None},
            "learned": [(x["primitive"], x["confirmed"]) for x in res.get("learned", [])],
            "forward": [x.get("lane_id") for x in res.get("forward", [])]})
        clock += timedelta(hours=1)
        if h.get("kind") == "IDLE":
            break
    report["ordering_after"] = _ordering(root)
    report["status"] = LC.status(root)
    (out / "demo_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report
