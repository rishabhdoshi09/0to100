"""Run H-XS-E3-01 once (development for all four models; holdout only for development passes).

    QT_UPSTOX_BULK_ROOT=/root/qt_upstox PYTHONPATH=. python scripts/run_h_xs_e3_01.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def load_panel(root: Path):
    import pandas as pd

    from research.sources import upstox_history as UH

    store = UH.Store(root)
    recs = [r for r in store.records() if r.get("status") in ("OK", "EMPTY", "NOT_SERVED")]
    keys = sorted({r["instrument_key"] for r in recs})
    served = sorted({r["instrument_key"] for r in recs if r.get("status") == "OK"})
    fields = {k: {} for k in ("open", "high", "close", "volume")}
    conflicts = 0
    for key in served:
        rows, issues = UH.assemble(store, key)
        conflicts += sum(1 for i in issues if "conflict" in i)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"].astype(str).str[:10])
        df = df.drop_duplicates("date").set_index("date").sort_index()
        for f in fields:
            fields[f][key] = df[f].astype(float)
    frames = {f: pd.DataFrame(v).sort_index() for f, v in fields.items()}
    last = pd.Timestamp("2025-10-31")
    frames = {f: x[x.index <= last] for f, x in frames.items()}
    return frames, {"keys_planned": len(keys), "keys_served": len(served), "assembly_conflicts": conflicts}


def main() -> int:
    from research import xs_rank as XS

    root = Path(os.environ["QT_UPSTOX_BULK_ROOT"])
    out = root / "h_xs_e3_01"
    if (out / "result.json").exists():
        print("REFUSING: H-XS-E3-01 already ran; the holdout look is spent", file=sys.stderr)
        return 3
    universe = json.loads((root / "universe.json").read_text())
    F, cov = load_panel(root)
    susp = {r["instrument_key"] for r in universe["suspended"]}
    cov["suspended_served"] = int(sum(1 for k in F["close"].columns if k in susp))
    cov["suspended_planned"] = len(susp)
    cov["sessions"] = int(len(F["close"].index))
    rows = XS.build_rows(F["open"], F["high"], F["close"], F["volume"])
    cov["decision_rows"] = int(len(rows))
    cov["no_entry_rows"] = int(rows["no_entry"].sum())
    cov["exit_fallback_rows"] = int(rows["exit_fallback"].sum())
    rep = {"hypothesis": "H-XS-E3-01", "prereg_sha256": XS.prereg_sha(), "evidence_class": "HISTORICAL_RESEARCH",
           "run_utc": datetime.now(timezone.utc).isoformat(), "coverage": cov, "models": {}, "reported": {}}
    books, p_dev, scored = {}, [], {}
    for m in XS.MODELS:
        scored[m] = XS.scores(rows, m)
        books[m] = XS.portfolio(rows, scored[m])
        dev = XS.summarize(XS.window(books[m], XS.DEV))
        rep["models"][m] = {"dev": dev}
        p_dev.append(dev["p"])
    holm = XS.harness.holm_bonferroni(p_dev)
    rep["holm_dev"] = holm
    for k, m in enumerate(XS.MODELS):
        v = rep["models"][m]
        v["dev"]["holm_p"] = holm["adjusted"][k]
        v["dev_pass"] = bool(holm["adjusted"][k] < 0.05 and v["dev"]["ic_mean"] > 0)
        if v["dev_pass"]:
            h = XS.summarize(XS.window(books[m], XS.HOLDOUT))
            v["holdout"] = h
            v["status"] = "PASS" if (h["excess_monthly"] > 0 and h["p"] < 0.05 and h["ic_mean"] > 0) else "FAIL"
        else:
            v["status"] = "FAIL"
        v["dev_cost_sensitivity_excess_annual"] = {
            str(c): XS.summarize(XS.window(XS.portfolio(rows, scored[m], cost=c), XS.DEV))["excess_annual"]
            for c in (0.0015, 0.0050)}
    # reported only (development window): negative control and single features
    rep["reported"]["SHUFFLED_dev"] = XS.summarize(XS.window(XS.portfolio(rows, XS.scores(rows, "SHUFFLED")), XS.DEV))
    for f in XS.FEATURES[1:]:
        rep["reported"][f"{f}_dev"] = XS.summarize(XS.window(XS.portfolio(rows, rows[f]), XS.DEV))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({m: rep["models"][m]["status"] for m in XS.MODELS}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
