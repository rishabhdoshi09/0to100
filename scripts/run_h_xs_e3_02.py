"""Run H-XS-E3-02 once on the untouched 2022-01..2025-09 decisions (single confirmatory look)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_h_xs_e3_01 import load_panel

    from research import xs_rank as XS

    root = Path(os.environ["QT_UPSTOX_BULK_ROOT"])
    out = root / "h_xs_e3_02"
    if (out / "result.json").exists():
        print("REFUSING: H-XS-E3-02 already ran; the confirmatory sample is spent", file=sys.stderr)
        return 3
    prereg = Path(__file__).resolve().parents[1] / "docs" / "research" / "h_xs_e3_02_preregistration.md"
    F, cov = load_panel(root)
    rows = XS.build_rows(F["open"], F["high"], F["close"], F["volume"])
    rep = {"hypothesis": "H-XS-E3-02", "prereg_sha256": hashlib.sha256(prereg.read_bytes()).hexdigest(),
           "evidence_class": "HISTORICAL_RESEARCH", "run_utc": datetime.now(timezone.utc).isoformat(),
           "coverage": cov, "candidates": {}}
    books = {"C1_f1": XS.portfolio(rows, rows["f1"]), "C2_f6": XS.portfolio(rows, rows["f6"])}
    ps = []
    for k, b in books.items():
        h = XS.window(b, XS.HOLDOUT)
        s = XS.summarize(h)
        s["by_year_excess"] = {str(y): float((g["top"] - g["ew"]).mean() * 12) for y, g in h.groupby(h.index.year)}
        s["cost_sensitivity_excess_annual"] = {
            str(c): XS.summarize(XS.window(XS.portfolio(rows, rows[k.split("_")[1]], cost=c), XS.HOLDOUT))["excess_annual"]
            for c in (0.0015, 0.0050)}
        rep["candidates"][k] = s
        ps.append(s["p"])
    holm = XS.harness.holm_bonferroni(ps)
    rep["holm"] = holm
    for i, k in enumerate(books):
        s = rep["candidates"][k]
        s["holm_p"] = holm["adjusted"][i]
        s["status"] = "PASS" if (holm["adjusted"][i] < 0.05 and s["excess_monthly"] > 0 and s["ic_mean"] > 0) else "FAIL"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v["status"] for k, v in rep["candidates"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
