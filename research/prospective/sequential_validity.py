"""Validation study for protocol amendment 3 (group-sequential confirmation under dependence and skew).

Fresh seeds only (``group_sequential.stress``; calibration uses ``CAL_SEED``). Reproduces the independent
ChatGPT audit's failure of the amendment-2 design, then measures the envelope-calibrated designs:

| Design | Information horizon | Planned looks (valid formations) | Statistic | Calibration |
| --- | --- | --- | --- | --- |
| A2 (audit reproduction) | 60 sessions | 3, 4, 6, 8, 10, 12 | t | iid Gaussian |
| E20t | 20 sessions | 12, 18, 24 (about 2 years) | t | envelope |
| E60 | 60 sessions | 3, 4, 6, 8 (about 2 years) | AJ | envelope |
| E20 (adopted) | 20 sessions | 12, 18, 24 (about 2 years) | AJ | envelope |

Power is compared at MATCHED CALENDAR INFORMATION: a mean IC of 0.6 standard deviations per 60-session
formation corresponds to 0.6 / sqrt(3) per 20-session formation (signal accrues steadily; noise per formation
is similar after neutralisation).

Run: ``python -m research.prospective.sequential_validity`` (about ten minutes on the research Mac).
"""
from __future__ import annotations

import json
import math

from research.prospective import group_sequential as G

AUDIT_CASES = (("GAUSS", 0.0, 0.0), ("T3", 0.0, 0.0), ("AR", 0.3, 0.0), ("AR", 0.6, 0.0), ("SKEW", 0.0, -2.0),
               ("SKEW", 0.0, 2.0))
EXTRA = (("SKEW", 0.0, -1.5), ("AR_SKEW", 0.3, -1.5), ("REGIME", 0.0, 0.0), ("AR_SKEW", 0.6, -2.0))
DESIGNS = {"A2": ((3, 4, 6, 8, 10, 12), "iid", "t", 0.6),
           "E20t": ((12, 18, 24), "envelope", "t", 0.6 / math.sqrt(3)),
           "E60": ((3, 4, 6, 8), "envelope", "AJ", 0.6),
           "E20": ((12, 18, 24), "envelope", "AJ", 0.6 / math.sqrt(3))}


def run(reps: int = 30000) -> dict:
    out = {}
    for name, (looks, cal, statistic, delta) in DESIGNS.items():
        out[name] = {}
        for label, a in (("single_0.05", 0.05), ("family4_0.0125", 0.0125)):
            null = G.stress(looks, a, processes=AUDIT_CASES + EXTRA, reps=reps, calibration=cal, statistic=statistic)
            power = G.stress(looks, a, processes=(("GAUSS", 0.0, 0.0), ("AR_SKEW", 0.3, -1.5)), reps=reps,
                             calibration=cal, statistic=statistic, mean_shift=delta, seed=821604)
            out[name][label] = {"constant": null["constant"], "null": null["rates"], "power": power["rates"]}
    return out


def main() -> int:
    res = run()
    for name, by in res.items():
        for label, r in by.items():
            print(f"== {name} {label}: C = {r['constant']:.4f}")
            for k, (p, lo, hi) in {**r["null"], **{f"POWER {k}": v for k, v in r["power"].items()}}.items():
                print(f"   {k:40s} {100 * p:6.2f}%  ({100 * lo:.2f}-{100 * hi:.2f})")
    print(json.dumps({n: {l: {"constant": r["constant"]} for l, r in by.items()} for n, by in res.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
