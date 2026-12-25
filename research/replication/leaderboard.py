"""Build the comparative research leaderboard (markdown) from the exploratory result files.

    PYTHONPATH=. python -m research.replication.leaderboard --results <dir> --out <md>

Rows come only from files that exist; missing studies are listed as PENDING. Every row carries its evidence class.
Units: returns are per holding period (h sessions) unless marked annualised; costs are round trip on turnover.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCANNER = ("Existing scanner (17 signals, V0 exit)", "3,705 trades", "≈0 vs EW (−0.17%, CI −0.49..+0.15)", "—",
           "−0.111R/trade", "0.11R/trade", "—", "6.2% (35.8% scratch)", "−0.111R", "—", "—", "not calibrated",
           "−0.17%/10d vs EW", "[−0.170, −0.051]R", "REJECT (walk-forward 7 Dec, 0/17 positive)")


def _f(x, pct=True, nd=2):
    if x is None:
        return "—"
    return f"{x * 100:+.{nd}f}%" if pct else f"{x:+.{nd}f}"


def econ_rows(path: Path, label: str, horizons=("10", "20", "60")):
    d = json.loads(path.read_text())
    rows = []
    for h in horizons:
        H = d["horizons"].get(h)
        if not H:
            continue
        ew = H["equal_weight_universe"]
        rows.append((f"{label} · EW universe · h={h}", f"{ew.get('n')} rebal", "—", _f(ew.get("mean")), _f(ew.get("mean")),
                     "~0", "low", _f(ew.get("win_rate"), nd=0), _f(ew.get("mean")), _f(ew.get("max_dd"), nd=1),
                     _f(ew.get("sharpe"), pct=False), "—", "benchmark", str([round(x * 100, 2) for x in ew.get("ci95", [])]),
                     "BENCHMARK"))
        for name, b in sorted(H["books"].items()):
            if not any(k in name for k in ("top5", "top20", "topQ", "ex_worstQ", "buffer")):
                continue
            g, n, nx = b["gross"], b["net"], b["net_excess"]
            rows.append((f"{label} · {name} · h={h}", f"{g.get('n')} rebal", "see quintiles", _f(g.get("mean")), _f(n.get("mean")),
                         f"{b['turnover_oneway_mean'] * 45.6:.1f}bp", f"{b['turnover_oneway_mean']:.0%}", _f(n.get("win_rate"), nd=0),
                         _f(nx.get("mean")), _f(n.get("max_dd"), nd=1), _f(n.get("sharpe"), pct=False), "—",
                         f"{_f(nx.get('mean'))} (BE {b['break_even_round_trip_bp']:.0f}bp)" if b.get("break_even_round_trip_bp") is not None else _f(nx.get("mean")),
                         str([round(x * 100, 2) for x in nx.get("ci95", [])]), "EXPLORATORY"))
    return rows


def challenger_rows(path: Path, label: str):
    d = json.loads(path.read_text())
    rows = []
    for sc, v in (d.get("pooled_test") or {}).items():
        ic, tq = v["ic"], v["top_quintile"]
        rows.append((f"{label} · {sc} (walk-forward test years)", f"{ic.get('n_dates')} dates", _f(ic.get("mean_ic"), pct=False, nd=3),
                     _f(tq.get("excess_gross_per10d")), _f(tq.get("excess_net_per10d")), f"{(tq.get('turnover') or 0) * 45.6:.1f}bp",
                     f"{(tq.get('turnover') or 0):.0%}", "—", _f(tq.get("excess_net_per10d")), "—", "—", "—", "excess vs universe",
                     f"t_gross {tq.get('t_gross'):.2f}" if tq.get("t_gross") is not None else "—", "EXPLORATORY"))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R = Path(a.results)
    head = ("Strategy", "Observations", "IC", "Gross", "Net", "Costs", "Turnover", "Win rate", "Net expectancy (excess)",
            "Max DD", "Sharpe", "Calibration", "Benchmark excess", "CI", "Validation status")
    rows, pending = [SCANNER], []
    for f, lab, kind in (("01_econ_legacy.json", "2014–19", "econ"), ("02_econ_dev.json", "2019–24", "econ"),
                         ("03_challengers_legacy.json", "2014–19", "chal"), ("04_challengers_dev.json", "2019–24", "chal")):
        p = R / f
        if not p.exists():
            pending.append(f)
            continue
        rows += econ_rows(p, lab) if kind == "econ" else challenger_rows(p, lab)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if pending:
        md.append(f"\nPENDING: {', '.join(pending)}")
    Path(a.out).write_text("\n".join(md) + "\n")
    print(f"{len(rows)} rows; pending {pending}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
