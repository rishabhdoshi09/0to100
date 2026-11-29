"""Build the full-universe research panel and its integrity report.

    python -m research.panel --archives DIR --actions DIR --identity DIR --out DIR

``--actions`` holds raw ``ca_*.json`` payloads from NSE corporates-corporateActions;
``--identity`` holds month-end CM bhavcopy ZIPs.  Output: ``returns.parquet``,
``bars.parquet`` (identity attached) and ``integrity.json``.  Inputs are read only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from research.panel import fullpanel as fp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", required=True)
    ap.add_argument("--actions", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2019-10-01")
    ap.add_argument("--end", default="2025-10-31")
    a = ap.parse_args(argv)
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = fp.index_archives(a.archives, start=start, end=end)
    panel = fp.load_panel(sessions)
    adjacency = fp.verify_adjacency(panel)

    ca_files = sorted(Path(a.actions).glob("ca_*.json"))
    raw_rows, ca_digests = [], []
    for f in ca_files:
        b = f.read_bytes()
        ca_digests.append(hashlib.sha256(b).hexdigest())
        raw_rows += json.loads(b)
    actions = fp.parse_corporate_actions(raw_rows)

    id_files = sorted(Path(a.identity).glob("cm_*.zip"))
    id_digests = [hashlib.sha256(f.read_bytes()).hexdigest() for f in id_files]
    identity = fp.read_identity(id_files)
    actions = fp.resolve_action_symbols(actions, identity)
    bars = fp.attach_identity(panel, identity)
    rets = fp.daily_returns(panel, actions, adjacency)

    bars.to_parquet(out / "bars.parquet", index=False)
    rets.to_parquet(out / "returns.parquet", index=False)
    for name, frame in actions.items():
        frame.to_parquet(out / f"actions_{name}.parquet", index=False)

    nonadj = adjacency[~adjacency["adjacent"]]
    report = {
        "panel_sha256": fp.panel_digest(sessions, ca_digests, id_digests),
        "reserve_boundary": str(fp.RESERVE_BOUNDARY),
        "sessions": len(sessions), "first": str(sessions[0].session), "last": str(sessions[-1].session),
        "replayed_filenames_collapsed": sum(len(s.replays) for s in sessions),
        "unreadable_archives": fp.unreadable_archives(a.archives),
        "non_adjacent_pairs": [{"date": str(r.date.date()), "prior": str(r.prior.date()),
                                "share": round(float(r.share), 4), "continuing": int(r.continuing)}
                               for r in nonadj.itertuples()],
        "rows": int(len(panel)), "symbols": int(panel["symbol"].nunique()),
        "ordinary_rows": int(bars["ordinary"].sum()),
        "identity_files": len(id_files), "action_payloads": len(ca_files),
        "actions": {k: int(len(v)) for k, v in actions.items()},
        "actions_resolved_to_historical_symbol": {
            k: int((v["symbol"] != v["reported_symbol"]).sum()) for k, v in actions.items()},
        "action_identity_mapping": {k: {m: int(n) for m, n in v["mapping"].value_counts().items()}
                                    for k, v in actions.items()},
        "unmapped_actions_in_panel": {k: int(((v["mapping"] == "UNMAPPED")
                                              & (v["ex_date"] >= str(sessions[0].session))).sum())
                                      for k, v in actions.items()},
        "return_status": {k: int(v) for k, v in rets["status"].value_counts().items()},
    }
    (out / "integrity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "non_adjacent_pairs"}, indent=1))
    print("non-adjacent pairs:", len(report["non_adjacent_pairs"]))
    for r in report["non_adjacent_pairs"][:20]:
        print("  ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
