"""Build the full-universe research panel and its integrity report.

    python -m research.panel --archives DIR --actions DIR --identity DIR --out DIR

``--actions`` holds raw ``ca_*.json`` payloads from NSE corporates-corporateActions;
``--identity`` holds month-end CM bhavcopy ZIPs.  Output: ``returns.parquet``,
``bars.parquet`` (identity attached) and ``integrity.json``.  Inputs are read only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import resource
import sys
import json
from datetime import date
from pathlib import Path

import pandas as pd

from research.panel import fullpanel as fp


def _stage(name: str) -> None:
    """QT_PANEL_PROFILE=1: print peak RSS after each stage (stderr), to size builds on a loaded host."""
    if os.environ.get("QT_PANEL_PROFILE"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"[stage] {name}: peak RSS {peak / (1 << 20 if sys.platform == 'darwin' else 1 << 10):.0f} MB",
              file=sys.stderr, flush=True)


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _by_year(panel, rets, nonadj) -> dict:
    """Completeness evidence per year: what an older period must show before admission."""
    m = rets[["date", "symbol", "status", "factor", "dividend"]].merge(
        panel[["date", "symbol", "turnover_lacs"]], on=["date", "symbol"], how="left")
    m["year"] = m["date"].dt.year
    liquid = m["turnover_lacs"] >= 1000
    out = {}
    for y, g in m.groupby("year"):
        lq = g[liquid.loc[g.index]]
        names = lq["symbol"].nunique()
        payers = lq.loc[lq["dividend"] > 0, "symbol"].nunique()
        out[str(y)] = {"sessions": int(g["date"].nunique()), "symbols": int(g["symbol"].nunique()),
                       "liquid_symbols": int(names),
                       "non_adjacent_pairs": int((nonadj["date"].dt.year == y).sum()),
                       "liquid_suspect_moves": int((lq["status"] == "SUSPECT_UNEXPLAINED_MOVE").sum()),
                       "liquid_unresolved_actions": int((lq["status"] == "UNRESOLVED_ACTION").sum()),
                       "factors_applied": int((g["factor"] != 1.0).sum()),
                       "dividends_applied": int((g["dividend"] > 0).sum()),
                       "liquid_dividend_payer_share": round(payers / names, 4) if names else None,
                       "ok_share": round(float((g["status"] == "OK").mean()), 5)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", required=True)
    ap.add_argument("--actions", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2019-10-01")
    ap.add_argument("--end", default="2025-10-31")
    ap.add_argument("--supplement-cm", help="official CM ZIPs used to recover symbol-days NSE's sec files omit")
    ap.add_argument("--legacy-cm", help="build the panel from official CM ZIPs instead of sec archives (pre-2019 era)")
    a = ap.parse_args(argv)
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    supplement_report = None
    if a.legacy_cm:
        sessions = fp.index_cm_archives(a.legacy_cm, start=start, end=end)
        panel, daily_identity = fp.load_cm_panel(sessions)
    else:
        sessions = fp.index_archives(a.archives, start=start, end=end)
        panel = fp.load_panel(sessions)
        daily_identity = None
        if a.supplement_cm:
            panel, supplement_report = fp.supplement_from_cm(panel, sorted(Path(a.supplement_cm).glob("cm_*.zip")))
    adjacency = fp.verify_adjacency(panel)
    _stage("load+adjacency")

    ca_files = sorted(Path(a.actions).glob("ca_*.json"))
    raw_rows, ca_digests = [], []
    for f in ca_files:
        b = f.read_bytes()
        ca_digests.append(hashlib.sha256(b).hexdigest())
        raw_rows += json.loads(b)
    actions = fp.parse_corporate_actions(raw_rows)
    _stage("actions")

    id_files = sorted(Path(a.identity).glob("cm_*.zip"))
    id_digests = [hashlib.sha256(f.read_bytes()).hexdigest() for f in id_files]
    identity = fp.read_identity(id_files)
    if daily_identity is not None and len(daily_identity):
        identity = (pd.concat([identity, daily_identity], ignore_index=True)
                    .drop_duplicates(["as_of", "symbol"]).sort_values(["as_of", "symbol"]).reset_index(drop=True))
        identity = identity.drop_duplicates(["as_of", "isin"])
    actions = fp.resolve_action_symbols(actions, identity)
    _stage("identity+resolve")
    bars = fp.attach_identity(panel, identity)
    _stage("attach_identity")
    del identity, daily_identity, raw_rows          # not needed below; keeps the build under the host's swap floor
    gc.collect()
    rets = fp.daily_returns(panel, actions, adjacency)
    _stage("daily_returns")

    written = [out / "bars.parquet", out / "returns.parquet"]
    bars.to_parquet(written[0], index=False)
    rets.to_parquet(written[1], index=False)
    for name, frame in actions.items():
        written.append(out / f"actions_{name}.parquet")
        frame.to_parquet(written[-1], index=False)

    nonadj = adjacency[~adjacency["adjacent"]]
    # Bounded memory: the report needs only scalars from ``bars``; free it
    # before the by-year merge (the 2014-2019 build hit the host's swap floor here).
    ordinary_rows = int(bars["ordinary"].sum())
    del bars
    gc.collect()
    by_year = _by_year(panel, rets, nonadj)
    _stage("by_year")
    report = {
        # panel_sha256 identifies the INPUT bytes only (kept for continuity with
        # earlier bindings).  The same inputs built by a different parser give a
        # different panel, so the builder source and the written bytes are bound
        # separately; a protocol must bind all three.
        "builder_sha256": fp.builder_digest(),
        "content_sha256": {f.name: _file_sha256(f) for f in written},
        "panel_sha256": fp.panel_digest(sessions, ca_digests, id_digests,
                                        [hashlib.sha256(f.read_bytes()).hexdigest()
                                         for f in sorted(Path(a.supplement_cm).glob("cm_*.zip"))]
                                        if a.supplement_cm and not a.legacy_cm else None),
        "reserve_boundary": str(fp.RESERVE_BOUNDARY),
        "sessions": len(sessions), "first": str(sessions[0].session), "last": str(sessions[-1].session),
        "replayed_filenames_collapsed": sum(len(s.replays) for s in sessions),
        "unreadable_archives": fp.unreadable_archives(a.archives),
        "non_adjacent_pairs": [{"date": str(r.date.date()), "prior": str(r.prior.date()),
                                "share": round(float(r.share), 4), "continuing": int(r.continuing)}
                               for r in nonadj.itertuples()],
        "rows": int(len(panel)), "symbols": int(panel["symbol"].nunique()),
        "ordinary_rows": ordinary_rows,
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
        "source": "LEGACY_CM" if a.legacy_cm else "SEC_BHAVDATA_FULL",
        "supplement": supplement_report.to_dict("records") if supplement_report is not None else None,
        "by_year": by_year,
    }
    (out / "integrity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "non_adjacent_pairs"}, indent=1))
    print("non-adjacent pairs:", len(report["non_adjacent_pairs"]))
    for r in report["non_adjacent_pairs"][:20]:
        print("  ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
