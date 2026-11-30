"""D4: bridge exact-ISIN ticker renames into a NEW, write-once panel version.

The parent panel is never modified; its hashes are verified first and recorded
in the child's integrity.json.

**Bridged.** A rename is bridged only when all of these hold:

* the old symbol's last row and the new symbol's first row are on consecutive
  panel sessions;
* both carry the same INE ISIN;
* the new symbol's exchange PREV_CLOSE equals the old symbol's last close within
  the builder's PRICE_TOL;
* no share-count action, dividend or unresolved action falls on the new
  symbol's first day;
* the bridged return passes the builder's suspect-move bounds.

A bridged row gets ``ret`` = close / old close − 1 (``gap_ret`` from the open)
and status ``RENAME_BRIDGED``. That is the same arithmetic the builder uses on
every other day. Every row carries ``entity``: the first symbol of its rename
chain, so a position can follow the company across tickers.

**Not bridged, and recorded:**

* same ISIN but non-consecutive sessions (``SAME_ISIN_NONADJACENT``): the gap
  return is unknown;
* a rename on an action day (``RENAME_ACTION_CONFLICT``);
* a PREV_CLOSE that does not chain.

Every series that ends before the panel's last session without a bridged
successor is listed in ``terminal.parquet``, with ``terminal_value = UNKNOWN``.
Mergers, schemes, delistings and suspensions end series, and the last traded
price is NOT their realised proceeds. Nothing here assumes it is.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research.panel.fullpanel import PRICE_TOL, SUSPECT_DOWN, SUSPECT_UP, verify_adjacency

BRIDGE_VERSION = "panel_bridge.v4"  # v2: successor ISIN may lag; v3: lag <= one month; v4: proven session adjacency
PANEL_FILES = ("bars.parquet", "returns.parquet", "actions_factors.parquet",
               "actions_dividends.parquet", "actions_unresolved.parquet")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bridge_sha256() -> str:
    return _sha(Path(__file__))


def verify_parent(parent: Path, *, allow_unrecorded: bool = False) -> dict:
    """Parent bytes must match the content hashes its builder recorded.

    Panels built before content hashing (D6) have none. ``allow_unrecorded``
    then computes them now and marks the child ``parent_content_hash_recorded:
    False``: the child is bound to these bytes, not to a build-time record.
    """
    integ = json.loads((parent / "integrity.json").read_text())
    want = integ.get("content_sha256") or {}
    if not want and allow_unrecorded:
        integ = dict(integ, content_sha256={n: _sha(parent / n) for n in PANEL_FILES if (parent / n).exists()},
                     parent_content_hash_recorded=False)
        return integ
    for name in PANEL_FILES:          # every artifact the bridge reads (review QT-C5-06)
        if name not in want:
            raise ValueError(f"parent integrity.json has no content hash for {name}")
        got = _sha(parent / name)
        if got != want[name]:
            raise ValueError(f"parent {name} does not match its recorded hash")
    return dict(integ, parent_content_hash_recorded=True)


# Sessions a ticker's first (or last) rows may lack the ISIN. 2019-25 identity comes
# from MONTHLY security-master files (75 over the panel), so a renamed ticker's
# ISIN can arrive up to one month of sessions late: measured 0-21 sessions over
# all 142 adjacent, PREV_CLOSE-chained 2019-25 renames. One month = 23 sessions.
ISIN_LAG_MAX = 23


def _symbol_isin(srt: pd.DataFrame, sessions_pos: dict, *, from_end: bool) -> pd.DataFrame:
    """Per symbol: first (or last) row, and the nearest INE ISIN with its distance in sessions."""
    g = srt.groupby("symbol", sort=False)
    edge = (g.tail(1) if from_end else g.head(1)).set_index("symbol")
    ine = srt[srt["isin"].fillna("").str.startswith("INE")]
    gi = ine.groupby("symbol", sort=False)
    near = (gi.tail(1) if from_end else gi.head(1)).set_index("symbol")[["date", "isin"]]
    edge = edge.drop(columns=["isin"]).join(near.rename(columns={"date": "isin_date"}), how="inner")
    edge["isin_lag"] = [abs(sessions_pos[a] - sessions_pos[b]) for a, b in zip(edge["date"], edge["isin_date"])]
    return edge


def find_renames(bars: pd.DataFrame, actions: dict[str, pd.DataFrame] | None = None,
                 nonadjacent_dates: set | None = None) -> pd.DataFrame:
    """Candidate exact-ISIN ticker renames with a verdict per pair.

    A symbol's ISIN is its nearest INE ISIN: the first one for a successor (its
    first rows may carry none while identity files catch up, e.g. TATACONSUM
    27 Feb 2020), the last one for a predecessor. The lag is recorded and
    capped at ISIN_LAG_MAX (one month of sessions); the row-level ISIN is never filled in.

    Positions in the surviving archive dates are NOT session adjacency: a
    missing archive day leaves two dates one position apart. Each bridge needs
    the pair proven adjacent by NSE's own PREV_CLOSE chain across continuing
    names: the parent builder's ``non_adjacent_pairs`` when given, else
    ``verify_adjacency`` on these bars (review QT-C5-03).
    """
    sessions = np.array(sorted(bars["date"].unique()))
    pos = {d: i for i, d in enumerate(sessions)}
    if nonadjacent_dates is None:
        adj = verify_adjacency(bars[["date", "symbol", "close", "prev_close"]])
        nonadjacent_dates = {pd.Timestamp(d) for d in adj.loc[~adj["adjacent"], "date"]} if len(adj) else set()
    else:
        nonadjacent_dates = {pd.Timestamp(d) for d in nonadjacent_dates}
    srt = bars.sort_values(["symbol", "date"], kind="mergesort")
    first = _symbol_isin(srt, pos, from_end=False)
    last = _symbol_isin(srt, pos, from_end=True)
    first = first[first["isin_lag"] <= ISIN_LAG_MAX]
    last = last[last["isin_lag"] <= ISIN_LAG_MAX]
    act_days: set[tuple[str, pd.Timestamp]] = set()
    for frame in (actions or {}).values():
        if frame is None or not len(frame):
            continue
        f = frame
        if "mapping" in f.columns:
            f = f[f["mapping"] != "UNMAPPED"]
        act_days |= {(str(s), pd.Timestamp(d)) for s, d in zip(f["symbol"], f["ex_date"])}
    rows = []
    by_isin_first = first.reset_index().groupby("isin")
    for s_old, r in last.iterrows():
        if r["date"] == sessions[-1] or r["isin"] not in by_isin_first.groups:
            continue
        cands = by_isin_first.get_group(r["isin"])
        cands = cands[(cands["symbol"] != s_old) & (cands["date"] > r["date"])]
        if len(cands):   # only the earliest same-ISIN successor; later ones succeed IT, not this symbol
            cands = cands[cands["date"] == cands["date"].min()]
        for _, c in cands.iterrows():
            gap = pos[c["date"]] - pos[r["date"]]
            chain = abs(float(c["prev_close"]) - float(r["close"])) <= PRICE_TOL
            act = (c["symbol"], pd.Timestamp(c["date"])) in act_days
            ret = float(c["close"]) / float(r["close"]) - 1.0 if r["close"] > 0 else np.nan
            logr = np.log1p(ret) if np.isfinite(ret) and ret > -1 else np.nan
            suspect = not np.isfinite(logr) or logr > SUSPECT_UP or logr < SUSPECT_DOWN
            if gap != 1:
                verdict = "SAME_ISIN_NONADJACENT"
            elif pd.Timestamp(c["date"]) in nonadjacent_dates:
                verdict = "SESSION_ADJACENCY_UNVERIFIED"
            elif not chain:
                verdict = "PREV_CLOSE_DOES_NOT_CHAIN"
            elif act:
                verdict = "RENAME_ACTION_CONFLICT"
            elif suspect:
                verdict = "SUSPECT_UNEXPLAINED_MOVE"
            else:
                verdict = "BRIDGED"
            rows.append({"old": s_old, "new": c["symbol"], "isin": r["isin"], "old_last": r["date"],
                         "new_first": c["date"], "session_gap": int(gap), "old_close": float(r["close"]),
                         "new_prev_close": float(c["prev_close"]), "new_open": float(c["open"]),
                         "new_close": float(c["close"]), "new_isin_lag_sessions": int(c["isin_lag"]),
                         "old_isin_lag_sessions": int(r["isin_lag"]), "verdict": verdict})
    cols = ["old", "new", "isin", "old_last", "new_first", "session_gap", "old_close", "new_prev_close",
            "new_open", "new_close", "new_isin_lag_sessions", "old_isin_lag_sessions", "verdict"]
    out = pd.DataFrame(rows, columns=cols)
    # One successor per old symbol and one predecessor per new symbol; anything else is ambiguous.
    ok = out["verdict"] == "BRIDGED"
    bridged = out[ok]
    dup_old = set(bridged.loc[bridged.duplicated("old", keep=False), "old"])
    dup_new = set(bridged.loc[bridged.duplicated("new", keep=False), "new"])
    out.loc[ok & (out["old"].isin(dup_old) | out["new"].isin(dup_new)), "verdict"] = "AMBIGUOUS_SUCCESSION"
    return out.sort_values(["new_first", "old"]).reset_index(drop=True)


def entities(symbols, bridged: pd.DataFrame) -> dict[str, str]:
    """symbol -> first symbol of its bridged rename chain (A->B->C gives C:A)."""
    pred = dict(zip(bridged["new"], bridged["old"]))
    out = {}
    for s in symbols:
        root, seen = s, {s}
        while root in pred and pred[root] not in seen:
            root = pred[root]
            seen.add(root)
        out[s] = root
    return out


def _apply_bridges(returns: pd.DataFrame, bridged: pd.DataFrame) -> pd.DataFrame:
    r = returns.copy()
    rsym, rdate = r["symbol"].to_numpy(), pd.to_datetime(r["date"]).to_numpy()
    for row in bridged.itertuples(index=False):
        hit = (rsym == row.new) & (rdate == np.datetime64(pd.Timestamp(row.new_first)))
        if hit.sum() != 1 or r.loc[hit, "status"].iloc[0] != "FIRST_OBSERVATION":
            raise ValueError(f"bridge target {row.new} {row.new_first} is not a unique FIRST_OBSERVATION row")
        r.loc[hit, "ret"] = row.new_close / row.old_close - 1.0
        r.loc[hit, "gap_ret"] = row.new_open / row.old_close - 1.0
        r.loc[hit, "span"] = 1
        r.loc[hit, "status"] = "RENAME_BRIDGED"
    return r


def terminal_table(bars: pd.DataFrame, bridged: pd.DataFrame, ent: dict[str, str]) -> pd.DataFrame:
    """Series ending before the panel's last session with no bridged successor; proceeds UNKNOWN."""
    last_session = bars["date"].max()
    srt = bars.sort_values(["symbol", "date"], kind="mergesort")
    tail = srt.groupby("symbol").tail(1)
    med = (srt.groupby("symbol")["turnover_lacs"].apply(lambda x: float(x.tail(20).median()))
           if "turnover_lacs" in srt.columns else None)
    has_succ = set(bridged["old"])
    term = tail[(tail["date"] < last_session) & (~tail["symbol"].isin(has_succ))][["symbol", "isin", "date", "close"]]
    term = term.rename(columns={"date": "last_date", "close": "last_close"})
    if med is not None:
        term["median_turnover_lacs_last20"] = term["symbol"].map(med)
    term["entity"] = term["symbol"].map(ent)
    term["terminal_value"] = "UNKNOWN"
    term["note"] = "last traded price is a mark, not realised merger/scheme/liquidation proceeds"
    return term.reset_index(drop=True)


def bridge_frames(bars: pd.DataFrame, returns: pd.DataFrame, actions: dict[str, pd.DataFrame]):
    renames = find_renames(bars, actions)
    bridged = renames[renames["verdict"] == "BRIDGED"]
    ent = entities(pd.unique(bars["symbol"]), bridged)
    r = _apply_bridges(returns, bridged)
    b = bars.copy()
    b["entity"] = b["symbol"].map(ent)
    r["entity"] = r["symbol"].map(ent)
    term = terminal_table(bars, bridged, ent)
    return b, r, renames, term


def build(parent_dir, out_dir, *, allow_unrecorded: bool = False) -> dict:
    """Memory-lean: renames from a column subset; bars gain ``entity`` through Arrow;
    returns are patched alone. Peak is a fraction of loading both tables whole."""
    import gc

    import pyarrow as pa
    import pyarrow.parquet as pq

    parent, out = Path(parent_dir), Path(out_dir)
    integ = verify_parent(parent, allow_unrecorded=allow_unrecorded)
    action_bytes = {}
    for k in ("factors", "dividends", "unresolved"):
        name = f"actions_{k}.parquet"
        data = (parent / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != integ["content_sha256"][name]:
            raise ValueError(f"parent {name} changed after verification")
        action_bytes[name] = data
    actions = {k: pd.read_parquet(io.BytesIO(action_bytes[f"actions_{k}.parquet"]))
               for k in ("factors", "dividends", "unresolved")}
    nonadj = ({p["date"] for p in integ["non_adjacent_pairs"]}
              if isinstance(integ.get("non_adjacent_pairs"), list) else None)
    slim = pd.read_parquet(parent / "bars.parquet",
                           columns=["date", "symbol", "isin", "prev_close", "open", "close", "turnover_lacs"])
    slim["date"] = pd.to_datetime(slim["date"])
    renames = find_renames(slim, actions, nonadjacent_dates=nonadj)
    bridged = renames[renames["verdict"] == "BRIDGED"]
    ent = entities(pd.unique(slim["symbol"]), bridged)
    term = terminal_table(slim, bridged, ent)
    del slim
    gc.collect()
    out.mkdir(parents=False, exist_ok=False)          # write-once: refuses an existing version
    written = {}
    t = pq.read_table(parent / "bars.parquet")
    syms = t.column("symbol").to_pylist()
    t = t.append_column("entity", pa.array([ent.get(x, x) for x in syms], type=pa.string()))
    del syms
    pq.write_table(t, out / "bars.parquet")
    del t
    gc.collect()
    written["bars.parquet"] = _sha(out / "bars.parquet")
    returns = pd.read_parquet(parent / "returns.parquet")
    status_parent = returns["status"].value_counts().to_dict()
    r = _apply_bridges(returns, bridged)
    r["entity"] = r["symbol"].map(ent)
    cols = ["date", "symbol", "ret", "gap_ret", "intraday", "factor", "dividend", "span", "status"]
    keep = (r["status"] != "RENAME_BRIDGED").to_numpy()
    unchanged = bool(r.loc[keep, cols].reset_index(drop=True).equals(returns.loc[keep, cols].reset_index(drop=True)))
    if not unchanged:
        raise RuntimeError("bridging changed rows other than the bridged ones")
    status_child = r["status"].value_counts().to_dict()
    n_rows = int(len(r))
    del returns
    gc.collect()
    r.to_parquet(out / "returns.parquet", index=False)
    del r
    gc.collect()
    written["returns.parquet"] = _sha(out / "returns.parquet")
    for name, frame in (("renames.parquet", renames), ("terminal.parquet", term)):
        frame.to_parquet(out / name, index=False)
        written[name] = _sha(out / name)
    for name in PANEL_FILES[2:]:                 # the exact bytes the decisions used
        data = action_bytes[name]
        (out / name).write_bytes(data)
        written[name] = hashlib.sha256(data).hexdigest()
    report = {
        "bridge_version": BRIDGE_VERSION, "bridge_sha256": bridge_sha256(),
        "parent": {"dir": str(parent), "panel_sha256": integ.get("panel_sha256"),
                   "builder_sha256": integ.get("builder_sha256"), "content_sha256": integ.get("content_sha256"),
                   "content_hash_recorded_at_build": integ.get("parent_content_hash_recorded")},
        "content_sha256": written,
        "first": integ.get("first"), "last": integ.get("last"), "reserve_boundary": integ.get("reserve_boundary"),
        "rows": n_rows, "renames": renames["verdict"].value_counts().to_dict(),
        "entities_with_renames": int(len({v for k, v in ent.items() if k != v})),
        "terminal_series": int(len(term)),
        "return_status_parent": status_parent, "return_status": status_child,
        "unchanged_rows_verified": unchanged,
    }
    fd = os.open(out / "integrity.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(report, indent=1, default=str))
    return report


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    print(json.dumps(build(args[0], args[1], allow_unrecorded="--allow-unrecorded-parent-hash" in sys.argv),
                     indent=1, default=str))
