"""Memory-light panel loading that is proven EQUAL to the frozen `primitives.load_panel` for the inputs a
given primitive uses (tests/test_native_panel_io.py). It exists because a frozen definition's loader
cannot be edited (any change to a frozen file is definition drift), while the full loader can exceed
this host's memory headroom. A run that uses it records the fact in its result.

Reads only the needed columns, merges on categorical symbols, and builds only the wide frames the
primitive and the eligibility rule read; wide keys a primitive does not read are present as None.
"""
from __future__ import annotations

from research.native_discovery import primitives as PR

_RET_COLS = ("ret", "gap_ret", "intraday")
_BAR_COLS = ("volume", "turnover_lacs", "deliv_pct")


_NEEDS = {"overnight_mean_21": ("gap_ret",), "intraday_mean_21": ("intraday",), "reversal_5": (),
          "max5_of_21": (), "volume_shock_50": ("volume",), "delivery_z_60": ("deliv_pct",), "same_month_5y": ()}


def load_panel_light(panel_dir, end: str, primitive: str):
    import pandas as pd
    import pyarrow.parquet as pq
    need = {"ret", "turnover_lacs"} | set(_NEEDS[primitive])
    rcols = ["date", "symbol", "ret", "gap_ret", "intraday", "status"]          # the frozen return frame's columns
    r = pq.read_table(f"{panel_dir}/returns.parquet", columns=rcols, read_dictionary=["symbol", "status"]).to_pandas()
    bcols = ["date", "symbol", "ordinary"] + [c for c in _BAR_COLS if c in need]
    b = pq.read_table(f"{panel_dir}/bars.parquet", columns=bcols, read_dictionary=["symbol"]).to_pandas()
    r = r[r["date"] <= end]
    b = b[(b["date"] <= end) & b["ordinary"]].drop(columns=["ordinary"])
    cats = pd.api.types.union_categoricals([r["symbol"], b["symbol"]]).categories
    r["symbol"] = r["symbol"].cat.set_categories(cats)
    b["symbol"] = b["symbol"].cat.set_categories(cats)
    r = r.merge(b[["date", "symbol"]], on=["date", "symbol"], how="inner")
    ok = r["status"].astype(str).eq("OK")
    r["symbol"] = r["symbol"].astype(str)
    r["status"] = r["status"].astype(str)
    b["symbol"] = b["symbol"].astype(str)
    wide = {k: None for k in _RET_COLS + _BAR_COLS}
    for col in [c for c in _RET_COLS if c in need]:
        wide[col] = r.assign(v=r[col].where(ok)).pivot(index="date", columns="symbol", values="v").sort_index()
    idx, columns = wide["ret"].index, wide["ret"].columns
    for col in [c for c in _BAR_COLS if c in need]:
        wide[col] = b.pivot(index="date", columns="symbol", values=col).reindex(index=idx, columns=columns)
    return r, wide
