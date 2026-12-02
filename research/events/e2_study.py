"""E2: corporate-action announcement event study, exactly as registered in
`docs/research/results_register_2026-12.md` (2 Dec 2026, before any outcome was read).

Read-only on the collector store; no request. Uses `research.prospective.event_study.study` unchanged.

Total-return correction (found while running, 2 Dec): `UpstoxStore.actions()` returned no corporate actions, so
the held panel's returns were computed without dividends, contrary to the registered "corporate-action-aware
total-return panel". Measured on the held data: ex-dividend-day returns fall by 1.07x the dividend yield (1,760
ex-days), so the candles are NOT dividend-adjusted; but on 77 of 80 bonus/split ex-days the raw price shows no
drop, so the candles ARE already split/bonus-adjusted. ``total_return_fix`` therefore adds every dividend on its
ex-date, (close + dividend) / previous close - 1, and applies a bonus/split share multiplier ((a + b) / b for an
a:b bonus, old / new face value for a split) only where the raw return shows the matching unadjusted drop. Rights cannot be adjusted
(no issue price in the lists), so E2-R carries that limitation.
Writes private outputs (event lists) to --out and prints aggregate statistics only (the repository is public).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from research import harness
from research.panel import fullpanel as fp
from research.prospective import event_study as ES
from research.prospective import upstox_collector as X

H, K, LOOKBACK, FLOOR_LACS = 20, 5, 60, 1000.0
ROUND_TRIP, SPREAD = 0.00456, 0.0020
TESTS = {"E2-B": ("long", ("Bonus", "Split")), "E2-R": ("avoid", ("Rights Issue",)), "E2-D": ("long", ("Dividend",))}


def load_panel(root: Path):
    st = X.UpstoxStore(root)
    hist = st.history_sessions()
    panel = X._panel(st, hist)
    r = fp.daily_returns(panel, st.actions(), st.adjacency_frame(hist)).astype({"ret": "float64", "intraday": "float64"})
    piv = lambda df, col: df.pivot(index="date", columns="symbol", values=col).sort_index()   # noqa: E731
    ret, entry = piv(r, "ret"), piv(r, "intraday")
    close, turn = piv(panel, "close").astype(float), piv(panel, "turnover_lacs").astype(float)
    for df in (ret, entry, close, turn):
        df.index = pd.to_datetime(df.index)
    return ret, entry, close.reindex(ret.index), turn.reindex(ret.index)


def load_events(root: Path) -> list[dict]:
    ca = root / "ca"
    seen, out = set(), []
    for line in (ca / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("status") != "OK":
            continue
        raw = ca / "raw" / f"{row['sha256']}.json.gz"
        if not raw.exists():
            continue
        for ev in json.load(gzip.open(raw)) or []:
            det = {d.get("name"): d.get("value") for d in ev.get("event_details") or []}
            ann = det.get("Announcement date")
            if not ann:
                continue
            key = (row["isin"], ev.get("name"), ann)
            if key in seen:
                continue
            seen.add(key)
            amount = det.get("Amount")
            try:
                amount = float(str(amount).replace(",", "")) if amount not in (None, "") else ev.get("amount")
            except ValueError:
                amount = ev.get("amount")
            out.append({"isin": row["isin"], "name": ev.get("name"), "announced": pd.Timestamp(ann), "amount": amount})
    return out


def _d(x):
    return pd.Timestamp(pd.to_datetime(x, format="%d %b %Y")) if x else None


def total_return_fix(ret: pd.DataFrame, close: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, dict]:
    ca = root / "ca"
    adj: dict = {}
    seen = set()
    for line in (ca / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        raw = ca / "raw" / f"{row['sha256']}.json.gz"
        if row.get("status") != "OK" or not raw.exists():
            continue
        for ev in json.load(gzip.open(raw)) or []:
            det = {d.get("name"): d.get("value") for d in ev.get("event_details") or []}
            n = ev.get("name")
            exd = _d(det.get({"Dividend": "Ex dividend date", "Bonus": "Ex Bonus date",
                              "Split": "Ex split date"}.get(n, "")) or None)
            if exd is None or (row["isin"], n, exd, det.get("Amount"), det.get("Ratio")) in seen:
                continue
            seen.add((row["isin"], n, exd, det.get("Amount"), det.get("Ratio")))
            a = adj.setdefault((row["isin"], exd), {"mult": 1.0, "div": 0.0})
            try:
                if n == "Dividend":
                    a["div"] += float(det.get("Amount") or 0.0)
                elif n == "Bonus":
                    x, y = (float(v) for v in str(det.get("Ratio")).split(":"))
                    a["mult"] *= (x + y) / y
                elif n == "Split":
                    a["mult"] *= float(det.get("Old face value")) / float(det.get("New face value"))
            except (TypeError, ValueError, ZeroDivisionError):
                a["bad"] = True
    fixed, applied = ret.copy(), {"dividend_days": 0, "factor_days": 0, "not_in_panel": 0, "unparsed": 0}
    prev = close.shift(1)
    for (isin, exd), a in adj.items():
        if a.get("bad"):
            applied["unparsed"] += 1
            continue
        if isin not in fixed.columns or exd not in fixed.index:
            applied["not_in_panel"] += 1
            continue
        c, pc = close.at[exd, isin], prev.at[exd, isin]
        if not (np.isfinite(c) and np.isfinite(pc) and pc > 0):
            continue
        mult = a["mult"]
        if mult != 1.0:
            raw = c / pc - 1.0
            if abs(raw - (1.0 / mult - 1.0)) < 0.10:
                applied["factor_days"] += 1                    # an unadjusted break: apply the multiplier
            else:
                applied["factor_already_adjusted"] = applied.get("factor_already_adjusted", 0) + 1
                mult = 1.0
        if mult == 1.0 and a["div"] == 0.0:
            continue
        fixed.at[exd, isin] = (c * mult + a["div"]) / pc - 1.0
        applied["dividend_days"] += a["div"] > 0
    return fixed, {k: int(v) for k, v in applied.items()}


def exposures_factory(ret: pd.DataFrame, turn: pd.DataFrame):
    def exposures_at(t: int) -> pd.DataFrame:
        W = ret.iloc[t - LOOKBACK + 1: t + 1]
        ok = W.columns[W.notna().sum() >= int(0.9 * LOOKBACK)]
        W = W[ok].fillna(0.0)
        mkt = W.mean(axis=1)
        beta = W.apply(lambda s: np.cov(s, mkt)[0, 1] / (mkt.var() or 1e-12))
        vol = W.std()
        liq = np.log(turn.iloc[t - 19: t + 1][ok].median().clip(lower=1e-3))
        Z = (W - W.mean()).to_numpy()
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        pcs = pd.DataFrame(Vt[:5].T, index=ok, columns=[f"pc{i}" for i in range(5)])
        return pd.concat([beta.rename("beta"), vol.rename("vol"), liq.rename("liq"), pcs], axis=1).dropna()
    return exposures_at


def select(events, ret, close, turn, names: tuple, *, dividend_yield_min: float | None) -> list[tuple]:
    idx = ret.index
    out = []
    for e in events:
        if e["name"] not in names or e["isin"] not in ret.columns:
            continue
        t = int(idx.searchsorted(e["announced"]))                   # first session on or after the announcement
        if t < LOOKBACK - 1 or t + H >= len(idx):
            continue
        if not (turn[e["isin"]].iloc[t - 19: t + 1].median() >= FLOOR_LACS):
            continue
        if dividend_yield_min is not None:
            c = close[e["isin"]].iloc[t]
            if not (e["amount"] and c and np.isfinite(c) and e["amount"] / c >= dividend_yield_min):
                continue
        out.append((idx[t], e["isin"]))
    return sorted(set(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m research.events.e2_study")
    ap.add_argument("--collector-root", default="/Users/apple/QuantTermResearch/prospective-upstox")
    ap.add_argument("--out", required=True, help="PRIVATE output directory")
    ap.add_argument("--as-first-computed", action="store_true", help="skip the total-return fix (price-only panel)")
    a = ap.parse_args(argv)
    root, out = Path(a.collector_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ret, entry, close, turn = load_panel(root)
    fix_report = None
    if not a.as_first_computed:
        ret, fix_report = total_return_fix(ret, close, root)
    events = load_events(root)
    expo = exposures_factory(ret, turn)
    res, pvals = {}, {}
    for test, (direction, names) in TESTS.items():
        sel = select(events, ret, close, turn, names, dividend_yield_min=0.02 if test == "E2-D" else None)
        costs = (0.0, 0.0) if direction == "avoid" else (ROUND_TRIP, SPREAD)
        r = ES.study(sel, ret, entry, expo, h=H, k=K, round_trip=costs[0], event_spread=costs[1])
        m = r.get("matched", {})
        p = None
        if m.get("t") is not None and r["dates"] >= 2:
            df = r["dates"] - 1
            p = float(stats.t.sf(m["t"], df)) if direction == "long" else float(stats.t.cdf(m["t"], df))
        res[test] = {"direction": direction, "candidates": len(sel), "event_dates": r["dates"], "events": r["events"],
                     "matched_mean": m.get("mean_net"), "matched_sd": m.get("sd"), "t": m.get("t"), "p_directional": p,
                     "vs_market_mean": r.get("vs_market", {}).get("mean_net")}
        pvals[test] = p
        (out / f"{test}_events.json").write_text(json.dumps([[str(s.date()), i] for s, i in sel]))
    tested = [k for k, p in pvals.items() if p is not None and res[k]["event_dates"] >= 20]
    if tested:
        holm = harness.holm_bonferroni([pvals[k] for k in tested], alpha=0.05)
        for k, adj in zip(tested, holm["adjusted"]):
            res[k]["holm_p"] = float(adj)
    for k, v in res.items():
        if k.startswith("_"):
            continue
        if v["event_dates"] < 20:
            v["verdict"] = "BLOCKED (fewer than 20 event-dates)"
        else:
            right_sign = (v["matched_mean"] or 0) > 0 if v["direction"] == "long" else (v["matched_mean"] or 0) < 0
            v["verdict"] = "PASS" if right_sign and v.get("holm_p", 1.0) < 0.05 else "FAIL"
    res["_panel"] = {"total_return_fix": fix_report}
    (out / "e2_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
