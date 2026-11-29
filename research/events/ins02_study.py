"""H-INS-02: is insider-purchase information PERSISTENT?  PRE-REGISTRATION DRAFT, NOT RUN.

H-INS-01 (spent, INCONCLUSIVE) found +0.25 pp/month of event-minus-matched-
control excess on 2019-10..2025-10, almost all of it in 2020.  This study asks
the same question on a sample H-INS-01 never touched: insider disclosures
disseminated 2015-11..2019-04 on the admitted 2014-2019 CM-era panel.  An ADVANCE
would make the effect recurrent across two disjoint samples; a REJECT would make
the 2020 episode the likelier explanation.

Rules are H-INS-01's except where ``PROTOCOL`` says otherwise.  The frozen
H-INS-01 source is reused, never edited: its schedule logic is re-stated here
with this protocol's parameters; matched controls, overlay and index legs are
imported unchanged.

``run`` refuses without ``authorization.json`` bound to ``protocol_sha256()``,
verifies the bound panel and disclosure files by SHA-256 BEFORE claiming,
refuses reserved-period input, and writes one immutable ``result.json``.
``preflight`` computes counts only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research.events import ear_study as ear
from research.events import ins_study as ins1
from research.events import insider
from research.events import overlay as ov

PROTOCOL = {
    "id": "H-INS-02",
    "status": "DRAFT: not frozen until the runner is reviewed and you authorize one look",
    "sample": {"panel": "admitted 2014-01..2019-09 CM-era panel (research/panel --legacy-cm)",
               "disclosures": "NSE corporates-pit, disseminated 2015-11-13..2019-09-30 (raw bytes + manifest)",
               "last_exit_on_or_before": "2019-09-30",
               "reserve": "input rows on/after 2025-11-01 are refused"},
    "families": {
        "A_all_insiders": ["Promoters", "Promoter Group", "Director", "Key Managerial Personnel"],
        "B_director_kmp_only": ["Director", "Key Managerial Personnel"],
    },
    "events": "H-INS-01 definition: OPEN_MARKET_PURCHASE, equity shares, >= Rs 10 lakh per disclosure, no timing "
              "error, aggregated per (symbol, entry session); family B keeps events whose filers are all Director/KMP",
    "public_time": "exchange dissemination; entry at the first 09:15 open after it",
    "universe_at_day_minus_1": {"series": "EQ", "isin_prefix": "INE", "min_history_sessions_of_80": 60,
                                "median_turnover_20_lacs_min": 200.0},
    "holding_sessions": 120,
    "burn_in_sessions": 252,
    "repeat_rule": "no second slot for a symbol while one is open (counted)",
    "matched_control": "research.events.ins_study._matched_controls unchanged (liquidity tercile x nearest 12-1 "
                       "momentum percentile, 10 names, >= 5 required, busy names excluded)",
    "slots": {"weight": 0.01, "max": 100},
    # Rs 10k-slot one-way: half the statutory + DP round trip (37.6 bp) + slippage
    "costs_one_way": {"stock_turnover_ge_10cr": 0.00188 + 0.0004, "stock_turnover_2_to_10cr": 0.00188 + 0.0010,
                      "stress_stock_turnover_ge_10cr": 0.00188 + 0.0015, "stress_stock_turnover_2_to_10cr": 0.00188 + 0.0025,
                      "fund": 0.0005, "stress_fund": 0.0008},
    "funding_asset": "Nifty 500 (official NSE index, price legs + reported dividend yield / 252) minus 0.72%/yr, "
                     "the measured tracking difference of the cheapest liquid Nifty 500 ETF (no such ETF existed in "
                     "2015-19; stated, not hidden)",
    "inference": {"bootstrap": "stationary block, research.harness.block_bootstrap_mean_ci", "n_boot": 5000,
                  "seed": 20261201},
    "multiplicity": "Holm across families A and B at family-wise 5% (bound form): a family whose one-sided 97.5% "
                    "lower bound > 0 is rejected first; the other then needs its one-sided 95% lower bound > 0",
    "advance_if_all": ["INFORMATION (Holm) + balance mean |momentum-percentile gap| <= 0.05",
                       "ECONOMICS: mean monthly overlay excess over the funding asset > 0 at base AND stress",
                       ">= 36 evaluated months and >= 10 mean occupied slots (else UNDERPOWERED)"],
    "reject_if": "mean monthly event-minus-control gross excess <= 0",
    "otherwise": "INCONCLUSIVE",
    "status_on_advance": "DISCOVERY ONLY; the prospective leg (successor feed, after the freeze) confirms",
    "reported_not_gated": ["yearly", "stress state at entry: Nifty 500 >= 15% below its 252-session high",
                           "stake-change terciles", "multi-filer clusters", "within 10 sessions after results",
                           "executable K=5 book at Rs 10k slots (research.execution_sim)",
                           "MidSmallcap 400 funding comparison", "dividend-omission sensitivity"],
}

FUND_INDEX = "Nifty 500"
FUND_INDEX_ALIASES = ("Nifty 500", "CNX 500", "S&P CNX 500")    # NSE renamed CNX indices to Nifty in Nov 2015
FUND_EXPENSE_PER_DAY = 0.0072 / 252


def protocol_sha256() -> str:
    mods = (__import__(__name__, fromlist=["x"]), ins1, ov, ear, insider)
    src = b"\n".join(Path(m.__file__).read_bytes() for m in mods)
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode() + b"\n" + src).hexdigest()


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def index_legs(index_dir, dates):
    """Nifty 500 legs (any of its official names), this protocol's expense.

    The series is assembled across the Nov-2015 rename BEFORE legs are taken,
    so the overnight leg on the first "Nifty 500" day uses the last "CNX 500"
    close.  Two names on one date must agree, else the input is refused.
    """
    rows = []
    for f in Path(index_dir).glob("*.csv"):
        try:
            x = pd.read_csv(f)
        except Exception:
            continue
        x.columns = [c.strip() for c in x.columns]
        if "Index Name" not in x:
            continue
        x = x[x["Index Name"].astype(str).str.strip().str.lower().isin([a.lower() for a in FUND_INDEX_ALIASES])]
        if len(x):
            # The NSE file name (DDMMYYYY.csv) is authoritative: three 2023 files carry month-day content
            # dates (06042023 -> "04-06-2023"), which put April data on Oct 4 and dropped Apr 6/10/11.
            named = pd.to_datetime(Path(f).name[:8], format="%d%m%Y", errors="coerce")
            content = pd.to_datetime(x["Index Date"], format="%d-%m-%Y", errors="coerce")
            rows.append(pd.DataFrame({"date": content if pd.isna(named) else pd.Series(named, index=x.index),
                                      "open": pd.to_numeric(x["Open Index Value"], errors="coerce"),
                                      "close": pd.to_numeric(x["Closing Index Value"], errors="coerce"),
                                      "dy": pd.to_numeric(x.get("Div Yield"), errors="coerce")}))
    ix = pd.concat(rows).dropna(subset=["date"])
    ix = ix[ix["date"].isin(pd.DatetimeIndex(dates))]                 # judge only the dates this study uses
    dup = ix[ix.duplicated("date", keep=False)].groupby("date")["close"].nunique()
    if (dup > 1).any():
        raise ValueError("two index names disagree on a date's close; refusing the funding leg")
    ix = ix.drop_duplicates("date").set_index("date").sort_index().reindex(pd.DatetimeIndex(dates))
    gap = ix["open"] / ix["close"].shift(1) - 1
    intra = ix["close"] / ix["open"] - 1 - FUND_EXPENSE_PER_DAY
    div = ix["dy"].fillna(0) / 100 / 252
    return gap.to_numpy(), intra.to_numpy(), div.to_numpy()


def family_events(pit: pd.DataFrame, sessions, family: str) -> pd.DataFrame:
    cats = PROTOCOL["families"][family]
    ev = insider.purchase_events(pit, sessions, insiders=tuple(PROTOCOL["families"]["A_all_insiders"]))
    if family == "B_director_kmp_only":
        ev = ev[ev["categories"].map(lambda s: set(str(s).split(",")) <= set(cats))]
    return ev.reset_index(drop=True)


def _schedule(events, R, T, ISIN, ordeq, official, gap_day):
    """H-INS-01's schedule rule with this protocol's parameters and Rs 10k-slot costs."""
    u = PROTOCOL["universe_at_day_minus_1"]
    hist = R.notna().astype(float).rolling(80, min_periods=1).sum()
    med = T.rolling(20, min_periods=15).median()
    elig = ordeq & (med >= u["median_turnover_20_lacs_min"]) & (hist >= u["min_history_sessions_of_80"])
    Ev, Mv, Iv = elig.to_numpy(), med.to_numpy(), (ISIN.to_numpy() if ISIN is not None else None)
    pos = {d: i for i, d in enumerate(R.index)}
    col = {s: j for j, s in enumerate(R.columns)}
    H, burn, n = PROTOCOL["holding_sessions"], PROTOCOL["burn_in_sessions"], len(R.index)
    c = PROTOCOL["costs_one_way"]
    last_open, out = {}, []
    for r in events.sort_values("entry").itertuples(index=False):
        k, j = pos.get(pd.Timestamp(r.entry)), col.get(r.symbol)
        rec = {"symbol": r.symbol, "entry": r.entry, "value": r.value, "categories": r.categories, "status": None,
               "k_entry": None, "k_exit": None, "k_break": None, "exit_at_mark": False, "cost": None, "liquid": None}
        if k is None or j is None:
            rec["status"] = "NOT_IN_PANEL"
        elif k < max(burn, 1) or official[-1] < official[k] + H - 1:
            rec["status"] = "OUTSIDE_WINDOW"
        elif gap_day.iloc[k]:
            rec["status"] = "ENTRY_SESSION_AFTER_MISSING_SESSION"
        elif not Ev[k - 1, j]:
            rec["status"] = "INELIGIBLE_AT_DAY_MINUS_1"
        elif r.symbol in last_open and k - last_open[r.symbol] < H:
            rec["status"] = "REPEAT_WITHIN_OPEN_WINDOW"
        else:
            issuer = str(Iv[k - 1, j])[:7] if Iv is not None else None
            observed = lambda kk: Iv is not None and isinstance(Iv[kk, j], str) and bool(Iv[kk, j])
            if observed(k) and str(Iv[k, j])[:7] != issuer:
                rec["status"] = "ISSUER_MISMATCH_AT_ENTRY"
            else:
                target = official[k] + H - 1
                k_exit = int(np.searchsorted(official, target, side="left"))
                k_break = next((kk for kk in range(k + 1, k_exit + 1) if observed(kk)
                                and str(Iv[kk, j])[:7] != issuer), n)
                liquid = bool(Mv[k - 1, j] >= 1000)
                rec.update(status="SCHEDULED", k_entry=k, k_exit=k_exit, k_break=k_break,
                           exit_at_mark=bool(official[k_exit] != target), liquid=liquid,
                           cost=c["stock_turnover_ge_10cr"] if liquid else c["stock_turnover_2_to_10cr"])
                last_open[r.symbol] = k
        out.append(rec)
    cols = ["symbol", "entry", "value", "categories", "status", "k_entry", "k_exit", "k_break", "exit_at_mark",
            "cost", "liquid"]
    return pd.DataFrame(out, columns=cols), elig          # an empty family keeps its schema


def holm_bounds(lower_975: dict, lower_95: dict) -> dict:
    """Holm across families in bound form (two families, FWER 5%)."""
    first = [f for f, lb in lower_975.items() if lb > 0]
    if not first:
        return {f: False for f in lower_975}
    out = {f: f in first for f in lower_975}
    for f in lower_975:
        if not out[f]:
            out[f] = lower_95[f] > 0
    return out


def _setup(returns, bars, pit, index_dir):
    ear._check_inputs(returns, bars, pd.DataFrame({"day0": pd.to_datetime(pit["disseminated"]).dropna()}))
    R, G, I, S, F, D, T, ISIN, O, C, ordeq, PG, DY, open_ok, close_ok, official, gap_day = ear._prepare(returns, bars)
    last = pd.Timestamp(PROTOCOL["sample"]["last_exit_on_or_before"])
    if R.index[-1] > last:
        raise ValueError(f"panel extends past {last.date()}: outcomes would cross into the H-INS-01 era")
    if len(R.index) <= PROTOCOL["burn_in_sessions"] + PROTOCOL["holding_sessions"]:
        raise ValueError("panel too short for burn-in + holding")
    fg, fi, fd = index_legs(index_dir, R.index)
    if np.isnan(fi[PROTOCOL["burn_in_sessions"]:]).mean() > 0.02:
        raise ValueError("funding index legs missing on more than 2% of evaluated sessions")
    fams = {}
    for fam in PROTOCOL["families"]:
        ev = family_events(pit, R.index, fam)
        sched, elig = _schedule(ev, R, T, ISIN, ordeq, official, gap_day)
        fams[fam] = {"events": ev, "sched": sched}
    return dict(R=R, I=I, S=S, T=T, PG=PG, DY=DY, open_ok=open_ok, close_ok=close_ok, fund=(fg, fi, fd),
                elig=elig, families=fams)


def preflight(returns, bars, pit, index_dir) -> dict:
    """Every input check of the look; counts only; no post-decision return; no claim."""
    s = _setup(returns, bars, pit, index_dir)
    out = {"sessions": int(len(s["R"].index)), "first": str(s["R"].index[0].date()), "last": str(s["R"].index[-1].date()),
           "fund_index_coverage": float(1 - np.isnan(s["fund"][1][PROTOCOL["burn_in_sessions"]:]).mean()),
           "protocol_sha256": protocol_sha256(), "families": {}}
    for fam, f in s["families"].items():
        sch = f["sched"]
        ok = sch[sch["status"] == "SCHEDULED"]
        out["families"][fam] = {"events": int(len(f["events"])), "schedule": sch["status"].value_counts().to_dict(),
                                "scheduled_per_year": ok["entry"].dt.year.value_counts().sort_index().to_dict(),
                                "approx_mean_concurrent_slots": float(len(ok) * PROTOCOL["holding_sessions"]
                                                                      / max(1, len(s["R"].index)
                                                                            - PROTOCOL["burn_in_sessions"]))}
    return out


def index_dir_manifest_sha256(index_dir) -> str:
    """One digest over every CSV the funding leg may read (name + content), QT-04."""
    h = hashlib.sha256()
    for f in sorted(Path(index_dir).glob("*.csv")):
        h.update(f.name.encode() + b"\0" + _file_sha(f).encode() + b"\n")
    return h.hexdigest()


def input_paths(panel_dir, pit_paths) -> dict:
    """Authorization keys for every consumed file; an ambiguous key is refused (QT-04)."""
    panel = Path(panel_dir)
    paths = {"returns.parquet": panel / "returns.parquet", "bars.parquet": panel / "bars.parquet"}
    for p in pit_paths:
        key = f"pit/{Path(p).name}"
        if key in paths:
            raise PermissionError(f"two disclosure files share the key {key}")
        paths[key] = Path(p)
    return paths


def _verify_inputs(auth: dict, paths: dict, index_dir) -> None:
    want = auth.get("inputs") or {}
    for name, path in paths.items():
        if name not in want:
            raise PermissionError(f"authorization does not bind input {name}")
        if _file_sha(path) != want[name]:
            raise PermissionError(f"input {name} does not match its authorized SHA-256")
    extra = set(k for k in want if k.startswith("pit/")) - set(paths)
    if extra:
        raise PermissionError(f"authorized disclosure files not supplied: {sorted(extra)[:3]}")
    if want.get("index_dir_manifest_sha256") != index_dir_manifest_sha256(index_dir):
        raise PermissionError("index CSVs do not match the authorized manifest")


def run(out_dir, *, panel_dir, pit_paths, index_dir) -> dict:
    """The single look.  Inputs are verified by hash before the claim; outcomes are computed after it."""
    out = Path(out_dir)
    digest = protocol_sha256()
    auth_path = out / "authorization.json"
    if not auth_path.exists():
        raise PermissionError(f"H-INS-02 is not authorized for protocol {digest}")
    auth = json.loads(auth_path.read_text())
    if auth.get("protocol_sha256") != digest:
        raise PermissionError(f"H-INS-02 is not authorized for protocol {digest}")
    paths = input_paths(panel_dir, pit_paths)
    _verify_inputs(auth, paths, index_dir)
    returns, bars = pd.read_parquet(paths["returns.parquet"]), pd.read_parquet(paths["bars.parquet"])
    pit = insider.load_pit(sorted(pit_paths))
    s = _setup(returns, bars, pit, index_dir)                       # outcome-free; failures happen before the claim
    try:
        fd_ = os.open(out / "claim.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError:
        raise PermissionError("H-INS-02 look already claimed or spent") from None
    os.write(fd_, json.dumps({"protocol_sha256": digest}).encode())
    os.close(fd_)
    R = s["R"]
    first = R.index[PROTOCOL["burn_in_sessions"]]
    legs = (s["PG"], s["I"], s["DY"], s["S"])
    inf = PROTOCOL["inference"]
    from research.harness import block_bootstrap_mean_ci
    res = {"protocol_sha256": digest, "families": {}}
    lb975, lb95 = {}, {}
    busy = {}
    for fam, f in s["families"].items():                           # every family's events mark names busy
        for r in f["events"].itertuples(index=False):
            k = R.index.get_indexer([pd.Timestamp(r.entry)])[0]
            if k >= 0:
                busy.setdefault(int(k), set()).add(r.symbol)
    for fam, f in s["families"].items():
        sched = f["sched"]
        sch = sched[sched["status"] == "SCHEDULED"].copy().reset_index(drop=True)
        sch["Index_id"] = np.arange(len(sch))
        controls, sizes, gaps = ins1._matched_controls(sch, R, s["I"], s["T"], s["elig"], busy)
        sch = sch[sch["Index_id"].map(lambda i: controls[i] is not None)].copy()
        r_fam = {"schedule": sched["status"].value_counts().to_dict(), "evaluated_events": int(len(sch))}
        if not len(sch):
            res["families"][fam] = {**r_fam, "verdict": "UNDERPOWERED"}
            lb975[fam] = lb95[fam] = -np.inf
            continue
        gap = sch["Index_id"].map(gaps)
        ev_book = ov.slot_book(sch, *legs).loc[first:]
        ct_book = ov.slot_book(sch, *legs, control_returns=controls).loc[first:]
        # QT-08: the daily difference as is.  Both books earn 0 when no slot is live; `n` is recorded after
        # exits, so masking on it would erase the return of the day the last slot exits.
        info_m = ins1._monthly(ev_book["ret"] - ct_book["ret"])
        b975 = block_bootstrap_mean_ci(info_m.to_numpy(), n_boot=inf["n_boot"], alpha=0.05, seed=inf["seed"])
        b95 = block_bootstrap_mean_ci(info_m.to_numpy(), n_boot=inf["n_boot"], alpha=0.10, seed=inf["seed"])
        lb975[fam], lb95[fam] = b975["ci_lower"], b95["ci_lower"]
        r_fam.update(information={"months": int(len(info_m)), "mean": float(info_m.mean()),
                                  "one_sided_lower_975": b975["ci_lower"], "one_sided_lower_95": b95["ci_lower"],
                                  "yearly": {str(k): float(v) for k, v in info_m.groupby(level=0).mean().items()}},
                     balance={"mean_abs_momentum_pct_gap": float(gap.abs().mean())},
                     mean_occupied_slots=float(ev_book["n"].mean()))
        fg, fi, fdv = s["fund"]
        c, sl = PROTOCOL["costs_one_way"], PROTOCOL["slots"]
        for label, k_liq, k_ill, k_fund in (("base", "stock_turnover_ge_10cr", "stock_turnover_2_to_10cr", "fund"),
                                            ("stress", "stress_stock_turnover_ge_10cr",
                                             "stress_stock_turnover_2_to_10cr", "stress_fund")):
            cost = {int(i): (c[k_liq] if liq else c[k_ill]) for i, liq in zip(sch["Index_id"], sch["liquid"])}
            o = ov.funding_overlay(sch, *legs, np.nan_to_num(fg), np.nan_to_num(fi), np.nan_to_num(fdv),
                                   slot_weight=sl["weight"], max_slots=sl["max"], cost_stock=cost,
                                   cost_fund=c[k_fund], open_ok=s["open_ok"], close_ok=s["close_ok"]).loc[first:]
            m = ins1._monthly(o["book"]) - ins1._monthly(o["fund"])
            r_fam[f"economics_{label}"] = {"months": int(len(m)), "mean": float(m.mean()),
                                           "mean_monthly_cost": float(ins1._monthly(o["cost"]).mean()),
                                           "skipped": o.attrs["skipped"]}
        res["families"][fam] = r_fam
    holm = holm_bounds(lb975, lb95)
    for fam, r_fam in res["families"].items():
        if "information" not in r_fam:
            continue
        powered = r_fam["information"]["months"] >= 36 and r_fam["mean_occupied_slots"] >= 10
        crit = [holm[fam] and r_fam["balance"]["mean_abs_momentum_pct_gap"] <= 0.05,
                r_fam["economics_base"]["mean"] > 0, r_fam["economics_stress"]["mean"] > 0, powered]
        r_fam["criteria"] = crit
        r_fam["verdict"] = ("ADVANCE_TO_PROSPECTIVE_CONFIRMATION" if all(crit)
                            else "UNDERPOWERED" if not powered
                            else "REJECTED" if r_fam["information"]["mean"] <= 0 else "INCONCLUSIVE")
    res["holm"] = holm
    fd2 = os.open(out / "result.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd2, "w") as fh:
        fh.write(json.dumps(res, indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    return res
