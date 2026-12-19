"""Bounded search for after-cost leads on real history. Three counted stages on window A, one test on window B.

    PYTHONPATH=. python -m research.alpha_lab.discover search     # window A only; writes the frozen selection
    PYTHONPATH=. python -m research.alpha_lab.discover test       # window B, once; refuses a second run

Window A (search and selection): decisions and outcomes 2017-01-02 .. 2021-12-31.
Window B (one test per selected candidate): 2022-01-03 .. 2024-10-31. Nothing after 2024-10-31 is loaded.
Both windows were used by earlier QuantTerm studies, so a pass here is a LEAD for a pre-registered forward
test. It is never called a confirmation and never makes a strategy VALIDATED.

Stages on A (every evaluation is a counted trial):
  S1 hypothesis generation : every library feature x both directions x five holding periods.
  S2 parameter optimisation: named window neighbours of each family, at the family's best direction and horizon.
  S3 formula search        : genetic search over 1-3 term rank composites with an optional market-state or
                             cross-sectional condition (conditional interactions), fixed budget.
Selection for B (rules fixed here, before B is read): t >= T_MIN on A, positive net excess in both halves of A,
at most MAX_PER_FAMILY per mechanism family, book overlap below MAX_OVERLAP with every earlier pick, MAX_TESTS in all.
B verdict: Benjamini-Hochberg at Q across the tested candidates, one-sided, direction fixed on A.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from research.alpha_lab import evaluate as EV
from research.alpha_lab import features as FT
from research.alpha_lab import panel as P

PROGRAMME = "alpha-lab-v1"
A = ("2017-01-02", "2021-12-31")
B = ("2022-01-03", "2024-10-31")
K = 10
T_MIN = 2.5
MAX_PER_FAMILY = 2
MAX_OVERLAP = 0.5
MAX_TESTS = 12
Q = 0.10
GA_BUDGET = 500
GA_POP = 80
SEED = 20261218


def root() -> Path:
    return P.cache_dir().parent / "discovery" / PROGRAMME


def build(end: str):
    frames = P.load(end=end)
    d = P.clean(frames)
    d["eligible"] = EV.eligibility(d)
    return d, P.context(end=end)


class Bank:
    """Feature values and their cross-sectional ranks, computed once."""

    def __init__(self, d, ctx):
        self.d, self.ctx, self.elig = d, ctx, d["eligible"].to_numpy()
        self.raw: dict[str, np.ndarray] = {}
        self.rank: dict[str, np.ndarray] = {}
        self.family: dict[str, str] = {}
        self.unavailable: dict[str, str] = {}
        self.states = {k: v.to_numpy() for k, v in FT.market_state(d, ctx).items()}

    def add(self, f: FT.Feature) -> bool:
        if f.name in self.raw:
            return True
        try:
            v = f.compute(self.d, self.ctx)
        except KeyError as exc:
            self.unavailable[f.name] = str(exc).strip("'\"")
            return False
        self.raw[f.name] = np.asarray(v, dtype=np.float32)
        self.family[f.name] = f.family
        return True

    def ranks(self, name: str) -> np.ndarray:
        if name not in self.rank:
            self.rank[name] = EV.xrank(self.raw[name], self.elig)
        return self.rank[name]


def genome_key(g: dict) -> str:
    return hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:16]


def genome_name(g: dict) -> str:
    terms = " + ".join(("" if s > 0 else "-") + n for n, s in g["terms"])
    cond = ""
    if g.get("cond"):
        c = g["cond"]
        cond = f" | when {c[1]}" if c[0] == "state" else f" | among {c[2]} third by {c[1]}"
    return f"{terms}{cond} | hold {g['h']}"


def signal_of(g: dict, bank: Bank):
    """(signal T x N, active sessions or None, gate T x N or None) for a genome."""
    terms = g["terms"]
    if len(terms) == 1:
        n, s = terms[0]
        sig = bank.raw[n] * s
    else:
        sig = sum(bank.ranks(n) * s + (0.0 if s > 0 else 1.0) for n, s in terms) / len(terms)
    active = gate = None
    c = g.get("cond")
    if c:
        if c[0] == "state":
            active = bank.states[c[1]]
        else:
            r = bank.ranks(c[1])
            gate = (r >= 2 / 3) if c[2] == "top" else (r <= 1 / 3)
    return sig, active, gate


def run_trial(lab: EV.Lab, bank: Bank, g: dict, stage: str, **kw) -> dict:
    sig, active, gate = signal_of(g, bank)
    st = lab.evaluate(sig, g["h"], active=active, gate=gate, **kw)
    st.pop("series", None)
    fams = sorted({bank.family[n] for n, _ in g["terms"]})
    return {"key": genome_key(g), "name": genome_name(g), "genome": g, "stage": stage, "families": fams,
            "complexity": len(g["terms"]) + (1 if g.get("cond") else 0), **st}


def fitness(tr: dict) -> float:
    return tr.get("t", 0.0) - 0.15 * (tr["complexity"] - 1)


def search() -> dict:
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists():
        raise SystemExit("REFUSING: the selection for this programme is already frozen")
    t0 = time.time()
    d, ctx = build(A[1])
    lab = EV.Lab(d, start=A[0], end=A[1], k=K)
    bank = Bank(d, ctx)
    trials: dict[str, dict] = {}

    def trial(g, stage):
        key = genome_key(g)
        if key not in trials:
            trials[key] = run_trial(lab, bank, g, stage)
        return trials[key]

    # S1: hypothesis generation over the mechanism library
    for f in FT.LIBRARY:
        if not bank.add(f):
            continue
        for s in (1, -1):
            for h in EV.HORIZONS:
                trial({"terms": [[f.name, s]], "h": h}, "S1")
    s1 = len(trials)
    # S2: parameter optimisation, by family, around each family's best base trial
    best_by_family: dict[str, dict] = {}
    for tr in trials.values():
        fam = tr["families"][0]
        if tr["status"] == "OK" and tr["t"] > best_by_family.get(fam, {"t": -9})["t"]:
            best_by_family[fam] = tr
    for fam, best in best_by_family.items():
        if best["t"] < 1.0:
            continue
        s, h = best["genome"]["terms"][0][1], best["genome"]["h"]
        hs = sorted({h} | {x for x in EV.HORIZONS if abs(EV.HORIZONS.index(x) - EV.HORIZONS.index(h)) == 1})
        for f in FT.NEIGHBOURS.get(fam, ()):
            if bank.add(f):
                for hh in hs:
                    trial({"terms": [[f.name, s]], "h": hh}, "S2")
    s2 = len(trials) - s1
    # S3: genetic search over composites and conditional interactions
    rng = random.Random(SEED)
    single = sorted((t for t in trials.values() if t["status"] == "OK"), key=lambda t: -t["t"])
    pool = []
    for t in single:
        term = t["genome"]["terms"][0]
        if term not in pool:
            pool.append(term)
        if len(pool) >= 30:
            break
    names = sorted(bank.raw)
    states = sorted(bank.states)

    def random_genome():
        n = rng.choice((1, 2, 2, 3))
        terms = []
        while len(terms) < n:
            t = rng.choice(pool) if rng.random() < 0.8 else [rng.choice(names), rng.choice((1, -1))]
            if t[0] not in [x[0] for x in terms]:
                terms.append(list(t))
        r = rng.random()
        cond = None
        if r < 0.3:
            cond = ["state", rng.choice(states)]
        elif r < 0.55:
            cond = ["gate", rng.choice(names), rng.choice(("top", "bottom"))]
        return {"terms": sorted(terms), "cond": cond, "h": rng.choice(EV.HORIZONS)}

    def mutate(g):
        g = json.loads(json.dumps(g))
        r = rng.random()
        if r < 0.3:
            g["h"] = rng.choice(EV.HORIZONS)
        elif r < 0.55:
            i = rng.randrange(len(g["terms"]))
            t = rng.choice(pool)
            if t[0] not in [x[0] for j, x in enumerate(g["terms"]) if j != i]:
                g["terms"][i] = list(t)
        elif r < 0.7 and len(g["terms"]) < 3:
            t = rng.choice(pool)
            if t[0] not in [x[0] for x in g["terms"]]:
                g["terms"].append(list(t))
        elif r < 0.8 and len(g["terms"]) > 1:
            g["terms"].pop(rng.randrange(len(g["terms"])))
        else:
            g["cond"] = random_genome()["cond"]
        g["terms"] = sorted(g["terms"])
        return g

    def cross(a, b):
        terms = {t[0]: t for t in a["terms"] + b["terms"]}
        pick = rng.sample(sorted(terms), min(len(terms), rng.choice((1, 2, 3))))
        return {"terms": sorted(list(terms[p]) for p in pick), "cond": rng.choice((a.get("cond"), b.get("cond"))),
                "h": rng.choice((a["h"], b["h"]))}

    used = 0
    pop = []
    while len(pop) < GA_POP and used < GA_BUDGET:
        g = random_genome()
        if genome_key(g) not in trials:
            used += 1
        pop.append(trial(g, "S3"))
    while used < GA_BUDGET:
        pop.sort(key=lambda t: -fitness(t))
        elite = pop[: GA_POP // 4]
        children = []
        while len(children) < GA_POP - len(elite) and used < GA_BUDGET:
            a, b = rng.choice(elite), rng.choice(elite)
            g = mutate(cross(a["genome"], b["genome"])) if rng.random() < 0.6 else mutate(a["genome"])
            if genome_key(g) in trials:
                continue
            used += 1
            children.append(trial(g, "S3"))
        pop = elite + children
    # Selection for B, by the rules in the module docstring
    ok = [t for t in trials.values() if t["status"] == "OK"]
    ranked = sorted(ok, key=lambda t: -fitness(t))
    chosen, fam_count, books = [], {}, []
    for t in ranked:
        if len(chosen) >= MAX_TESTS or t["t"] < T_MIN:
            break
        if not (t["net_excess_annual"] > 0 and t["first_half"] > 0 and t["second_half"] > 0):
            continue
        if any(fam_count.get(f, 0) >= MAX_PER_FAMILY for f in t["families"]):
            continue
        mine = _book(lab, bank, t["genome"])
        if any(_overlap(mine, other) >= MAX_OVERLAP for other in books):
            continue
        chosen.append(t)
        books.append(mine)
        for f in t["families"]:
            fam_count[f] = fam_count.get(f, 0) + 1
    srs = [t["sharpe_period"] for t in ok]
    best = ranked[0] if ranked else None
    dsr = EV.deflated_sharpe(best["sharpe_period"], best["n_periods"], best["skew"], best["kurt"], srs) if best else {}
    selection = {"programme": PROGRAMME, "frozen_utc": datetime.now(timezone.utc).isoformat(), "window_a": A, "window_b": B,
                 "k": K, "cost_round_trip": EV.COST, "rules": {"t_min": T_MIN, "max_per_family": MAX_PER_FAMILY,
                                                              "max_overlap": MAX_OVERLAP, "max_tests": MAX_TESTS, "q": Q},
                 "candidates": [{"key": t["key"], "name": t["name"], "genome": t["genome"], "families": t["families"],
                                 "a": {k: t[k] for k in ("t", "n_periods", "net_excess_annual", "gross_excess_annual", "turnover",
                                                         "sharpe_annual", "first_half", "second_half", "hit_rate")}} for t in chosen]}
    blob = json.dumps(selection, sort_keys=True).encode()
    selection["sha256"] = hashlib.sha256(blob).hexdigest()
    stage_a = {"programme": PROGRAMME, "evidence_class": "HISTORICAL SEARCH · WINDOW A · NOT A CONFIRMATION",
               "run_utc": datetime.now(timezone.utc).isoformat(), "window": A, "seconds": round(time.time() - t0, 1),
               "trials": {"S1_hypothesis_generation": s1, "S2_parameter_optimisation": s2, "S3_formula_search": len(trials) - s1 - s2,
                          "total": len(trials)},
               "features": len(bank.raw), "unavailable_features": bank.unavailable, "blocked_mechanisms": list(FT.BLOCKED),
               "universe": {"mean_eligible": float(d["eligible"].loc[A[0]:A[1]].sum(axis=1).mean()), "sessions": int(len(lab.days(1)))},
               "best_trial_deflated_sharpe": dict(dsr, name=best["name"] if best else None, t=best["t"] if best else None),
               "t_distribution": {q: float(np.quantile([t["t"] for t in ok], q)) for q in (0.5, 0.9, 0.99, 1.0)},
               "by_family_best": {f: {"name": t["name"], "t": round(t["t"], 2), "net_excess_annual": round(t["net_excess_annual"], 4)}
                                  for f, t in sorted(best_by_family.items(), key=lambda kv: -kv[1]["t"])},
               "top_30": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items() if k not in ("genome",)}
                          for t in ranked[:30]],
               "selected_for_b": len(chosen)}
    (out / "stage_a.json").write_text(json.dumps(stage_a, indent=1, default=str))
    (out / "trials_a.json").write_text(json.dumps(list(trials.values()), default=str))
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    return stage_a


def _book(lab, bank, g, sample: int = 12):
    sig, active, gate = signal_of(g, bank)
    elig = lab.elig if gate is None else lab.elig & gate
    days = lab.days(1)[::sample]
    out = {}
    for t in days:
        s = sig[t]
        ok = elig[t] & np.isfinite(s)
        if ok.sum() >= 3 * K:
            cand = np.flatnonzero(ok)
            out[int(t)] = set(cand[np.argpartition(-s[cand], K - 1)[:K]].tolist())
    return out


def _overlap(a: dict, b: dict) -> float:
    common = [len(a[t] & b[t]) / K for t in a if t in b]
    return float(np.mean(common)) if common else 0.0


def test() -> dict:
    out = root()
    if (out / "stage_b.json").exists():
        raise SystemExit("REFUSING: window B was already read for this programme")
    selection = json.loads((out / "selection.json").read_text())
    cands = selection["candidates"]
    marker = {"started_utc": datetime.now(timezone.utc).isoformat(), "selection_sha256": selection["sha256"], "status": "RUNNING"}
    (out / "stage_b.json").write_text(json.dumps(marker))          # the look is spent from here, even if interrupted
    d, ctx = build(B[1])
    lab = EV.Lab(d, start=B[0], end=B[1], k=K)
    bank = Bank(d, ctx)
    by_name = {f.name: f for f in FT.LIBRARY}
    for fs in FT.NEIGHBOURS.values():
        by_name.update({f.name: f for f in fs})
    results = []
    rand = {h: lab.random_books(h, n=200) for h in sorted({c["genome"]["h"] for c in cands} | {21})}
    for c in cands:
        g = c["genome"]
        for n, _ in g["terms"]:
            bank.add(by_name[n])
        if g.get("cond") and g["cond"][0] == "gate":
            bank.add(by_name[g["cond"][1]])
        st = run_trial(lab, bank, g, "B", with_ic=True)
        sig, active, gate = signal_of(g, bank)
        top5 = lab.evaluate(sig, g["h"], active=active, gate=gate, k=5)
        r = rand[g["h"]]
        st["top5_net_excess_annual"] = top5.get("net_excess_annual")
        st["top5_t"] = top5.get("t")
        st["random_books"] = {k: round(v, 4) for k, v in r.items() if k != "values"}
        st["beats_random_share"] = float((r["values"] < st.get("net_excess_annual", -9)).mean()) if st["status"] == "OK" else None
        st["a"] = c["a"]
        results.append(st)
    pvals = [r.get("p_one_sided", 1.0) if r["status"] == "OK" else 1.0 for r in results]
    passed = EV.benjamini_hochberg(pvals, Q) if results else []
    for r, ok in zip(results, passed):
        net = r.get("net_excess_annual") or 0.0
        r["bh_pass"] = bool(ok)
        r["verdict"] = "LEAD" if ok and net > 0 and (r.get("beats_random_share") or 0) >= 0.95 else \
            "REJECTED" if net <= 0 else "INCONCLUSIVE"
    bank.add(by_name["mom_12_1"])
    base_mom = run_trial(lab, bank, {"terms": [["mom_12_1", 1]], "h": 21}, "BASELINE")
    report = {"programme": PROGRAMME, "evidence_class": "HISTORICAL TEST · WINDOW B · ALREADY USED BY EARLIER STUDIES · NOT A CONFIRMATION",
              "run_utc": datetime.now(timezone.utc).isoformat(), "window": B, "selection_sha256": selection["sha256"],
              "tested": len(results), "leads": sum(r["verdict"] == "LEAD" for r in results), "q": Q, "status": "COMPLETE",
              "baselines": {"equal_weight_universe": "the zero line: every figure is excess over it, after the book's costs",
                            "simple_momentum_12_1_hold_21": {k: base_mom.get(k) for k in ("t", "net_excess_annual", "turnover")},
                            "random_books_hold_21": {k: round(v, 4) for k, v in rand[21].items() if k != "values"}},
              "results": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "series"} for r in results]}
    (out / "stage_b.json").write_text(json.dumps(report, indent=1, default=str))
    return report


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "search"
    rep = search() if mode == "search" else test()
    print(json.dumps({k: v for k, v in rep.items() if k not in ("top_30", "results")}, indent=1, default=str)[:6000])
    os._exit(0)
