"""
🧬 Native hypothesis generation by bounded mathematical search (P3, catalogue method X-GP). No LLM.

A hypothesis is a typed expression over point-in-time panel fields (ret, gap_ret, intraday,
log volume, delivery share, log turnover) built from a small grammar:

    leaf      := field
    unary     := ts_mean(x, w) | ts_std(x, w) | zprior(x, w) | delta(x, k)      w in {5, 21, 63}, k in {1, 5}
    binary    := sub(a, b) | ratio(a, b)                                          depth <= 2

Search and test never share data:
- SEARCH on development part A (decisions to 2022-12-30): fitness = |t| of the mean daily rank IC on
  every 10th session (non-overlapping 10-session labels) minus a complexity penalty; seeded
  enumeration + evolutionary mutation of the elite; diversity: a candidate correlated >= 0.7 (mean
  daily rank correlation) with an existing lead or a better candidate is dropped.
- TEST the single winner ONCE on development part B (decisions 2023-01-02 .. outcomes by 2024-10-31)
  with the full research.factor_eval screen (overlap-robust). Only that test enters LORD++, as one
  counted trial whose registry row records the search size (the selection is disclosed, and part B
  never influenced it).
Validation (2024-11 .. 2025-10) and the reserved holdout are never read.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

FIELDS = ("ret", "gap_ret", "intraday", "logvol", "deliv", "logturn")
WINDOWS = (5, 21, 63)
LAGS = (1, 5)
A_END = "2022-12-30"
B_START = "2023-01-02"


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()
    param: int = 0

    def __str__(self) -> str:
        if self.op == "field":
            return str(self.args[0])
        inner = ", ".join(str(a) for a in self.args)
        return f"{self.op}({inner}{', ' + str(self.param) if self.param else ''})"

    @property
    def depth(self) -> int:
        return 0 if self.op == "field" else 1 + max(a.depth for a in self.args)

    @property
    def size(self) -> int:
        return 1 if self.op == "field" else 1 + sum(a.size for a in self.args)

    def key(self) -> str:
        return hashlib.sha256(str(self).encode()).hexdigest()[:16]


def leaf(f):
    return Expr("field", (f,))


def evaluate(e: Expr, data: dict) -> pd.DataFrame:
    if e.op == "field":
        return data[e.args[0]]
    if e.op in ("ts_mean", "ts_std", "zprior", "delta"):
        x = evaluate(e.args[0], data)
        w = e.param
        if e.op == "ts_mean":
            return x.rolling(w, min_periods=max(2, int(w * 0.7))).mean()
        if e.op == "ts_std":
            return x.rolling(w, min_periods=max(3, int(w * 0.7))).std()
        if e.op == "zprior":
            prior = x.shift(1)
            mu = prior.rolling(w, min_periods=max(3, int(w * 0.7))).mean()
            sd = prior.rolling(w, min_periods=max(3, int(w * 0.7))).std()
            return (x - mu) / sd.where(sd > 0)
        return x - x.shift(w)
    a, b = (evaluate(x, data) for x in e.args)
    if e.op == "sub":
        return a - b
    if e.op == "ratio":
        return a / b.where(b.abs() > 1e-12)
    raise KeyError(e.op)


def grammar_inputs(wide: dict) -> dict:
    vol = wide.get("volume")
    turn = wide.get("turnover_lacs")
    return {"ret": wide["ret"], "gap_ret": wide["gap_ret"], "intraday": wide["intraday"],
            "logvol": np.log(vol.where(vol > 0)) if vol is not None else None,
            "deliv": wide.get("deliv_pct"), "logturn": np.log(turn.where(turn > 0)) if turn is not None else None}


def random_expr(rng: random.Random, depth: int = 2) -> Expr:
    if depth == 0 or rng.random() < 0.2:
        return leaf(rng.choice(FIELDS))
    r = rng.random()
    if r < 0.7 or depth < 2:
        op = rng.choice(("ts_mean", "ts_std", "zprior", "delta"))
        param = rng.choice(LAGS if op == "delta" else WINDOWS)
        return Expr(op, (random_expr(rng, depth - 1),), param)
    op = rng.choice(("sub", "ratio"))
    return Expr(op, (random_expr(rng, depth - 1), random_expr(rng, depth - 1)))


def mutate(e: Expr, rng: random.Random) -> Expr:
    if e.op == "field" or rng.random() < 0.3:
        return random_expr(rng, 2)
    if e.op in ("ts_mean", "ts_std", "zprior"):
        return Expr(e.op, e.args, rng.choice(WINDOWS)) if rng.random() < 0.5 else Expr(e.op, (mutate(e.args[0], rng),), e.param)
    if e.op == "delta":
        return Expr(e.op, (mutate(e.args[0], rng),), e.param)
    i = rng.randrange(len(e.args))
    args = list(e.args)
    args[i] = mutate(args[i], rng)
    return Expr(e.op, tuple(args))


def _rank_ic_series(feature: pd.DataFrame, fwd: pd.DataFrame, dates) -> np.ndarray:
    f = feature.reindex(index=dates)
    y = fwd.reindex(index=dates, columns=feature.columns)
    out = []
    for d in dates:
        a, b = f.loc[d], y.loc[d]
        ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 30:
            continue
        out.append(a[ok].rank().corr(b[ok].rank()))
    return np.array([x for x in out if np.isfinite(x)])


def fitness(e: Expr, data: dict, fwd: pd.DataFrame, dates, eligible: pd.DataFrame) -> tuple[float, float]:
    if any(data.get(f) is None for f in _fields(e)):
        return -np.inf, 0.0
    feat = evaluate(e, data).where(eligible)
    ics = _rank_ic_series(feat, fwd, dates)
    if len(ics) < 12:
        return -np.inf, 0.0
    t = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)) + 1e-12)
    return abs(t) - 0.25 * (e.size - 1), float(ics.mean())


def _fields(e: Expr) -> set:
    return {e.args[0]} if e.op == "field" else set().union(*(_fields(a) for a in e.args))


def forward_simple(wide: dict, horizon: int) -> pd.DataFrame:
    """Search-stage label (part A only): compounded next-open-to-close return over `horizon`
    sessions, from intraday(t+1) and ret(t+2..t+h). NaN when any piece is unknown."""
    r, intra = wide["ret"], wide["intraday"]
    acc = (1 + intra.shift(-1))
    for k in range(2, horizon + 1):
        acc = acc * (1 + r.shift(-k))
    return acc - 1


def search(wide: dict, *, budget: int = 160, generations: int = 3, elite: int = 8, seed: int = 7,
           existing: dict | None = None, horizon: int = 10) -> dict:
    """Search on part A only. Returns the winner, its part-A statistics and the full search record."""
    data = grammar_inputs(wide)
    idx = wide["ret"].index
    a_dates = [d for d in idx if str(d)[:10] <= A_END]
    fwd = forward_simple({k: v.loc[:A_END] for k, v in wide.items() if v is not None}, horizon)
    step_dates = a_dates[63::horizon]                 # warm-up, then non-overlapping labels
    step_dates = [d for d in step_dates if d in fwd.index]
    turn = wide.get("turnover_lacs")
    eligible = (turn.rolling(20, min_periods=15).median() >= 100.0) if turn is not None else wide["ret"].notna()
    rng = random.Random(seed)
    seen, scored = set(), []

    def score(e):
        k = str(e)
        if k in seen:
            return
        seen.add(k)
        fit, ic = fitness(e, data, fwd, step_dates, eligible)
        if np.isfinite(fit):
            scored.append((fit, ic, e))

    per_gen = max(1, budget // generations)
    for g in range(generations):
        if g == 0 or not scored:
            for _ in range(per_gen):
                score(random_expr(rng))
        else:
            top = [e for _, _, e in sorted(scored, key=lambda s: -s[0])[:elite]]
            for _ in range(per_gen):
                score(mutate(rng.choice(top), rng))
    scored.sort(key=lambda s: -s[0])
    # diversity: drop candidates near-duplicating an existing lead or a better candidate
    keep_feats, winner = [], None
    ex_feats = {n: f.where(eligible) for n, f in (existing or {}).items()}
    for fit, ic, e in scored:
        feat = evaluate(e, data).where(eligible)
        sample = step_dates[::3]
        too_close = any(abs(np.nanmean(_rank_ic_series(feat, other, sample))) >= 0.7
                        for other in list(ex_feats.values()) + keep_feats)
        if too_close:
            continue
        winner = (fit, ic, e)
        break
    return {"evaluated": len(seen), "scored": len(scored), "seed": seed, "budget": budget,
            "generations": generations, "part_a_end": A_END,
            "top": [{"expr": str(e), "fitness": round(f, 4), "ic": round(i, 5)} for f, i, e in scored[:10]],
            "winner": None if winner is None else {"expr": str(winner[2]), "fitness": round(winner[0], 4),
                                                   "part_a_mean_ic": round(winner[1], 5), "obj": winner[2]}}


# ------------------------------------------------------------------ identity for confirmation (16 Dec) --
_UNARY = {"ts_mean": WINDOWS, "ts_std": WINDOWS, "zprior": WINDOWS, "delta": LAGS}
_BINARY = ("sub", "ratio")


def parse(s: str) -> Expr:
    """The exact inverse of ``str(Expr)`` for this grammar; anything else is refused (ValueError). An automatic
    confirmation re-creates the expression from its registry text, so the round trip is part of its identity."""
    s = str(s).strip()

    def node(i: int) -> tuple[Expr, int]:
        j = i
        while j < len(s) and (s[j].isalnum() or s[j] == "_"):
            j += 1
        name = s[i:j]
        if j >= len(s) or s[j] != "(":
            if name not in FIELDS:
                raise ValueError(f"unknown field {name!r}")
            return leaf(name), j
        if name not in _UNARY and name not in _BINARY:
            raise ValueError(f"unknown operator {name!r}")
        args, param, k = [], 0, j + 1
        while True:
            if s[k].isdigit():
                m = k
                while k < len(s) and s[k].isdigit():
                    k += 1
                param = int(s[m:k])
            else:
                a, k = node(k)
                args.append(a)
            if s.startswith(", ", k):
                k += 2
                continue
            if k < len(s) and s[k] == ")":
                k += 1
                break
            raise ValueError(f"malformed expression at {k}")
        if name in _UNARY and (len(args) != 1 or param not in _UNARY[name]):
            raise ValueError(f"{name} takes one argument and a parameter in {_UNARY[name]}")
        if name in _BINARY and (len(args) != 2 or param):
            raise ValueError(f"{name} takes two arguments and no parameter")
        return Expr(name, tuple(args), param), k

    e, end = node(0)
    if end != len(s) or str(e) != s:
        raise ValueError("expression does not round-trip")
    return e


def definition_hash(e: Expr, horizon: int = 10) -> str:
    """The definition hash engine.run_search registers for a search winner (same formula)."""
    return hashlib.sha256(json.dumps({"expr": str(e), "grammar": "v1", "horizon": horizon},
                                     sort_keys=True).encode()).hexdigest()[:16]


def mean_rank_corr(a: pd.DataFrame, b: pd.DataFrame, dates) -> float | None:
    """Mean daily cross-sectional rank correlation of two features (the search's own diversity measure)."""
    x = _rank_ic_series(a, b, dates)
    return float(np.mean(x)) if len(x) else None
