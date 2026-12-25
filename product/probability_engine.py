"""Probability engine for one trading plan, from SETTLED outcomes only (25 Dec 2026).

What it answers, for a plan (entry, stop, target, horizon, extra costs, strata):

    P(fill)                    buy-stop at entry triggered within the horizon
    P(net R > 0 | fill)        the rulebook's net R (core.evaluation_spec) after costs
    P(target before stop)      only when outcomes carry the rulebook outcome kind
    E[gain | win], E[loss | loss], E[net R | fill], E[net R per plan] = P(fill) x E[net R | fill]
    expected adverse excursion only when outcomes carry MAE, else UNAVAILABLE
    q05 and expected shortfall (mean of the worst 5%) of net R given a fill
    break-even win rate: from the empirical payoff ratio, and from the plan's own levels

How (no score, no model of "goodness" -- only frequencies of settled outcomes):

* Chronology. An outcome is usable for a decision on day D only when its own
  session is more than ``horizon + HOLIDAY_BUFFER`` weekdays before D (the
  embargo: its 10-session window closed before D) and, when known, it was
  settled before D. Nothing from D or later is ever read.
* Rulebook families never pool. An outcome measured under ``sim:h10:be2:gap``
  answers only plans with a 10-session horizon under that rulebook. Legacy
  5-session close-to-close rows (``forward_return_pct`` only) form their own
  family whose only measurable event is "close-to-close return > 0".
* Duplicates. One decision frozen by several paper cycles is one outcome:
  rows are de-duplicated on (family, symbol, session, entry, stop, target).
* Dependence. Trades on the same session share the market's day, so they are
  not independent. ``n_eff`` = n / design effect with the one-way ANOVA
  intra-session correlation (Kish): DEFF = 1 + (sum m_i^2 / n - 1) * ICC.
  When ICC is not estimable the conservative ``n_eff`` = number of sessions.
* Probabilities are Beta posteriors over ``n_eff`` pseudo-observations.
  Pooled prior: Jeffreys Beta(0.5, 0.5). Stratum: empirical-Bayes Beta prior
  centred on the pooled posterior mean, concentration kappa by method of moments
  over the strata cells (kappa = 30 when fewer than 3 cells make it inestimable;
  kappa capped at 10 000 = full pooling when cells look homogeneous).
* Gating. Below ``MIN_SETTLED`` (30) outcomes or ``MIN_SESSIONS`` (10) distinct
  sessions in scope, a quantity is UNAVAILABLE with the reason; no number.

Every quantity carries n, n_eff, sessions, prior, method, as_of and status.
``evaluate_ledger`` runs a rolling-origin chronological evaluation (Brier, log
loss, reliability deciles, logistic calibration slope/intercept) of the engine
against a base-rate forecaster. Read-only: the ledger is streamed, never written.

product/ must not import research.*; the small statistics are re-implemented here.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

ENGINE_VERSION = "probability_engine.v1"
MIN_SETTLED = 30
MIN_SESSIONS = 10
HOLIDAY_BUFFER = 2              # extra weekdays: NSE holidays make weekdays >= sessions
CI_MASS = 0.90
PRIOR_A = PRIOR_B = 0.5         # Jeffreys
PRIOR_TEXT = "Jeffreys Beta(0.5, 0.5) on the pooled rate"
KAPPA_FALLBACK = 30.0
KAPPA_MAX = 10_000.0
TAIL_Q = 0.05
LEGACY_FAMILY = "legacy:c2c:h5"
AVAILABLE, UNAVAILABLE = "AVAILABLE", "UNAVAILABLE"
DEFAULT_LEDGER = Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/product/forward_evidence.jsonl")


# --------------------------------------------------------------------------- records
@dataclass(frozen=True)
class OutcomeRecord:
    """One settled outcome. ``r_net`` only for filled rulebook trades (costs already applied)."""

    family: str                          # rulebook tag, e.g. "sim:h10:be2:gap"
    session: date                        # decision / signal session
    symbol: str
    filled: bool | None                  # None: the source does not say
    r_net: float | None                  # net R given a fill
    positive: bool | None                # the family's "worked" event (R > 0, or return > 0 for legacy)
    outcome_kind: str | None = None      # WIN | LOSS | SCRATCH | FLAT | NO_FILL when recorded
    mae_r: float | None = None           # maximum adverse excursion in R when recorded
    settled_on: date | None = None
    strata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TradePlan:
    entry: float
    stop: float
    target: float
    decision_date: date
    horizon_sessions: int = 10
    family: str = "sim:h10:be2:gap"
    extra_cost_R: float = 0.0            # costs beyond those already netted into the outcomes
    strata: Mapping[str, str] = field(default_factory=dict)


def family_horizon(family: str) -> int | None:
    for part in str(family).split(":"):
        if part.startswith("h") and part[1:].isdigit():
            return int(part[1:])
    return None


# --------------------------------------------------------------------------- small maths
def _finite(x: Any) -> float | None:
    try:
        if x is None or x == "" or isinstance(x, bool):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-12:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def weekdays_between(a: date, b: date) -> int:
    """Weekdays in (a, b]; 0 when b <= a."""
    if b <= a:
        return 0
    days = (b - a).days
    full, rem = divmod(days, 7)
    count = full * 5
    for i in range(1, rem + 1):
        if (a + timedelta(days=full * 7 + i)).weekday() < 5:
            count += 1
    return count


def clustered_n_eff(values: Sequence[float], clusters: Sequence[Any]) -> tuple[float, float | None]:
    """(n_eff, ICC). One-way ANOVA ICC; conservative n_eff = #clusters when ICC is inestimable."""
    n = len(values)
    groups: dict[Any, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(float(v))
    k = len(groups)
    if n == 0:
        return 0.0, None
    if k < 2 or n - k < 1:
        return float(k), None
    grand = sum(values) / n
    msb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups.values()) / (k - 1)
    msw = sum(sum((v - sum(g) / len(g)) ** 2 for v in g) for g in groups.values()) / (n - k)
    sum_m2 = sum(len(g) ** 2 for g in groups.values())
    m0 = (n - sum_m2 / n) / (k - 1)
    denom = msb + (m0 - 1.0) * msw
    if denom <= 0:
        return float(k), None
    icc = min(1.0, max(0.0, (msb - msw) / denom))
    deff = 1.0 + (sum_m2 / n - 1.0) * icc
    return max(float(k), min(float(n), n / deff)), icc


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _cluster_se(values: Sequence[float], clusters: Sequence[Any]) -> float | None:
    n = len(values)
    groups: dict[Any, float] = defaultdict(float)
    mean = sum(values) / n
    for v, c in zip(values, clusters):
        groups[c] += v - mean
    k = len(groups)
    if k < 2:
        return None
    return math.sqrt(sum(s * s for s in groups.values()) / (n * n) * k / (k - 1))


# --------------------------------------------------------------------------- selection
def eligible(records: Iterable[OutcomeRecord], decision_date: date, horizon: int,
             family: str | None = None, *, require_settled_before: bool = True,
             holiday_buffer: int = HOLIDAY_BUFFER) -> list[OutcomeRecord]:
    """Outcomes whose window closed (embargo) and which were settled strictly before the decision.

    ``require_settled_before=False`` (evaluator only) keeps outcomes that were knowable in
    principle (window closed) but that the settlement job recorded on or after the decision.
    """
    out = []
    for r in records:
        if family is not None and r.family != family:
            continue
        if weekdays_between(r.session, decision_date) <= horizon + holiday_buffer:
            continue
        if require_settled_before and r.settled_on is not None and r.settled_on >= decision_date:
            continue
        out.append(r)
    return out


def _cell(r: OutcomeRecord, keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(r.strata.get(k, "")) for k in keys)


def _meta(n: int, n_eff: float, sessions: int, prior: str, method: str, as_of: date) -> dict[str, Any]:
    return {"n": n, "n_eff": round(n_eff, 2), "sessions": sessions, "prior": prior,
            "method": method, "as_of": as_of.isoformat()}


def _gate(n: int, sessions: int) -> str | None:
    if n < MIN_SETTLED:
        return f"{n} settled outcomes in scope < {MIN_SETTLED}"
    if sessions < MIN_SESSIONS:
        return f"{sessions} distinct sessions in scope < {MIN_SESSIONS}"
    return None


def _unavailable(reason: str, **meta: Any) -> dict[str, Any]:
    return {"status": UNAVAILABLE, "value": None, "reason": reason, **meta}


def _probability(rows: Sequence[OutcomeRecord], event, plan_cell: tuple[str, ...], keys: Sequence[str],
                 as_of: date, *, enforce: bool = True) -> dict[str, Any]:
    """EB-shrunk Beta posterior of ``event(r)`` (True/False/None=unknown) for the plan's stratum cell."""
    rows = [r for r in rows if event(r) is not None]
    sessions = len({r.session for r in rows})
    y = [1.0 if event(r) else 0.0 for r in rows]
    n_eff, icc = clustered_n_eff(y, [r.session for r in rows])
    method = (f"Beta posterior over session-clustered n_eff (ANOVA ICC={'NA' if icc is None else round(icc, 3)}); "
              f"stratum shrunk to pooled by empirical Bayes")
    meta = _meta(len(rows), n_eff, sessions, PRIOR_TEXT, method, as_of)
    reason = _gate(len(rows), sessions)
    if not rows:
        return _unavailable(reason or "no outcomes", **meta)
    p_hat = sum(y) / len(y)
    a_pool = PRIOR_A + p_hat * n_eff
    b_pool = PRIOR_B + (1 - p_hat) * n_eff
    p_pool = a_pool / (a_pool + b_pool)
    # empirical-Bayes concentration across cells
    cells: dict[tuple[str, ...], list[OutcomeRecord]] = defaultdict(list)
    for r in rows:
        cells[_cell(r, keys)].append(r)
    stats = {}
    for c, rs in cells.items():
        yc = [1.0 if event(r) else 0.0 for r in rs]
        ne, _ = clustered_n_eff(yc, [r.session for r in rs])
        stats[c] = (sum(yc) / len(yc), ne, len(rs), len({r.session for r in rs}))
    if not keys:
        kappa, kappa_how = None, "no strata requested: pooled posterior"
    elif len(stats) < 3:
        kappa, kappa_how = KAPPA_FALLBACK, f"fewer than 3 cells: fixed kappa={KAPPA_FALLBACK:g}"
    else:
        w = sum(s[1] for s in stats.values())
        between = sum(s[1] * (s[0] - p_pool) ** 2 for s in stats.values()) / w
        noise = p_pool * (1 - p_pool) * len(stats) / w
        tau2 = between - noise
        if tau2 <= 0:
            kappa, kappa_how = KAPPA_MAX, "cells homogeneous (method of moments): full pooling"
        else:
            kappa = min(KAPPA_MAX, max(1.0, p_pool * (1 - p_pool) / tau2 - 1.0))
            kappa_how = f"method of moments over {len(stats)} cells: kappa={kappa:.1f}"
    cell_stat = stats.get(plan_cell)
    if kappa is None:
        a, b, scope = a_pool, b_pool, "pooled"
        cell_info = None
    else:
        p_c, ne_c, n_c, s_c = cell_stat if cell_stat else (0.0, 0.0, 0, 0)
        a = kappa * p_pool + p_c * ne_c
        b = kappa * (1 - p_pool) + (1 - p_c) * ne_c
        scope = "stratum" if cell_stat else "stratum unseen: pooled"
        cell_info = {"cell": dict(zip(keys, plan_cell)), "n": n_c, "n_eff": round(ne_c, 2), "sessions": s_c}
    p = a / (a + b)
    lo_q = (1 - CI_MASS) / 2
    out = {
        **meta,
        "status": AVAILABLE,
        "value": round(p, 4),
        "credible_interval": [round(beta_ppf(lo_q, a, b), 4), round(beta_ppf(1 - lo_q, a, b), 4)],
        "credible_mass": CI_MASS,
        "pooled": round(p_pool, 4),
        "raw_frequency": round(p_hat, 4),
        "shrinkage": kappa_how,
        "scope": scope,
        "stratum": cell_info,
        "reason": None,
    }
    if reason:
        out.update(status=UNAVAILABLE, reason=reason)
        if enforce:
            out.update(value=None, credible_interval=None)
            out.pop("raw_frequency")
            out.pop("pooled")
    return out


def _magnitude_scope(filled: Sequence[OutcomeRecord], plan_cell: tuple[str, ...], keys: Sequence[str]):
    cell_rows = [r for r in filled if keys and _cell(r, keys) == plan_cell]
    if keys and _gate(len(cell_rows), len({r.session for r in cell_rows})) is None:
        return cell_rows, "stratum"
    return list(filled), "pooled (stratum below thresholds)" if keys else "pooled"


def _magnitudes(filled: Sequence[OutcomeRecord], plan: TradePlan, keys, plan_cell, as_of) -> dict[str, Any]:
    rows, scope = _magnitude_scope(filled, plan_cell, keys)
    sessions = len({r.session for r in rows})
    rs = [r.r_net - plan.extra_cost_R for r in rows]
    n_eff, _ = clustered_n_eff(rs, [r.session for r in rows]) if rs else (0.0, None)
    reason = _gate(len(rows), sessions)
    base = {"n": len(rows), "n_eff": round(n_eff, 2), "sessions": sessions, "prior": "none (empirical)",
            "as_of": as_of.isoformat(), "scope": scope}
    out: dict[str, Any] = {}

    def put(name: str, value: float | None, method: str, extra: dict | None = None, sub_reason: str | None = None):
        r = reason or sub_reason
        if r or value is None:
            out[name] = _unavailable(r or "not estimable", **base, method=method)
        else:
            out[name] = {"status": AVAILABLE, "value": round(value, 4), "reason": None, **base,
                         "method": method, **(extra or {})}

    wins = [x for x in rs if x > 0]
    losses = [-x for x in rs if x < 0]
    put("mean_gain_given_win_R", sum(wins) / len(wins) if wins else None,
        "mean net R of filled outcomes with net R > 0", {"n_wins": len(wins)},
        None if wins else "no winning outcomes in scope")
    put("mean_loss_given_loss_R", sum(losses) / len(losses) if losses else None,
        "mean |net R| of filled outcomes with net R < 0", {"n_losses": len(losses)},
        None if losses else "no losing outcomes in scope")
    if rs:
        mean = sum(rs) / len(rs)
        se = _cluster_se(rs, [r.session for r in rows])
        z = 1.6449
        put("expected_net_R_given_fill", mean, "sample mean net R; session-cluster-robust 90% interval",
            {"interval_90": None if se is None else [round(mean - z * se, 4), round(mean + z * se, 4)]})
        srt = sorted(rs)
        q05 = _quantile(srt, TAIL_Q)
        tail = [x for x in srt if x <= q05] or [srt[0]]
        put("q05_net_R", q05, "empirical 5% quantile of net R given a fill (linear interpolation)")
        put("expected_shortfall_05_R", sum(tail) / len(tail), "mean net R of outcomes at or below q05",
            {"tail_n": len(tail)})
    else:
        for name in ("expected_net_R_given_fill", "q05_net_R", "expected_shortfall_05_R"):
            put(name, None, "empirical", sub_reason="no filled outcomes with net R")
    g, l = out["mean_gain_given_win_R"], out["mean_loss_given_loss_R"]
    if g["status"] == AVAILABLE and l["status"] == AVAILABLE:
        put("breakeven_win_rate_empirical", l["value"] / (g["value"] + l["value"]),
            "L / (G + L) from the empirical payoff ratio (scratches ignored)",
            {"payoff_ratio": round(g["value"] / l["value"], 4)})
    else:
        put("breakeven_win_rate_empirical", None, "L / (G + L)", sub_reason="payoff ratio unavailable")
    mae = [r.mae_r for r in rows if r.mae_r is not None]
    if len(mae) < len(rows) or not rows:
        out["expected_adverse_excursion_R"] = _unavailable(
            f"MAE recorded on {len(mae)} of {len(rows)} outcomes in scope; the source does not store excursions",
            **base, method="mean MAE in R")
    else:
        put("expected_adverse_excursion_R", sum(mae) / len(mae), "mean MAE in R")
    return out


# --------------------------------------------------------------------------- the engine
def estimate(plan: TradePlan, records: Iterable[OutcomeRecord], *, enforce: bool = True) -> dict[str, Any]:
    """All plan quantities from outcomes settled before ``plan.decision_date``.

    ``enforce=False`` is the evaluator's diagnostic mode: thin probabilities keep
    their number beside status UNAVAILABLE. Product callers keep the default.
    """
    as_of = plan.decision_date
    keys = sorted(plan.strata)
    plan_cell = tuple(str(plan.strata[k]) for k in keys)
    header: dict[str, Any] = {
        "engine": ENGINE_VERSION, "as_of": as_of.isoformat(), "family": plan.family,
        "horizon_sessions": plan.horizon_sessions, "strata": dict(plan.strata),
        "embargo": f"outcome session > {plan.horizon_sessions}+{HOLIDAY_BUFFER} weekdays before as_of and settled before as_of",
        "thresholds": {"min_settled": MIN_SETTLED, "min_sessions": MIN_SESSIONS},
        "extra_cost_R": plan.extra_cost_R,
    }
    rr = None
    if plan.entry > plan.stop > 0 and plan.target > plan.entry:
        rr = (plan.target - plan.entry) / (plan.entry - plan.stop)
    header["planned_reward_risk"] = None if rr is None else round(rr, 4)
    header["breakeven_win_rate_planned"] = (
        None if rr is None else {
            "status": AVAILABLE, "value": round((1 + plan.extra_cost_R) / (rr + 1), 4),
            "method": "(1 + extra cost) / (RR + 1): arithmetic from plan levels, assumes exits exactly at target/stop",
        })
    names = ("p_fill", "p_net_R_positive_given_fill", "p_net_R_positive", "p_target_before_stop",
             "mean_gain_given_win_R", "mean_loss_given_loss_R", "expected_net_R_given_fill",
             "expected_net_R_per_plan", "expected_adverse_excursion_R", "q05_net_R",
             "expected_shortfall_05_R", "breakeven_win_rate_empirical")
    fh = family_horizon(plan.family)
    problem = None
    if rr is None:
        problem = "invalid plan levels: need target > entry > stop > 0"
    elif fh is not None and fh != plan.horizon_sessions:
        problem = f"plan horizon {plan.horizon_sessions} differs from the family's rulebook horizon {fh}"
    if problem:
        return {**header, "status": UNAVAILABLE, "reason": problem,
                "quantities": {k: _unavailable(problem) for k in names}}
    rows = eligible(records, as_of, plan.horizon_sessions, plan.family)
    q: dict[str, Any] = {}
    q["p_fill"] = _probability(rows, lambda r: r.filled, plan_cell, keys, as_of, enforce=enforce)
    filled = [r for r in rows if r.filled and r.r_net is not None]
    q["p_net_R_positive_given_fill"] = _probability(
        filled, lambda r: r.r_net - plan.extra_cost_R > 0, plan_cell, keys, as_of, enforce=enforce)
    known_kind = [r for r in filled if r.outcome_kind]
    if len(known_kind) < len(filled) or not filled:
        q["p_target_before_stop"] = _unavailable(
            f"rulebook outcome kind recorded on {len(known_kind)} of {len(filled)} filled outcomes; "
            "a positive net R does not distinguish a target hit from a profitable horizon mark",
            n=len(filled), sessions=len({r.session for r in filled}), as_of=as_of.isoformat())
    else:
        q["p_target_before_stop"] = _probability(
            filled, lambda r: r.outcome_kind == "WIN", plan_cell, keys, as_of, enforce=enforce)
    q.update(_magnitudes(filled, plan, keys, plan_cell, as_of))
    pf, pw, er = q["p_fill"], q["p_net_R_positive_given_fill"], q["expected_net_R_given_fill"]
    if pf["status"] == AVAILABLE and pw["status"] == AVAILABLE:
        q["p_net_R_positive"] = {"status": AVAILABLE, "value": round(pf["value"] * pw["value"], 4),
                                 "method": "P(fill) x P(net R > 0 | fill); a no-fill is 0R",
                                 "reason": None, "as_of": as_of.isoformat()}
    else:
        q["p_net_R_positive"] = _unavailable(pf.get("reason") or pw.get("reason") or "inputs unavailable",
                                             as_of=as_of.isoformat())
    if pf["status"] == AVAILABLE and er["status"] == AVAILABLE:
        q["expected_net_R_per_plan"] = {"status": AVAILABLE, "value": round(pf["value"] * er["value"], 4),
                                        "method": "P(fill) x E[net R | fill]; a no-fill costs 0R",
                                        "reason": None, "as_of": as_of.isoformat()}
    else:
        q["expected_net_R_per_plan"] = _unavailable(pf.get("reason") or er.get("reason") or "inputs unavailable",
                                                    as_of=as_of.isoformat())
    available = [k for k in names if q[k]["status"] == AVAILABLE]
    return {**header, "status": AVAILABLE if available else UNAVAILABLE,
            "reason": None if available else "no quantity met the evidence thresholds",
            "eligible_outcomes": len(rows), "eligible_sessions": len({r.session for r in rows}),
            "quantities": {k: q[k] for k in names}}


# --------------------------------------------------------------------------- ledger adapter
_STRATA_FIELDS = ("setup", "entry_state", "sector", "reason_code", "regime", "selection_result", "recommendation_tier")


def _day(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def normalize_forward_row(row: Mapping[str, Any]) -> tuple[OutcomeRecord | None, str]:
    """One forward_evidence.jsonl row -> (record, "") or (None, exclusion reason)."""
    later = row.get("later_outcome")
    if not isinstance(later, Mapping):
        return None, "unsettled (later_outcome null)"
    session = _day(row.get("market_timestamp"))
    if session is None:
        return None, "no market_timestamp"
    strata = {k: str(row.get(k) or "") for k in _STRATA_FIELDS}
    common = dict(session=session, symbol=str(row.get("symbol") or "").upper(),
                  settled_on=_day(later.get("settled_at")), strata=strata)
    spec = str(later.get("eval_spec") or "")
    cls = str(row.get("counterfactual_classification") or "")
    if spec:
        if cls == "UNMEASURED":
            return None, "rulebook row UNMEASURED (no levels / no bars)"
        r = _finite(later.get("counterfactual_R"))
        if cls == "NOT_TRIGGERED":
            # classify_rulebook: NOT_TRIGGERED <=> rulebook outcome NO_FILL (R stored as 0.0)
            return OutcomeRecord(family=spec, filled=False, r_net=None, positive=False, **common), ""
        if r is None:
            return None, "rulebook row without counterfactual_R"
        kind = row.get("rulebook_outcome") or later.get("rulebook_outcome")
        return OutcomeRecord(family=spec, filled=True, r_net=r, positive=r > 0,
                             outcome_kind=str(kind) if kind else None,
                             mae_r=_finite(later.get("mae_R")), **common), ""
    ret = _finite(later.get("forward_return_pct"))
    if ret is None:
        return None, "legacy row without forward_return_pct"
    # Legacy 5-session close-to-close move from the decision close: no fill, no stop path, no R.
    return OutcomeRecord(family=LEGACY_FAMILY, filled=None, r_net=None, positive=ret > 0, **common), ""


def _dedupe_key(row: Mapping[str, Any], rec: OutcomeRecord) -> tuple:
    return (rec.family, rec.symbol, rec.session, row.get("entry"), row.get("stop"), row.get("target"))


def load_forward_ledger(path: str | Path = DEFAULT_LEDGER) -> tuple[list[OutcomeRecord], dict[str, Any]]:
    """Stream the ledger read-only; returns (records, accounting of every row)."""
    records: list[OutcomeRecord] = []
    seen: set[tuple] = set()
    excluded: Counter = Counter()
    families: Counter = Counter()
    total = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except ValueError:
                excluded["unparseable JSON line"] += 1
                continue
            if not isinstance(row, Mapping):
                excluded["not an object"] += 1
                continue
            rec, why = normalize_forward_row(row)
            if rec is None:
                excluded[why] += 1
                continue
            key = _dedupe_key(row, rec)
            if key in seen:
                excluded[f"duplicate decision ({rec.family}: same symbol/session/levels, later cycle)"] += 1
                continue
            seen.add(key)
            families[rec.family] += 1
            records.append(rec)
    return records, {"rows_read": total, "records": len(records), "families": dict(families),
                     "excluded": dict(excluded)}


# --------------------------------------------------------------------------- evaluator
def _clip(p: float) -> float:
    return min(1 - 1e-6, max(1e-6, p))


def brier(ps: Sequence[float], ys: Sequence[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)


def log_loss(ps: Sequence[float], ys: Sequence[int]) -> float:
    return -sum(y * math.log(_clip(p)) + (1 - y) * math.log(1 - _clip(p)) for p, y in zip(ps, ys)) / len(ps)


def reliability_table(ps: Sequence[float], ys: Sequence[int], bins: int = 10) -> list[dict[str, Any]]:
    table = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(ps) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if idx:
            table.append({"bin": f"[{lo:.1f},{hi:.1f})", "n": len(idx),
                          "mean_p": round(sum(ps[i] for i in idx) / len(idx), 4),
                          "observed": round(sum(ys[i] for i in idx) / len(idx), 4)})
    return table


def calibration_slope_intercept(ps: Sequence[float], ys: Sequence[int]) -> dict[str, Any]:
    """Logistic recalibration y ~ a + b*logit(p) by Newton-Raphson. Perfect calibration: a=0, b=1."""
    xs = [math.log(_clip(p) / (1 - _clip(p))) for p in ps]
    n = len(xs)
    mx = sum(xs) / n
    if n < 10 or math.sqrt(sum((x - mx) ** 2 for x in xs) / n) < 0.05:
        return {"status": UNAVAILABLE, "reason": "forecasts (near) constant: slope not identifiable"}
    if len(set(ys)) < 2:
        return {"status": UNAVAILABLE, "reason": "outcomes all one class"}
    a, b = 0.0, 1.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in zip(xs, ys):
            z = max(-35.0, min(35.0, a + b * x))
            mu = 1 / (1 + math.exp(-z))
            w = mu * (1 - mu)
            g0 += y - mu
            g1 += (y - mu) * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return {"status": UNAVAILABLE, "reason": "singular information matrix"}
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-9:
            break
    return {"status": AVAILABLE, "intercept": round(a, 4), "slope": round(b, 4)}


def score_forecasts(ps: Sequence[float], ys: Sequence[int]) -> dict[str, Any]:
    if not ps:
        return {"n": 0, "status": UNAVAILABLE, "reason": "no forecasts"}
    return {"n": len(ps), "brier": round(brier(ps, ys), 5), "log_loss": round(log_loss(ps, ys), 5),
            "mean_p": round(sum(ps) / len(ps), 4), "observed_rate": round(sum(ys) / len(ys), 4),
            "reliability": reliability_table(ps, ys), "calibration": calibration_slope_intercept(ps, ys)}


def evaluate_rolling(records: Sequence[OutcomeRecord], family: str, *, horizon: int,
                     strata_keys: Sequence[str] = (), target: str = "p_net_R_positive_given_fill",
                     require_settled_before: bool = True, snapshot: date | None = None,
                     holiday_buffer: int = HOLIDAY_BUFFER) -> dict[str, Any]:
    """Rolling-origin chronological evaluation: every test session is forecast only from outcomes
    eligible before it (embargo), by the engine and by a base-rate forecaster (Jeffreys-smoothed
    pooled training frequency, no strata, no clustering).

    A test session is scored only when its own window had closed by the ledger ``snapshot``
    (latest settlement date): rows of an open window settle early only when the stop or target
    already hit, so they are a biased sample of that session.
    """
    fam = [r for r in records if r.family == family]
    if snapshot is None:
        snapshot = max((r.settled_on for r in fam if r.settled_on), default=None)
    if target == "p_fill":
        event = lambda r: r.filled                                      # noqa: E731
    elif target == "p_net_R_positive_given_fill":
        event = lambda r: (r.r_net > 0) if (r.filled and r.r_net is not None) else None  # noqa: E731
    elif target == "p_positive":
        event = lambda r: r.positive                                    # noqa: E731
    else:
        raise ValueError(target)
    sessions = sorted({r.session for r in fam})
    eng_p: list[float] = []
    base_p: list[float] = []
    ys: list[int] = []
    gated: list[bool] = []
    per_session = []
    for s in sessions:
        test = [r for r in fam if r.session == s and event(r) is not None]
        if snapshot is None or weekdays_between(s, snapshot) <= horizon + HOLIDAY_BUFFER:
            per_session.append({"session": s.isoformat(), "test_n": len(test),
                                "skipped": "window still open at the ledger snapshot (early settlements are biased)"})
            continue
        train = [r for r in eligible(fam, s, horizon, require_settled_before=require_settled_before,
                                     holiday_buffer=holiday_buffer) if event(r) is not None]
        if not test or not train:
            per_session.append({"session": s.isoformat(), "test_n": len(test), "train_n": len(train),
                                "skipped": "no eligible training outcomes" if test else "no test outcomes"})
            continue
        yt = [1.0 if event(r) else 0.0 for r in train]
        p_base = (PRIOR_A + sum(yt)) / (PRIOR_A + PRIOR_B + len(yt))
        cache: dict[tuple, tuple[float, bool]] = {}
        keys = sorted(strata_keys)
        for r in test:
            cell = _cell(r, keys)
            if cell not in cache:
                res = _probability(train, event, cell, keys, s, enforce=False)
                cache[cell] = (res["value"], res["status"] == AVAILABLE)
            p, ok = cache[cell]
            eng_p.append(p)
            base_p.append(p_base)
            ys.append(1 if event(r) else 0)
            gated.append(ok)
        per_session.append({"session": s.isoformat(), "test_n": len(test), "train_n": len(train),
                            "train_sessions": len({r.session for r in train}),
                            "engine_available": all(cache[c][1] for c in cache), "base_rate": round(p_base, 4)})
    eng = score_forecasts(eng_p, ys)
    base = score_forecasts(base_p, ys)
    skill = None
    if eng.get("brier") is not None and base.get("brier"):
        skill = round(1 - eng["brier"] / base["brier"], 4)
    sel = [i for i, g in enumerate(gated) if g]
    return {
        "family": family, "target": target, "horizon": horizon, "strata": list(strata_keys),
        "training_rule": "settled before the test session" if require_settled_before
        else "window closed before the test session (knowable in principle)",
        "embargo_weekdays": horizon + holiday_buffer,
        "snapshot": None if snapshot is None else snapshot.isoformat(),
        "sessions_in_family": len(sessions), "forecasts": len(ys),
        "coverage_available": round(len(sel) / len(ys), 4) if ys else 0.0,
        "engine_diagnostic": eng, "base_rate": base, "brier_skill_vs_base": skill,
        "engine_gated_only": score_forecasts([eng_p[i] for i in sel], [ys[i] for i in sel]),
        "per_session": per_session,
        "note": "engine_diagnostic scores the posterior means even where the product would show UNAVAILABLE",
    }


def _early_settlement_bias(records: Sequence[OutcomeRecord]) -> dict[str, Any]:
    """Rulebook rows of sessions whose window was still open at the snapshot vs closed windows."""
    out = {}
    for fam in sorted({r.family for r in records if r.family != LEGACY_FAMILY}):
        rows = [r for r in records if r.family == fam]
        snap = max((r.settled_on for r in rows if r.settled_on), default=None)
        h = family_horizon(fam) or 10
        if snap is None:
            continue
        for label, keep in (("window_closed", True), ("window_open", False)):
            sub = [r for r in rows if (weekdays_between(r.session, snap) > h + HOLIDAY_BUFFER) == keep]
            filled = [r for r in sub if r.filled and r.r_net is not None]
            out[f"{fam}|{label}"] = {
                "rows": len(sub), "sessions": len({r.session for r in sub}),
                "fill_rate": round(sum(1 for r in sub if r.filled) / len(sub), 4) if sub else None,
                "positive_rate_given_fill": round(sum(1 for r in filled if r.r_net > 0) / len(filled), 4) if filled else None,
                "mean_net_R_given_fill": round(sum(r.r_net for r in filled) / len(filled), 4) if filled else None,
            }
    return out


def evaluate_ledger(path: str | Path = DEFAULT_LEDGER) -> dict[str, Any]:
    records, accounting = load_forward_ledger(path)
    out: dict[str, Any] = {"engine": ENGINE_VERSION, "ledger": str(path), "accounting": accounting, "evaluations": []}
    for fam in sorted(accounting["families"]):
        h = family_horizon(fam) or 10
        if fam == LEGACY_FAMILY:
            specs = [("p_positive", ()), ("p_positive", ("entry_state",))]
        else:
            specs = [("p_fill", ()), ("p_fill", ("entry_state",)),
                     ("p_net_R_positive_given_fill", ()), ("p_net_R_positive_given_fill", ("entry_state",)),
                     ("p_net_R_positive_given_fill", ("sector",))]
        for strict in (True, False):
            for target, keys in specs:
                out["evaluations"].append(evaluate_rolling(records, fam, horizon=h, strata_keys=keys, target=target,
                                                           require_settled_before=strict))
        if fam != LEGACY_FAMILY:
            # Sensitivity only: no holiday buffer (a holiday inside the window can leak <= 2 bars).
            for target, keys in specs:
                ev = evaluate_rolling(records, fam, horizon=h, strata_keys=keys, target=target,
                                      require_settled_before=False, holiday_buffer=0)
                ev["sensitivity"] = "NO holiday buffer and knowable-in-principle training: optimistic, may leak"
                out["evaluations"].append(ev)
    out["early_settlement_bias"] = _early_settlement_bias(records)
    sims = [r for r in records if r.family != LEGACY_FAMILY]
    if sims:
        last = max(r.session for r in sims)
        fam = Counter(r.family for r in sims).most_common(1)[0][0]
        plan = TradePlan(entry=100.0, stop=95.0, target=110.0, decision_date=last + timedelta(days=21),
                         family=fam, strata={"entry_state": "near_setup"})
        out["example_plan_estimate"] = estimate(plan, records)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate the probability engine on the forward-evidence ledger (read-only).")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    result = evaluate_ledger(args.ledger)
    if args.out:
        from core.atomic_io import atomic_write_json

        atomic_write_json(args.out, result, sort_keys=False)
    else:
        print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
