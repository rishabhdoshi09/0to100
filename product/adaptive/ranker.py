"""The adaptive ranker and its governor.

Each session:  decide()   scores today's candidates with every learner, blends the champion with the
                          non-adaptive benchmark by the governor's influence, and remembers the cohort.
Later:         feedback() receives that cohort's settled outcomes (only when its holding period has
                          ended), scores every learner on it BEFORE any of them learns from it, detects
                          drift, re-selects the champion and applies the rollback and safety rules.

Rollback is graded and evidence-based (owner's defaults):
  - evidence is counted in independent trading days (one per decision date), inside the current regime
    and after the last detected break, with a serial-correlation-robust standard error;
  - ROLLBACK needs >= 20 such days, the adaptive lane trailing the benchmark with 95% confidence, and by
    at least 0.10R per trade; a negative but inconclusive result (>= 10 days) halves the influence;
  - losses the benchmark suffered equally cancel in the paired difference;
  - IMMEDIATE SAFETY STOPS need no statistics: a data-integrity failure, an invalid model output, any
    risk-limit breach, or an adaptive-lane drawdown more than 1% of capital deeper than the benchmark's.
    Control stays with the benchmark until the graded rule clears it (>= 20 fresh days, not trailing).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from product.adaptive import learners as L

TRUST, REDUCE, ROLLED_BACK, SAFETY_STOP, COLD = "TRUST", "REDUCE", "ROLLED_BACK", "SAFETY_STOP", "COLD_START"
INFLUENCE = {TRUST: 1.0, REDUCE: 0.5, ROLLED_BACK: 0.0, SAFETY_STOP: 0.0, COLD: 0.0}


@dataclass
class Config:
    top: int = 5
    horizon: int = 10
    min_days: int = 20
    min_days_reduce: int = 10
    meaningful_r: float = 0.10
    confidence: float = 0.95
    capital: float = 1e7
    daily_risk_rupees: float = 50_000.0      # one exploration trade a day at 0.5% of capital (the lane's capacity)
    drawdown_stop_pct: float = 1.0
    champion_margin: float = 0.01
    champion_patience: int = 5
    ph_delta: float = 0.5                    # Page-Hinkley on the standardised champion IC stream
    ph_lambda: float = 12.0
    break_cooldown: int = 20
    flip_cosine: float = -0.3                # fast and slow learners pointing in opposite directions
    ew_half_life: float = 15.0
    max_history: int = 800
    # Second detector (product/adaptive/changepoint.py). ADOPTED 22 Dec 2026 after passing its pre-registered synthetic
    # test (lab/BOCD_PREREG.md; docs/research/bocd_lab_2026-12-22.md). QT_ADAPTIVE_BOCD=0 turns it off. Its settings are
    # never written into the saved config, so states stay loadable by builds that predate it.
    bocd: bool = True
    bocd_expected_run: float = 120.0
    bocd_threshold: float = 0.5


def _rank01(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def _ic(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(_rank01(a), _rank01(b))[0, 1])


def evidence(x, horizon: int, confidence: float = 0.95) -> dict:
    """Mean of a daily paired difference with a Newey-West standard error (overlapping holding periods)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(x.mean()) if n else 0.0, "se": None, "upper": None, "lower": None}
    xc = x - x.mean()
    g0 = float(xc @ xc) / n
    lag = min(horizon, n // 3)
    var = g0 + 2 * sum((1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / n for k in range(1, lag + 1))
    se = math.sqrt(max(var, 0.25 * g0) / n)
    q = float(stats.t.ppf(confidence, n - 1))
    return {"n": n, "mean": float(x.mean()), "se": se, "upper": float(x.mean() + q * se), "lower": float(x.mean() - q * se)}


def graded(x, cfg: Config) -> tuple[str, dict]:
    """The graded rule on a series of daily (adaptive minus benchmark) results, in R per trade."""
    ev = evidence(x, cfg.horizon, cfg.confidence)
    if ev["n"] >= cfg.min_days and ev["upper"] is not None and ev["upper"] < 0 and ev["mean"] <= -cfg.meaningful_r:
        return ROLLED_BACK, ev
    if ev["n"] >= cfg.min_days_reduce and ev["mean"] < 0:
        return REDUCE, ev
    return TRUST, ev


class AdaptiveRanker:
    def __init__(self, features: list[str], config: Config | None = None):
        self.features = list(features)
        self.cfg = config or Config()
        self.bank = L.Bank(len(self.features))
        self.pending: dict[str, dict] = {}
        self.history: list[dict] = []
        self.journal: list[dict] = []
        self.state = COLD
        self.champion = "slow"
        self.breaks: list[str] = []
        self.window_start = 0                 # index into history where the current comparison began
        self.stop_reason = ""
        self._ph = {"n": 0, "mean": 0.0, "var": 1e-4, "m": 0.0, "min": 0.0, "since": 0}
        self._lead: dict[str, int] = {}
        self._ew: dict[str, float] = {}
        self._pnl = {"final": 0.0, "final_peak": 0.0, "bench": 0.0, "bench_peak": 0.0}
        self.cohorts = 0
        self._bocd = None
        import os
        if self.cfg.bocd and os.environ.get("QT_ADAPTIVE_BOCD", "1") != "0":
            from product.adaptive.changepoint import OnlineBOCD
            self._bocd = OnlineBOCD(expected_run=self.cfg.bocd_expected_run, threshold=self.cfg.bocd_threshold)

    # ---------------------------------------------------------------- decide --
    def influence(self) -> float:
        return INFLUENCE[self.state]

    def _log(self, session: str, action: str, why: str, **extra) -> None:
        self.journal.append({"session": session, "action": action, "why": why, **extra})
        del self.journal[:-600]

    def decide(self, session: str, ids: list[str], X: np.ndarray, bench: np.ndarray, *, regime: str = "",
               context: dict | None = None, clusters: list[str] | None = None) -> dict:
        ctx = context or {}
        X = np.asarray(X, dtype=float)
        bench = np.asarray(bench, dtype=float)
        bad = ~np.isfinite(X)
        integrity = bool(ctx.get("data_integrity_failed")) or (X.size > 0 and bad.mean() > 0.2)
        X = np.where(bad, 0.0, X)
        thetas = self.bank.thetas(regime)
        scores = {k: (X @ th if th is not None else None) for k, th in thetas.items()}
        champ = self.champion if scores.get(self.champion) is not None else next(
            (k for k in ("slow", "medium", "expanding", "rolling", "fast", "regime", "post_break") if scores.get(k) is not None), None)
        if integrity:
            self._stop(session, "data-integrity failure in today's inputs")
        if ctx.get("risk_limit_breach"):
            self._stop(session, f"risk-limit breach: {ctx.get('risk_limit_breach')}")
        adaptive = scores.get(champ) if champ else None
        if adaptive is not None and (not np.all(np.isfinite(adaptive)) or (len(adaptive) > 1 and np.std(adaptive) == 0)):
            self._stop(session, f"invalid model output from learner '{champ}'")
            adaptive = None
        if self.state == COLD and adaptive is not None:
            self.state = TRUST
            self._log(session, "TRUST", f"learner '{champ}' has enough settled outcomes to rank")
        w = self.influence() if adaptive is not None else 0.0
        if ctx.get("abnormal_volatility") or ctx.get("abnormal_liquidity"):
            w *= 0.5
        brank = _rank01(bench) if len(bench) > 1 else np.zeros(len(bench))
        final = brank if adaptive is None else (1 - w) * brank + w * _rank01(adaptive)
        # Ascending ordinal ranks reverse equal scores when sorted descending.
        # Zero influence must preserve the fixed rule including its tie order.
        if w == 0:
            order = np.argsort(-bench, kind="mergesort")
            final = np.empty(len(order), dtype=float)
            final[order] = np.linspace(1., 0., len(order)) if len(order) > 1 else 0.
        else:
            order = np.argsort(-final, kind="mergesort")
        crowded = False
        if clusters is not None and len(order) > self.cfg.top:
            order, crowded = _spread(order, clusters, self.cfg.top)
        self.pending[session] = {"ids": list(ids), "X": X, "regime": regime, "bench": bench, "final": final,
                                 "scores": {k: v for k, v in scores.items() if v is not None},
                                 "champion": champ, "influence": w, "order": order.tolist()}
        return {"order": order, "final": final, "influence": w, "champion": champ, "state": self.state,
                "adaptive_available": adaptive is not None, "crowding": crowded,
                "abnormal": bool(ctx.get("abnormal_volatility") or ctx.get("abnormal_liquidity"))}

    def _stop(self, session: str, why: str) -> None:
        if self.state != SAFETY_STOP:
            self.state, self.stop_reason = SAFETY_STOP, why
            self.window_start = len(self.history)
            self._log(session, "SAFETY_STOP", why + "; the non-adaptive ranking has control until the graded rule clears it")

    # -------------------------------------------------------------- feedback --
    def feedback(self, decision_session: str, y: np.ndarray, *, now: str = "") -> dict | None:
        """Settled net R for every candidate of one past session (0 for a valid never-filled buy-stop).

        NaN marks an UNKNOWN outcome (missing or invalid data). Unknown outcomes are never labels (22 Dec 2026: they
        used to become 0R through nan_to_num): every learner and the benchmark are scored on the same known subset,
        and only known rows reach the learners."""
        c = self.pending.pop(decision_session, None)
        if c is None:
            return None
        y = np.asarray(y, dtype=float)
        known = np.isfinite(y)
        if len(y) != len(c["bench"]) or known.sum() < 5:
            self._log(now or decision_session, "NO_LEARNING", f"session {decision_session}: {int(known.sum())} known outcomes "
                      f"of {len(y)}; nothing learned")
            return None
        if not known.all():
            keep = np.flatnonzero(known)
            remap = {int(old): new for new, old in enumerate(keep)}
            c = dict(c, X=c["X"][keep], bench=c["bench"][keep], final=c["final"][keep],
                     scores={k: v[keep] for k, v in c["scores"].items()},
                     order=[remap[int(i)] for i in (c.get("order") or []) if int(i) in remap])
            y = y[keep]
        k = min(self.cfg.top, len(y))
        row = {"d": decision_session, "regime": c["regime"], "n": len(y), "mean": float(y.mean()) if len(y) else 0.0,
               "influence": c["influence"], "champion": c["champion"], "ic": {}, "top": {}}
        arms = dict(c["scores"])
        arms["benchmark"] = c["bench"]
        arms["final"] = c["final"]
        if c["champion"] in c["scores"]:
            arms["adaptive"] = c["scores"][c["champion"]]
        for name, s in arms.items():
            row["ic"][name] = _ic(s, y)
            row["top"][name] = float(y[np.argsort(-s, kind="mergesort")[:k]].mean()) if k else 0.0
        if "order" in c and k:
            row["top"]["final"] = float(y[np.asarray(c["order"][:k])].mean())
        self.history.append(row)
        if len(self.history) > self.cfg.max_history:
            drop = len(self.history) - self.cfg.max_history
            del self.history[:drop]
            self.window_start = max(0, self.window_start - drop)
        self.cohorts += 1
        now = now or decision_session
        a = 0.5 ** (1.0 / self.cfg.ew_half_life)
        for name, v in row["ic"].items():
            self._ew[name] = a * self._ew.get(name, v) + (1 - a) * v
        broke = self._detect(row, now)
        if len(y) >= 5:
            self.bank.add(c["X"], y - y.mean(), c["regime"])
        self._select_champion(now, force=broke)
        self._safety(row, now)
        self._govern(now)
        return row

    def _detect(self, row: dict, now: str) -> bool:
        """Regime change: the champion's ranking skill falls (Page-Hinkley), or fast and slow learners point opposite ways."""
        x = row["ic"].get("adaptive")
        p = self._ph
        p["since"] += 1
        fired, why = False, ""
        if x is not None:
            p["n"] += 1
            if p["n"] > 10:
                z = (p["mean"] - x) / math.sqrt(max(p["var"], 1e-6))
                p["m"] += z - self.cfg.ph_delta
                p["min"] = min(p["min"], p["m"])
                if p["m"] - p["min"] > self.cfg.ph_lambda and p["since"] > self.cfg.break_cooldown:
                    fired, why = True, f"the champion's ranking skill fell persistently (Page-Hinkley {p['m'] - p['min']:.1f})"
            g = 1.0 / min(p["n"], 60)
            d = x - p["mean"]
            p["mean"] += g * d
            p["var"] = (1 - g) * p["var"] + g * d * d
            if self._bocd is not None:
                b = self._bocd.update(x)
                if not fired and b["fired"] and p["since"] > self.cfg.break_cooldown:
                    fired, why = True, (f"the champion's ranking skill entered a new regime (Bayesian changepoint: "
                                        f"P(run < {self._bocd.short} sessions) = {b['p_short']:.2f})")
        th = self.bank.thetas(row["regime"])
        f, s = th.get("fast"), th.get("slow")
        if not fired and f is not None and s is not None and p["since"] > self.cfg.break_cooldown:
            nf, ns = np.linalg.norm(f), np.linalg.norm(s)
            if nf > 0 and ns > 0 and float(f @ s) / (nf * ns) < self.cfg.flip_cosine and self._ew.get("fast", 0) > self._ew.get("slow", 0) + 0.02:
                fired, why = True, "recent outcomes reward the opposite of what long history rewarded (fast and slow learners disagree in sign)"
        if fired:
            if self._bocd is not None:
                self._bocd.reset()
            self.breaks.append(now)
            self._ph.update({"n": 0, "mean": 0.0, "var": 1e-4, "m": 0.0, "min": 0.0, "since": 0})
            self.window_start = len(self.history)
            self.bank.post_break.reset()
            self._log(now, "REGIME_CHANGE", why)
            self._log(now, "RELEARN", "a fresh learner now trains only on sessions after this break; the comparison with the benchmark restarts")
        return fired

    def _select_champion(self, now: str, *, force: bool) -> None:
        warm = [k for k, th in self.bank.thetas(self.history[-1]["regime"] if self.history else "").items() if th is not None]
        if not warm:
            return
        cur = self._ew.get(self.champion, -1.0) if self.champion in warm else -1.0
        best = max(warm, key=lambda k: self._ew.get(k, -1.0))
        if best == self.champion:
            self._lead.clear()
            return
        if self._ew.get(best, -1.0) > cur + self.cfg.champion_margin:
            self._lead[best] = self._lead.get(best, 0) + 1
        else:
            self._lead.pop(best, None)
        if self.champion not in warm or self._lead.get(best, 0) >= (1 if force else self.cfg.champion_patience):
            old = self.champion
            self.champion = best
            self._lead.clear()
            self._log(now, "REPLACE", f"learner '{best}' ({L.DESCRIPTION[best]}) ranked recent settled sessions better than '{old}' "
                                      f"(recent IC {self._ew.get(best, 0):+.3f} against {cur:+.3f})", champion=best, replaced=old)

    def _safety(self, row: dict, now: str) -> None:
        p = self._pnl
        p["final"] += row["top"].get("final", 0.0) * self.cfg.daily_risk_rupees
        p["bench"] += row["top"].get("benchmark", 0.0) * self.cfg.daily_risk_rupees
        p["final_peak"], p["bench_peak"] = max(p["final_peak"], p["final"]), max(p["bench_peak"], p["bench"])
        gap = (p["final_peak"] - p["final"]) - (p["bench_peak"] - p["bench"])
        if gap > self.cfg.drawdown_stop_pct / 100.0 * self.cfg.capital and self.state not in (SAFETY_STOP, ROLLED_BACK, COLD):
            self._stop(now, f"the adaptive lane's drawdown is Rs {gap:,.0f} deeper than the benchmark's (limit {self.cfg.drawdown_stop_pct:g}% of capital)")
            p["final_peak"], p["bench_peak"] = p["final"], p["bench"]

    def comparison(self) -> list[float]:
        """Daily adaptive-minus-benchmark results inside the current regime and after the last break or stop."""
        rows = self.history[self.window_start:]
        if not rows:
            return []
        regime = rows[-1]["regime"]
        return [r["top"]["adaptive"] - r["top"]["benchmark"] for r in rows if "adaptive" in r["top"] and r["regime"] == regime]

    def _govern(self, now: str) -> None:
        if self.state == COLD:
            return
        verdict, ev = graded(self.comparison(), self.cfg)
        if self.state in (SAFETY_STOP, ROLLED_BACK):
            if ev["n"] >= self.cfg.min_days and ev["mean"] >= 0:
                self._log(now, "TRUST", f"cleared: over {ev['n']} fresh trading days the adaptive ranking did not trail the benchmark "
                                        f"({ev['mean']:+.3f}R a trade)", evidence=ev)
                self.state, self.stop_reason = TRUST, ""
                self.window_start = len(self.history)
            return
        if verdict == self.state:
            return
        if verdict == ROLLED_BACK:
            self._log(now, "ROLLBACK", f"over {ev['n']} trading days in this regime the adaptive ranking trailed the benchmark by "
                                       f"{-ev['mean']:.3f}R a trade (95% bound {ev['upper']:+.3f}R); the benchmark ranking has control",
                      evidence=ev)
            self.window_start = len(self.history)
        elif verdict == REDUCE:
            self._log(now, "REDUCE", f"the adaptive ranking trails the benchmark by {-ev['mean']:.3f}R a trade over {ev['n']} days, "
                                     "not conclusively; its influence is halved", evidence=ev)
        else:
            self._log(now, "TRUST", f"the adaptive ranking no longer trails the benchmark ({ev['mean']:+.3f}R over {ev['n']} days)", evidence=ev)
        self.state = verdict

    # ------------------------------------------------------------- reporting --
    def summary(self, last: int = 60) -> dict:
        rows = self.history[-last:]

        def avg(key, arm):
            v = [r[key][arm] for r in rows if arm in r[key]]
            return round(float(np.mean(v)), 4) if v else None
        arms = sorted({a for r in rows for a in r["ic"]})
        ev = evidence(self.comparison(), self.cfg.horizon, self.cfg.confidence)
        return {"state": self.state, "influence": self.influence(), "champion": self.champion, "stop_reason": self.stop_reason,
                "cohorts_learned": self.cohorts, "breaks": self.breaks[-5:], "sessions_measured": len(rows),
                "ic": {a: avg("ic", a) for a in arms}, "top_five_r": {a: avg("top", a) for a in arms},
                "cohort_mean_r": round(float(np.mean([r["mean"] for r in rows])), 4) if rows else None,
                "adaptive_minus_benchmark": ev, "journal": self.journal[-25:],
                "learners": {k: L.DESCRIPTION[k] for k in L.NAMES}}

    # ----------------------------------------------------------- persistence --
    def to_state(self) -> dict:
        pend = {s: {"ids": c["ids"], "X": np.round(c["X"], 5).tolist(), "regime": c["regime"], "bench": np.round(c["bench"], 5).tolist(),
                    "final": np.round(c["final"], 5).tolist(), "scores": {k: np.round(v, 6).tolist() for k, v in c["scores"].items()},
                    "champion": c["champion"], "influence": c["influence"], "order": c.get("order")} for s, c in self.pending.items()}
        cfg = asdict(self.cfg)
        for k in ("bocd", "bocd_expected_run", "bocd_threshold"):
            cfg.pop(k, None)                       # rollback-safe: older builds reject unknown config keys
        extra = {"bocd_state": self._bocd.to_state()} if self._bocd is not None else {}
        return {**extra, "schema": "adaptive-ranker/1", "features": self.features, "config": cfg, "bank": self.bank.dump(),
                "pending": pend, "history": self.history, "journal": self.journal, "state": self.state, "champion": self.champion,
                "breaks": self.breaks, "window_start": self.window_start, "stop_reason": self.stop_reason, "ph": self._ph,
                "lead": self._lead, "ew": self._ew, "pnl": self._pnl, "cohorts": self.cohorts}

    @classmethod
    def from_state(cls, raw: dict) -> "AdaptiveRanker":
        r = cls(raw["features"], Config(**raw["config"]))
        r.bank = L.Bank.load(raw["bank"])
        for s, c in raw.get("pending", {}).items():
            r.pending[s] = {"ids": c["ids"], "X": np.asarray(c["X"], float), "regime": c["regime"], "bench": np.asarray(c["bench"], float),
                            "final": np.asarray(c["final"], float), "scores": {k: np.asarray(v, float) for k, v in c["scores"].items()},
                            "champion": c["champion"], "influence": c["influence"], "order": c.get("order")}
        r.history, r.journal, r.state, r.champion = raw["history"], raw["journal"], raw["state"], raw["champion"]
        r.breaks, r.window_start, r.stop_reason = raw["breaks"], raw["window_start"], raw["stop_reason"]
        r._ph, r._lead, r._ew, r._pnl, r.cohorts = raw["ph"], raw["lead"], raw["ew"], raw["pnl"], raw["cohorts"]
        if r._bocd is not None and raw.get("bocd_state"):
            from product.adaptive.changepoint import OnlineBOCD
            r._bocd = OnlineBOCD.from_state(raw["bocd_state"])
        return r


def _spread(order: np.ndarray, clusters: list[str], top: int, cap: int = 2) -> tuple[np.ndarray, bool]:
    """Crowding control: at most `cap` of the top picks from one cluster; later names of a full cluster step back."""
    head, tail, count, moved = [], [], {}, False
    for i in order:
        c = clusters[i]
        if len(head) < top and count.get(c, 0) >= cap and c:
            tail.append(i)
            moved = True
            continue
        if len(head) < top:
            count[c] = count.get(c, 0) + 1
            head.append(i)
        else:
            tail.append(i)
    rest = [i for i in order if i not in set(head)]
    return np.asarray(head + rest), moved
