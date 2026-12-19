"""Strategy monitor: for every strategy the system decides to trust, reduce, suspend, retire or restore, and says why.

A "strategy" here is whatever the caller keys its settled results by: a scanner setup, a registered lead, or
the exploration lane itself. Evidence is one number per decision date (the mean settled result of that day's
signals, after costs), so it is counted in independent trading days with a serial-correlation-robust error.

  TRUST     no conclusive loss.
  REDUCE    at least 20 days and losing, not conclusively: half weight.
  SUSPEND   at least 40 days, losing with 95% confidence and by at least 0.05R a signal: no paper capital.
            The strategy keeps being tracked in SHADOW, which is how a recovery is seen.
  RETIRE    still losing in shadow 120 sessions after suspension: its history is forgotten.
  RESTORE   40 fresh shadow days that are not losing (after suspension), or 60 that are winning with 95%
            confidence (after retirement, a relearn): TRUST again.

The monitor only ever removes paper capital or gives it back inside the existing limits. It never raises a
size, never labels anything VALIDATED and never touches a frozen prospective lane.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from product.adaptive.ranker import evidence

TRUST, REDUCE, SUSPEND, RETIRED = "TRUST", "REDUCE", "SUSPEND", "RETIRED"
WEIGHT = {TRUST: 1.0, REDUCE: 0.5, SUSPEND: 0.0, RETIRED: 0.0}


@dataclass
class MonitorConfig:
    horizon: int = 10
    window: int = 120                 # trading days of evidence kept per strategy
    min_days_reduce: int = 20
    min_days_suspend: int = 40
    meaningful_r: float = 0.05
    confidence: float = 0.95
    retire_after: int = 120
    relearn_days: int = 60
    min_signals: int = 1              # a day counts only if the strategy produced at least this many signals


class StrategyMonitor:
    def __init__(self, config: MonitorConfig | None = None):
        self.cfg = config or MonitorConfig()
        self.book: dict[str, dict] = {}
        self.journal: list[dict] = []
        self.clock = 0

    def _entry(self, key: str) -> dict:
        return self.book.setdefault(key, {"state": TRUST, "days": [], "since": self.clock, "changed": ""})

    def state(self, key: str) -> str:
        return self.book.get(key, {}).get("state", TRUST)

    def weight(self, key: str) -> float:
        return WEIGHT[self.state(key)]

    def blocked(self, keys) -> bool:
        """A candidate is kept if any of its strategies still holds paper capital; with none known it is kept."""
        keys = list(keys)
        return bool(keys) and all(self.weight(k) == 0.0 for k in keys)

    def _log(self, session: str, key: str, action: str, why: str, ev: dict) -> None:
        self.journal.append({"session": session, "strategy": key, "action": action, "why": why,
                             "days": ev.get("n"), "mean_r": ev.get("mean"), "upper_r": ev.get("upper"), "lower_r": ev.get("lower")})
        del self.journal[:-800]

    def feedback(self, results: dict[str, tuple[float, int]], *, now: str) -> None:
        """One settled decision date: {strategy: (mean result in R after costs, number of signals)}."""
        c = self.cfg
        self.clock += 1
        for key, (mean_r, n) in results.items():
            if n < c.min_signals:
                continue
            e = self._entry(key)
            e["days"].append(float(mean_r))
            del e["days"][:-c.window]
            ev = evidence(e["days"], c.horizon, c.confidence)
            st = e["state"]
            if st in (TRUST, REDUCE):
                if ev["n"] >= c.min_days_suspend and ev["upper"] is not None and ev["upper"] < 0 and ev["mean"] <= -c.meaningful_r:
                    self._set(e, key, SUSPEND, now, f"lost {-ev['mean']:.3f}R a signal after costs over {ev['n']} trading days "
                                                    f"(95% bound {ev['upper']:+.3f}R); paper capital removed, tracked in shadow", ev)
                elif ev["n"] >= c.min_days_reduce and ev["mean"] < 0:
                    if st != REDUCE:
                        self._set(e, key, REDUCE, now, f"losing {-ev['mean']:.3f}R a signal over {ev['n']} days, not conclusively; half weight",
                                  ev, keep=True)
                elif st == REDUCE:
                    self._set(e, key, TRUST, now, f"no longer losing ({ev['mean']:+.3f}R over {ev['n']} days)", ev, keep=True)
            elif st == SUSPEND:
                if ev["n"] >= c.min_days_suspend and ev["mean"] >= 0:
                    self._set(e, key, TRUST, now, f"restored: {ev['n']} shadow days since suspension were not losing ({ev['mean']:+.3f}R)", ev)
                elif self.clock - e["since"] >= c.retire_after and ev["mean"] < 0:
                    self._set(e, key, RETIRED, now, f"retired: still losing in shadow {self.clock - e['since']} sessions after suspension "
                                                    f"({ev['mean']:+.3f}R); its history is forgotten", ev)
            elif st == RETIRED:
                if ev["n"] >= c.relearn_days and ev["lower"] is not None and ev["lower"] > 0:
                    self._set(e, key, TRUST, now, f"relearned: {ev['n']} fresh shadow days were profitable after costs with 95% confidence "
                                                  f"({ev['mean']:+.3f}R)", ev)

    def _set(self, e: dict, key: str, state: str, now: str, why: str, ev: dict, *, keep: bool = False) -> None:
        action = {TRUST: "RESTORE" if e["state"] in (SUSPEND, RETIRED) else "TRUST", REDUCE: "REDUCE", SUSPEND: "SUSPEND", RETIRED: "RETIRE"}[state]
        e["state"], e["changed"] = state, now
        if not keep:
            e["days"], e["since"] = [], self.clock          # the comparison restarts on fresh evidence
        self._log(now, key, action, why, ev)

    def summary(self) -> dict:
        c = self.cfg
        rows = {}
        for key, e in sorted(self.book.items()):
            ev = evidence(e["days"], c.horizon, c.confidence)
            rows[key] = {"state": e["state"], "weight": WEIGHT[e["state"]], "since": e["changed"], "days": ev["n"],
                         "mean_r": ev["mean"], "upper_r": ev["upper"], "lower_r": ev["lower"]}
        return {"strategies": rows, "journal": self.journal[-40:],
                "counts": {s: sum(1 for e in self.book.values() if e["state"] == s) for s in (TRUST, REDUCE, SUSPEND, RETIRED)}}

    def to_state(self) -> dict:
        return {"schema": "strategy-monitor/1", "config": asdict(self.cfg), "book": self.book, "journal": self.journal, "clock": self.clock}

    @classmethod
    def from_state(cls, raw: dict) -> "StrategyMonitor":
        m = cls(MonitorConfig(**raw["config"]))
        m.book, m.journal, m.clock = raw["book"], raw["journal"], int(raw["clock"])
        return m
